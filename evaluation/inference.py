"""Load the six Table II checkpoints onto the frozen Qwen text decoder."""

import re

import torch
from safetensors.torch import load_file
from torch import nn
from torch.nn import functional as F

from ptcm_core.engram_layer import EngramLayer
from ptcm_core.readout import MiddleReadout, rms

SHALLOW_LAYER = 2
READER_LAYER = 19
SHALLOW_PREFIX = f"backbone.backbone.model.layers.{SHALLOW_LAYER}.engram_layer."
READER_PREFIX = "task_adapter_v5."
LABEL_COUNTS = {"a": 4, "b": 5, "c": 9}


class ShallowContext(nn.Module):
    def __init__(self, memory_dim, hidden_dim, rank):
        super().__init__()
        self.memory_down = nn.Linear(memory_dim, rank, bias=False)
        self.context_down = nn.Linear(hidden_dim, rank, bias=False)
        self.up = nn.Linear(rank, hidden_dim, bias=False)

    def forward(self, memory, hidden):
        content = F.silu(self.memory_down(rms(memory)))
        context = 1 + torch.tanh(self.context_down(rms(hidden)))
        return self.up(content * context)


class FactorShallowLayer(EngramLayer):
    """Shallow layer used by the two factor-recognition checkpoints."""

    def __init__(self, *, context_rank, **kwargs):
        super().__init__(**kwargs)
        self.task_adapter = ShallowContext(self.d_mem, self.hidden_size, context_rank)

    def _project_value(self, memory, hidden_states):
        return self.value_proj(memory) + self.task_adapter(memory, hidden_states)


def _load_module(module, state, prefix):
    subset = {name[len(prefix):]: tensor for name, tensor in state.items() if name.startswith(prefix)}
    module.load_state_dict(subset, strict=True)
    return {prefix + name for name in subset}


class PTCMInference(nn.Module):
    def __init__(self, decoder, state, variant):
        super().__init__()
        self.decoder = decoder
        self.task = variant[0]
        if len(decoder.layers) != 32:
            raise ValueError("Expected the 32-layer Qwen3.5-4B-Base text decoder")

        ngram_slots = {}
        hash_heads = set()
        for name, tensor in state.items():
            match = re.fullmatch(r"lookup\.tables\.n(\d+)_h(\d+)\.weight", name.removeprefix(SHALLOW_PREFIX))
            if name.startswith(SHALLOW_PREFIX) and match:
                order, head = map(int, match.groups())
                ngram_slots[order] = tensor.shape[0]
                hash_heads.add(head)
        hidden_dim, memory_dim = state[SHALLOW_PREFIX + "value_proj.weight"].shape
        if hidden_dim != decoder.config.hidden_size:
            raise ValueError("Checkpoint hidden dimension differs from the backbone")
        conv = state.get(SHALLOW_PREFIX + "conv.conv.weight")
        shallow_args = dict(
            hidden_size=hidden_dim,
            ngram_orders=sorted(ngram_slots),
            num_hash_heads=len(hash_heads),
            d_mem=memory_dim,
            memory_slots_per_head=ngram_slots,
            conv_kernel_size=conv.shape[-1] if conv is not None else None,
        )
        if self.task == "c":
            context_rank = state[SHALLOW_PREFIX + "task_adapter.memory_down.weight"].shape[0]
            self.shallow = FactorShallowLayer(context_rank=context_rank, **shallow_args)
        else:
            self.shallow = EngramLayer(**shallow_args)

        local = state.get(READER_PREFIX + "local_context.conv.weight")
        if (local is not None) != (variant == "b-prelearned"):
            raise ValueError("The local citation context branch belongs to b-prelearned")
        rank = state[READER_PREFIX + "memory_down.weight"].shape[0]
        self.reader = MiddleReadout(memory_dim, hidden_dim, rank, local.shape[-1] if local is not None else None)
        self.head = nn.Linear(hidden_dim, LABEL_COUNTS[self.task])
        loaded = _load_module(self.shallow, state, SHALLOW_PREFIX)
        loaded |= _load_module(self.reader, state, READER_PREFIX)
        loaded |= _load_module(self.head, state, "head.classifier.")
        if self.task == "a":
            self.boundary_head = nn.Linear(hidden_dim, 1)
            loaded |= _load_module(self.boundary_head, state, "boundary_head.")
        remaining = state.keys() - loaded
        if remaining:
            raise ValueError(f"Checkpoint contains unmapped tensors: {sorted(remaining)}")

    @classmethod
    def from_checkpoint(cls, decoder, checkpoint, variant, device):
        state = load_file(str(checkpoint), device="cpu")
        return cls(decoder, state, variant).requires_grad_(False).eval().to(device)

    def forward(self, input_ids, attention_mask):
        shallow_result = None

        def inject_shallow(hidden):
            nonlocal shallow_result
            with torch.autocast(device_type=hidden.device.type, enabled=False):
                enhanced, memory, valid = self.shallow(hidden.float(), input_ids, attention_mask)
            shallow_result = memory, valid
            return enhanced.to(hidden.dtype)

        def inject_reader(hidden):
            if shallow_result is None:
                raise RuntimeError("The intermediate reader ran before the shallow lookup")
            memory, valid = shallow_result
            return (hidden.float() + self.reader(memory, hidden, valid)).to(hidden.dtype)

        def pre_hook(inject):
            def hook(module, args, kwargs):
                if args and torch.is_tensor(args[0]):
                    return (inject(args[0]), *args[1:]), kwargs
                return args, {**kwargs, "hidden_states": inject(kwargs["hidden_states"])}
            return hook

        def shallow_post_hook(module, args, output):
            if isinstance(output, tuple):
                return (inject_shallow(output[0]), *output[1:])
            if isinstance(output, list):
                return [inject_shallow(output[0]), *output[1:]]
            return inject_shallow(output)

        layer = self.decoder.layers[SHALLOW_LAYER]
        if self.task == "c":
            shallow_hook = layer.register_forward_pre_hook(pre_hook(inject_shallow), with_kwargs=True)
        else:
            shallow_hook = layer.register_forward_hook(shallow_post_hook)
        reader_hook = self.decoder.layers[READER_LAYER].register_forward_pre_hook(pre_hook(inject_reader), with_kwargs=True)
        try:
            hidden = self.decoder(
                input_ids=input_ids, attention_mask=attention_mask,
                output_hidden_states=False, return_dict=True, use_cache=False,
            ).last_hidden_state
        finally:
            reader_hook.remove()
            shallow_hook.remove()
        if self.task == "c":
            mask = attention_mask.unsqueeze(-1).to(hidden.dtype)
            hidden = (hidden * mask).sum(dim=1) / mask.sum(dim=1).clamp_min(1.0)
        return self.head(hidden.to(self.head.weight.dtype))


def load_decoder(backbone, device):
    from transformers import AutoConfig, AutoModelForCausalLM

    config = AutoConfig.from_pretrained(backbone)
    loader = AutoModelForCausalLM
    if config.model_type == "qwen3_5" and hasattr(config, "vision_config"):
        from transformers import Qwen3_5ForConditionalGeneration

        loader = Qwen3_5ForConditionalGeneration
    base = loader.from_pretrained(backbone, config=config, dtype=torch.bfloat16)
    decoder = getattr(base.model, "language_model", base.model)
    return decoder.requires_grad_(False).eval().to(device)
