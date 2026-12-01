# PTCM core modules

The evaluator uses these PyTorch modules for the memory computations in Fig. 2(a)–(b) and Sections III-B through III-D of the paper. The [repository README](../README.md) shows how to load the released checkpoints and run the evaluation.

| Component | Source | Computation |
| --- | --- | --- |
| Local memory lookup | [`EngramLookup`](engram_lookup.py) | Hashes suffix n-grams and concatenates the retrieved memory vectors by order and head. |
| Shallow injection | [`EngramLayer`](engram_layer.py) | Projects the retrieved memory to a value and uses a scalar gate to control the shallow residual. `DepthwiseCausalConv1d` implements the optional sequence operator on the gated values. |
| Intermediate readout | [`MiddleReadout`](readout.py) | Uses the current hidden state to modulate each feature of the retrieved memory and a separate scalar gate to scale the residual. |

The shallow module returns the updated hidden states, the original lookup result, and a mask marking positions with at least one complete n-gram. The intermediate reader uses that same lookup result together with the hidden states at its own depth. You can follow the two paths in Fig. 2 using this pseudocode.

```python
shallow_hidden, memory, valid = shallow(shallow_hidden, input_ids, attention_mask)
middle_hidden = frozen_blocks_between(shallow_hidden)
delta = readout(memory, middle_hidden, valid)
middle_hidden = (middle_hidden.float() + delta).to(middle_hidden.dtype)
```

In Fig. 2(c), PTCM-Direct initializes the memory tables and shallow module randomly before downstream adaptation. PTCM-Prelearned initializes them from pattern-guided pretraining. The modules above implement the memory mechanism shared by both routes. [`evaluation/inference.py`](../evaluation/inference.py) connects them to the backbone and task heads when loading the checkpoints.
