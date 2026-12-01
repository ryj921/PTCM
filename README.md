# Pattern-Triggered Conditional Memory (PTCM)

Code and evaluation assets for **Pattern-Triggered Conditional Memory for Document
Understanding with Frozen Language Models**. See Table II in the paper for the
reported results.

| Path | Contents |
| --- | --- |
| [`ptcm_core/`](ptcm_core/README.md) | Suffix n-gram lookup, shallow injection, and intermediate readout from Fig. 2. The evaluator uses these modules. |
| [`evaluation/`](evaluation/) | Checkpoint loading, model inference, token windows, and metrics. |
| [`ptcm_rebuild_test.py`](ptcm_rebuild_test.py) | Reconstructs the test inputs from LeCaRDv2 and the released annotations. |
| [`evaluate.py`](evaluate.py) | Runs the released checkpoints and writes the computed metrics. |

## Download the weights and annotations

Download `ptcm-table-ii.tar` from [Release v0.1.0](https://github.com/ryj921/PTCM/releases/tag/v0.1.0).
It contains six PTCM checkpoints, the test annotations for 4,194 judgments, and a
checksum file. From the repository root, extract and verify the archive:

```bash
mkdir -p assets
tar -xf ptcm-table-ii.tar -C assets
(cd assets && sha256sum -c SHA256SUMS.txt)
```

## Reconstruct the test inputs

Download the candidate documents from [LeCaRDv2](https://github.com/THUIR/LeCaRDv2)
and point `--candidates` to the extracted candidates:

```bash
python ptcm_rebuild_test.py \
  --candidates /path/to/LeCaRDv2/candidates \
  --annotations assets/ptcm-test-annotations.jsonl \
  --output ptcm-test
```

## Evaluate the checkpoints

Use a CUDA-enabled PyTorch installation, Transformers with support for
[Qwen3.5-4B-Base](https://huggingface.co/Qwen/Qwen3.5-4B-Base), NumPy, and Safetensors.

```bash
python evaluate.py --weights-dir assets --test-dir ptcm-test --output metrics.json
```

The command evaluates all six checkpoints for structure segmentation, statutory
citation extraction, and judgment factor recognition. Use `--variant` to select
one checkpoint, or `--backbone /path/to/Qwen3.5-4B-Base` to load a local copy of
the backbone.
