# Pattern-Triggered Conditional Memory (PTCM)

Model checkpoints and test annotations for **Pattern-Triggered Conditional
Memory for Document Understanding with Frozen Language Models**. See Table II
in the paper for the reported results.

## Core module implementation

The [PTCM core modules](ptcm_core/README.md) illustrate the shared memory lookup, shallow injection, and intermediate readout in Fig. 2.

## Test data and weights

Download `ptcm-table-ii.tar` from [Release v0.1.0](https://github.com/ryj921/PTCM/releases/tag/v0.1.0). It contains six PTCM checkpoints, the test annotations for 4,194 judgments, and a checksum file.

```bash
mkdir -p assets
tar -xf ptcm-table-ii.tar -C assets
(cd assets && sha256sum -c SHA256SUMS.txt)
```

Get the candidate documents from [LeCaRDv2](https://github.com/THUIR/LeCaRDv2). Use the released test annotations to prepare the evaluation input.

```bash
python ptcm_rebuild_test.py \
  --candidates /path/to/LeCaRDv2/candidates \
  --annotations assets/ptcm-test-annotations.jsonl \
  --output ptcm-test
```

## Evaluation status

The reconstruction script prepares the test inputs from LeCaRDv2. The
inference and evaluation code will be added after manuscript submission.
