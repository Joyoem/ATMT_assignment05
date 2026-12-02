# ATMT Assignment 5 — Improving Decoding in NMT

Advanced Techniques of Machine Translation
University of Zurich, Autumn 2026

## Experimental Setup

We used our constant warmup Transformer from
Assignment 3 (previous BLEU: 22.58).
No new model was trained.

- Language pair: Czech to English
- GPU: NVIDIA GeForce RTX 3060
- Test set: 10,000 sentences
- Batch size: 1
- Seed: 42
- Maximum source length: 300
- Maximum generation steps: 100
- PyTorch: 2.15.0+cu132

## Results

### 1. Encoder Optimization

We tested 80 sentences with three beam sizes.

| Beam size | Original (s) | Optimized (s) | Speedup |
|---|---:|---:|---:|
| 1 | 5.448 | 3.637 | 1.498x |
| 3 | 16.065 | 10.619 | 1.513x |
| 5 | 26.834 | 17.747 | 1.512x |

Decoding time decreased by about 34%.
All 240 output sequence comparisons were identical.

[Full results](results/exp1/speed.csv)

### 2. Length Penalty

We used the same 80 sentences and beam size 5.

| Alpha | Average output words |
|---|---:|
| 0.0 | 9.0625 |
| 0.5 | 9.2000 |
| 0.7 | 9.2750 |
| 1.0 | 9.4750 |
| 2.0 | 10.2250 |

Average reference length: 10.5875 words.

Increasing alpha increased the average output length.

[Full results](results/exp2/length.csv)

### 3. Pruning Strategies

We used all 10,000 test sentences, beam size 5
and alpha 0.

| Method | BLEU | Time (s) | Time reduction |
|---|---:|---:|---:|
| No pruning | 22.7195 | 2127.93 | — |
| Absolute threshold (2.5) | 22.7226 | 1965.66 | 7.63% |
| Maximum candidates (3) | 22.7734 | 2044.05 | 3.94% |

Both strategies reduced decoding time while
maintaining similar BLEU scores.

[Full results](results/exp3/pruning.csv)

### Test Set Translations

- [No pruning](results/exp3/no_pruning.translations.txt)
- [Absolute threshold](results/exp3/absolute_ap2.5.translations.txt)
- [Maximum candidates](results/exp3/max_candidates_mc3.translations.txt)

## Repository Structure

| Path | Description |
|---|---|
| seq2seq/decode_original.py | Original decoder |
| seq2seq/decode.py | Optimized decoder |
| seq2seq/decode_length.py | Length normalization |
| seq2seq/decode_pruning.py | Two pruning strategies |
| scripts/ | Experiment scripts |
| jobs/ | Slurm job scripts |
| results/exp1/ | Speed comparison |
| results/exp2/ | Length penalty results |
| results/exp3/ | Pruning results and test translations |

## Reproduction

The experiments require the Assignment 3 checkpoint,
matching tokenizers and prepared test data.
These files are not included in the repository.

Expected paths:

    checkpoint.pt
    course_data/
        prepared/test.cz
        prepared/test.en
        tokenizers/cz-bpe-8000.model
        tokenizers/en-bpe-8000.model

Install the dependencies in requirements.txt.
Use a CUDA-enabled GPU environment.

Run the experiments in order:

    python scripts/experiment1_speed.py
    python scripts/experiment2_length.py
    python scripts/experiment3_pruning.py

The Slurm scripts in jobs/ use our original cluster
paths and may need adjustment on other machines.

## References

- Course toolkit:
  https://github.com/DaryaZareM/ATMT_2026
- Assignment 3:
  https://github.com/Joyoem/ATMT_assignment03
- Freitag and Al-Onaizan (2017).
  Beam Search Strategies for Neural Machine Translation.
  https://aclanthology.org/W17-3207/

## LLM Usage

ChatGPT was used to help understand the original code,
implement decoding changes, write experiment scripts,
analyze results and prepare documentation.
All reported results come from experiments run
on the cluster.
