# LaplaceAdapter

Implementation of *LaplaceAdapter: Laplace-based Bayesian Fine-tuning for Vision-Language Models*.

LaplaceAdapter (LA) models uncertainty in fitted CLIP class prototypes with a local Gaussian. Both encoders remain frozen. Linearization allows Jacobian reuse across draws, while Monte Carlo sampling adds inference cost (Table 6).

## Main results

The main comparison covers 11 datasets, two CLIP backbones, six shot settings (1, 2, 4, 8, 16 and 32), three support seeds and nine methods.

**Complete configurations (Table 1).** LA uses a temperature selected on the training support set (P2). The baselines use unit prediction temperature (T1). LA achieves accuracy close to CLAP. The table shows macro expected calibration error (ECE). Lower values indicate better calibration.

| Method and temperature | RN50 | ViT-B/16 |
| --- | ---: | ---: |
| LA · P2 | 2.320% | 2.313% |
| BayesAdapter (BA) · T1 | 4.169% | 3.863% |
| CLAP · T1 | 6.539% | 5.288% |

**Common temperature-selection rule (Table 3).** Under P3, each method and backbone selects its own temperature by minimizing 10-bin ECE on the original training support images over the same candidate grid. LA has lower macro ECE than both BA and CLAP on both backbones. The reductions below are in percentage points.

| P3 comparison | RN50 | ViT-B/16 |
| --- | ---: | ---: |
| BA ECE − LA ECE | 4.47 | 3.58 |
| CLAP ECE − LA ECE | 0.29 | 0.48 |

The calibration advantage depends on temperature selection. In the separate CIFAR-10 out-of-distribution experiment with RN50 at T1, LA and CLAP have nearly identical MSP AUROC (Table 5).

## Installation

```bash
cd code
python -m pip install -e .
python -m laplace_portable doctor
```

Optional encoder and analysis dependencies are available via `.[encoders,analysis]`. For OpenAI CLIP, use the [included implementation](clip/) or its pinned upstream version.

## P2 evaluation

The [recorded temperatures](code/configs/P2_completed_evaluation_temperatures.csv) match Supplementary Table A.3. Each dataset, shot setting and support seed has one RN50 temperature, shared across methods in the matched comparison and transferred unchanged to ViT-B/16. The original search logs are incomplete. Supplementary Section A.7 describes the selection protocol and the limits of reconstructing individual searches.

From `code/`, check all 396 temperature entries and preview the [evaluation example](code/configs/portable/evaluate_P2.example.json).

```bash
python -m laplace_portable.check_p2
python -m laplace_portable plan --config configs/portable/evaluate_P2.example.json
```

The example uses EuroSAT, RN50, 16 shots and seed 1. For inference, set `paths.p2_csv` to the published CSV, `output` to the fitted run directory and `temperature` to the recorded value. Use `historical_shared` for RN50 and `explicit_RN50_transfer` for ViT-B/16. Paths are relative to the configuration file.

The [evaluation script](code/revision_benchmark_v3/run_formal.py) requires a matching checkpoint, fitting code, feature bank and input metadata. Enable prediction in the local execution policy, then run `python -m laplace_portable run --config YOUR_CONFIG.json --execute`. The configuration check and preview above do not run a model.

## Code and data

- [Configurations and prompts](code/configs/) · [Dataset splits](code/data_splits/) · [Aggregation and plotting scripts](code/analysis/)
- Caltech101 follows the BayesAdapter sampling rule without replacement. Flowers102 keeps the original split and uses up to 32 training images per class at 32 shots. Neither dataset draws extra samples from the test set.
- Obtain images and pretrained weights from their original sources. Analysis scripts take local experiment results as inputs.
- [Baseline sources and versions](code/provenance/THIRD_PARTY_SOURCES.txt) lists the original CLAP, BayesAdapter, Tip-Adapter, TaskRes, CrossModal and LP++ repositories. See each project for its applicable terms and notices.
