# Ensemble Diversity Optimization (EDO)

EDO is a codebase for the paper *Ensemble Diversity Optimization for Subjective Supervision* at UAI2026. It implements a two-stage pipeline for subjective text classification:

1. Train diverse transformer-based ensemble members.
2. Optimize how those members are combined with a differentiable ensemble objective that balances task performance, calibration and diversity.

The repository is organized around the experiment workflow used in the paper:

- `collect_info.py` prepares the dataset splits and annotator-level views.
- `trainer_bert.py` trains individual transformer members and stores their predictions.
- `EDO.py` learns and evaluates the ensemble composition.
- `utils.py` provides shared metric and I/O helpers.

## What EDO Does

EDO learns ensemble weights and an effective ensemble size end-to-end with a Gumbel-Softmax relaxation. The objective combines:

- a soft F1 surrogate,
- class-weighted cross-entropy,
- a reliability-weighted diversity term,
- and L2 regularization.

This makes the method useful for tasks where annotators disagree systematically and a single hard label does not capture the full target distribution.

## Repository Layout

```text
collect_info.py        Data preprocessing from the original JSON files
trainer_bert.py        Base transformer member training and prediction export
EDO.py                 Ensemble optimization and evaluation
utils.py               Shared metrics, data loading, and result utilities
data_processed.zip     Processed CSV data used in the WEL-style pipeline
data_unprocessed.zip   Original JSON data from the LeWiDi 2023 dataset
```

## To Install 

```
pip install -r requirements.txt
```

## Data Setup

The repository includes data archives rather than unpacked datasets:

- `data_unprocessed.zip` contains the original JSON data, from LeWiDi2023: https://le-wi-di.github.io/LeWiDi2023/
- `data_processed.zip` contains CSV files produced by the preprocessing scripts, from WEL: https://github.com/summer1278/mo-wel

Typical usage is:

1. Extract the archive you want to use into the project root.
2. Make sure the expected folder structure matches what the scripts read, such as `data/`, `reports/`, `trained_models/`, and the dataset-specific folders used by `collect_info.py`.
3. Run preprocessing if you need to regenerate CSVs from the JSON sources.

The scripts expect the four datasets used in the paper:

- `ArMIS`
- `ConvAbuse`
- `MD-Agreement`
- `HS-Brexit`

## Quick Start

```bash
python -m pip install -r requirements.txt
```

If you want a clean environment, create one first with your preferred tool (`venv`, `conda`, or similar), then install the dependencies above.

## Workflow

### 1. Prepare the data

Use `collect_info.py` to convert the raw JSON inputs into CSVs and annotator-level files. The script includes helpers for:

- train/dev split export,
- test split export,
- annotator-level label extraction,
- and result aggregation.

### 2. Train ensemble members

`trainer_bert.py` trains the base transformer members and saves each model under `trained_models/`. It also exports member predictions for downstream ensemble optimization.

The script uses Hugging Face models such as:

- `bert-base-uncased` for the English datasets,
- `aubmindlab/bert-base-arabertv2` for `ArMIS`.

### 3. Optimize the ensemble

`EDO.py` loads member predictions, optimizes ensemble weights and effective cardinality, and writes evaluation artifacts to `reports/` and `figs/`.

Typical outputs include:

- CSV summaries of optimization runs,
- optimization history plots,
- Pareto trade-off visualizations,
- and the selected member indices and weights.

## Reproducing the Results

The code in this repository is intended to reproduce the experiments in the paper by first training multiple weak or diverse members and then optimizing their combination with EDO. The exact hyperparameters used in the paper may need to be adapted to your hardware and data layout.

If you are using the repository for a fresh run, a practical order is:

1. preprocess the data,
2. train the member models,
3. export member predictions,
4. run the EDO optimization,
5. inspect the saved Pareto plots and summary CSVs.

## Citation
Xia Cui, Ziyi Huang, and Nishanthi Rupika Abeynayake. Ensemble diversity optimization for subjective supervision. In Emilija Perkovi and Daniel Malinsky, editors, Proceedings of the 42nd Conference on Uncertainty in Artificial Intelligence, volume 337 of Proceedings of Machine Learning Research, pages 1357–1377. PMLR, 17–21 Aug 2026.

```bibtex
@InProceedings{pmlr-v337-cui26a,
  title = 	 {Ensemble Diversity Optimization for Subjective Supervision},
  author =       {Cui, Xia and Huang, Ziyi and Abeynayake, Nishanthi Rupika},
  booktitle = 	 {Proceedings of the 42nd Conference on Uncertainty in Artificial Intelligence},
  pages = 	 {1357--1377},
  year = 	 {2026},
  editor = 	 {Perković, Emilija and Malinsky, Daniel},
  volume = 	 {337},
  series = 	 {Proceedings of Machine Learning Research},
  month = 	 {17--21 Aug},
  publisher =    {PMLR},
  pdf = 	 {https://raw.githubusercontent.com/mlresearch/v337/main/assets/cui26a/cui26a.pdf},
  url = 	 {https://proceedings.mlr.press/v337/cui26a.html},
  abstract = 	 {Subjective NLP tasks often exhibit systematic annotator disagreement, requiring models that represent uncertainty rather than collapse it. We introduce Ensemble Diversity Optimization (EDO), a prediction-space framework that jointly optimizes ensemble weights, effective cardinality, and calibration through a unified differentiable objective. EDO learns ensemble composition and size end-to-end via Gumbel–Softmax relaxation and incorporates a signed diversity regularizer, tuned on validation data, to steer optimization toward either preserving or suppressing disagreement. This regularization prevents ensemble collapse and enables controlled navigation of the utility–calibration trade-off. The framework integrates a soft F1 surrogate, class-weighted cross-entropy to address imbalance, and reliability-weighted diversity to regulate intra-ensemble variability. Experiments on four subjective text-classification benchmarks (ArMIS, ConvAbuse, HS-Brexit, MD-Agreement) show that EDO substantially improves probabilistic calibration, reducing cross-entropy (40–78% depending on baseline) and lowering Brier scores relative to Soft-CE, Soft-MD, Top-5 Voting, and WEL, while maintaining competitive F1 and better alignment with annotator distributions. These results demonstrate that jointly optimizing ensemble structure with a signed diversity regularizer provides an efficient, model-agnostic approach for modeling human subjectivity in supervised learning.}
}

```

