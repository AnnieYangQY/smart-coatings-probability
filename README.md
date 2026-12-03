<div align="center">

# Smart Coatings: Probability Estimation

**Estimating specification success from process variables and high-dimensional scan data.**

`PCA · Covariance features · Logistic regression`

[Method](#method) · [Results](#results-and-selection) · [Usage](#usage)

</div>

---

Predict the probability that a coating specimen meets its specification from six process variables and 2,042 nondestructive scan measurements. This project selects a PCA and covariance-based quadratic feature model (B1), evaluated with binary log loss; lower is better.

![Workflow from process variables and scan data to predicted probabilities](model-workflow.svg)

<p align="center"><sub>High-dimensional measurements → compact factors → probability estimates</sub></p>

## Method

Each training fold fits its own scan and process scalers. The scan is reduced to 192 principal components and whitened. These components and the six process features form 198 factors. A generalized eigendecomposition of the two class covariance matrices selects 16 directions with the largest absolute log eigenvalue. Squared centered projections along these directions are appended to the factors, standardized, and passed to L2 logistic regression (C = 0.01). All fitted transformations are reused for new data; identifiers are never model inputs.

## Results and selection

The 12,000 synthetic labelled examples were divided into a 9,600-row development set and a 2,400-row holdout. On five stratified development folds (seed 4602):

| Method | OOF log loss | OOF AUC |
| --- | ---: | ---: |
| Full-feature logistic regression | 0.6068 | 0.732 |
| PCA plus logistic regression | 0.6072 | 0.731 |
| B1: PCA, quadratic covariance directions, logistic regression | **0.3677** | **0.915** |

![Comparison of cross-validation log loss for three methods](model-comparison.svg)

<p align="center"><sub>Five-fold development results on synthetic challenge data · lower log loss is better</sub></p>

The B1 holdout log loss was 0.3500 versus 0.5890 for the full-feature baseline. The holdout was used to choose regularization, so it is not an independent final estimate. Feature and model choices were also informed by development results. A calibrated model and a blend had very small apparent gains with insufficient independent validation; they are not the selected model here. The original challenge's private leaderboard score is unknown.

## Usage

Requires Python 3.9 or newer. Install dependencies:

```bash
python -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
```

Obtain the original challenge data separately. It is not bundled here. `train.npz` must contain `X` and binary `y`; `test.npz` must contain `X` and specimen `id`. Rows must align and feature columns must match the order described above.

```bash
# Recreate the 80% development split and five-fold evaluation
python run.py --train /path/to/train.npz --cv

# Fit on all labelled data and save probabilities
python run.py --train /path/to/train.npz --test /path/to/test.npz --output predictions.csv
```

The default output has `id,target` columns. Course competition submissions may have separate naming and format rules. This repository contains no original submission files. Full PCA on the large data is computationally intensive and requires several gigabytes of memory. Small numerical differences can arise from numerical libraries and hardware.

## Limitations

These are synthetic challenge data and results should not be assumed to generalize to real coatings. The covariance directions require positive-definite class covariance matrices. The reported experiment used the entire training spectrum and development data to guide model choices, and the holdout for parameter selection; final performance on unseen data is unknown.
