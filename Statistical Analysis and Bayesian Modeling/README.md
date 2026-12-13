# Statistical Analysis & Bayesian Modeling

Statistical inference, regression, probabilistic programming, posterior analysis, and experimental analysis.

This repository is part of a broader Python Library Reference collection. It focuses on this domain and keeps each library in its own Jupyter notebook.

## Libraries

| Library | Notebook | Main focus |
|---|---|---|
| Statsmodels | [`statsmodels.ipynb`](code/statsmodels.ipynb) | Classical statistical estimation and inference: OLS, GLM, robust covariance, diagnostics, time-series models, and formula interfaces |
| PyMC | [`pymc.ipynb`](code/pymc.ipynb) | Probabilistic programming and Bayesian inference using model graphs, prior distributions, posterior sampling, and posterior predictive checks |
| ArviZ | [`arviz.ipynb`](code/arviz.ipynb) | Exploratory analysis and diagnostics for Bayesian models: posterior summaries, convergence diagnostics, effective sample sizes, and model comparison |
| Pingouin | [`pingouin.ipynb`](code/pingouin.ipynb) | Practical statistical testing and effect-size analysis: t-tests, correlations, ANOVA, repeated-measures tests, and reliability statistics |

## Topics covered

- Regression and generalized linear models
- Bayesian probabilistic programming
- Posterior summaries and diagnostics
- Hypothesis tests and effect sizes

## Repository structure

```text
Statistical-Analysis-and-Bayesian-Modeling/
├── README.md
├── requirements.txt
├── LICENSE
├── .gitignore
└── code/
    ├── statsmodels.ipynb
    ├── pymc.ipynb
    ├── arviz.ipynb
    └── pingouin.ipynb
```

## Installation

Create a dedicated virtual environment, then install the category dependencies:

```bash
python -m venv .venv
# Windows: .venv\Scripts\activate
# macOS/Linux: source .venv/bin/activate
python -m pip install --upgrade pip
pip install -r requirements.txt
```

Open the notebooks:

```bash
jupyter lab
```

## Installation notes
This reference targets PyMC 6 and ArviZ 1.x. PyMC 6 returns `xarray.DataTree` inference results; the ArviZ notebook follows the 1.x `from_dict`, `ci_prob`, and `prob` APIs. Do not mix this environment with PyMC 5 / ArviZ 0.x.



## Datasets and reproducibility

Examples use generated data, built-in package examples, or established Python dataset utilities where appropriate. Randomized examples use fixed seeds when this is meaningful. Some pretrained-model workflows require internet access to download weights; these are marked inside the relevant notebook.

## Notebook conventions

Each notebook includes an overview, installation guidance, core API examples, a practical workflow, advanced usage where appropriate, and official documentation links. Code is written for sequential execution in Jupyter. Package APIs can change; check the installed version and official documentation when adapting examples.

## License

MIT License. See `LICENSE`.
