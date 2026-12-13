# Reinforcement Learning & Optimization

Environment APIs, policy learning, evaluation, and hyperparameter optimization.

This repository is part of a broader Python Library Reference collection. It focuses on this domain and keeps each library in its own Jupyter notebook.

## Libraries

| Library | Notebook | Main focus |
|---|---|---|
| Gymnasium | [`gymnasium.ipynb`](code/gymnasium.ipynb) | A standard API for reinforcement-learning environments, observations, actions, rewards, episode termination, wrappers, and custom environments |
| Stable-Baselines3 | [`stable-baselines3.ipynb`](code/stable-baselines3.ipynb) | Reliable PyTorch implementations of reinforcement-learning algorithms with a Gymnasium-compatible environment API, callbacks, evaluation, and model persistence |
| Optuna | [`optuna.ipynb`](code/optuna.ipynb) | Hyperparameter optimization with define-by-run search spaces, samplers, pruning, study persistence, and experiment analysis |

## Topics covered

- Environment APIs and observation/action spaces
- Policy learning and evaluation
- Hyperparameter search and samplers
- Pruning and experiment persistence

## Repository structure

```text
Reinforcement-Learning-and-Optimization/
├── README.md
├── requirements.txt
├── LICENSE
├── .gitignore
└── code/
    ├── gymnasium.ipynb
    ├── stable-baselines3.ipynb
    └── optuna.ipynb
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
The Stable-Baselines3 notebook runs a short training example for API orientation, not a performance benchmark. Optuna is used for hyperparameter and experiment optimization. Rendering environments may require additional system packages.

## Datasets and reproducibility

Examples use generated data, built-in package examples, or established Python dataset utilities where appropriate. Randomized examples use fixed seeds when this is meaningful. Some pretrained-model workflows require internet access to download weights; these are marked inside the relevant notebook.

## Notebook conventions

Each notebook includes an overview, installation guidance, core API examples, a practical workflow, advanced usage where appropriate, and official documentation links. Code is written for sequential execution in Jupyter. Package APIs can change; check the installed version and official documentation when adapting examples.

## License

MIT License. See `LICENSE`.
