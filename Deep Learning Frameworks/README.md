# Deep Learning Frameworks

Tensor computation, automatic differentiation, neural network architecture, training loops, and backend-aware model development.

This repository is part of a broader Python Library Reference collection. It focuses on this domain and keeps each library in its own Jupyter notebook.

## Libraries

| Library | Notebook | Main focus |
|---|---|---|
| PyTorch | [`pytorch.ipynb`](code/pytorch.ipynb) | Tensor-based deep learning with automatic differentiation, modular neural networks, data loaders, training loops, and checkpointing |
| TensorFlow | [`tensorflow.ipynb`](code/tensorflow.ipynb) | TensorFlow workflows for tensor computation, tf |
| Keras | [`keras.ipynb`](code/keras.ipynb) | High-level deep learning APIs for model construction, training, custom layers, callbacks, and backend-agnostic neural network development |
| JAX | [`jax.ipynb`](code/jax.ipynb) | Accelerated numerical computing with NumPy-like APIs, automatic differentiation, JIT compilation, vectorization, and functional random-number generation |

## Topics covered

- Tensor operations and automatic differentiation
- Neural network construction
- Training loops and callbacks
- Model persistence and backend configuration

## Repository structure

```text
Deep-Learning-Frameworks/
├── README.md
├── requirements.txt
├── LICENSE
├── .gitignore
└── code/
    ├── pytorch.ipynb
    ├── tensorflow.ipynb
    ├── keras.ipynb
    └── jax.ipynb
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
This category contains multiple large frameworks. Installing every backend into one environment is unnecessary and can create a very large environment. Install only the framework used by the notebook you are studying. Keras 3 also requires a backend; the Keras notebook selects TensorFlow before importing Keras. For GPU acceleration, follow each framework's official installation selector rather than assuming a universal CUDA wheel.

## Datasets and reproducibility

Examples use generated data, built-in package examples, or established Python dataset utilities where appropriate. Randomized examples use fixed seeds when this is meaningful. Some pretrained-model workflows require internet access to download weights; these are marked inside the relevant notebook.

## Notebook conventions

Each notebook includes an overview, installation guidance, core API examples, a practical workflow, advanced usage where appropriate, and official documentation links. Code is written for sequential execution in Jupyter. Package APIs can change; check the installed version and official documentation when adapting examples.

## License

MIT License. See `LICENSE`.
