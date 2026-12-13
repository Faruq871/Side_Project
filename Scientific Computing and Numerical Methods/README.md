# Scientific Computing & Numerical Methods

Numerical foundations for scientific Python, mathematical modeling, and high-performance computation.

This repository is part of a broader Python Library Reference collection. It focuses on this domain and keeps each library in its own Jupyter notebook.

## Libraries

| Library | Notebook | Main focus |
|---|---|---|
| NumPy | [`numpy.ipynb`](code/numpy.ipynb) | Numerical computing with n-dimensional arrays, vectorization, broadcasting, linear algebra, random simulation, and memory-aware operations |
| SciPy | [`scipy.ipynb`](code/scipy.ipynb) | Scientific algorithms for optimization, integration, statistics, signal processing, sparse matrices, and numerical linear algebra |
| SymPy | [`sympy.ipynb`](code/sympy.ipynb) | Symbolic mathematics: exact algebra, calculus, equation solving, symbolic matrices, series expansions, and numerical code generation |
| Numba | [`numba.ipynb`](code/numba.ipynb) | JIT compilation for numerical Python functions, loops, array kernels, parallel execution, and profiling-oriented optimization |

## Topics covered

- N-dimensional arrays and broadcasting
- Numerical algorithms and optimization
- Symbolic algebra and calculus
- JIT compilation and numerical kernels

## Repository structure

```text
Scientific-Computing-and-Numerical-Methods/
├── README.md
├── requirements.txt
├── LICENSE
├── .gitignore
└── code/
    ├── numpy.ipynb
    ├── scipy.ipynb
    ├── sympy.ipynb
    └── numba.ipynb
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

## Datasets and reproducibility

Examples use generated data, built-in package examples, or established Python dataset utilities where appropriate. Randomized examples use fixed seeds when this is meaningful. Some pretrained-model workflows require internet access to download weights; these are marked inside the relevant notebook.

## Notebook conventions

Each notebook includes an overview, installation guidance, core API examples, a practical workflow, advanced usage where appropriate, and official documentation links. Code is written for sequential execution in Jupyter. Package APIs can change; check the installed version and official documentation when adapting examples.

## License

MIT License. See `LICENSE`.
