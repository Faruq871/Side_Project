# Python Visualization

A practical reference for major Python visualization libraries. Each library is documented in a separate Jupyter notebook, with executable examples built around datasets supplied by Python packages.

## Repository Structure

```text
Python-Visualization-Reference/
├── README.md
├── requirements.txt
├── LICENSE
├── .gitignore
└── code/
    ├── matplotlib.ipynb
    ├── seaborn.ipynb
    ├── plotly.ipynb
    ├── altair.ipynb
    ├── bokeh.ipynb
    ├── geopandas.ipynb
    ├── folium.ipynb
    ├── networkx.ipynb
    ├── holoviews.ipynb
    └── pyvista.ipynb
```

## Libraries and Datasets

| Library | Main purpose | Dataset | Dataset source |
|---|---|---|---|
| Matplotlib | Static and scientific plotting | Iris | scikit-learn |
| Seaborn | Statistical visualization | Penguins | Seaborn example datasets |
| Plotly | Interactive and animated charts | Gapminder | Plotly Express |
| Altair | Declarative statistical charts | Cars | vega_datasets |
| Bokeh | Browser-based interactive charts | Iris | scikit-learn |
| GeoPandas | Geospatial analysis and mapping | NYC boroughs | geodatasets |
| Folium | Interactive web maps | NYC boroughs | geodatasets |
| NetworkX | Graph and network visualization | Karate Club | NetworkX |
| HoloViews | Declarative and interactive visualization | Iris | scikit-learn |
| PyVista | 3D scientific visualization | Random Hills | PyVista examples |

## Getting Started

Use Python 3.10 or newer, create a virtual environment, and install the dependencies:

```bash
python -m venv .venv
```

Activate the environment:

```bash
# Windows
.venv\Scripts\activate

# macOS / Linux
source .venv/bin/activate
```

Install the packages:

```bash
python -m pip install --upgrade pip
pip install -r requirements.txt
```

Start Jupyter:

```bash
jupyter lab
```

Open the notebooks inside `code/`. Some datasets are downloaded and cached the first time they are loaded. An internet connection is therefore required for the first run of those examples.

## Notes

- Install all dependencies in `requirements.txt` for the complete set of notebooks.
- GeoPandas and PyVista have larger or platform-sensitive dependencies. Use a clean virtual environment if installation conflicts occur.
- Seaborn's `load_dataset()` retrieves its example dataset online.
- The GeoPandas and Folium notebooks use `geodatasets` to retrieve and cache the NYC borough dataset.
- The PyVista notebook uses a built-in example dataset.
- The examples are designed for learning and reference. They are not intended as production dashboards.

## License

This repository's original code and documentation are released under the MIT License. Individual datasets retain their respective licenses and attributions.
