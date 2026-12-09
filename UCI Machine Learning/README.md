
# UCI Data Projects

A collection of machine learning and data analysis projects built using datasets from the [UCI Machine Learning Repository](https://archive.ics.uci.edu/).

Each dataset is developed as an independent Python project with a consistent repository structure, an interactive command-line interface, and implementations suited to its data characteristics and analytical objectives.

## Project Components

Depending on the dataset and its characteristics, projects may include:

**Data Inspection and Cleaning**

Examination of data types, missing values, duplicate records, distributions, and inconsistencies.

**Exploratory Data Analysis**

Statistical summaries, feature distributions, correlations, and relationships between variables.

**Data Visualization**

Charts and plots designed to examine relevant patterns and characteristics.

**Feature Engineering**

Feature transformation, encoding, selection, and construction when analytically justified.

**Machine Learning**

Implementation of suitable algorithms for classification, regression, clustering, or other relevant tasks.

**Model Evaluation**

Evaluation using appropriate metrics, validation strategies, and comparisons between models.

**Result Export**

Saving processed datasets, visualizations, model evaluation results, predictions, and trained models.

Not every project implements every component. Methods are selected according to the dataset and its analytical objectives.

## Dataset Sources

All original datasets are obtained from the UCI Machine Learning Repository.

[UCI Machine Learning Repository](https://archive.ics.uci.edu/)

Datasets are retrieved programmatically using `ucimlrepo` whenever supported. Local CSV and Excel files are also supported where applicable.

The original UCI dataset ID is retained for each project.

## Installation

Each project has its own dependencies and installation instructions.

Navigate to the desired project directory:

```bash
cd Abalone #example
```

Create and activate a virtual environment:

```bash
python -m venv .venv
```

```bash
# Windows
.venv\Scripts\activate

# Linux / macOS
source .venv/bin/activate
```

Install the required packages:

```bash
pip install -r requirements.txt
```

## Usage

Run the project's main program:

```bash
python main.py
```

Each project provides an interactive command-line interface for selecting available analyses, configuring parameters, training models, and exporting results.

Refer to the individual project README for specific instructions and implementation details.

## Technologies

The projects primarily use:

- Python
- NumPy
- Pandas
- Matplotlib
- Seaborn
- Scikit-learn
- UCI ML Repository (`ucimlrepo`)

Additional libraries are included only when required by a particular project.

## License

License refer to UCI Machine Learning
