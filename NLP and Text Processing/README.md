# NLP & Text Processing

Tokenization, linguistic processing, semantic representation, topic modeling, and sentence embeddings.

This repository is part of a broader Python Library Reference collection. It focuses on this domain and keeps each library in its own Jupyter notebook.

## Libraries

| Library | Notebook | Main focus |
|---|---|---|
| NLTK | [`nltk.ipynb`](code/nltk.ipynb) | Natural language processing fundamentals: tokenization, normalization, n-grams, frequency analysis, tagging, and corpus representations |
| spaCy | [`spacy.ipynb`](code/spacy.ipynb) | Production-oriented NLP pipelines for tokenization, linguistic annotations, rule-based matching, entity patterns, and custom processing components |
| Gensim | [`gensim.ipynb`](code/gensim.ipynb) | Topic modeling and semantic representation of text using token dictionaries, bag-of-words corpora, TF-IDF, LDA, and Word2Vec |
| Sentence-Transformers | [`sentence-transformers.ipynb`](code/sentence-transformers.ipynb) | Sentence and text embeddings for semantic similarity, semantic search, clustering, and retrieval-oriented NLP workflows |

## Topics covered

- Tokenization and linguistic processing
- Rule-based matching and text normalization
- Topic modeling and vector representations
- Sentence embeddings and semantic search

## Repository structure

```text
NLP-and-Text-Processing/
├── README.md
├── requirements.txt
├── LICENSE
├── .gitignore
└── code/
    ├── nltk.ipynb
    ├── spacy.ipynb
    ├── gensim.ipynb
    └── sentence-transformers.ipynb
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
The Sentence-Transformers notebook downloads a pretrained embedding model the first time it runs. The spaCy notebook uses a blank English pipeline and does not download a statistical language model. NLTK examples avoid optional corpora downloads.

## Datasets and reproducibility

Examples use generated data, built-in package examples, or established Python dataset utilities where appropriate. Randomized examples use fixed seeds when this is meaningful. Some pretrained-model workflows require internet access to download weights; these are marked inside the relevant notebook.

## Notebook conventions

Each notebook includes an overview, installation guidance, core API examples, a practical workflow, advanced usage where appropriate, and official documentation links. Code is written for sequential execution in Jupyter. Package APIs can change; check the installed version and official documentation when adapting examples.

## License

MIT License. See `LICENSE`.
