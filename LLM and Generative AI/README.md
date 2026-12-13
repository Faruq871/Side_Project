# LLM & Generative AI

Transformer inference, parameter-efficient adaptation, post-training, and composable LLM applications.

This repository is part of a broader Python Library Reference collection. It focuses on this domain and keeps each library in its own Jupyter notebook.

## Libraries

| Library | Notebook | Main focus |
|---|---|---|
| Hugging Face Transformers | [`transformers.ipynb`](code/transformers.ipynb) | Transformer model workflows for tokenization, language modeling, text generation, model configuration, inference, and fine-tuning interfaces |
| PEFT | [`peft.ipynb`](code/peft.ipynb) | Parameter-efficient fine-tuning methods including LoRA and adapters, reducing the number of trainable parameters for adapting pretrained models |
| TRL | [`trl.ipynb`](code/trl.ipynb) | Post-training methods for language models: supervised fine-tuning, preference optimization, reward modeling, and reinforcement-learning-based alignment |
| LangChain | [`langchain.ipynb`](code/langchain.ipynb) | Composable LLM application components: prompts, runnable sequences, structured outputs, tools, retrieval interfaces, and orchestration patterns |

## Topics covered

- Transformer inference and tokenization
- Parameter-efficient fine-tuning
- Supervised fine-tuning and preference optimization
- Composable LLM application components

## Repository structure

```text
LLM-and-Generative-AI/
├── README.md
├── requirements.txt
├── LICENSE
├── .gitignore
└── code/
    ├── transformers.ipynb
    ├── peft.ipynb
    ├── trl.ipynb
    └── langchain.ipynb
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
Transformers, PEFT, and TRL examples use a small public Hugging Face checkpoint. The first run needs internet access and disk space. The TRL training cell is disabled by default. LangChain examples use local runnable components and do not require provider API keys.

## Datasets and reproducibility

Examples use generated data, built-in package examples, or established Python dataset utilities where appropriate. Randomized examples use fixed seeds when this is meaningful. Some pretrained-model workflows require internet access to download weights; these are marked inside the relevant notebook.

## Notebook conventions

Each notebook includes an overview, installation guidance, core API examples, a practical workflow, advanced usage where appropriate, and official documentation links. Code is written for sequential execution in Jupyter. Package APIs can change; check the installed version and official documentation when adapting examples.

## License

MIT License. See `LICENSE`.
