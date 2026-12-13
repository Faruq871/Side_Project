# Audio & Speech AI

Audio signal analysis, speech feature extraction, speaker representations, and automatic speech recognition.

This repository is part of a broader Python Library Reference collection. It focuses on this domain and keeps each library in its own Jupyter notebook.

## Libraries

| Library | Notebook | Main focus |
|---|---|---|
| Librosa | [`librosa.ipynb`](code/librosa.ipynb) | Audio analysis with waveform loading, STFT, mel spectrograms, MFCCs, onset detection, tempo estimation, and feature extraction |
| TorchAudio | [`torchaudio.ipynb`](code/torchaudio.ipynb) | PyTorch audio utilities for waveform I/O, resampling, spectrograms, mel features, audio transformations, and speech-oriented data pipelines |
| SpeechBrain | [`speechbrain.ipynb`](code/speechbrain.ipynb) | A PyTorch-based speech toolkit covering speech recognition, speaker recognition, enhancement, separation, and modular audio model training |
| Faster-Whisper | [`faster-whisper.ipynb`](code/faster-whisper.ipynb) | Efficient Whisper speech-to-text inference using CTranslate2, with CPU/GPU execution, quantized compute types, timestamps, and transcription controls |

## Topics covered

- Waveform and audio signal representation
- Time-frequency analysis and audio features
- Speaker and speech model interfaces
- Automatic speech recognition workflows

## Repository structure

```text
Audio-and-Speech-AI/
├── README.md
├── requirements.txt
├── LICENSE
├── .gitignore
└── code/
    ├── librosa.ipynb
    ├── torchaudio.ipynb
    ├── speechbrain.ipynb
    └── faster-whisper.ipynb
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
Torchaudio must match the installed PyTorch version. SpeechBrain and Faster-Whisper pretrained inference examples are optional and download model weights only when their run flags are enabled. The synthetic tone example is for signal-processing and file-I/O demonstrations, not speech recognition evaluation.

## Datasets and reproducibility

Examples use generated data, built-in package examples, or established Python dataset utilities where appropriate. Randomized examples use fixed seeds when this is meaningful. Some pretrained-model workflows require internet access to download weights; these are marked inside the relevant notebook.

## Notebook conventions

Each notebook includes an overview, installation guidance, core API examples, a practical workflow, advanced usage where appropriate, and official documentation links. Code is written for sequential execution in Jupyter. Package APIs can change; check the installed version and official documentation when adapting examples.

## License

MIT License. See `LICENSE`.
