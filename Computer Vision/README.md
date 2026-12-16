# Computer Vision & Image Processing

Image representation, image transformations, feature extraction, segmentation, and computer-vision model utilities.

This repository is part of a broader Python Library Reference collection. It focuses on this domain and keeps each library in its own Jupyter notebook.

## Libraries

| Library | Notebook | Main focus |
|---|---|---|
| OpenCV | [`opencv.ipynb`](code/opencv.ipynb) | Image and video processing with color-space conversion, filtering, thresholding, morphology, edges, contours, and geometric transforms |
| scikit-image | [`scikit-image.ipynb`](code/scikit-image.ipynb) | Scientific image processing with filters, segmentation, morphology, feature detection, transformations, and measurements |
| Pillow | [`pillow.ipynb`](code/pillow.ipynb) | Image loading, creation, conversion, enhancement, filtering, compositing, drawing, and metadata-oriented image workflows |
| Torchvision | [`torchvision.ipynb`](code/torchvision.ipynb) | Computer-vision utilities for PyTorch: datasets, image transforms, pretrained model interfaces, detection, and reusable training components |

## Topics covered

- Image loading and representation
- Filtering and geometric transformations
- Segmentation and morphology
- Vision datasets, transforms, and model interfaces

## Repository structure

```text
Computer-Vision-and-Image-Processing/
├── README.md
├── requirements.txt
├── LICENSE
├── .gitignore
└── code/
    ├── opencv.ipynb
    ├── scikit-image.ipynb
    ├── pillow.ipynb
    └── torchvision.ipynb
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
Torchvision must match the installed PyTorch build. If you do not need GUI windows, consider `opencv-python-headless` instead of `opencv-python`. The examples use generated images or built-in image samples, so no external image dataset is required.

## Datasets and reproducibility

Examples use generated data, built-in package examples, or established Python dataset utilities where appropriate. Randomized examples use fixed seeds when this is meaningful. Some pretrained-model workflows require internet access to download weights; these are marked inside the relevant notebook.

## Notebook conventions

Each notebook includes an overview, installation guidance, core API examples, a practical workflow, advanced usage where appropriate, and official documentation links. Code is written for sequential execution in Jupyter. Package APIs can change; check the installed version and official documentation when adapting examples.

## License

MIT License. See `LICENSE`.
