<div align="center">

# 👕 Computer Vision with PyTorch: FashionMNIST

**Three image classifiers built step by step, from a linear baseline to a TinyVGG convolutional network, with training and evaluation loops written from scratch.**

![Python](https://img.shields.io/badge/Python-3776AB?logo=python&logoColor=white)
![PyTorch](https://img.shields.io/badge/PyTorch-EE4C2C?logo=pytorch&logoColor=white)
![torchvision](https://img.shields.io/badge/torchvision-EE4C2C)
![Jupyter](https://img.shields.io/badge/Jupyter-F37626?logo=jupyter&logoColor=white)

</div>

---

## Overview

This repository shows how image classification works in PyTorch by training three models of increasing complexity on **FashionMNIST**: 70,000 greyscale 28 × 28 images of clothing in 10 classes. Each model is trained and evaluated on the same data, so the effect of each architectural change is easy to see.

| Model | Architecture | Idea |
| --- | --- | --- |
| **Model 0** | Flatten → Linear → Linear | Linear baseline |
| **Model 1** | Flatten → Linear → ReLU → Linear → ReLU | Adds non-linearity |
| **Model 2** | TinyVGG CNN: 2 × (Conv → ReLU → Conv → ReLU → MaxPool) → Linear | Learns spatial features |

## Results

The CNN (Model 2) reaches **about 89% test accuracy** after 10 epochs with SGD (learning rate 0.1). The notebook compares all three models in a results table and a chart.

## What's inside

- 📦 Loading datasets with `torchvision.datasets` and batching with `DataLoader`
- 🔁 Reusable `train_step()`, `test_step()` and `eval_model()` functions
- 🖥️ Code that runs on either GPU or CPU, with training time measured for each
- 🔍 A walk-through of `nn.Conv2d` and `nn.MaxPool2d` showing how tensor shapes change
- 📊 A comparison of all three models' loss, accuracy and training time, with a chart

## Files

```
Computer-vision/
├── CNN.ipynb             # Main notebook: all three models, training, evaluation, comparison
├── CNN_practice.ipynb    # Practice run of the baseline model
└── helper_functions.py   # accuracy_fn, print_train_time and plotting helpers
```

## Run it

```bash
git clone https://github.com/parsaestakhry/Computer-vision.git
cd Computer-vision
pip install torch torchvision matplotlib pandas tqdm jupyter
jupyter notebook CNN.ipynb
```

FashionMNIST downloads automatically the first time you run the notebook.

## Author

**Parsa Estakhri**: M.Sc. Embedded Systems Engineering, University of Freiburg
[GitHub](https://github.com/parsaestakhry) · [LinkedIn](https://www.linkedin.com/in/parsa-estakhri)
