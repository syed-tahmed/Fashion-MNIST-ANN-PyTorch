# Fashion-MNIST Clothing Classification with an ANN (PyTorch)

A small feedforward neural network built in PyTorch that looks at a 28x28 grayscale image of a clothing item and predicts which of 10 categories it belongs to.

This was my mini project for learning the core parts of PyTorch: tensors, autograd, `Dataset` and `DataLoader`, `torch.nn`, `torch.optim`, and a proper training and evaluation loop.

**Author:** Syed Tahmed Ahmed, CSE, Metropolitan University, Sylhet

---

## Dataset

- **Source:** [Fashion-MNIST (Zalando Research) on Kaggle](https://www.kaggle.com/datasets/zalando-research/fashionmnist)
- **Used here:** a 6,000 image subset saved as `fmnist_small.csv`
- **Format:** one row per image, first column is `label` (0 to 9), the other 784 columns are pixel values (0 to 255)

| Label | Class | Label | Class |
|:---:|---|:---:|---|
| 0 | T-shirt/top | 5 | Sandal |
| 1 | Trouser | 6 | Shirt |
| 2 | Pullover | 7 | Sneaker |
| 3 | Dress | 8 | Bag |
| 4 | Coat | 9 | Ankle boot |

If `fmnist_small.csv` is not in the folder, the notebook builds a 6,000 image subset from the official dataset by itself, so it runs straight after cloning.

![Sample images](figures/sample_images.png)

---

## What the notebook covers

| Step | Section |
|:---:|---|
| 1 | Why PyTorch |
| 2 | Setup (imports, seed, device) |
| 3 | Loading and exploring the data |
| 4 | Preprocessing and a 70 / 10 / 20 train / validation / test split |
| 5 | Converting to PyTorch tensors |
| 6 | Autograd examples (including a tiny linear regression learned with autograd) |
| 7 | Custom `Dataset` class and `DataLoader` |
| 8 | ANN built with `nn.Module` |
| 9 | Training loop (forward pass, loss, zero_grad, backward, step) with best-epoch checkpointing |
| 10 | Test evaluation, classification report, confusion matrix, error analysis |
| 11 | Six architecture experiments compared side by side |
| 12 | Saving, loading and predicting with the final model |
| 13 | Results summary |
| 14 | Findings and conclusion |

---

## Model

Baseline network:

```
Input (784) -> Linear(784,128) + ReLU -> Linear(128,64) + ReLU -> Linear(64,10)
```

- Loss: `CrossEntropyLoss`
- Optimizer: Adam, learning rate 0.001
- Batch size 64, 20 epochs
- The weights from the epoch with the lowest validation loss are kept

---

## Results

Numbers from my run (they can move a little between machines or with a different subset of the data).

| Model | Parameters | Test accuracy |
|---|---:|---:|
| A. Baseline (128-64, ReLU) | 109,386 | 85.25% |
| B. Wider (256-128, ReLU) | 235,146 | 84.25% |
| C. Deeper (256-128-64, ReLU) | 242,762 | 83.92% |
| D. Tanh (128-64) | 109,386 | 85.17% |
| E. LeakyReLU (128-64) | 109,386 | 85.17% |
| **F. Deeper + BatchNorm + Dropout** | 243,658 | **86.00%** |

The final model was picked by validation accuracy, not test accuracy.

![Experiment comparison](figures/experiment_comparison.png)

![Confusion matrix](figures/confusion_matrix_baseline.png)

### Main takeaways

- A plain ANN gets to about 85% on this subset pretty quickly.
- Most mistakes are between Shirt, T-shirt/top, Pullover and Coat. Shirt is the hardest class by a long way.
- The model overfits a bit: training loss keeps going down while validation loss levels off around the middle of training.
- Making the network wider or deeper didn't help. Adding Dropout and BatchNorm to the deeper model was what made the extra size useful, but the lead over the baseline is small (under 1 point).
- All six models finished within about 2 points of each other, so the amount of data matters more than the network size here.

---

## How to run

```bash
git clone <your-repo-url>
cd <repo-folder>
pip install -r requirements.txt
jupyter notebook Fashion_MNIST_ANN_PyTorch.ipynb
```

Or open the notebook in Google Colab and run all cells. Put `fmnist_small.csv` next to the notebook if you have it.

On CPU the whole notebook runs in about a minute.

---

## Project structure

```
.
├── Fashion_MNIST_ANN_PyTorch.ipynb   # main notebook
├── fmnist_small.csv                  # dataset (add yourself, or let the notebook create it)
├── figures/                          # plots saved by the notebook
├── models/                           # saved model weights (created when you run it)
├── requirements.txt
└── README.md
```

---

## Possible next steps

- Train on the full 60,000 training images
- Try a small CNN (usually 90%+ on Fashion-MNIST)
- Data augmentation, weight decay and a learning rate scheduler
- Repeat each experiment with several seeds and average the results
