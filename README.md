# Neural Network from Scratch

A feedforward neural network built with NumPy only. Forward propagation, backpropagation and gradient descent are implemented by hand, without a machine learning framework. The same classes are trained on two problems: a synthetic spiral dataset and MNIST handwritten digits.

![Correct and incorrect predictions on MNIST test images](images/mnist_predictions.png)

## Results

| Dataset | Architecture | Training | Train accuracy | Test accuracy |
|---|---|---|---|---|
| MNIST | 784 - 128 - 10 | 10 epochs, batch size 256, learning rate 0.1 | 95.7% | 95.3% |
| Spiral (3 classes, 300 points) | 2 - 64 - 3 | 10,000 full-batch updates, learning rate 1.0 | 71.3% | Not measured |

MNIST test accuracy is measured on the 10,000 images held out from training.

![MNIST train and test accuracy per epoch](images/mnist_accuracy.png)

The spiral classes cannot be separated by straight lines. The shaded regions show the class the trained network assigns to each point in the plane.

<img src="images/spiral_decision_regions.png" alt="Decision regions learned on the spiral dataset" width="520">

## Architecture

Both networks have one hidden layer with ReLU activation and a softmax output.

```mermaid
flowchart LR
    X[Input] --> D1[Dense] --> R[ReLU] --> D2[Dense] --> S[Softmax] --> L[Cross-entropy loss]
    L -. gradients .-> D2
    D2 -. gradients .-> R
    R -. gradients .-> D1
```

## How It Works

Each layer receives the gradient of the loss with respect to its output, `dZ`, and applies the chain rule to compute its own gradients.

| Component | Forward | Backward |
|---|---|---|
| Dense | `Z = XW + B` | `dW = XᵀdZ`, `dB = sum of dZ over samples`, `dX = dZWᵀ` |
| ReLU | `A = max(0, Z)` | `dZ = dA` where `Z > 0`, otherwise `0` |
| Softmax and cross-entropy | `L = -log(p_correct)` | `dZ = (p - y) / samples` |
| SGD | | `W = W - lr * dW`, `B = B - lr * dB` |

Softmax and cross-entropy are differentiated together because their combined gradient simplifies to the predicted probabilities minus the one-hot targets.

## Getting Started

Requires Python 3, NumPy and Matplotlib.

```bash
git clone https://github.com/varun27saxena/Neural-Network.git
cd Neural-Network
pip install numpy matplotlib
```

Train on the spiral dataset:

```bash
python3 Classes/nn.py
```

Train on MNIST. The dataset (about 11 MB) is downloaded with `curl` on the first run:

```bash
python3 train_mnist.py
```

Regenerate the figures in this document:

```bash
python3 make_figures.py
```

## Project Structure

```
Basics/             Step-by-step scripts, from a single neuron to backpropagation
Classes/nn.py       Layers, activations, loss, optimizer and spiral training
Datasets/           Spiral generator and MNIST loader
images/             Figures used in this document
make_figures.py     Trains both networks and saves the figures
train_mnist.py      MNIST training script
```
