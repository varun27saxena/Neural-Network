import os
import subprocess
import numpy as np

URL = "https://storage.googleapis.com/tensorflow/tf-keras-datasets/mnist.npz"
PATH = os.path.join(os.path.dirname(os.path.abspath(__file__)), "mnist.npz")

def load_mnist():
    if not os.path.exists(PATH):
        print("downloading MNIST (about 11 MB)...")
        subprocess.run(["curl", "-fsSL", "-o", PATH + ".part", URL], check=True)
        os.rename(PATH + ".part", PATH)

    with np.load(PATH) as data:
        X_train, y_train = data["x_train"], data["y_train"]
        X_test, y_test = data["x_test"], data["y_test"]

    # flatten 28x28 images to 784 inputs, and scale pixels from 0-255 to 0-1
    X_train = X_train.reshape(len(X_train), 784) / 255.0
    X_test = X_test.reshape(len(X_test), 784) / 255.0
    return X_train, y_train, X_test, y_test
