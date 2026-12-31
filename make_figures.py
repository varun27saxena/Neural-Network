"""Train the networks and save the figures used in the README.

Usage: python3 make_figures.py [spiral] [mnist]    (default: both)
"""
import os
import runpy
import sys

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.colors import ListedColormap
import numpy as np

ROOT = os.path.dirname(os.path.abspath(__file__))
IMAGES = os.path.join(ROOT, "images")
COLORS = ["#257de0", "#f47230", "#00b894"]
INK, MUTED, GRID = "#191919", "#666666", "#e6e6e6"

plt.rcParams.update({
    "font.size": 11, "text.color": INK, "axes.labelcolor": MUTED,
    "xtick.color": MUTED, "ytick.color": MUTED, "axes.edgecolor": GRID,
    "axes.spines.top": False, "axes.spines.right": False,
    "axes.titlesize": 13, "axes.titlelocation": "left", "axes.titlepad": 12,
})

def save(fig, name):
    os.makedirs(IMAGES, exist_ok=True)
    fig.savefig(os.path.join(IMAGES, name), dpi=160, bbox_inches="tight", facecolor="white")
    plt.close(fig)

def spiral():
    # run nn.py as a script and pick up the trained layers
    net = runpy.run_path(os.path.join(ROOT, "Classes", "nn.py"), run_name="__main__")
    X, y = net["X"], net["y"]

    axis = np.linspace(-1.1, 1.1, 500)
    xx, yy = np.meshgrid(axis, axis)
    net["layer1"].forward(np.c_[xx.ravel(), yy.ravel()])
    net["activation1"].forward(net["layer1"].output)
    net["layer2"].forward(net["activation1"].output)
    regions = np.argmax(net["layer2"].output, axis=1).reshape(xx.shape)

    fig, ax = plt.subplots(figsize=(6.4, 6))
    ax.pcolormesh(xx, yy, regions, cmap=ListedColormap(COLORS), vmin=0, vmax=2,
                  alpha=0.2, shading="auto", rasterized=True)
    for c in range(3):
        ax.scatter(*X[y == c].T, s=42, color=COLORS[c], edgecolor="white",
                   linewidth=1, label=f"Class {c}")
    ax.set_title("Spiral decision regions after training")
    ax.set(xlabel="x1", ylabel="x2", aspect="equal")
    ax.legend(loc="upper center", bbox_to_anchor=(0.5, -0.1), ncol=3, frameon=False)
    save(fig, "spiral_decision_regions.png")

def mnist():
    net = runpy.run_path(os.path.join(ROOT, "train_mnist.py"))
    epochs, train, test = np.array(net["history"]).T

    fig, ax = plt.subplots(figsize=(7.5, 4.2))
    for values, name, color in ((train, "Train", COLORS[0]), (test, "Test", COLORS[1])):
        ax.plot(epochs, values * 100, color=color, linewidth=2, marker="o", markersize=6,
                markeredgecolor="white", label=name)
        ax.annotate(f"{name} {values[-1]:.1%}", (epochs[-1], values[-1] * 100),
                    xytext=(10, 0), textcoords="offset points", va="center")
    ax.set_title("MNIST accuracy per epoch")
    ax.set(xlabel="Epoch", ylabel="Accuracy (%)", xticks=epochs)
    ax.grid(axis="y", color=GRID, linewidth=0.8)
    ax.set_axisbelow(True)
    ax.legend(loc="lower right", frameon=False)
    save(fig, "mnist_accuracy.png")

    X, y = net["X_test"], net["y_test"]
    predictions = np.argmax(net["forward"](X), axis=1)
    rows = (("Correct predictions", np.flatnonzero(predictions == y)[:8]),
            ("Incorrect predictions", np.flatnonzero(predictions != y)[:8]))
    fig = plt.figure(figsize=(10, 3.4))
    for part, (title, indices) in zip(fig.subfigures(2, 1), rows):
        part.suptitle(title, x=0.125, ha="left", fontsize=12)
        for ax, i in zip(part.subplots(1, 8, gridspec_kw={"top": 0.7, "bottom": 0.02}), indices):
            ax.imshow(X[i].reshape(28, 28), cmap="gray_r")
            ax.set_title(f"pred {predictions[i]}, true {y[i]}", fontsize=9, loc="center", pad=5)
            ax.set_xticks([]); ax.set_yticks([])
            for spine in ax.spines.values():
                spine.set_visible(True)
    save(fig, "mnist_predictions.png")

if __name__ == "__main__":
    figures = {"spiral": spiral, "mnist": mnist}
    for name in sys.argv[1:] or figures:
        figures[name]()
