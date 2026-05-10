"""
Neural Network from Scratch using NumPy
========================================
A fully-connected feedforward neural network implemented using only NumPy.
Supports configurable layers, multiple activations, and SGD with momentum.

Author: [Your Name]
"""

import numpy as np
import matplotlib.pyplot as plt
from sklearn.datasets import make_moons, make_circles
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler


# ─────────────────────────────────────────────
#  Activation Functions
# ─────────────────────────────────────────────

class ReLU:
    def forward(self, z):
        self.mask = z > 0
        return z * self.mask

    def backward(self, grad):
        return grad * self.mask


class Sigmoid:
    def forward(self, z):
        self.out = 1 / (1 + np.exp(-np.clip(z, -500, 500)))
        return self.out

    def backward(self, grad):
        return grad * self.out * (1 - self.out)


class Tanh:
    def forward(self, z):
        self.out = np.tanh(z)
        return self.out

    def backward(self, grad):
        return grad * (1 - self.out ** 2)


ACTIVATIONS = {"relu": ReLU, "sigmoid": Sigmoid, "tanh": Tanh}


# ─────────────────────────────────────────────
#  Dense Layer
# ─────────────────────────────────────────────

class Dense:
    def __init__(self, in_features, out_features, activation="relu"):
        # He initialization for ReLU, Xavier for others
        scale = np.sqrt(2.0 / in_features) if activation == "relu" else np.sqrt(1.0 / in_features)
        self.W = np.random.randn(in_features, out_features) * scale
        self.b = np.zeros((1, out_features))
        self.activation = ACTIVATIONS[activation]()

        # Momentum buffers
        self.vW = np.zeros_like(self.W)
        self.vb = np.zeros_like(self.b)

    def forward(self, x):
        self.x = x
        self.z = x @ self.W + self.b
        return self.activation.forward(self.z)

    def backward(self, grad):
        grad = self.activation.backward(grad)
        self.dW = self.x.T @ grad
        self.db = grad.sum(axis=0, keepdims=True)
        return grad @ self.W.T


# ─────────────────────────────────────────────
#  Neural Network
# ─────────────────────────────────────────────

class NeuralNetwork:
    """
    Flexible feedforward neural network.

    Parameters
    ----------
    layer_sizes : list[int]
        Neuron counts per layer including input. e.g. [2, 16, 8, 1]
    activations : list[str]
        Activation per hidden/output layer. e.g. ["relu", "relu", "sigmoid"]
    lr : float
        Learning rate.
    momentum : float
        SGD momentum coefficient (0 = plain SGD).
    """

    def __init__(self, layer_sizes, activations, lr=0.01, momentum=0.9):
        assert len(activations) == len(layer_sizes) - 1
        self.lr = lr
        self.momentum = momentum
        self.layers = [
            Dense(layer_sizes[i], layer_sizes[i + 1], activations[i])
            for i in range(len(activations))
        ]
        self.history = {"loss": [], "val_loss": [], "acc": [], "val_acc": []}

    # ── Forward Pass ──────────────────────────
    def predict_proba(self, X):
        out = X
        for layer in self.layers:
            out = layer.forward(out)
        return out

    def predict(self, X):
        return (self.predict_proba(X) >= 0.5).astype(int)

    def accuracy(self, X, y):
        return np.mean(self.predict(X) == y)

    # ── Loss: Binary Cross-Entropy ─────────────
    def _loss(self, y_pred, y_true):
        eps = 1e-9
        return -np.mean(y_true * np.log(y_pred + eps) + (1 - y_true) * np.log(1 - y_pred + eps))

    def _loss_grad(self, y_pred, y_true):
        eps = 1e-9
        n = y_true.shape[0]
        return (-(y_true / (y_pred + eps)) + (1 - y_true) / (1 - y_pred + eps)) / n

    # ── Backward Pass ──────────────────────────
    def _backward(self, y_pred, y_true):
        grad = self._loss_grad(y_pred, y_true)
        for layer in reversed(self.layers):
            grad = layer.backward(grad)

    # ── Parameter Update (SGD + Momentum) ─────
    def _update(self):
        for layer in self.layers:
            layer.vW = self.momentum * layer.vW - self.lr * layer.dW
            layer.vb = self.momentum * layer.vb - self.lr * layer.db
            layer.W += layer.vW
            layer.b += layer.vb

    # ── Training Loop ─────────────────────────
    def fit(self, X, y, epochs=500, batch_size=32, X_val=None, y_val=None, verbose=True):
        n = X.shape[0]
        for epoch in range(1, epochs + 1):
            # Shuffle
            idx = np.random.permutation(n)
            X_s, y_s = X[idx], y[idx]

            # Mini-batch SGD
            for start in range(0, n, batch_size):
                xb = X_s[start:start + batch_size]
                yb = y_s[start:start + batch_size]
                out = self.predict_proba(xb)
                self._backward(out, yb)
                self._update()

            # Metrics
            train_pred = self.predict_proba(X)
            loss = self._loss(train_pred, y)
            acc = self.accuracy(X, y)
            self.history["loss"].append(loss)
            self.history["acc"].append(acc)

            if X_val is not None:
                val_pred = self.predict_proba(X_val)
                val_loss = self._loss(val_pred, y_val)
                val_acc = self.accuracy(X_val, y_val)
                self.history["val_loss"].append(val_loss)
                self.history["val_acc"].append(val_acc)

            if verbose and epoch % 50 == 0:
                msg = f"Epoch {epoch:4d} | Loss: {loss:.4f} | Acc: {acc:.4f}"
                if X_val is not None:
                    msg += f" | Val Loss: {val_loss:.4f} | Val Acc: {val_acc:.4f}"
                print(msg)

        return self


# ─────────────────────────────────────────────
#  Visualization Helpers
# ─────────────────────────────────────────────

def plot_decision_boundary(model, X, y, title="Decision Boundary", ax=None):
    h = 0.02
    x_min, x_max = X[:, 0].min() - 0.5, X[:, 0].max() + 0.5
    y_min, y_max = X[:, 1].min() - 0.5, X[:, 1].max() + 0.5
    xx, yy = np.meshgrid(np.arange(x_min, x_max, h),
                         np.arange(y_min, y_max, h))
    grid = np.c_[xx.ravel(), yy.ravel()]
    Z = model.predict_proba(grid).reshape(xx.shape)

    if ax is None:
        _, ax = plt.subplots()
    ax.contourf(xx, yy, Z, levels=50, cmap="RdYlBu", alpha=0.8)
    ax.scatter(X[:, 0], X[:, 1], c=y.ravel(), cmap="RdYlBu",
               edgecolors="k", linewidths=0.5, s=40)
    ax.set_title(title, fontweight="bold")
    ax.set_xlabel("Feature 1")
    ax.set_ylabel("Feature 2")
    return ax


def plot_training_curves(history, ax=None):
    if ax is None:
        _, ax = plt.subplots()
    ax.plot(history["loss"], label="Train Loss", color="#e74c3c")
    if history["val_loss"]:
        ax.plot(history["val_loss"], label="Val Loss", color="#e74c3c", linestyle="--")
    ax.plot(history["acc"], label="Train Acc", color="#2ecc71")
    if history["val_acc"]:
        ax.plot(history["val_acc"], label="Val Acc", color="#2ecc71", linestyle="--")
    ax.set_xlabel("Epoch")
    ax.set_title("Training Curves", fontweight="bold")
    ax.legend()
    ax.grid(alpha=0.3)
    return ax


# ─────────────────────────────────────────────
#  Demo: Moons & Circles Benchmarks
# ─────────────────────────────────────────────

def run_demo():
    np.random.seed(42)
    fig, axes = plt.subplots(2, 3, figsize=(16, 10))
    fig.suptitle("Neural Network from Scratch — NumPy Only", fontsize=16, fontweight="bold", y=1.01)

    datasets = {
        "make_moons": make_moons(n_samples=500, noise=0.2, random_state=42),
        "make_circles": make_circles(n_samples=500, noise=0.1, factor=0.5, random_state=42),
    }

    for row_idx, (name, (X, y)) in enumerate(datasets.items()):
        y = y.reshape(-1, 1)
        scaler = StandardScaler()
        X = scaler.fit_transform(X)
        X_train, X_val, y_train, y_val = train_test_split(X, y, test_size=0.2, random_state=42)

        model = NeuralNetwork(
            layer_sizes=[2, 32, 16, 1],
            activations=["relu", "relu", "sigmoid"],
            lr=0.05,
            momentum=0.9
        )
        print(f"\n{'='*50}")
        print(f"Dataset: {name}")
        print(f"{'='*50}")
        model.fit(X_train, y_train, epochs=300, batch_size=32,
                  X_val=X_val, y_val=y_val, verbose=True)

        val_acc = model.accuracy(X_val, y_val)
        print(f"\nFinal Val Accuracy: {val_acc:.4f}")

        plot_decision_boundary(model, X, y, title=f"{name}\nVal Acc: {val_acc:.2%}",
                               ax=axes[row_idx][0])
        plot_training_curves(model.history, ax=axes[row_idx][1])

        # Weight distribution of first layer
        axes[row_idx][2].hist(model.layers[0].W.ravel(), bins=30, color="#9b59b6", edgecolor="white")
        axes[row_idx][2].set_title("Layer 1 Weight Distribution", fontweight="bold")
        axes[row_idx][2].set_xlabel("Weight value")
        axes[row_idx][2].grid(alpha=0.3)

    plt.tight_layout()
    plt.savefig("results.png", dpi=150, bbox_inches="tight")
    print("\nPlot saved to results.png")
    plt.show()


if __name__ == "__main__":
    run_demo()