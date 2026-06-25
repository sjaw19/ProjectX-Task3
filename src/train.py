import numpy as np

from neural_network import NeuralNetwork
from dataset import load_xor
from utils import mse, accuracy, print_predictions

X, y = load_xor()

nn = NeuralNetwork()

nn.train(
    X,
    y,
    epochs=10000,
    lr=1.0
)

predictions = nn.forward(X)

print(f"\nFinal Loss: {mse(y, predictions):.6f}")
print(f"Accuracy: {accuracy(y, predictions) * 100:.2f}%")

print_predictions(X, y, predictions)