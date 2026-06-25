import numpy as np
from utils import mse

class NeuralNetwork:
    def __init__(self):
        np.random.seed(42)

        # Input Layer (2) -> Hidden Layer (2)
        self.W1 = np.random.randn(2, 2)
        self.b1 = np.zeros((1, 2))

        # Hidden Layer (2) -> Output Layer (1)
        self.W2 = np.random.randn(2, 1)
        self.b2 = np.zeros((1, 1))

    def sigmoid(self, x):
        return 1 / (1 + np.exp(-x))

    def sigmoid_derivative(self, x):
        return x * (1 - x)

    def forward(self, X):
        self.z1 = np.dot(X, self.W1) + self.b1
        self.a1 = self.sigmoid(self.z1)

        self.z2 = np.dot(self.a1, self.W2) + self.b2
        self.output = self.sigmoid(self.z2)

        return self.output

    def backward(self, X, y, lr):
        m = X.shape[0]

        error = y - self.output

        d_output = error * self.sigmoid_derivative(self.output)

        error_hidden = np.dot(d_output, self.W2.T)
        d_hidden = error_hidden * self.sigmoid_derivative(self.a1)

        self.W2 += lr * np.dot(self.a1.T, d_output) / m
        self.b2 += lr * np.sum(d_output, axis=0, keepdims=True) / m

        self.W1 += lr * np.dot(X.T, d_hidden) / m
        self.b1 += lr * np.sum(d_hidden, axis=0, keepdims=True) / m

    def train(self, X, y, epochs=10000, lr=1.0):
        for epoch in range(epochs):
            output = self.forward(X)
            self.backward(X, y, lr)

            if epoch % 1000 == 0:
                loss = mse(y, output)
                print(f"Epoch {epoch:5d} | Loss: {loss:.6f}")