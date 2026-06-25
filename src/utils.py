import numpy as np

def mse(y_true, y_pred):
    return np.mean((y_true - y_pred) ** 2)

def accuracy(y_true, y_pred):
    predictions = (y_pred >= 0.5).astype(int)
    return np.mean(predictions == y_true)

def print_predictions(X, y_true, y_pred):
    print("\nResults:")
    print("-" * 35)

    for x, yt, yp in zip(X, y_true, y_pred):
        predicted_class = 1 if yp[0] >= 0.5 else 0

        print(
            f"Input: {x} | "
            f"Actual: {yt[0]} | "
            f"Output: {yp[0]:.4f} | "
            f"Predicted: {predicted_class}"
        )

    print("-" * 35)