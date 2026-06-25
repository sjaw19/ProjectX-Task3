# Backpropagation Neural Network Implementation (Rumelhart, Hinton & Williams, 1986)

## Overview

This project implements the core backpropagation algorithm proposed in the paper **"Learning Representations by Back-Propagating Errors"** by Rumelhart, Hinton, and Williams (1986).

The objective is to understand how neural networks learn by propagating prediction errors backward through the network and adjusting weights using gradient descent. Instead of relying on modern deep learning frameworks for automatic differentiation, all gradient calculations are implemented manually using NumPy.

The implementation trains a simple feedforward neural network to solve the XOR problem, a classic benchmark that cannot be solved using a single-layer perceptron.

---

## Paper Information

**Title:** Learning Representations by Back-Propagating Errors

**Authors:** David E. Rumelhart, Geoffrey E. Hinton, Ronald J. Williams

**Year:** 1986

---

## Central Claim

The paper demonstrates that multilayer neural networks can learn complex nonlinear relationships by propagating prediction errors backward through the network and updating weights using gradient descent.

The key contribution is the backpropagation algorithm, which efficiently computes gradients for all network parameters and enables learning in networks with hidden layers.

---

## Project Objectives

* Understand the backpropagation algorithm.
* Implement a feedforward neural network from scratch.
* Manually compute gradients without automatic differentiation.
* Train the network on the XOR dataset.
* Verify that the network successfully learns the XOR function.

---

## Network Architecture

Input Layer (2 Neurons)

↓

Hidden Layer (2 Neurons)

↓

Output Layer (1 Neuron)

Activation Function:

* Sigmoid

Loss Function:

* Mean Squared Error (MSE)

Optimization:

* Gradient Descent

---

## Dataset

The XOR dataset is used for training and evaluation.

| Input 1 | Input 2 | Output |
| ------- | ------- | ------ |
| 0       | 0       | 0      |
| 0       | 1       | 1      |
| 1       | 0       | 1      |
| 1       | 1       | 0      |

XOR is a nonlinear problem and serves as a classic example demonstrating why hidden layers are necessary.

---

## Project Structure

```text
backpropagation-1986/
│
├── PAPER_NOTES.md
├── README.md
│
├── src/
│   ├── neural_network.py
│   ├── dataset.py
│   ├── utils.py
│   └── train.py
│
└── results/
    ├── training_log.txt
    └── screenshots/
```

---

## Requirements

Python 3.8+

Required library:

```bash
pip install numpy
```

---

## Running the Project

Navigate to the source directory:

```bash
cd src
```

Run training:

```bash
python train.py
```

---

## Expected Output

Training loss should decrease steadily during training.

Example:

```text
Epoch     0 | Loss: 0.281234
Epoch  1000 | Loss: 0.249812
Epoch  2000 | Loss: 0.201523
Epoch  3000 | Loss: 0.086412
Epoch  4000 | Loss: 0.028931
Epoch  5000 | Loss: 0.014123
Epoch  6000 | Loss: 0.009102
Epoch  7000 | Loss: 0.006655
Epoch  8000 | Loss: 0.005202
Epoch  9000 | Loss: 0.004241
```

Final predictions:

```text
Input: [0. 0.] → Output ≈ 0.03
Input: [0. 1.] → Output ≈ 0.97
Input: [1. 0.] → Output ≈ 0.97
Input: [1. 1.] → Output ≈ 0.03
```

Expected accuracy:

```text
100%
```

---

## Implementation Details

### Forward Propagation

The network computes predictions using:

1. Weighted sum of inputs.
2. Sigmoid activation in the hidden layer.
3. Weighted sum of hidden activations.
4. Sigmoid activation in the output layer.

---

### Backpropagation

The training process consists of:

1. Computing prediction error.
2. Calculating output layer gradients.
3. Propagating error to hidden neurons.
4. Computing hidden layer gradients.
5. Updating weights and biases using gradient descent.

All gradients are derived manually and implemented without using any automatic differentiation tools.

---

## Evaluation Metric

### Mean Squared Error (MSE)

```text
MSE = mean((y_true - y_pred)^2)
```

### Accuracy

Predictions greater than or equal to 0.5 are classified as 1, otherwise 0.

Accuracy is computed as:

```text
Correct Predictions / Total Predictions
```

---

## Results

The model successfully learns the XOR function and achieves perfect classification accuracy on the training dataset.

Observed results:

* Loss decreases consistently during training.
* Final predictions closely match expected outputs.
* Accuracy reaches 100%.

This demonstrates that the implemented backpropagation algorithm is functioning correctly.

---

## Limitations

* Uses a very small XOR dataset.
* Contains only one hidden layer.
* Uses Mean Squared Error instead of more modern classification losses.
* Intended as an educational implementation rather than a production-ready neural network framework.

---

## Future Work

Possible extensions include:

* Increasing the number of hidden neurons.
* Training on MNIST digit classification.
* Implementing additional activation functions such as ReLU or Tanh.
* Adding momentum-based optimization.
* Comparing performance with modern deep learning frameworks.

---

## References

Rumelhart, D. E., Hinton, G. E., & Williams, R. J. (1986).

Learning Representations by Back-Propagating Errors.

Nature, 323, 533–536.
