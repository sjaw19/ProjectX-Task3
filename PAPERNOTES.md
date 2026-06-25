# PAPER_NOTES.md

## Paper Chosen

**Learning Representations by Back-Propagating Errors**
David E. Rumelhart, Geoffrey E. Hinton, Ronald J. Williams (1986)

---

## What is the paper trying to show?

The main idea of this paper is that a neural network with one or more hidden layers can learn complex patterns if the error made by the network is sent backwards through the layers and used to update the weights.

Before this work, neural networks were limited because it was difficult to train networks with hidden layers. The authors introduced the backpropagation algorithm, which provides an efficient way to calculate how each weight contributes to the final error and how it should be adjusted.

The paper shows that multilayer neural networks can learn tasks that cannot be solved by a simple perceptron.

---

## What is the core algorithm?

The core algorithm is **Backpropagation**.

The training process happens in two stages:

### 1. Forward Pass

The input data is passed through the network layer by layer until an output is produced.

For each neuron:

* Inputs are multiplied by weights
* Bias is added
* Activation function is applied

The final output is compared with the expected output.

---

### 2. Backward Pass

After calculating the error, the error is propagated backwards through the network.

Using the chain rule from calculus, the algorithm calculates:

* How much each weight contributed to the error
* How much each bias contributed to the error

The weights and biases are then updated using gradient descent.

This process is repeated many times until the error becomes small.

---

## Why is this important?

A single-layer perceptron can only learn linearly separable problems.

Problems such as XOR cannot be solved using a single layer.

By introducing hidden layers and training them using backpropagation, neural networks become capable of learning much more complex relationships.

This paper laid the foundation for modern deep learning systems.

---

## Dataset Used in My Implementation

For this project I used the XOR dataset.

Training samples:

| Input 1 | Input 2 | Output |
| ------- | ------- | ------ |
| 0       | 0       | 0      |
| 0       | 1       | 1      |
| 1       | 0       | 1      |
| 1       | 1       | 0      |

The XOR problem is commonly used to demonstrate why hidden layers are necessary.

---

## Network Architecture Implemented

My implementation uses:

* 2 input neurons
* 2 hidden neurons
* 1 output neuron
* Sigmoid activation function
* Mean Squared Error loss
* Gradient Descent optimization

All gradient calculations are implemented manually without using automatic differentiation.

---

## Evaluation Metric

The main metric used is Mean Squared Error (MSE).

I also report classification accuracy after training.

A prediction greater than or equal to 0.5 is classified as 1, otherwise it is classified as 0.

---

## Results

After training for multiple epochs, the network successfully learned the XOR function.

The loss decreased steadily during training and the final predictions matched the expected outputs.

The model achieved 100% accuracy on the XOR dataset.

Example outputs:

* [0, 0] → approximately 0
* [0, 1] → approximately 1
* [1, 0] → approximately 1
* [1, 1] → approximately 0

---

## What I Learned

Reading this paper helped me understand how neural networks actually learn.

The most important takeaway was that the backpropagation algorithm allows errors to be distributed across all layers of a network, making it possible to train hidden layers efficiently.

Although modern frameworks perform these calculations automatically, implementing backpropagation manually gave me a much clearer understanding of how neural network training works internally.
