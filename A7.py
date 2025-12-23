# -----------------------------
# PART A: MP Neuron (AND & OR Gates)
# -----------------------------
print("PART A: MP Neuron - AND & OR Gates")

# Step activation function
def step_function(z, threshold):
    return 1 if z >= threshold else 0

# AND Gate
w_and = [1, 1]
threshold_and = 2
inputs = [(0,0), (0,1), (1,0), (1,1)]
print("\nAND Gate:")
for x1, x2 in inputs:
    z = x1*w_and[0] + x2*w_and[1]
    output = step_function(z, threshold_and)
    print(f"Input: ({x1},{x2}) => Output: {output}")

# OR Gate
w_or = [1, 1]
threshold_or = 1
print("\nOR Gate:")
for x1, x2 in inputs:
    z = x1*w_or[0] + x2*w_or[1]
    output = step_function(z, threshold_or)
    print(f"Input: ({x1},{x2}) => Output: {output}")

# -----------------------------
# PART B: Activation Functions
# -----------------------------
print("\nPART B: Activation Functions")

import numpy as np
import matplotlib.pyplot as plt

Z = np.linspace(-10, 10, 400)

# Sigmoid
def sigmoid(z):
    return 1 / (1 + np.exp(-z))

# ReLU
def relu(z):
    return np.maximum(0, z)

# Tanh
def tanh(z):
    return np.tanh(z)

# Softmax (for demonstration, applied to small vector)
def softmax(z):
    exp_z = np.exp(z - np.max(z))
    return exp_z / exp_z.sum()

# Plotting Sigmoid, ReLU, Tanh
plt.figure(figsize=(10,6))
plt.plot(Z, sigmoid(Z), label="Sigmoid")
plt.plot(Z, relu(Z), label="ReLU")
plt.plot(Z, tanh(Z), label="Tanh")
plt.title("Activation Functions")
plt.xlabel("Z")
plt.ylabel("Output")
plt.legend()
plt.grid(True)
plt.show()

# Softmax example
print("\nSoftmax Example for vector [-2, 0, 2]:")
print(softmax(np.array([-2, 0, 2])))

# -----------------------------
# PART C: Single Artificial Neuron (ONE training iteration)
# -----------------------------
print("\nPART C: Single Artificial Neuron with ONE Training Step")

# Inputs
x1, x2, x3 = 1, 2, -1

# Initial weights and bias
w1, w2, w3 = 0.5, -1.5, 2
b = 1

# Target output
target = 1

# Learning rate
eta = 0.1

# Forward pass (calculate weighted sum and output)
Z = x1*w1 + x2*w2 + x3*w3 + b
output = 1 / (1 + np.exp(-Z))  # Sigmoid

print("\nBefore Training")
print("Weighted sum (Z):", Z)
print("Neuron output:", output)

# Calculate error
error = target - output
print("Error:", error)

# ONE iteration training (update weights and bias)
w1 = w1 + eta * error * x1
w2 = w2 + eta * error * x2
w3 = w3 + eta * error * x3
b  = b  + eta * error

print("\nUpdated Weights and Bias after ONE iteration")
print("w1:", w1)
print("w2:", w2)
print("w3:", w3)
print("b :", b)

# Forward pass after training
Z_new = x1*w1 + x2*w2 + x3*w3 + b
output_new = 1 / (1 + np.exp(-Z_new))  # Sigmoid
print("\nAfter ONE Training Step")
print("Weighted sum (Z):", Z_new)
print("Neuron output:", output_new)
# 