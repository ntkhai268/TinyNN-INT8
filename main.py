import numpy as np
import random
class NeuralNetwork:
    def __init__():
        pass

class Neural:
    def __init__(self, input, activation, weight = 0, bias = 0):
        self.input = input
        self.weight = weight
        self.bias = bias 
        self.activation = activation

    def get_value(self):
        return self.activation(np.dot(self.input, self.weight) + self.bias).item()

def sigmoid(x):
    """Compute the sigmoid activation function."""
    return 1.0 / (1.0 + np.exp(-x))

if __name__ == "__main__":
    x = 3
    y = 4
    h11 = Neural(np.array([[x, y]]), sigmoid, np.random.uniform(-1.0, 1.0, size=(2, 1)), random.uniform(-1.0, 1.0))
    h12 = Neural(np.array([[x, y]]), sigmoid, np.random.uniform(-1.0, 1.0, size=(2, 1)), random.uniform(-1.0, 1.0))
    h21 = Neural(np.array([[h11.get_value(), h12.get_value()]]), sigmoid, np.random.uniform(-1.0, 1.0, size=(2, 1)), random.uniform(-1.0, 1.0))
    h22 = Neural(np.array([[h11.get_value(), h12.get_value()]]), sigmoid, np.random.uniform(-1.0, 1.0, size=(2, 1)), random.uniform(-1.0, 1.0))
    output1 = Neural(np.array([[h21.get_value(), h22.get_value()]]), sigmoid, np.random.uniform(-1.0, 1.0, size=(2, 1)), random.uniform(-1.0, 1.0))
    output2 = Neural(np.array([[h21.get_value(), h22.get_value()]]), sigmoid, np.random.uniform(-1.0, 1.0, size=(2, 1)), random.uniform(-1.0, 1.0))
    print(output1.get_value(), output2.get_value())

