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
        return self.activation(np.dot(self.weight, self.input) + self.bias)

def sigmoid(x):
    """Compute the sigmoid activation function."""
    return 1.0 / (1.0 + np.exp(-x))

if __name__ == "__main__":
    input = Neural(3, sigmoid, random.uniform(-100.0, 100.0), random.uniform(-100.0, 100.0))
    hidden_1 = Neural(input.get_value(), sigmoid, random.uniform(-100.0, 100.0), random.uniform(-100.0, 100.0))
    hidden_2 = Neural(hidden_1.get_value(), sigmoid, random.uniform(-100.0, 100.0), random.uniform(-100.0, 100.0))
    print(hidden_2.get_value())

