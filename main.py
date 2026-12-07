import numpy as np    
class Layer:
    def __init__(self, input, activation, weight, bias):
        self.input = input
        self.weight = weight
        self.bias = bias 
        self.activation = activation
    
    def forward(self):
        return self.activation(np.dot(self.input, self.weight) + self.bias)

def sigmoid(x):
    """Compute the sigmoid activation function."""
    return 1.0 / (1.0 + np.exp(-x))

if __name__ == "__main__":
    x = np.array([[3, 4]])  # (1, 2)
    h1 = Layer(x, sigmoid, np.random.uniform(-1, 1, (2, 2)), np.random.uniform(-1, 1, (1, 2)))
    h2 = Layer(h1.forward(), sigmoid, np.random.uniform(-1, 1, (2, 2)), np.random.uniform(-1, 1, (1, 2)))
    out = Layer(h2.forward(), sigmoid, np.random.uniform(-1, 1, (2, 2)), np.random.uniform(-1, 1, (1, 2)))
    print(out.forward())  # shape (1, 2)

