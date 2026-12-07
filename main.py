import numpy as np    
class Layer:
    def __init__(self, activation, weight, bias):
        self.weight = weight
        self.bias = bias 
        self.activation = activation
    
    def forward(self, x):
        return self.activation(np.dot(x, self.weight) + self.bias)
class NeuralNetwork:
    def __init__(self, layers, activation):
        self.activation = activation
        self.layers = self.creat_layer(layers)
        
    def creat_layer(self, layers):
        arr_layers = []
        for i in range (1, len(layers)):
            new_layer = Layer(self.activation, np.random.uniform(-1, 1, (layers[i - 1], layers[i])), np.random.uniform(-1, 1, (1, layers[i])))
            arr_layers.append(new_layer)
        return arr_layers

    def forward(self, x):
        for layer in self.layers:
            x = layer.forward(x)
        return x

def sigmoid(x):
    return 1.0 / (1.0 + np.exp(-x))

if __name__ == "__main__":
    x = np.array([[3, 4]])

    nn = NeuralNetwork([2, 4, 4, 2], sigmoid)

    output = nn.forward(x)

    print(output.shape)
    print(output)
