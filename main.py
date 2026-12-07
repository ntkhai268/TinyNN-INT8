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

def cal_cost(y_pred, y_true):
    """Compute Mean Squared Error cost (3Blue1Brown style) across a batch."""
    return np.mean(np.sum((y_pred - y_true) ** 2, axis=1))

if __name__ == "__main__":
    data = np.load("data/mnist.npz")
    x = data["x_train"][0]
    y = np.zeros((1, 10))
    y[0, data["y_train"][0]] = 1.0 
    x = x.reshape(1, -1) / 255.0

    nn = NeuralNetwork([784, 16, 16, 10], sigmoid)

    output = nn.forward(x)

    print("Dự đoán: ", output)
    print("Thực tế: ", y)
    print("Cost = ", cal_cost(output, y))
