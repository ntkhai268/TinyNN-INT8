...

Đơn giản hóa lại một Neural Network chúng ta sẽ có:

![Simplified 4-Layer Neural Network](docs/simplified-neural-network.png)

Khi đó, dễ thấy là một thực thể Neural Network sẽ có các layer (các layer ở đây tương ứng sẽ là những Neural, vì chúng ta đang đơn giản hóa), mỗi Neural sẽ có input và output, và sâu bên trong Neural cũng sẽ có hàm kích hoạt(activation function), kèm theo đó là trọng số(weight), và bias.

Vậy chúng ta có thể thiết kế được 1 class Neural đơn giản có shape như sau:

```python
class Neural:
    def __init__(self, input, activation, weight = 0, bias = 0):
        self.input = input
        self.weight = weight
        self.bias = bias 
        self.activation = activation

    def get_value(self):
        return self.activation(np.dot(self.weight, self.input) + self.bias)
```

Như theesd thì chúng ta có thể tính ra output một cách cực kì đơn giản: 

```python
input = Neural(3, sigmoid, random.uniform(-100.0, 100.0), random.uniform(-100.0, 100.0))
hidden_1 = Neural(input.get_value(), sigmoid, random.uniform(-100.0, 100.0), random.uniform(-100.0, 100.0))
hidden_2 = Neural(hidden_1.get_value(), sigmoid, random.uniform(-100.0, 100.0), random.uniform(-100.0, 100.0))
print(hidden_2.get_value()) # đây là output
```
