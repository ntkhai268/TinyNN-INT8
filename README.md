## 1. Đơn giản hóa Neural Network

Đơn giản hóa lại một Neural Network chúng ta sẽ có:

<p align="center">
  <img src="docs/simplified-neural-network.png" alt="Simplified 4-Layer Neural Network" />
</p>

Khi đó, dễ thấy là một thực thể Neural Network sẽ có các layer (các layer ở đây tương ứng sẽ là những Neural, vì chúng ta đang đơn giản hóa), mỗi Neural sẽ có input và output, và sâu bên trong Neural cũng sẽ có hàm kích hoạt(activation function), kèm theo đó là trọng số(weight), và bias.

Vậy chúng ta có thể thiết kế được 1 class Neural đơn giản có shape như sau:

```python
class Neural:
    def __init__(self, input, activation, weight = 0, bias = 0):
        self.input = input
        self.weight = weight
        self.bias = bias 
        self.activation = activation

    def forward(self):
        return self.activation(self.weight* self.input + self.bias)
```

Như thế thì chúng ta có thể tính ra output một cách cực kì đơn giản: 

```python
x = 3 #input
h1 = Neural(x, sigmoid, random.uniform(-1.0, 1.0), random.uniform(-1.0, 1.0)) #hidden layer 1
h2 = Neural(h1.forward(), sigmoid, random.uniform(-1.0, 1.0), random.uniform(-1.0, 1.0)) #hidden layer 2
print(hidden_2.forward()) #output
```

## 2. Góc nhìn Ma trận & Từ Neural sang Layer

Tuy nhiên, ta nên đặt vấn đề là, liệu cách code này sẽ ổn nếu mạng neural của chúng ta phức tạp hơn?

Thử code xem trường hợp mạng Neural của chúng ta gấp đôi số neural hiện tại ở mỗi lớp thì code sẽ trông như thế nào. Thật ra chúng ta sẽ không dùng class Neural để code được, bởi vì hàm forward của nó chỉ nhận input và weight là một số, nhưng ở đây chúng ta lại có 2 input và 2 weight. Vậy nên, chúng ta sẽ nhìn ở góc độ nhân 2 ma trận. 
 
Cùng tính tay một biểu thức của 1 neural bất kì, ta được công thức như sau:

<p align="center">
  <img src="docs/single-neuron-h11.png" alt="Single Neuron h11" />
</p>

Nhìn vào công thức này, chúng ta có thể liên tưởng tới phép nhân của 2 ma trận (viết lại như sau).

<p align="center">
  <img src="docs/matrix-multiplication-view.png" alt="Matrix Multiplication View" />
</p>

vậy nên, chúng ta có thể sửa nhẹ hàm forward() lại để đáp ứng cho 2 ma trận

```python
class Neural:
    ...
    def forward(self):
        return self.activation(np.dot(self.input, self.weight) + self.bias)
```

sau khi sửa xong thì chúng ta sẽ được code như sau

```python
x = 3
y = 4
h11 = Neural(np.array([[x, y]]), sigmoid, np.random.uniform(-1.0, 1.0, size=(2, 1)), random.uniform(-1.0, 1.0))
h12 = Neural(np.array([[x, y]]), sigmoid, np.random.uniform(-1.0, 1.0, size=(2, 1)), random.uniform(-1.0, 1.0))
h21 = Neural(np.array([[h11.forward(), h12.forward()]]), sigmoid, np.random.uniform(-1.0, 1.0, size=(2, 1)), random.uniform(-1.0, 1.0))
h22 = Neural(np.array([[h11.forward(), h12.forward()]]), sigmoid, np.random.uniform(-1.0, 1.0, size=(2, 1)), random.uniform(-1.0, 1.0))
output1 = Neural(np.array([[h21.forward(), h22.forward()]]), sigmoid, np.random.uniform(-1.0, 1.0, size=(2, 1)), random.uniform(-1.0, 1.0))
output2 = Neural(np.array([[h21.forward(), h22.forward()]]), sigmoid, np.random.uniform(-1.0, 1.0, size=(2, 1)), random.uniform(-1.0, 1.0))
print(output1.forward(), output2.forward())
```

Như chúng ta thấy, số LoC đã tăng theo số neural, như vậy, nếu một mạng, với mỗi layer của nó có hàng trăm neural thì chúng ta sẽ khai báo từng biến như vậy? 

Đương nhiên chúng ta sẽ không làm như vậy.

Chúng ta đã có một góc nhìn khác là theo hướng ma trận, vậy tại sao chúng ta không nhìn rộng ra thêm tí nữa. Nhìn vào công thức tính h11 và h12, chúng ta cũng có thể viết lại theo hướng ma trận. Như vậy, mỗi Layer sẽ là một ma trận, và layer sau sẽ phụ thuộc vào layer trước. Vậy nên, để code đỡ rối hơn, trông gọn hơn, chúng ta sẽ define một class lớn hơn là class Layer.

```python
class Layer:
    def __init__(self, input, activation, weight, bias):
        self.input = input
        self.weight = weight
        self.bias = bias 
        self.activation = activation
    
    def forward(self):
        return self.activation(np.dot(self.input, self.weight) + self.bias)
```
Khi đó, code của chúng ta sẽ được tinh gọn hơn nhiều

```python
x = np.array([[3, 4]])  # (1, 2)
h1 = Layer(x, sigmoid, np.random.uniform(-1, 1, (2, 2)), np.random.uniform(-1, 1, (1, 2)))
h2 = Layer(h1.forward(), sigmoid, np.random.uniform(-1, 1, (2, 2)), np.random.uniform(-1, 1, (1, 2)))
out = Layer(h2.forward(), sigmoid, np.random.uniform(-1, 1, (2, 2)), np.random.uniform(-1, 1, (1, 2)))
```

## 3. Đóng gói OOP: `NeuralNetwork`

Hiện tại chúng ta vẫn đang code mạng nơ-ron theo kiểu ghép thủ công từng Layer ở bên ngoài, chưa đóng gói lại thành một thực thể nơ ron thống nhất. Vậy nên chúng ta cần phải define thêm class NeuralNetwork để quản lý toàn bộ các lớp theo đúng tinh thần của OOP.

Nguyên cụm code trên chính là một mạng neural, nhìn vào đó, chúng ta cũng có thể ngờ ngợ hình dung được class NeuralNetwork shape nó sẽ như nào. Các khái niệm liên quan là input, các hidden layers, output, weight, bias, activation, tuy nhiên, input + hidden layers + output có thể được coi là 1 layer. Và thông tin của chúng ta cần biết đối với mỗi layer chỉ là số neural của nó. 

Đây là class NeuralNetwork mà tôi đã định nghĩa:

```python
class NeuralNetwork:
    def __init__(self, layers, activation):
        self.activation = activation
        self.layers = self.creat_layers(layers)
        
    def creat_layers(self, layers):
        arr_layers = []
        for i in range (1, len(layers)):
            new_layer = Layer(self.activation, np.random.uniform(-1, 1, (layers[i - 1], layers[i])), np.random.uniform(-1, 1, (1, layers[i])))
            arr_layers.append(new_layer)
        return arr_layers

    def forward(self, x):
        for layer in self.layers:
            x = layer.forward(x)
        return x
```

và cũng có sửa lại class Layer để đáp ứng được
```python
class Layer:
    def __init__(self, activation, weight, bias):
        self.weight = weight
        self.bias = bias 
        self.activation = activation
    
    def forward(self, x):
        return self.activation(np.dot(x, self.weight) + self.bias)
```

khi đó code của chúng ta sẽ đơn giản hơn nhiều:
```python
x = np.array([[3, 4]])
nn = NeuralNetwork([2, 4, 4, 2], sigmoid)
output = nn.forward(x)
```

## 4. Áp dụng vào bài toán nhận diện chữ số viết tay (MNIST)

Vậy là chúng ta đã xây được một mạng nơ ron cơ bản. Quay trở lại với bài toán ban đầu là nhận diện chữ số viết tay, mạng nơ ron sẽ làm gì trong bài toán này? Hãy xem mạng nơ ron như một hàm số, cho nó đầu vào, và nó sẽ cho chúng ta đầu ra mong muốn, thế nên, trong bài toán này, mạng nơ ron sẽ nhận vào một hình ảnh chữ số viết tay, và cho ra một con số mà nó nhận diện được (0-9).

Chúng ta sẽ giải bài toán này trên một tập dữ liệu là MNIST, ở đây có hàng ngàn bức ảnh (28 x 28) chữ số viết tay từ 0 - 9, và đáp án tương ứng để chúng ta đối chiếu. 

Vì đầu vào là một hình ảnh, hay nói cách khác là một ma trận 28 x 28, chúng ta sẽ flat nó thành 1 ma trận (1 x 784). Đầu ra sẽ là một ma trận (1, 10) (vì có 10 số), và đáp án của mạng sẽ là phần tử có giá trị cao nhất trong ma trận đó.

Chúng ta sẽ khai báo một mạng nơ ron với kiến trúc như bên dưới để hoàn thành bài toán này, thật ra số lớp, số neural ở lớp ẩn tùy thuộc vào chúng ta quyết định, không phải là bắt buộc phải làm giống bên dưới.

<p align="center">
  <img src="docs/mnist-architecture.png" alt="MNIST Architecture 784-16-16-10" />
</p>


```python
nn = NeuralNetwork([784, 16, 16, 10], sigmoid)
```

Bây giờ, chúng ta sẽ thử dự đoán 1 bức ảnh trước

```python
data = np.load("data/mnist.npz")
x = data["x_train"][0]
y = np.zeros((1, 10))
y[0, data["y_train"][0]] = 1.0 
x = x.reshape(1, -1) / 255.0

print("Dự đoán: ", output)
print("Thực tế: ", y)
```

output là:

```text
Dự đoán:  [[0.42956631 0.94434944 0.91935676 0.35771531 0.88010886 0.88533065 0.0916909  0.35193381 0.25403093 0.52514561]]
Thực tế:  [[0. 0. 0. 0. 0. 1. 0. 0. 0. 0.]]
```

Nghĩa là mạng Neural hiện tại của chúng ta đang đoán là số 1, còn đáp án chính xác là số 5.

## 5. Hàm Cost — Dạy máy biết đúng sai

Để mạng của chúng ta có thể đoán chính xác, thì nó bắt buộc phải qua quá trình học. Vậy thì làm sao những dòng code vô tri của mạng này, lại có thể "học" được? 

Con người chúng ta muốn học được một thứ gì đó thì phải biết được cái gì là đúng, cái gì là sai. Vậy làm sao để chúng ta có thể nói với máy tính là kết quả nó cho ra là đúng hay là sai? Các nhà khoa học máy tính/ toán học đã nghĩ ra một khái niệm chính là "Cost", Cost càng thấp mạng càng gần với việc trả lời đúng, ngược lại Cost càng cao thì mạng chỉ đang cho ra một kết quả "utter trash". Cost được tính như sau:

Với **1 bức ảnh** (10 đầu ra tương ứng chữ số `0..9`):

$$
\text{Loss} = \sum_{j=0}^{9} (\hat{y}_j - y_j)^2
$$

Với **1 batch gồm $B$ bức ảnh** (lấy trung bình cộng của tất cả các ảnh):

$$
\text{Cost} = \frac{1}{B} \sum_{k=1}^{B} \sum_{j=0}^{9} (\hat{y}_{k,j} - y_{k,j})^2
$$

Trong đó:
- $\hat{y}$ (`y_pred`): kết quả mạng dự đoán.
- $y$ (`y_true`): đáp án thật ở dạng one-hot.
- $B$: số lượng ảnh trong batch.

Chuyển sang code NumPy:

```python
def cal_cost(y_pred, y_true):
    return np.mean(np.sum((y_pred - y_true) ** 2, axis=1))
```

Vậy bây giờ chúng ta đã có một mục tiêu rõ ràng, đó chính là làm sao cho Cost thấp nhất có thể (điều đó đồng nghĩa với việc mạng của chúng ta đoán càng chính xác). Hãy xem lại công thức Cost, chúng ta đang có 2 biến là y_pred và y_true, nhưng thực chất, để tạo ra y_pred thì chúng ta cần hàng chục ngàn weight + bias, và việc tìm Cost thấp nhất không khác gì bài toán tìm giá trị thấp nhất của một hàm số như chúng ta học toán cấp 3 và đại học ở các môn đại cương cả, có điều giờ quy mô nó lên tới hàng chục ngàn biến. 

$$
C(\hat{y}, y) = C(w_1, w_2, \dots, w_n, b_1, b_2, \dots, b_m)
$$

Để dễ hình dung, chúng ta lại tiếp tục chiêu bài đơn giản hóa mọi thứ. Ta sẽ gom lại với chỉ một biến:

$$
C(w_1, w_2, \dots) = C(W)
$$

Như vậy chúng ta đã có một hàm với chỉ một biến đầu vào. Để tìm min nhỏ nhất của hàm C, ta cứ pick đại một điểm P bất kì, rồi tính đạo hàm của điểm đó, xem nó dương hay âm. Nếu dương thì hàm số đang đi lên tại điểm P, chúng ta sẽ đi ngược lại chiều của đạo hàm để tiếp tục tìm giá trị cực tiểu, nếu âm thì hàm số đang đi xuống, chúng ta sẽ đi theo hướng đó để tìm cực tiểu.

<p align="center">
  <img src="docs/gradient-descent-1d.png" alt="Tìm cực tiểu của hàm một biến C(W)" />
</p>

Nếu hàm chỉ có 1 cực tiểu, thì đương nhiên với cách này chúng ta sẽ tìm được cực tiểu toàn cục, nghĩa là đáp án tối ưu nhất, còn giả sử nếu hàm có nhiều cực tiểu, thì chưa chắc cực tiểu của chúng ta là cực tiểu toàn cục, đôi khi nó cũng chỉ là cực tiểu cục bộ. 

<p align="center">
  <img src="docs/local-vs-global-minimum.png" alt="Cực tiểu cục bộ và cực tiểu toàn cục" />
</p>

Với mạng neural nhiều tham số như vậy, chúng ta cũng không thể tránh khỏi trường hợp đó, tuy nhiên, sau này chúng ta sẽ tìm cách giải quyết vấn đề này sau. Mục tiêu của chúng ta bây giờ là tìm cách làm như nào để mạng neural có thể tối ưu các tham số của nó để hàm Cost trở nên thấp nhất có thể, aka, "có thể học".

Giả sử bằng một cách thần kì nào đó, chúng ta có thể tính được đạo hàm của hàm số C(W), ta gọi là $\nabla C(W)$ (hay $C^{\prime}(W)$) chẳng hạn, nó sẽ là vector:

$$
\nabla C(W) = \begin{bmatrix}
\dfrac{\partial C}{\partial w_1} \\
\dfrac{\partial C}{\partial w_2} \\
\dfrac{\partial C}{\partial w_3} \\
\vdots
\end{bmatrix}
\quad \text{Ví dụ:} \quad
\nabla C(W) = \begin{bmatrix}
+2.50 \\
+0.80 \\
-1.20 \\
\vdots
\end{bmatrix}
$$

Với ví dụ trên, ta có thể thấy được là w1, w2 đang tăng, và w3 đang giảm, vậy chúng ta chỉ cần lấy ngược hướng đạo hàm này, sẽ ra được một vector "rút kinh nghiệm", hay vector "học" (tên tự chế) là $-\nabla C(W)$, và nó được gọi với cái tên chính xác là gradient desent:

$$
-\nabla C(W) = \begin{bmatrix}
-2.50 \\
-0.80 \\
+1.20 \\
\vdots
\end{bmatrix}
$$

Và việc học của chúng ta cũng rất đơn giản là chỉ cần lấy trọng số hiện tại, cộng với gradient desent (hay trừ với vector gradient), thì chúng ta có thể thể hiện được việc học của máy:

$$
W_{\text{mới}} = W + \big(-\nabla C(W)\big) = W - \nabla C(W)
$$

Vậy làm sao để tìm ra chính xác bộ giá trị tăng giảm $-\nabla C(W)$ đó? Trước khi đi vào bản chất toán học, hãy nhìn việc này bằng một góc nhìn dễ hình dung hơn, giúp chúng ta có một trực giác về quá trình này hơn.

Tiếp tục với ví dụ ở trên (nhưng làm tròn để dễ hình dung)

```text
Dự đoán:  [[0.4 0.9 0.9 0.6 0.8 0.8 0.01 0.3 0.2 0.5 ]]
Thực tế:  [[0. 0. 0. 0. 0. 1. 0. 0. 0. 0.]]
```

<p align="center">
  <img src="docs/output-desired-adjustments.png" alt="Điều chỉnh mong muốn ở lớp Output (Ảnh số 5)" />
</p>

Như vậy, đại đa số các kết quả của neural lớp cuối cùng chúng ta đều muốn nó giảm xuống về gần 0.0 nhất có thể, chỉ riêng neural thứ 5 (stt đánh từ 0) thì chúng ta muốn nó nhích nhẹ để có thể gần với 1.0 hơn.

Lấy đại 1 neural bất kì nào đó, giả sử là neural thứ 5 đi, nó đang là 0.9 và muốn tăng lên gần 1.0, vậy chúng ta cùng xem giá trị của nó được những thứ gì quyết định.

Cùng nhìn xem neural này đều được tạo nên từ 16 weight ($w$), 16 giá trị kích hoạt ($a$) cùng với 1 bias ($b$). Để tăng được giá trị này thì chúng ta có 3 hướng:
- Tăng $b$
- Tăng $w_i$
- Thay đổi $a_i$

<p align="center">
  <img src="docs/neuron-3-ways-to-adjust.png" alt="3 cách tăng giá trị nơ-ron số 5" />
</p>


Chúng ta có thể kiểm soát được $b$, kiểm soát được $w_i$, nhưng làm sao chúng ta có thể kiểm soát được các $a_i$? Điều này còn liên quan tới các lớp trước, tuy nhiên, chúng ta cũng nên ghi nhận **mong muốn thay đổi** của các neural đó, giả sử neural thứ 0 của hidden 2 chúng ta muốn tăng, còn neural thứ 15 chúng ta muốn giảm, sau này chúng ta sẽ áp dụng bước này cho chính neural đó.

Tuy nhiên, chúng ta nên nhớ rằng các **mong muốn thay đổi** đó chỉ đang áp dụng cho neural số 5 ở layer output, còn 9 neural khác nữa, chúng ta sẽ cộng dồn chúng lại thì sẽ được giá trị **mong muốn thay đổi** cuối cùng của từng neural ở lớp này.

<p align="center">
  <img src="docs/hidden2-desired-sum.png" alt="Cộng dồn mong muốn thay đổi tại Hidden 2" />
</p>

Khi có các giá trị mong muốn đó, chúng ta áp dụng bước này thêm một lần nữa, sẽ có các giá trị mong muốn của các neural thuộc layer trước đó.

<p align="center">
  <img src="docs/propagate-backwards.png" alt="Lan truyền ngược (Propagate backwards)" />
</p>

Và cứ như thế, khi về được lớp đầu tiên, chúng ta chỉ cần kiểm soát $w_i$ và $b$ thôi, vì $a_i$ lúc này là đầu vào, là hằng số của mỗi ảnh đó rồi, nên chúng ta không thể thay đổi nữa.

Sau đó, chúng ta sẽ áp dụng cho nhiều đầu vào khác nhau (vì đơn giản chúng ta không chỉ học riêng cho việc nhận diện số 5) và chúng ta sẽ cộng lại giá trị của từng weight và bias tương ứng, chúng ta sẽ có được giá trị thay đổi cuối cùng.

Vậy là chúng ta đã tìm được đạo hàm $-\nabla C(W)$ mà không cần dùng bất kì phép tính phức tạp nào ở đây cả. Và phương pháp này có một cái tên là, **Lan Truyền Ngược**, Backpropagation (back-propagation, back là ngược, propagation là lan truyền).