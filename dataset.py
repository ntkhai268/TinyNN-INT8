import numpy as np

with np.load("data/mnist.npz") as data:
    print("Keys:", data.files)
    for key in data.files:
        arr = data[key]
        print(f"{key}: shape={arr.shape}, dtype={arr.dtype}")

    print(data["x_train"][0].shape)
