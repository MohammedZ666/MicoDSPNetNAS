import os
os.environ["ONEDNN_VERBOSE"] = "1"      # must be set before importing TF
os.environ["TF_CPP_MIN_LOG_LEVEL"] = "1"

import numpy as np
import tensorflow as tf
import intel_extension_for_tensorflow as itex

print("TF:", tf.__version__, "| ITEX:", itex.__version__)
print("Devices:", tf.config.list_physical_devices())

# 1. Graph-mode matmul
@tf.function
def mm(a, b):
    return tf.matmul(a, b)

a = tf.random.normal([512, 512])
b = tf.random.normal([512, 512])
print("matmul:", mm(a, b).shape)

# 2. Conv2D (a common oneDNN path)
x = tf.random.normal([8, 64, 64, 3])
conv = tf.keras.layers.Conv2D(16, 3, activation="relu")
print("conv:", conv(x).shape)

# 3. Tiny training run (forward + backward)
model = tf.keras.Sequential([
    tf.keras.layers.Dense(64, activation="relu", input_shape=(32,)),
    tf.keras.layers.Dense(1),
])
model.compile(optimizer="adam", loss="mse")
X = np.random.rand(1024, 32).astype("float32")
y = np.random.rand(1024, 1).astype("float32")
model.fit(X, y, epochs=2, batch_size=64, verbose=2)

print("OK")