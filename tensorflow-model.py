import os
os.environ['TF_CPP_MIN_LOG_LEVEL'] = '2'

import tensorflow as tf
import numpy as np
import matplotlib.pyplot as plt

print("Num GPUs Available:", len(tf.config.list_physical_devices('GPU')))
print("Using GPU" if tf.config.list_physical_devices('GPU') else "Using CPU")

# Data
# X = np.array([150, 160, 170, 180, 190], dtype=float)
# y = np.array([50, 60, 70, 80, 90], dtype=float)

# # Choose device automatically
# device = '/GPU:0' if tf.config.list_physical_devices('GPU') else '/CPU:0'
# with tf.device(device):
#     model = tf.keras.Sequential([
#         tf.keras.layers.Dense(units=1, input_shape=[1])
#     ])
#     model.compile(optimizer='sgd', loss='mean_squared_error')
#     history = model.fit(X, y, epochs=500, verbose=0)

# # Predict
# pred = model.predict([175])
# print(f"Predicted weight for 175 cm: {pred[0][0]:.2f} kg")

# Data (make them 2D: (n_samples, 1))
X = np.array([150, 160, 170, 180, 190], dtype=np.float32).reshape(-1, 1)
y = np.array([50, 60, 70, 80, 90], dtype=np.float32).reshape(-1, 1)

# Choose device automatically
device = '/GPU:0' if tf.config.list_physical_devices('GPU') else '/CPU:0'
with tf.device(device):
    model = tf.keras.Sequential([
        tf.keras.Input(shape=(1,)),      # <- preferred way in Keras 3
        tf.keras.layers.Dense(1)
    ])
    model.compile(optimizer='sgd', loss='mse')
    history = model.fit(X, y, epochs=500, verbose=0)

# Predict: provide (batch, features) shape
pred_input = np.array([[175]], dtype=np.float32)
pred = model.predict(pred_input, verbose=0)
print(f"Predicted weight for 175 cm: {pred[0,0]:.2f} kg")


# Plot loss
plt.plot(history.history['loss'])
plt.xlabel('Epoch')
plt.ylabel('Loss')
plt.title('Training Loss')
plt.show()