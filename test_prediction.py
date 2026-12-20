import tensorflow as tf
import numpy as np

# Load the saved model
model = tf.keras.models.load_model("digitlab_mnist.keras")

print("Model loaded successfully!")

# Load MNIST test data
(_, _), (X_test, y_test) = tf.keras.datasets.mnist.load_data()

# Normalize pixels
X_test = X_test / 255.0

# Flatten images
X_test = X_test.reshape(10000, 784)

# Select one image
index = 25
sample = X_test[index]

# Make prediction
prediction = model.predict(sample.reshape(1, 784))

# Get predicted digit
predicted_digit = np.argmax(prediction)

print("Actual digit:", y_test[index])
print("Predicted digit:", predicted_digit)
print("Confidence:", prediction[0][predicted_digit] * 100, "%")

print("\nProbability distribution:")

for digit, probability in enumerate(prediction[0]):
    print(f"Digit {digit}: {probability * 100:.2f}%")


print("\nTest image pixels:")
print(X_test[index].tolist())