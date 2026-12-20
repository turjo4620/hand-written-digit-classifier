import tensorflow as tf
import numpy as np
import matplotlib.pyplot as plt

# Load MNIST dataset
(X_train, y_train), (X_test, y_test) = tf.keras.datasets.mnist.load_data()

# Display dataset information
print("Training data shape:", X_train.shape)
print("Training labels shape:", y_train.shape)

print("Testing data shape:", X_test.shape)
print("Testing labels shape:", y_test.shape)

# Display the first training image
plt.imshow(X_train[0], cmap='gray')

# Display its actual label
plt.title(f"Actual Digit: {y_train[0]}")

plt.axis('off')
plt.show()


# 10*10 size - figure creation
plt.figure(figsize=(10, 10))

for i in range(25):
    # grid creation 5 row and 5 columns
    plt.subplot(5, 5, i + 1)

    plt.imshow(X_train[i], cmap='gray')

    plt.title(f"Label: {y_train[i]}")
    plt.axis('off')

# adjust layout everything, no overlapping
plt.tight_layout()
plt.show()

# Select the first image
image = X_train[0]

# Print the pixel matrix
print("Pixel matrix:")
print(image)

# Display image properties
print("\nImage shape:", image.shape)
print("Minimum pixel value:", image.min())
print("Maximum pixel value:", image.max())
print("Data type:", image.dtype)


# Normalize the training and testing images
X_train = X_train / 255.0
X_test = X_test / 255.0

print("After normalization:")
print("Minimum:", X_train.min())
print("Maximum:", X_train.max())
print("Data type:", X_train.dtype)

plt.imshow(X_train[0], cmap='gray')
plt.title(f"Normalised Image: {y_train[0]}")
plt.colorbar()
plt.show()

# Inspect image-label pairs
for i in range(10):
    print(f"Image {i} -> Label: {y_train[i]}")

unique_digits, digit_counts = np.unique(y_train, return_counts=True)

for digit, count in zip(unique_digits, digit_counts):
    print(f"Digit {digit}: {count} images")

print("Total training images:", len(X_train))
print("Total testing images:", len(X_test))

# Flatten the MNIST images
X_train_flat = X_train.reshape(60000, 784)
X_test_flat = X_test.reshape(10000, 784)

print("Original training shape:", X_train.shape)
print("Flattened training shape:", X_train_flat.shape)

print("Original testing shape:", X_test.shape)
print("Flattened testing shape:", X_test_flat.shape)