import tensorflow as tf

(X_train, y_train), (X_test, y_test) = tf.keras.datasets.mnist.load_data()

# Normalize pixel values
X_train = X_train / 255.0
X_test = X_test / 255.0

# Flatten images
X_train = X_train.reshape(60000, 784)
X_test = X_test.reshape(10000, 784)

model = tf.keras.Sequential(
    [
        tf.keras.layers.Input(shape=(784,)),
        tf.keras.layers.Dense(128, activation='relu'),
        tf.keras.layers.Dense(64, activation='relu'),
        tf.keras.layers.Dense(10, activation='softmax'),

    ]
)

model.summary()


# Configure the learning process
model.compile(
    optimizer='adam',
    loss='sparse_categorical_crossentropy',
    metrics=['accuracy']
)

print("Model compilation successful!")

# print("\nTraining data shape:", X_train.shape)
# print("Testing data shape:", X_test.shape)

# print("Training labels shape:", y_train.shape)
# print("Testing labels shape:", y_test.shape)

history = model.fit(
    X_train,
    y_train,
    epochs=5,
    batch_size=32,
    validation_split=0.1
)

test_loss, test_accuracy = model.evaluate(
    X_test,
    y_test
)

print("\nTest Accuracy:", test_accuracy * 100, "%")
print("Test Loss:", test_loss)


model.save("digitlab_mnist.keras")

print("Model saved successfully!")