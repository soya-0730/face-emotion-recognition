
import os
import tensorflow as tf
from tensorflow.keras import layers, models, callbacks

# Project paths
BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
DATASET_DIR = os.path.join(BASE_DIR, "dataset")
MODEL_DIR = os.path.join(BASE_DIR, "models")

# Emotion categories
EMOTIONS = [
    "angry", "disgust", "fear", "happy",
    "neutral", "sad", "surprise"
]

# Settings
IMG_SIZE = 48
BATCH_SIZE = 64
EPOCHS = 30
SEED = 123

# Data augmentation
data_augmentation = models.Sequential([
    layers.RandomFlip("horizontal"),
    layers.RandomRotation(0.05),
    layers.RandomZoom(0.1)
])

# Load training data
train_data = tf.keras.utils.image_dataset_from_directory(
    os.path.join(DATASET_DIR, "train"),
    image_size=(IMG_SIZE, IMG_SIZE),
    color_mode="grayscale",
    batch_size=BATCH_SIZE,
    label_mode="categorical",
    class_names=EMOTIONS,
    validation_split=0.1,
    subset="training",
    seed=SEED
)

# Load validation data
validation_data = tf.keras.utils.image_dataset_from_directory(
    os.path.join(DATASET_DIR, "train"),
    image_size=(IMG_SIZE, IMG_SIZE),
    color_mode="grayscale",
    batch_size=BATCH_SIZE,
    label_mode="categorical",
    class_names=EMOTIONS,
    validation_split=0.1,
    subset="validation",
    seed=SEED
)

# Load separate test data
test_data = tf.keras.utils.image_dataset_from_directory(
    os.path.join(DATASET_DIR, "test"),
    image_size=(IMG_SIZE, IMG_SIZE),
    color_mode="grayscale",
    batch_size=BATCH_SIZE,
    label_mode="categorical",
    class_names=EMOTIONS,
    shuffle=False
)

# Normalize images
train_data = train_data.map(
    lambda x, y: (x / 255.0, y)
)

validation_data = validation_data.map(
    lambda x, y: (x / 255.0, y)
)

test_data = test_data.map(
    lambda x, y: (x / 255.0, y)
)

# Improve data loading
AUTOTUNE = tf.data.AUTOTUNE

train_data = train_data.prefetch(AUTOTUNE)
validation_data = validation_data.prefetch(AUTOTUNE)
test_data = test_data.prefetch(AUTOTUNE)

# Build CNN Version 2
model = models.Sequential([
    layers.Input(shape=(48, 48, 1)),

    data_augmentation,

    layers.Conv2D(32, (3, 3), padding="same", use_bias=False),
    layers.BatchNormalization(),
    layers.Activation("relu"),
    layers.MaxPooling2D((2, 2)),

    layers.Conv2D(64, (3, 3), padding="same", use_bias=False),
    layers.BatchNormalization(),
    layers.Activation("relu"),
    layers.MaxPooling2D((2, 2)),

    layers.Conv2D(128, (3, 3), padding="same", use_bias=False),
    layers.BatchNormalization(),
    layers.Activation("relu"),
    layers.MaxPooling2D((2, 2)),

    layers.Conv2D(256, (3, 3), padding="same", use_bias=False),
    layers.BatchNormalization(),
    layers.Activation("relu"),

    layers.Flatten(),

    layers.Dense(256, activation="relu"),
    layers.Dropout(0.5),

    layers.Dense(7, activation="softmax")
])

# Compile model
model.compile(
    optimizer=tf.keras.optimizers.Adam(
        learning_rate=0.0005
    ),
    loss="categorical_crossentropy",
    metrics=["accuracy"]
)

# Display model details
model.summary()

# Early stopping
early_stopping = callbacks.EarlyStopping(
    monitor="val_loss",
    patience=5,
    restore_best_weights=True
)

# Reduce learning rate when progress slows
reduce_lr = callbacks.ReduceLROnPlateau(
    monitor="val_loss",
    factor=0.5,
    patience=3,
    min_lr=0.00001
)

# Train model
history = model.fit(
    train_data,
    validation_data=validation_data,
    epochs=EPOCHS,
    callbacks=[early_stopping, reduce_lr]
)

# Evaluate on separate test data
test_loss, test_accuracy = model.evaluate(test_data)

print("\nVersion 2 Test Results")
print(f"Test Accuracy: {test_accuracy * 100:.2f}%")
print(f"Test Loss: {test_loss:.4f}")

# Save Version 2 model
os.makedirs(MODEL_DIR, exist_ok=True)

model.save(
    os.path.join(MODEL_DIR, "emotion_cnn_v2.keras")
)

print("\nTraining completed!")
print("CNN Version 2 model saved successfully.")
