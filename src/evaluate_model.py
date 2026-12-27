
import os
import numpy as np
import tensorflow as tf

# Project paths
BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
DATASET_DIR = os.path.join(BASE_DIR, "dataset")
MODEL_PATH = os.path.join(
    BASE_DIR, "models", "emotion_cnn_v2.keras"
)

# Emotion categories
EMOTIONS = [
    "angry", "disgust", "fear", "happy",
    "neutral", "sad", "surprise"
]

# Check model file
if not os.path.exists(MODEL_PATH):
    raise FileNotFoundError(
        f"Model not found: {MODEL_PATH}"
    )

# Load trained Version 2 model
print("Loading CNN Version 2 model...")
model = tf.keras.models.load_model(MODEL_PATH)

# Load test dataset
test_data = tf.keras.utils.image_dataset_from_directory(
    os.path.join(DATASET_DIR, "test"),
    image_size=(48, 48),
    color_mode="grayscale",
    batch_size=64,
    label_mode="categorical",
    class_names=EMOTIONS,
    shuffle=False
)

# Normalize images
test_data = test_data.map(
    lambda images, labels: (
        tf.cast(images, tf.float32) / 255.0,
        labels
    )
)

# Get actual labels
actual_labels = np.concatenate([
    labels.numpy()
    for images, labels in test_data
], axis=0)

y_true = np.argmax(actual_labels, axis=1)

# Get predictions
print("\nEvaluating model...")
predictions = model.predict(test_data, verbose=1)
y_pred = np.argmax(predictions, axis=1)

# Create confusion matrix
num_classes = len(EMOTIONS)

confusion = np.zeros(
    (num_classes, num_classes),
    dtype=int
)

for actual, predicted in zip(y_true, y_pred):
    confusion[actual, predicted] += 1

# Display confusion matrix
print("\nCONFUSION MATRIX")
print("Rows = Actual, Columns = Predicted")
print("Emotion order:", EMOTIONS)
print(confusion)

# Classification report
print("\nCLASSIFICATION REPORT")
print(
    f"{'Emotion':<12}"
    f"{'Precision':>12}"
    f"{'Recall':>12}"
    f"{'F1-Score':>12}"
)

f1_scores = []

for i, emotion in enumerate(EMOTIONS):

    true_positive = confusion[i, i]
    false_positive = confusion[:, i].sum() - true_positive
    false_negative = confusion[i, :].sum() - true_positive

    precision = (
        true_positive / (true_positive + false_positive)
        if true_positive + false_positive > 0 else 0
    )

    recall = (
        true_positive / (true_positive + false_negative)
        if true_positive + false_negative > 0 else 0
    )

    f1 = (
        2 * precision * recall / (precision + recall)
        if precision + recall > 0 else 0
    )

    f1_scores.append(f1)

    print(
        f"{emotion:<12}"
        f"{precision:>12.3f}"
        f"{recall:>12.3f}"
        f"{f1:>12.3f}"
    )

# Overall evaluation
accuracy = np.mean(y_true == y_pred)
macro_f1 = np.mean(f1_scores)

print("\nOVERALL RESULTS")
print(f"Total test images: {len(y_true)}")
print(f"Test Accuracy: {accuracy * 100:.2f}%")
print(f"Macro F1-Score: {macro_f1:.3f}")

print("\nVersion 2 evaluation completed!")
