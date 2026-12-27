
import os
import cv2
import numpy as np
import tensorflow as tf

# Find project folders
BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))

# Load Version 2 model
MODEL_PATH = os.path.join(
    BASE_DIR, "models", "emotion_cnn_v2.keras"
)

# Emotion labels
EMOTIONS = [
    "angry",
    "disgust",
    "fear",
    "happy",
    "neutral",
    "sad",
    "surprise"
]

# Load trained CNN model
model = tf.keras.models.load_model(MODEL_PATH)

# Load OpenCV face detector
face_detector = cv2.CascadeClassifier(
    cv2.data.haarcascades + "haarcascade_frontalface_default.xml"
)

# Start webcam
camera = cv2.VideoCapture(0)

if not camera.isOpened():
    raise RuntimeError("Could not open webcam.")

print("Version 2 CNN Webcam Started. Press Q to quit.")

while True:
    success, frame = camera.read()

    if not success:
        print("Could not read webcam frame.")
        break

    # Convert frame to grayscale
    gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)

    # Detect faces
    faces = face_detector.detectMultiScale(
        gray,
        scaleFactor=1.3,
        minNeighbors=5,
        minSize=(30, 30)
    )

    for (x, y, w, h) in faces:

        # Crop detected face
        face = gray[y:y+h, x:x+w]

        # Resize face to 48x48
        face = cv2.resize(face, (48, 48))

        # Normalize pixel values
        face = face.astype("float32") / 255.0

        # Prepare image for CNN
        face = np.expand_dims(face, axis=-1)
        face = np.expand_dims(face, axis=0)

        # Predict emotion
        predictions = model.predict(face, verbose=0)

        emotion_index = np.argmax(predictions[0])
        emotion = EMOTIONS[emotion_index]

        confidence = predictions[0][emotion_index] * 100

        # Draw rectangle around face
        cv2.rectangle(
            frame,
            (x, y),
            (x+w, y+h),
            (0, 255, 0),
            2
        )

        # Display predicted category and model score
        label = f"{emotion}: {confidence:.1f}%"

        cv2.putText(
            frame,
            label,
            (x, y-10),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.7,
            (0, 255, 0),
            2
        )

    # Display webcam window
    cv2.imshow("Face Emotion Recognition - CNN Version 2", frame)

    # Press Q to quit
    if cv2.waitKey(1) & 0xFF == ord("q"):
        break

# Release resources
camera.release()
cv2.destroyAllWindows()

print("Webcam closed successfully.")
