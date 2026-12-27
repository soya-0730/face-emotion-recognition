
# Face Emotion Recognition Using CNN

## Project Overview

This project is a real-time facial expression recognition system developed using Python, TensorFlow, Keras, Convolutional Neural Networks (CNN), and OpenCV.

The application detects faces through a webcam and classifies facial expressions into seven categories using a trained CNN model.

## Technologies Used

- Python
- TensorFlow
- Keras
- Convolutional Neural Network (CNN)
- OpenCV
- NumPy

## Emotion Categories

The model classifies facial expressions into seven categories:

1. Angry
2. Disgust
3. Fear
4. Happy
5. Neutral
6. Sad
7. Surprise

## Dataset

This project uses the FER-2013 facial expression dataset.

Dataset source:
https://www.kaggle.com/datasets/msambare/fer2013

Image preprocessing:
- Grayscale conversion
- Resizing to 48 × 48 pixels
- Pixel normalization between 0 and 1
- Categorical label encoding

The dataset is not included in this repository. Download it separately and place its `train` and `test` folders inside the `dataset` directory.

## CNN Model Architecture

The selected CNN Version 2 architecture includes:

- Convolutional layers
- Batch Normalization
- ReLU activation
- Max Pooling
- Flatten layer
- Fully connected Dense layer
- Dropout
- Softmax output layer

Data augmentation is also used during training.

## Project Features

- Facial image preprocessing
- CNN model training
- Seven-category facial expression classification
- Real-time webcam face detection
- Facial expression prediction with model scores
- Model evaluation using a confusion matrix
- Precision, Recall and F1-score calculation
- Trained model saved in Keras format

## Model Experiments and Results

Three CNN experiments were conducted.

| Version | Test Accuracy | Test Loss |
|---|---:|---:|
| Version 1 | 54.65% | 1.1954 |
| Version 2 | 50.40% | 1.2845 |
| Version 3 | 40.21% | 1.5946 |

Version 1 achieved the highest recorded test accuracy.

Version 2 is the currently saved model used by the webcam application and evaluation script.

Version 3 experimented with class weighting to address dataset imbalance.

The results demonstrate that increasing model complexity does not necessarily improve performance.

Note: The original Version 1 model weights were overwritten during later experiments. Its results are retained as experimental records.

## How to Run

### 1. Clone the repository

```bash
git clone https://github.com/soya-0730/face-emotion-recognition.git
cd face-emotion-recognition
```

### 2. Install dependencies

```bash
pip install -r requirements.txt
```

### 3. Prepare the dataset

Download the FER-2013 dataset and place the extracted folders in this structure:

```text
dataset/
├── train/
│   ├── angry/
│   ├── disgust/
│   ├── fear/
│   ├── happy/
│   ├── neutral/
│   ├── sad/
│   └── surprise/
└── test/
    ├── angry/
    ├── disgust/
    ├── fear/
    ├── happy/
    ├── neutral/
    ├── sad/
    └── surprise/
```

### 4. Train the CNN model

```bash
python src/train_model.py
```

This trains Version 2 and saves the model as `emotion_cnn_v2.keras`.

### 5. Run webcam prediction

```bash
python src/predict_emotion.py
```

Press Q to close the webcam window.

### 6. Evaluate the model

```bash
python src/evaluate_model.py
```

This displays the confusion matrix, precision, recall, F1-score and overall test accuracy.

## Project Structure

```text
face-emotion-recognition/
│
├── models/
│   └── emotion_cnn_v2.keras
│
├── src/
│   ├── train_model.py
│   ├── predict_emotion.py
│   └── evaluate_model.py
│
├── requirements.txt
├── README.md
└── .gitignore
```

## Limitations

- Prediction accuracy varies across emotion categories.
- Lighting, face angle and image quality can affect predictions.
- Some emotion categories are harder to classify than others.
- Facial expressions do not reliably reveal a person's actual emotional state.
- This project is intended for educational purposes and should not be used for high-stakes decisions.

## Future Improvements

- Improve classification performance.
- Experiment with different CNN architectures.
- Improve recognition of underrepresented emotion categories.
- Develop a graphical user interface.
- Add image upload and prediction functionality.

## Author

Soyansi Dalei