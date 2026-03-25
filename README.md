# Facial Emotion Recognition with CNN

This project implements a deep convolutional neural network for **facial emotion recognition** using the FER2013 dataset.  
The model is capable of classifying emotions from:
- single images
- multiple faces in an image
- real-time video streams

---

## Project Overview

The pipeline includes:
1. Data loading and preprocessing
2. CNN model training with TensorFlow/Keras
3. Model evaluation and confusion matrix analysis
4. Real-time emotion detection using OpenCV

The system predicts the following 7 emotions:
- Angry
- Disgust
- Fear
- Happy
- Neutral
- Sad
- Surprise

---

## Technologies Used

- TensorFlow / Keras
- OpenCV
- NumPy
- Matplotlib / Seaborn
- FER2013 dataset

---

## Dataset

The model was trained on the **FER2013 facial expression dataset**, which contains grayscale facial images labeled with emotion categories.

Images are resized to:

```
48 × 48 pixels
```

Data augmentation was applied to improve generalization:
- rotation
- horizontal flip
- zoom

---

## Model Architecture

The CNN consists of multiple convolutional blocks:

```
Conv2D → BatchNorm → Conv2D → BatchNorm → MaxPooling → Dropout
```

The number of filters increases in deeper layers:
```
32 → 64 → 128 → 256
```

Fully connected layers:
```
Flatten → Dense → Dropout → Dense → Softmax
```

This architecture allows the model to learn hierarchical facial features such as:
- edges
- facial regions
- emotion-specific patterns

---

## Training

The network was trained using:

```
Optimizer: Adam
Loss: Categorical Crossentropy
Epochs: 70
```

Data was split into:
```
Training set
Validation set
```

---

## Evaluation

The model was evaluated using:

- Accuracy score
- Confusion matrix
- Classification report (precision, recall, F1)

---

## Inference Capabilities

### Single Image Classification

The model can detect a face using Haar cascades and classify its emotion.

Pipeline:
```
Image → Face detection → Resize → Normalize → CNN → Emotion label
```

---

### Multiple Face Detection

The system supports multiple faces in a single image:

```
for each detected face:
    crop → preprocess → predict → draw bounding box + label
```

---

### Video Emotion Recognition

The project includes real-time emotion classification in video streams using OpenCV:

```
Video → Frame extraction → Face detection → CNN → Overlay emotion
```

The processed video is also saved to disk.

---

## Saving and Loading the Model

The model is stored in two parts:

```
network_emotions.json
weights_emotions.hdf5
```

This allows the architecture and weights to be reused without retraining.

---

## Example Use Cases

- Human-computer interaction research
- Emotion-aware applications
- Smart surveillance systems
- AI-assisted video analysis

---

## Limitations

- FER2013 contains low-resolution grayscale images, which limits model accuracy
- Haar cascade face detection is sensitive to lighting and head pose
- Real-time performance depends on CPU/GPU availability

---

## Future Improvements

- Replace Haar cascades with modern face detectors (e.g. MTCNN or RetinaFace)
- Use transfer learning with pretrained CNNs (ResNet, MobileNet)
- Deploy as a web application using Streamlit or Flask

---

## Author

- LinkedIn: www.linkedin.com/in/bence-kupecz-119701305
- GitHub: https://github.com/kupeczbence
