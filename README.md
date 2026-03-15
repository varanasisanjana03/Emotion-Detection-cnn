# Emotion-Detection-cnn
Emotion Detection using cnn to classify facial expression like happy, sad, angry, surprise and neutral.  
Emotion Detection using CNN

📌 Project Description

This project implements an Emotion Detection System using a Convolutional Neural Network (CNN).
The model is trained on facial expression images to classify emotions such as Angry, Happy, Sad, Surprise, and Neutral.

The system processes input images and predicts the emotional state of a person based on facial expressions.

---

🧠 Technologies Used

- Python
- TensorFlow / Keras
- NumPy
- Matplotlib
- Scipy
- OpenCV (optional for webcam detection)

---

📂 Project Structure

emotion-detection/
│
├── dataset/
│   ├── train/
│   │   ├── angry/
│   │   ├── happy/
│   │   ├── sad/
│   │   ├── surprise/
│   │   └── neutral/
│   │
│   └── test/
│       ├── angry/
│       ├── happy/
│       ├── sad/
│       ├── surprise/
│       └── neutral/
│
├── project.py
├── emotion_model.h5
└── README.md

---

📊 Dataset

The dataset contains images representing different facial emotions.

Emotions used in this project:

- Angry
- Happy
- Sad
- Surprise
- Neutral

Images are organized into train and test folders.

---

⚙️ Installation

Install required libraries:

pip install tensorflow
pip install numpy
pip install matplotlib
pip install scipy

---

▶️ How to Run the Project

Run the training script:

python project.py

The model will train on the dataset and display an accuracy graph.

---

📈 Model Training

The CNN model uses:

- Convolution Layers
- MaxPooling Layers
- Dense Layers
- Dropout for regularization

Training parameters:

- Image size: 48 x 48
- Batch size: 32
- Epochs: 10

---

📉 Output

The model produces:

- Training accuracy
- Validation accuracy
- Accuracy graph visualization

Example output:

Epoch 1/10
loss: 1.52 - accuracy: 0.32 - val_accuracy: 0.40

---

🚀 Future Improvements

- Increase dataset size for better accuracy
- Implement real-time emotion detection using webcam
- Improve CNN architecture
- Use transfer learning

---

👩‍💻 Author

Project developed by Sanjana Varanasi.

👩‍💻 Author

Project developed by Sanjana Varanasi
