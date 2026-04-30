# 🚀 Real-Time Face Gender Detection using CNN (InceptionV3)

An end-to-end real-time face gender detection system built using **Convolutional Neural Network (CNN)** with **InceptionV3 architecture**, integrated with **MediaPipe** for face detection and optimized using **ONNX Runtime** for fast and efficient inference.

---

## 🧠 Features

* 🎯 Real-time face detection using MediaPipe
* 🤖 Gender classification using CNN (InceptionV3)
* ⚡ Fast inference with ONNX Runtime
* 📷 Webcam-based detection (OpenCV)
* 📊 High accuracy model (~96%)
* 🔍 Robust against variations in lighting, pose, and expression

---

## 🛠️ Tech Stack

* Python
* OpenCV
* MediaPipe
* ONNX Runtime
* NumPy
* Deep Learning (CNN - InceptionV3)

---

## 📂 Project Structure

```
.
├── app_gender2.py
├── Program Model.ipynb
├── model/
│   └── (downloaded ONNX model)
└── README.md
```

---

## ⚙️ Installation

### 1. Clone Repository

```bash
git clone https://github.com/your-username/real-time-face-gender-detection-cnn.git
cd real-time-face-gender-detection-cnn
```

### 2. Install Dependencies

```bash
pip install -r requirements.txt
```

---

## 📦 Model File (Download Required)

Due to GitHub file size limitations, the trained ONNX model is stored on Google Drive.

🔗 **Download Model Here:**
https://drive.google.com/drive/folders/1Lp_1YAP2LRKQcpluyn99i6tlzg3gThUI?usp=sharing

### 📁 After Download

Place the model file in your project directory:

```
.
├── app.py
├── model_bs-32_lr-0.001_dropout-0.5.onnx
├── requirements.txt
└── README.md
```

---

## ▶️ Run the Project

```bash
python app.py
```

Press **ESC** to exit the application.

---

## ⚙️ How It Works

1. Capture video from webcam
2. Detect face using MediaPipe
3. Crop & preprocess face image
4. Resize to 299x299 and normalize
5. Run inference using ONNX model
6. Display prediction (Male / Female) in real-time

---

## 📊 Model Information

* Architecture: InceptionV3 (CNN)
* Input Size: 299x299
* Output: Binary Classification (Male / Female)
* Framework: ONNX Runtime
* Accuracy: ~96%
* Optimization: Transfer Learning + Fine-Tuning

---

## 💡 Use Cases

* Smart surveillance systems
* Digital advertising (targeted ads)
* Demographic analytics
* AI-based interactive applications

---

## 🏷️ Topics

```
cnn, deep-learning, computer-vision, opencv, mediapipe, onnx, gender-detection
```

---

## 👨‍💻 Author

**Ahmad Alvin Griffin**

* GitHub: https://github.com/ahmadalvin92
* LinkedIn: https://linkedin.com/in/ahmad-alvin-griffin

---

## ⭐ Support

If you find this project useful, please consider giving it a ⭐ on GitHub!

---
