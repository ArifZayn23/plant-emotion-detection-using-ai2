# 🌱 Plant Emotion Detection using AI  

An AI-powered application that detects the **emotional state of plants** (e.g., healthy, stressed, diseased) using deep learning and real-time image capture.  

---

## 🚀 Features  
- Detects plant “emotions” from images in real time  
- Built with **TensorFlow/Keras CNN model**  
- Webcam integration using **OpenCV**  
- Easy to train on your own dataset  

---

## 📂 Project Structure  
```
plant-emotion-detection-using-ai/
│── dataset/                 # (sample images or link to dataset)
│── train_model.py           # Training script
│── camera_inference.py      # Real-time detection
│── requirements.txt         # Python dependencies
│── README.md                # Project description
│── plant_emotion_model.h5   # Saved model (after training)
```

---

## 🛠 Installation  
```bash
git clone https://github.com/YOUR-USERNAME/plant-emotion-detection-using-ai.git
cd plant-emotion-detection-using-ai
pip install -r requirements.txt
```

---

## 📊 Dataset  
Dataset should be structured as:  
```
dataset/
├── train/
│   ├── healthy/
│   ├── stressed/
│   ├── diseased/
├── validation/
    ├── healthy/
    ├── stressed/
    ├── diseased/
```

---

## ▶️ Usage  

### Train Model  
```bash
python train_model.py
```

### Run Real-time Detection  
```bash
python camera_inference.py
```

---

## 📈 Future Work  
- More plant categories  
- Deploy as a mobile/web app  
- IoT integration for smart farming  
