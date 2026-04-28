# Morphological Noise Removal and Classification System

A Dual-Phase Image Processing and Machine Learning System for **Salt-and-Pepper Noise Removal** and **Image Quality Classification** using **Morphological Operations** and **Morphological Gradient Detection (MGD)**.

---

## 📌 Overview

Digital images often suffer from salt-and-pepper noise during transmission, storage, or acquisition. This project focuses on restoring noisy images using morphological filtering techniques and classifying images as **Clean** or **Noisy** using Machine Learning.

The system applies **Opening** and **Closing** operations to remove impulse noise while preserving image structures. Then, **Morphological Gradient Detection (MGD)** is used for feature extraction, followed by an **SVM classifier** for prediction.

---

## 🚀 Key Features

✅ Salt-and-Pepper Noise Removal  
✅ Morphological Opening & Closing Filters  
✅ MGD-Based Feature Extraction  
✅ Support Vector Machine (SVM) Classification  
✅ Interactive GUI Application  
✅ Real-Time Before/After Comparison  
✅ Supports Multiple Datasets  

---

## 🧠 Technology Stack

- **Python 3.x**
- **OpenCV** – Image Processing
- **Scikit-Learn** – SVM Classifier
- **PyTorch / Torchvision** – Dataset Loading
- **NumPy** – Numerical Computation
- **Matplotlib** – Visualization
- **Tkinter** – GUI Application

---

## 📂 Dataset Used

### MNIST
Handwritten digit dataset with artificially added salt-and-pepper noise.

### CIFAR-10
Low-resolution object dataset with noise addition for testing restoration quality.

### Custom Images
User-uploaded images through GUI.

---

## ⚙️ Workflow

Input Image  
⬇  
Add Noise (Testing Phase)  
⬇  
Preprocessing  
⬇  
Morphological Opening & Closing  
⬇  
Morphological Gradient Detection (MGD)  
⬇  
Feature Extraction  
⬇  
SVM Classification  
⬇  
Output (Clean / Noisy / Filtered)

---

## 📁 Project Structure

```bash
Morphological-Noise-Removal-and-Classification-System/
│── demo_app.py
│── step1_noise.py
│── step2_filter.py
│── step3_features.py
│── step4_classify.py
│── step5_demo.py
│── README.md# Morphological-Noise-Removal-and-Classification-System
