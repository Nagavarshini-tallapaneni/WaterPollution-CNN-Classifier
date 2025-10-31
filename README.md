# 🌊 Water Pollution Detection Using CNN Model

A **Convolutional Neural Network (CNN)** based deep learning project to classify images of water bodies as **Clean** or **Polluted**, supporting sustainable water management through AI-powered image analysis.



## 📘 Project Overview

Water pollution is a major environmental issue that affects aquatic life and human health.  
This project uses **deep learning** to automatically identify pollution levels in water bodies using images.

The model classifies images into two categories:
- 🩵 **Clean Water**
- 🧫 **Polluted Water**

By detecting pollution automatically, this system can assist in **environmental monitoring** and **sustainable resource management**.



## 🎯 Objectives

- Build a CNN-based image classifier for water body images.  
- Use **Transfer Learning (MobileNetV2)** to improve accuracy and reduce training time.  
- Apply **data augmentation** to handle limited datasets.  
- Design a modular project for easy deployment using Flask.  



## 🧠 Model Architecture

1. **Base Model:** MobileNetV2 (pre-trained on ImageNet)  
2. **Custom Layers:**
   - Global Average Pooling  
   - Dense (128 units, ReLU activation)  
   - Dropout (0.3 for regularization)  
   - Dense (1 unit, Sigmoid activation)  
3. **Loss Function:** Binary Crossentropy  
4. **Optimizer:** Adam  
5. **Metrics:** Accuracy  



