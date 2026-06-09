# 🎥 Video Caption Generator

## 📌 Overview
This project implements a **Video Caption Generator** that automatically generates meaningful textual descriptions for input videos.  
It combines **Computer Vision** and **Natural Language Processing (NLP)** by connecting two deep learning models:  
1. **CNN (Convolutional Neural Network)** for extracting video frame features.  
2. **RNN (Recurrent Neural Network with LSTMs/GRUs)** for generating captions based on extracted features.  

The model takes a sequence of video frames, processes them through a CNN to extract spatial features, and then passes these features into an RNN that generates descriptive captions word by word.

---

## 🚀 Features
- Extracts frame-level visual features using a CNN.  
- Processes temporal information across frames with an RNN.  
- Generates grammatically coherent captions.  
- Trained on paired video–caption datasets.  
- Modularized code for easy training, evaluation, and inference.  

---

## 🧠 Model Architecture

### 1. **Feature Extraction (CNN)**
- Input video is split into frames.  
- Each frame passes through a **Convolutional Neural Network**.  
- CNN extracts **spatial features** like objects, shapes, and textures.  

### 2. **Sequence Modeling (RNN with Attention)**
- Extracted frame features are passed to an **RNN (LSTM/GRU)**.  
- RNN learns **temporal dependencies** between frames.  
- Attention mechanism allows the model to focus on important frames while generating captions.  

### 3. **Caption Generation**
- At each time step, the RNN predicts the next word in the caption.  
- Process continues until the `<END>` token is generated.  

---

## ⚙️ Hyperparameters
```python
embed_size = 256
hidden_size = 512
num_layers = 3
num_epochs = 100
batch_size = 4
learning_rate = 1e-4
num_frames = 8
max_len = 25
