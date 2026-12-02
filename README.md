# ClearVision AI – AI/ML-Based Image Dehazing, Desmoking and Video-Based Person Detection

An AI-powered computer vision application that enhances the visibility of hazy and smoky images using deep learning and performs person detection in videos using YOLO object detection.

## 📌 Project Overview

**ClearVision AI** is an AI/ML-based image restoration and video analysis system developed to address visibility challenges caused by haze and smoke. Such environmental conditions can reduce image clarity, hide important visual information, and make object identification difficult.

The project integrates deep learning-based image restoration techniques and object detection into a unified web application developed using Streamlit.

The system uses an Improved U-Net architecture for image dehazing and desmoking. It also integrates YOLO-based object detection to identify persons in uploaded video files. The restored images can be evaluated using Peak Signal-to-Noise Ratio (PSNR) and Structural Similarity Index Measure (SSIM), whenever corresponding ground-truth images are available.

The main goal of ClearVision AI is to provide an accessible platform for improving image visibility and supporting automated person detection under challenging visual conditions.

## 🎯 Project Objectives

- Develop an AI-based system to remove haze from images and improve visual clarity.
- Implement a deep learning-based approach for removing smoke-related disturbances from images.
- Integrate YOLO object detection for identifying persons in uploaded videos.
- Evaluate image restoration quality using PSNR and SSIM metrics when reference images are available.
- Develop a unified and user-friendly Streamlit dashboard.
- Demonstrate the application of AI and computer vision in image enhancement and video analysis.

## ✨ Key Features

### 1. Image Dehazing
- Upload hazy images through the Streamlit interface.
- Process images using the trained Improved U-Net dehazing model.
- Generate restored images with improved visibility and clarity.
- Display the original and restored images for comparison.

### 2. Image Desmoking
- Upload images affected by smoke.
- Apply the trained deep learning-based desmoking model.
- Generate enhanced images with reduced smoke interference.
- Compare the input and restored outputs.

### 3. Video-Based Person Detection
- Upload video files for automated analysis.
- Process video frames using YOLO object detection.
- Identify persons present in the video.
- Display bounding boxes around detected persons.
- Show confidence scores associated with detections.
- Generate an annotated video containing detection results.

### 4. Image Quality Evaluation
- Calculate Peak Signal-to-Noise Ratio (PSNR).
- Calculate Structural Similarity Index Measure (SSIM).
- Evaluate restored images against corresponding clean reference images.
- Present quantitative measurements to understand restoration quality.

### 5. Interactive Streamlit Dashboard
- Simple and user-friendly interface.
- Separate modules for dehazing, desmoking, and video detection.
- Image and video upload functionality.
- Visual comparison of input and processed outputs.
- Centralized access to all major project functionalities.

## 🏗️ System Architecture

The proposed system consists of three major processing modules integrated into a single Streamlit application.

1. **Input Module:** Accepts hazy images, smoky images, and video files from the user.
2. **Image Restoration Module:** Uses trained Improved U-Net models to perform image dehazing and desmoking.
3. **Video Detection Module:** Uses YOLO object detection to identify persons in video frames.
4. **Evaluation Module:** Calculates PSNR and SSIM when suitable ground-truth images are available.
5. **Output Module:** Displays restored images, detection results, confidence scores, and processed video outputs.

## 🔄 Project Workflow

1. Launch the ClearVision AI Streamlit application.
2. Select the required functionality.
3. Upload a hazy image, smoky image, or video file.
4. The application validates and preprocesses the uploaded input.
5. The corresponding trained model processes the input.
6. For images, the system generates restored outputs.
7. For videos, the YOLO model detects persons and generates bounding boxes.
8. Display the processed results through the dashboard.
9. Evaluate image restoration quality using PSNR and SSIM when reference images are available.

## 🧠 Models and Techniques Used

| Component | Model / Technique | Purpose |
|---|---|---|
| Image Dehazing | Improved U-Net | Restoration of hazy images |
| Image Desmoking | Improved U-Net | Restoration of smoky images |
| Person Detection | YOLOv8n | Detection of persons in video frames |
| Image Evaluation | PSNR | Pixel-level image quality measurement |
| Image Evaluation | SSIM | Structural similarity measurement |

### Improved U-Net

Improved U-Net is used as the deep learning architecture for image restoration. Its encoder-decoder structure helps extract image features and reconstruct restored outputs. The architecture is trained separately for dehazing and desmoking tasks using the corresponding image datasets.

### YOLO Object Detection

YOLOv8n is integrated for video-based person detection. It processes video frames and identifies persons by generating bounding boxes and associated confidence scores.

## 📂 Datasets Used

The following datasets were used during model development and experimentation:

- **O-HAZE:** Real-world paired hazy and haze-free outdoor images used for image dehazing research.
- **NH-HAZE:** Non-homogeneous hazy and corresponding haze-free images used for training and evaluation.
- **SmokeBench:** Dataset used for studying smoke-affected images and image desmoking.

Dataset preparation includes organizing image pairs, resizing images, normalization, and splitting the available data into training and testing sets.


## 🛠️ Technologies and Tools

| Technology | Application |
|---|---|
| Python | Core programming language |
| PyTorch | Deep learning model development and execution |
| U-Net | Image restoration architecture |
| YOLOv8 | Person detection |
| OpenCV | Image and video processing |
| NumPy | Numerical operations |
| Pillow | Image handling |
| Scikit-image | Image quality evaluation |
| Streamlit | Web application development |
| Git and GitHub | Version control and project hosting |

## 📁 Project Structure

```text
AIML-Dehazing-Desmoking/
│
├── ClearVision_AI_DEMO_READY_HIGH_CONTRAST_v2.py
│
├── models/
│   ├── dehazing_nhhaze_finetuned.pth
│   └── desmoke_model.pth
│
├── yolov8n.pt
│
├── requirements.txt
│
└── README.md
```

## ⚙️ Installation and Setup

### Prerequisites

Ensure that the following software is installed:

- Python 3.10 or later
- Git
- pip package manager
- Visual Studio Code or any Python-supported IDE

### Step 1: Clone the Repository

```bash
git clone https://github.com/Bhagyalakshmi217/AIML-Dehazing-Desmoking.git
```

### Step 2: Navigate to the Project Directory

```bash
cd AIML-Dehazing-Desmoking
```

### Step 3: Create a Virtual Environment

```bash
python -m venv venv
```

### Step 4: Activate the Virtual Environment

For Windows:

```bash
venv\Scripts\activate
```

### Step 5: Install Required Dependencies

```bash
pip install -r requirements.txt
```

## ▶️ Running the Application

After installing the required dependencies, execute the following command:

```bash
python -m streamlit run ClearVision_AI_DEMO_READY_HIGH_CONTRAST_v2.py
```

The Streamlit application will start, and the dashboard will open in your default web browser.

If it does not open automatically, access:

```text
http://localhost:8501
```

## 📊 Performance Evaluation

The system uses quantitative image quality metrics to assess the performance of the image restoration models.

**1. Peak Signal-to-Noise Ratio (PSNR)**

PSNR measures the difference between a restored image and its corresponding reference image. A higher PSNR generally indicates lower pixel-level reconstruction error.

**2. Structural Similarity Index Measure (SSIM)**

SSIM measures the structural similarity between two images by considering luminance, contrast, and structural information. Values closer to 1 indicate greater structural similarity.

**3. Person Detection Results**

The video detection module is evaluated by examining the detected persons, generated bounding boxes, and confidence scores across processed video frames.

## 🌐 Live Application

**Streamlit Deployment:**  
https://aiml-dehazing-desmoking-h3ptt28kkaadjlk55bqczc.streamlit.app/

**GitHub Repository:**  
https://github.com/Bhagyalakshmi217/AIML-Dehazing-Desmoking

## ⚠️ Limitations

- Image restoration quality may vary depending on the intensity and distribution of haze or smoke.
- Processing time depends on image resolution and available computational resources.
- PSNR and SSIM evaluation requires corresponding clean reference images.
- Person detection performance may vary with lighting conditions, image quality, occlusion, and video resolution.
- The system's performance depends on the training data and the capabilities of the selected models.

## 🚀 Future Enhancements

- Improve image restoration quality using advanced deep learning architectures.
- Expand training with larger and more diverse hazy and smoky image datasets.
- Optimize model inference for faster image and video processing.
- Extend video detection to additional object classes.
- Explore real-time video processing through live camera feeds.
- Enhance the dashboard with additional performance visualizations and evaluation features.

## 🎓 Project Significance

ClearVision AI demonstrates how Artificial Intelligence, Machine Learning, Deep Learning, and Computer Vision can be combined to solve practical visual processing challenges.

By integrating image dehazing, desmoking, and video-based person detection into a single application, the project provides a foundation for exploring applications in intelligent surveillance, visual monitoring, environmental analysis, and other computer vision-based systems.

## 👩‍💻 Project Information

**Project Title:** AIML-Based Image Dehazing, Desmoking and Video-Based Person Detection

**Project Name:** ClearVision AI

**Domain:** Artificial Intelligence, Machine Learning and Computer Vision

**Framework:** Streamlit

**Programming Language:** Python

---

*Developed as an academic project to demonstrate the practical application of deep learning and computer vision techniques for image restoration and automated video analysis.*
