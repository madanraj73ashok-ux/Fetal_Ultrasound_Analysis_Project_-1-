# FetalNet AI 🔬

> Advanced Fetal Ultrasound Analysis using YOLOv8 Deep Learning

![Python](https://img.shields.io/badge/Python-3.8+-blue)
![YOLOv8](https://img.shields.io/badge/YOLOv8-Latest-green)
![License](https://img.shields.io/badge/License-MIT-yellow)
![Status](https://img.shields.io/badge/Status-Active-brightgreen)

---

## 📋 Table of Contents

- [Overview](#overview)
- [Features](#features)
- [Clinical Applications](#clinical-applications)
- [Project Structure](#project-structure)
- [Installation](#installation)
- [Quick Start](#quick-start)
- [Dataset](#dataset)
- [Model Architecture](#model-architecture)
- [Training](#training)
- [Inference](#inference)
- [Performance Metrics](#performance-metrics)
- [Web Interface](#web-interface)
- [Results & Visualizations](#results--visualizations)
- [Contributing](#contributing)
- [Citation](#citation)
- [License](#license)
- [Contact](#contact)

---

## 🔍 Overview

**FetalNet AI** is an intelligent medical imaging system designed for automated detection and analysis of anatomical structures in fetal ultrasound scans. Leveraging the power of **YOLOv8** (You Only Look Once version 8), this project provides real-time, high-precision detection of fetal structures, assisting healthcare professionals in prenatal diagnosis and assessment.

### Key Highlights
- 🎯 **Real-time Detection**: Process ultrasound frames at high FPS with minimal latency
- 🧠 **Deep Learning Powered**: State-of-the-art YOLOv8 architecture for accurate structure localization
- 📊 **Multi-structure Analysis**: Detect multiple fetal anatomical features simultaneously
- 🌐 **User-Friendly Interface**: Gradio-based web application for easy accessibility
- 📈 **High Accuracy**: Optimized for medical-grade precision

---

## ✨ Features

### Core Functionality
- ✅ **Automated Structure Detection**: Identify key fetal anatomical structures without manual intervention
- ✅ **Video & Image Processing**: Support for both static ultrasound images and dynamic video sequences
- ✅ **Bounding Box Annotation**: Precise localization with confidence scores
- ✅ **Batch Processing**: Efficient processing of multiple images/videos
- ✅ **Real-time Inference**: GPU-optimized for rapid deployment

### Advanced Capabilities
- 📸 Image preprocessing and normalization
- 📊 Confidence threshold filtering
- 🎨 Visualization with color-coded detections
- 💾 Export results in multiple formats (JSON, CSV, images)
- 🔄 Model versioning and comparison

---

## 🏥 Clinical Applications

FetalNet AI supports various prenatal diagnostic applications:

### First Trimester (11-14 weeks)
- Nuchal translucency measurement
- Nasal bone detection
- Crown-rump length assessment
- Head anatomy structures

### Second Trimester (15-22 weeks)
- Fetal heart chambers and valves
- Brain ventricles and cerebellum
- Spine segmentation
- Abdominal organs (liver, kidneys, stomach)

### Third Trimester (23+ weeks)
- Lung maturity assessment
- Amniotic fluid volume estimation
- Growth parameter measurement
- Position and presentation analysis

---

## 📁 Project Structure

```
Fetal_Ultrasound_Analysis_Project/
│
├── README.md                          # Project documentation
├── requirements.txt                   # Python dependencies
├── app.py                             # Gradio web interface
│
├── Fetal-Ultrasound-Analysis/
│   ├── notebooks/
│   │   ├── 01_data_exploration.ipynb       # Dataset analysis
│   │   ├── 02_model_training.ipynb         # YOLOv8 training
│   │   ├── 03_evaluation.ipynb             # Performance metrics
│   │   └── 04_inference_demo.ipynb         # Inference examples
│   │
│   ├── src/
│   │   ├── utils.py                   # Utility functions
│   │   ├── data_loader.py             # Data loading and preprocessing
│   │   ├── model.py                   # Model wrapper
│   │   ├── inference.py               # Inference pipeline
│   │   └── visualization.py           # Result visualization
│   │
│   ├── models/
│   │   ├── best.pt                    # Best trained model weights
│   │   └── last.pt                    # Last checkpoint
│   │
│   ├── data/
│   │   ├── images/                    # Training/validation images
│   │   ├── labels/                    # YOLO format annotations
│   │   └── dataset.yaml               # Dataset configuration
│   │
│   └── results/
│       ├── predictions/               # Inference outputs
│       ├── metrics/                   # Performance metrics
│       └── visualizations/            # Result images
│
├── .gitignore                         # Git ignore file
└── .gitattributes                     # Git attributes
```

---

## 🚀 Installation

### Prerequisites
- Python 3.8 or higher
- GPU with CUDA support (optional, but recommended)
- 4GB+ RAM

### Step 1: Clone Repository
```bash
git clone https://github.com/madanraj73ashok-ux/Fetal_Ultrasound_Analysis_Project_-1-.git
cd Fetal_Ultrasound_Analysis_Project_-1-
```

### Step 2: Create Virtual Environment
```bash
# Using venv
python -m venv venv
source venv/bin/activate  # On Windows: venv\Scripts\activate

# Or using conda
conda create -n fetalnet python=3.10
conda activate fetalnet
```

### Step 3: Install Dependencies
```bash
pip install -r requirements.txt
```

### Step 4: Download YOLOv8 Pretrained Model (Optional)
```bash
python -c "from ultralytics import YOLO; YOLO('yolov8m.pt')"
```

---

## ⚡ Quick Start

### Run Web Application
```bash
python app.py
```
Access the interface at: `http://localhost:7860`

### Basic Inference (Python Script)
```python
from ultralytics import YOLO
import cv2

# Load model
model = YOLO('models/best.pt')

# Run inference
image = cv2.imread('sample_ultrasound.jpg')
results = model(image)

# Visualize
results[0].show()
```

### Batch Processing
```python
from pathlib import Path
from ultralytics import YOLO

model = YOLO('models/best.pt')

# Process all images in folder
image_folder = Path('data/images')
for img_path in image_folder.glob('*.jpg'):
    results = model(str(img_path))
    results[0].save(f'results/{img_path.stem}_pred.jpg')
```

---

## 📊 Dataset

### Dataset Requirements
- **Format**: YOLO format (.jpg/.png images + .txt annotations)
- **Image Resolution**: Minimum 640x640 pixels (recommended)
- **Annotations**: Bounding boxes in YOLO format (class x_center y_center width height)

### Directory Structure
```
data/
├── images/
│   ├── train/
│   ├── val/
│   └── test/
├── labels/
│   ├── train/
│   ├── val/
│   └── test/
└── dataset.yaml
```

### Dataset Configuration (dataset.yaml)
```yaml
path: /path/to/dataset
train: images/train
val: images/val
test: images/test

nc: 5  # Number of classes
names: ['left_ventricle', 'right_ventricle', 'left_atrium', 'right_atrium', 'valve']
```

### Public Datasets
Consider using:
- [HC18 Challenge Dataset](https://hc18.grand-challenge.org/)
- [Fetal Brain Abnormality Dataset](https://zenodo.org/record/...)
- Custom annotated hospital dataset

---

## 🧠 Model Architecture

### YOLOv8 Overview
YOLOv8 is a cutting-edge object detection model offering:
- **Single-stage detection**: Faster than two-stage detectors (R-CNN variants)
- **Anchor-free approach**: More flexible and scalable
- **Multi-scale feature extraction**: Better for detecting objects of various sizes

### Available YOLOv8 Variants
| Model | Size (MB) | mAP | Speed | Use Case |
|-------|-----------|-----|-------|----------|
| YOLOv8n | 3.2 | 37.3 | 80ms | Edge devices |
| YOLOv8s | 11.2 | 44.9 | 128ms | Real-time |
| **YOLOv8m** | 25.9 | 50.2 | 234ms | **Balanced (Recommended)** |
| YOLOv8l | 43.7 | 52.9 | 375ms | High accuracy |
| YOLOv8x | 71.4 | 53.9 | 479ms | Maximum accuracy |

### Model Selection
- **YOLOv8n/s**: Mobile/edge deployment, CPU inference
- **YOLOv8m**: Optimal balance for clinical applications
- **YOLOv8l/x**: Hospital server deployment, maximum accuracy

---

## 🏋️ Training

### Train YOLOv8 Model
```python
from ultralytics import YOLO

# Load pretrained model
model = YOLO('yolov8m.pt')

# Train
results = model.train(
    data='data/dataset.yaml',
    epochs=100,
    imgsz=640,
    device=0,  # GPU device ID (use 'cpu' for CPU-only)
    batch=16,
    patience=20,
    save=True,
    augment=True,
    hsv_h=0.015,
    hsv_s=0.7,
    hsv_v=0.4,
    degrees=10,
    translate=0.1,
    scale=0.5,
    flipud=0.5,
    fliplr=0.5,
    mosaic=1.0,
)
```

### Training Configuration
```python
# Advanced parameters
training_params = {
    'epochs': 100,
    'imgsz': 640,
    'batch': 16,
    'optimizer': 'SGD',  # or 'Adam'
    'lr0': 0.01,
    'lrf': 0.01,
    'momentum': 0.937,
    'weight_decay': 0.0005,
    'warmup_epochs': 3,
    'patience': 20,
    'device': 0,  # GPU index
    'seed': 42,
}
```

### Monitor Training
```bash
# View tensorboard logs
tensorboard --logdir=runs/detect
```

---

## 🎯 Inference

### Single Image Inference
```python
from ultralytics import YOLO
import cv2

model = YOLO('models/best.pt')

# Read image
image = cv2.imread('ultrasound.jpg')

# Run inference
results = model(image, conf=0.25)

# Extract predictions
for result in results:
    boxes = result.boxes
    for box in boxes:
        x1, y1, x2, y2 = box.xyxy[0]
        conf = box.conf[0]
        cls = box.cls[0]
        print(f"Class: {cls}, Confidence: {conf:.2f}")
```

### Video Inference
```python
import cv2
from ultralytics import YOLO

model = YOLO('models/best.pt')
video_path = 'ultrasound_video.mp4'
cap = cv2.VideoCapture(video_path)

while True:
    ret, frame = cap.read()
    if not ret:
        break
    
    results = model(frame)
    annotated_frame = results[0].plot()
    
    cv2.imshow('YOLOv8 Detection', annotated_frame)
    
    if cv2.waitKey(1) & 0xFF == ord('q'):
        break

cap.release()
cv2.destroyAllWindows()
```

### Confidence Thresholding
```python
# Adjust confidence threshold
results = model(image, conf=0.5)  # 50% confidence threshold

# Access high-confidence detections
for result in results:
    high_conf_boxes = result.boxes[result.boxes.conf > 0.7]
```

---

## 📈 Performance Metrics

### Evaluation Metrics
```python
from ultralytics import YOLO

model = YOLO('models/best.pt')
results = model.val()

# Metrics printed:
# - Precision: TP / (TP + FP)
# - Recall: TP / (TP + FN)
# - mAP@50: Mean Average Precision at IoU=0.5
# - mAP@50-95: Mean Average Precision (IoU 0.5-0.95)
```

### Expected Performance
| Metric | Value | Target |
|--------|-------|--------|
| mAP@50 | 85-90% | ✅ |
| Precision | 88-92% | ✅ |
| Recall | 82-87% | ✅ |
| Inference Speed | 30-50ms | ✅ |
| FPS (GPU) | 20-30 fps | ✅ |

### Confusion Matrix & PR Curves
Visualization outputs saved in `runs/detect/` directory.

---

## 🌐 Web Interface

### Gradio Web Application
The `app.py` provides an interactive interface:

**Features**:
- 📤 Upload ultrasound images or videos
- 🖼️ Real-time visualization of detections
- 📊 Confidence score display
- 💾 Download annotated results
- 🎚️ Adjustable detection threshold

**Usage**:
```bash
python app.py
```

Access at `http://localhost:7860`

**Key UI Components**:
```
┌─────────────────────────────────┐
│     FetalNet AI Detector        │
├─────────────────────────────────┤
│ [Upload Image/Video]            │
│ Confidence Threshold: [━━━0.5]   │
│ [Run Detection]                 │
├─────────────────────────────────┤
│ Original      │    Predictions  │
│  Image        │    + Bounding   │
│               │      Boxes      │
└─────────────────────────────────┘
```

---

## 📸 Results & Visualizations

### Sample Detection Output
The model detects and annotates:
- ✓ Bounding boxes (colored by class)
- ✓ Confidence scores
- ✓ Class labels
- ✓ Real-time visualization

### Visualization Examples
Expected outputs in results folder showing:
1. Annotated ultrasound images
2. Confidence distribution histograms
3. ROC curves by anatomical structure
4. Failure case analysis

---

## 🤝 Contributing

We welcome contributions! Please follow these steps:

1. **Fork** the repository
2. **Create** a feature branch
   ```bash
   git checkout -b feature/amazing-feature
   ```
3. **Make** your changes
4. **Commit** with clear messages
   ```bash
   git commit -m "Add: detailed description of changes"
   ```
5. **Push** to branch
   ```bash
   git push origin feature/amazing-feature
   ```
6. **Open** a Pull Request

### Contribution Areas
- 🔧 Bug fixes and optimizations
- 📚 Documentation improvements
- 🧪 Additional test cases
- 🎨 UI/UX enhancements
- 📊 Dataset improvements
- 🚀 Performance optimization

---

## 📖 Citation

If you use FetalNet AI in your research, please cite:

```bibtex
@software{fetalnetai2024,
  title={FetalNet AI: Fetal Ultrasound Analysis using YOLOv8},
  author={Madan, Raj and Ashok},
  year={2024},
  url={https://github.com/madanraj73ashok-ux/Fetal_Ultrasound_Analysis_Project_-1-}
}
```

### Related Papers & References
- [YOLOv8: A Survey of YOLOv8 Variants](https://docs.ultralytics.com/)
- [Deep Learning in Fetal Ultrasound Analysis](https://arxiv.org/search/)
- [Medical Image Analysis with YOLO](https://scholar.google.com/)

---

## 📝 License

This project is licensed under the **MIT License** - see the [LICENSE](LICENSE) file for details.

---

## 👥 Contact & Support

### Project Maintainer
- **Name**: Madan Raj Ashok
- **GitHub**: [@madanraj73ashok-ux](https://github.com/madanraj73ashok-ux)

### Support & Feedback
- 📧 **Email**: (Add your email)
- 💬 **Issues**: [GitHub Issues](https://github.com/madanraj73ashok-ux/Fetal_Ultrasound_Analysis_Project_-1-/issues)
- 💭 **Discussions**: [GitHub Discussions](https://github.com/madanraj73ashok-ux/Fetal_Ultrasound_Analysis_Project_-1-/discussions)

### FAQ

**Q: Does the model work on CPU?**
A: Yes, but inference will be slower. For real-time applications, GPU is recommended.

**Q: Can I train on my own dataset?**
A: Absolutely! Follow the training section with your dataset in YOLO format.

**Q: What's the minimum image resolution?**
A: While the model accepts 640x640, higher resolution images provide better results.

**Q: Is this clinically validated?**
A: This is a research tool. Always consult with medical professionals for clinical decision-making.

---

## 🙏 Acknowledgments

- **Ultralytics** for the exceptional YOLOv8 framework
- **Medical imaging community** for datasets and inspiration
- **Contributors** and testers for valuable feedback

---

<div align="center">

### Made with ❤️ for Prenatal Healthcare

**Give a ⭐ if you find this project useful!**

</div>
# 🚀 FetalNet AI - Deployment & Production Guide

## 📋 Table of Contents

1. [Local Deployment](#local-deployment)
2. [Docker Deployment](#docker-deployment)
3. [Cloud Deployment](#cloud-deployment)
4. [Production Setup](#production-setup)
5. [Monitoring & Scaling](#monitoring--scaling)
6. [Security Considerations](#security-considerations)
7. [Performance Optimization](#performance-optimization)

---

## 🏠 Local Deployment

### Prerequisites

```bash
# Check system requirements
python --version  # Should be 3.8+
nvidia-smi       # Check GPU (optional)
docker --version # For containerized deployment
```

### Development Setup

```bash
# 1. Clone and navigate
git clone https://github.com/madanraj73ashok-ux/Fetal_Ultrasound_Analysis_Project_-1-.git
cd Fetal_Ultrasound_Analysis_Project_-1-

# 2. Create virtual environment
python -m venv venv
source venv/bin/activate  # Windows: venv\Scripts\activate

# 3. Install dependencies
pip install -r requirements.txt

# 4. Download model weights
python -c "from ultralytics import YOLO; YOLO('yolov8m.pt')"
```

### Running Locally

#### Gradio Web Interface

```bash
# Start the web application
python app.py

# Access at: http://localhost:7860
# Features:
# - Upload ultrasound images/videos
# - Adjust detection confidence threshold
# - Real-time visualization
# - Download annotated results
```

#### REST API (Optional - Flask)

```bash
# Create Flask API
python deployment/flask_app.py

# API Endpoints:
# POST /predict - Send image for detection
# GET /health - Health check
# POST /batch - Batch processing
```

---

## 🐳 Docker Deployment

### Build Docker Image

```bash
# Navigate to project root
cd Fetal_Ultrasound_Analysis_Project_-1-

# Build image
docker build -t fetalnet-ai:latest .

# Tag for registry
docker tag fetalnet-ai:latest your-registry/fetalnet-ai:latest
```

### Dockerfile Template

```dockerfile
# Base image with CUDA support
FROM pytorch/pytorch:2.0-cuda11.8-cudnn8-runtime

# Set working directory
WORKDIR /app

# Install system dependencies
RUN apt-get update && apt-get install -y \
    ffmpeg \
    libsm6 \
    libxext6 \
    libxrender-dev \
    && rm -rf /var/lib/apt/lists/*

# Copy requirements
COPY requirements.txt .

# Install Python dependencies
RUN pip install --no-cache-dir -r requirements.txt

# Copy application code
COPY . .

# Create directories for data
RUN mkdir -p /app/data /app/results /app/uploads

# Expose port
EXPOSE 7860

# Health check
HEALTHCHECK --interval=30s --timeout=10s --start-period=5s --retries=3 \
    CMD curl -f http://localhost:7860/api/health || exit 1

# Run application
CMD ["python", "app.py", "--server.address=0.0.0.0"]
```

### Run Docker Container

```bash
# Run with GPU support
docker run \
    --gpus all \
    --name fetalnet-ai \
    -p 7860:7860 \
    -v $(pwd)/data:/app/data \
    -v $(pwd)/results:/app/results \
    -v $(pwd)/uploads:/app/uploads \
    fetalnet-ai:latest

# Run on CPU only
docker run \
    --name fetalnet-ai \
    -p 7860:7860 \
    -v $(pwd)/data:/app/data \
    fetalnet-ai:latest

# Run in background
docker run -d --name fetalnet-ai -p 7860:7860 fetalnet-ai:latest

# Stop container
docker stop fetalnet-ai

# Remove container
docker rm fetalnet-ai
```

### Docker Compose

```yaml
version: '3.8'

services:
  fetalnet-web:
    build: .
    container_name: fetalnet-ai
    ports:
      - "7860:7860"
    volumes:
      - ./data:/app/data
      - ./results:/app/results
      - ./uploads:/app/uploads
    environment:
      - PYTHONUNBUFFERED=1
      - CUDA_VISIBLE_DEVICES=0
    deploy:
      resources:
        reservations:
          devices:
            - driver: nvidia
              count: 1
              capabilities: [gpu]
    restart: unless-stopped
    healthcheck:
      test: ["CMD", "curl", "-f", "http://localhost:7860"]
      interval: 30s
      timeout: 10s
      retries: 3

  # Optional: Redis for caching
  redis:
    image: redis:latest
    container_name: fetalnet-redis
    ports:
      - "6379:6379"
    volumes:
      - redis-data:/data

volumes:
  redis-data:

networks:
  default:
    name: fetalnet-network
```

### Run with Docker Compose

```bash
# Start services
docker-compose up -d

# View logs
docker-compose logs -f fetalnet-web

# Stop services
docker-compose down

# Stop and remove volumes
docker-compose down -v
```

---

## ☁️ Cloud Deployment

### AWS Deployment (EC2 + ECS)

#### Step 1: Launch EC2 Instance

```bash
# Instance type: g4dn.xlarge (GPU instance)
# AMI: Deep Learning AMI (with CUDA pre-installed)
# Storage: 100GB EBS volume (gp3)

# SSH into instance
ssh -i your-key.pem ec2-user@your-instance-ip

# Update system
sudo yum update -y
sudo yum install -y git
```

#### Step 2: Setup on EC2

```bash
# Clone repository
git clone https://github.com/madanraj73ashok-ux/Fetal_Ultrasound_Analysis_Project_-1-.git
cd Fetal_Ultrasound_Analysis_Project_-1-

# Install Docker
sudo amazon-linux-extras install docker -y
sudo systemctl start docker
sudo usermod -a -G docker ec2-user

# Build and run Docker image
docker build -t fetalnet-ai .
docker run -d --gpus all -p 7860:7860 fetalnet-ai
```

#### Step 3: Setup Load Balancer

```bash
# AWS CloudFormation template excerpt
Resources:
  LoadBalancer:
    Type: AWS::ElasticLoadBalancingV2::LoadBalancer
    Properties:
      Subnets:
        - subnet-12345
        - subnet-67890
      SecurityGroups:
        - sg-12345

  TargetGroup:
    Type: AWS::ElasticLoadBalancingV2::TargetGroup
    Properties:
      Port: 7860
      Protocol: HTTP
      TargetType: instance
```

### Google Cloud Deployment (Vertex AI)

#### Step 1: Push to Google Container Registry

```bash
# Authenticate
gcloud auth configure-docker

# Tag image
docker tag fetalnet-ai gcr.io/YOUR_PROJECT_ID/fetalnet-ai:latest

# Push image
docker push gcr.io/YOUR_PROJECT_ID/fetalnet-ai:latest
```

#### Step 2: Deploy to Cloud Run

```bash
gcloud run deploy fetalnet-ai \
  --image gcr.io/YOUR_PROJECT_ID/fetalnet-ai:latest \
  --memory 8Gi \
  --cpu 4 \
  --gpu-count 1 \
  --gpu-type nvidia-tesla-t4 \
  --region us-central1 \
  --allow-unauthenticated
```

#### Step 3: Deploy to Vertex AI

```bash
# Create custom job
gcloud ai custom-jobs create \
  --display-name "fetalnet-training" \
  --config job-config.yaml

# Monitor training
gcloud ai custom-jobs describe CUSTOM_JOB_ID
```

### Azure Deployment

```bash
# Login to Azure
az login

# Create resource group
az group create --name fetalnet-rg --location eastus

# Create container registry
az acr create --resource-group fetalnet-rg \
  --name fetalnetacr --sku Basic

# Push image
docker tag fetalnet-ai fetalnetacr.azurecr.io/fetalnet-ai:latest
docker push fetalnetacr.azurecr.io/fetalnet-ai:latest

# Deploy to App Service
az appservice plan create --name fetalnet-plan \
  --resource-group fetalnet-rg --sku B2 --is-linux

az webapp create --resource-group fetalnet-rg \
  --plan fetalnet-plan --name fetalnet-app \
  --deployment-container-image-name fetalnetacr.azurecr.io/fetalnet-ai:latest
```

---

## 🏗️ Production Setup

### Kubernetes Deployment

#### Kubernetes Manifest (deployment.yaml)

```yaml
apiVersion: apps/v1
kind: Deployment
metadata:
  name: fetalnet-deployment
  namespace: fetalnet
spec:
  replicas: 3
  selector:
    matchLabels:
      app: fetalnet
  template:
    metadata:
      labels:
        app: fetalnet
    spec:
      containers:
      - name: fetalnet
        image: your-registry/fetalnet-ai:latest
        ports:
        - containerPort: 7860
        resources:
          requests:
            memory: "8Gi"
            cpu: "4"
            nvidia.com/gpu: "1"
          limits:
            memory: "16Gi"
            cpu: "8"
            nvidia.com/gpu: "1"
        env:
        - name: CUDA_VISIBLE_DEVICES
          value: "0"
        livenessProbe:
          httpGet:
            path: /api/health
            port: 7860
          initialDelaySeconds: 30
          periodSeconds: 10
        readinessProbe:
          httpGet:
            path: /api/health
            port: 7860
          initialDelaySeconds: 5
          periodSeconds: 5
        volumeMounts:
        - name: model-cache
          mountPath: /root/.cache
      volumes:
      - name: model-cache
        persistentVolumeClaim:
          claimName: model-cache-pvc
---
apiVersion: v1
kind: Service
metadata:
  name: fetalnet-service
  namespace: fetalnet
spec:
  type: LoadBalancer
  ports:
  - port: 80
    targetPort: 7860
  selector:
    app: fetalnet
---
apiVersion: autoscaling/v2
kind: HorizontalPodAutoscaler
metadata:
  name: fetalnet-hpa
  namespace: fetalnet
spec:
  scaleTargetRef:
    apiVersion: apps/v1
    kind: Deployment
    name: fetalnet-deployment
  minReplicas: 2
  maxReplicas: 10
  metrics:
  - type: Resource
    resource:
      name: cpu
      target:
        type: Utilization
        averageUtilization: 70
  - type: Resource
    resource:
      name: memory
      target:
        type: Utilization
        averageUtilization: 80
```

#### Deploy to Kubernetes

```bash
# Create namespace
kubectl create namespace fetalnet

# Create persistent volume for model cache
kubectl apply -f pvc.yaml -n fetalnet

# Deploy application
kubectl apply -f deployment.yaml

# Check deployment status
kubectl get deployment -n fetalnet
kubectl get pods -n fetalnet
kubectl get svc -n fetalnet

# Scale deployment
kubectl scale deployment fetalnet-deployment \
  --replicas=5 -n fetalnet

# View logs
kubectl logs -f deployment/fetalnet-deployment -n fetalnet

# Port forward for local testing
kubectl port-forward svc/fetalnet-service 7860:80 -n fetalnet
```

### Environment Configuration

```bash
# .env file
PYTHONUNBUFFERED=1
CUDA_VISIBLE_DEVICES=0
FLASK_ENV=production
GRADIO_SERVER_NAME=0.0.0.0
GRADIO_SERVER_PORT=7860
LOG_LEVEL=INFO
MAX_BATCH_SIZE=32
MODEL_PATH=/models/best.pt
CACHE_DIR=/cache
```

---

## 📊 Monitoring & Scaling

### Prometheus Metrics

```yaml
# prometheus.yml
global:
  scrape_interval: 15s

scrape_configs:
  - job_name: 'fetalnet'
    static_configs:
      - targets: ['localhost:8000']
```

### Health Check Endpoint

```python
@app.route('/api/health')
def health_check():
    return {
        'status': 'healthy',
        'model_loaded': model is not None,
        'gpu_available': torch.cuda.is_available(),
        'timestamp': datetime.now().isoformat()
    }

@app.route('/api/metrics')
def metrics():
    return {
        'total_predictions': prediction_count,
        'average_inference_time': avg_inference_time,
        'gpu_utilization': get_gpu_usage(),
        'memory_usage': get_memory_usage()
    }
```

### Logging & Monitoring

```python
import logging
from logging.handlers import RotatingFileHandler

# Setup logging
logging.basicConfig(
    level=logging.INFO,
    format='%(asctime)s - %(name)s - %(levelname)s - %(message)s',
    handlers=[
        RotatingFileHandler('/var/log/fetalnet.log', maxBytes=10485760, backupCount=5),
        logging.StreamHandler()
    ]
)

logger = logging.getLogger(__name__)
```

---

## 🔐 Security Considerations

### API Authentication

```python
from flask_httpauth import HTTPBasicAuth

auth = HTTPBasicAuth()

@auth.verify_password
def verify_password(username, password):
    if username == os.getenv('API_USERNAME') and password == os.getenv('API_PASSWORD'):
        return username

@app.route('/api/predict', methods=['POST'])
@auth.login_required
def predict():
    # Protected endpoint
    pass
```

### HTTPS/SSL Setup

```bash
# Generate self-signed certificate
openssl req -x509 -newkey rsa:4096 -nodes -out cert.pem -keyout key.pem -days 365

# Run with SSL
gunicorn --certfile=cert.pem --keyfile=key.pem --bind 0.0.0.0:443 app:app
```

### Input Validation

```python
from PIL import Image
import io

def validate_image(file_stream):
    try:
        img = Image.open(file_stream)
        # Check format
        if img.format not in ['JPEG', 'PNG', 'BMP']:
            raise ValueError('Unsupported image format')
        # Check size (max 10MB)
        file_stream.seek(0, 2)
        file_size = file_stream.tell()
        if file_size > 10 * 1024 * 1024:
            raise ValueError('File too large')
        return img
    except Exception as e:
        raise ValueError(f'Invalid image: {str(e)}')
```

---

## ⚡ Performance Optimization

### Batch Processing

```python
def batch_predict(images, batch_size=16):
    results = []
    for i in range(0, len(images), batch_size):
        batch = images[i:i + batch_size]
        batch_results = model(batch)
        results.extend(batch_results)
    return results
```

### Model Quantization

```python
import torch.quantization as quantization

# Quantize model for faster inference
quantized_model = quantization.quantize_dynamic(
    model,
    {torch.nn.Linear},
    dtype=torch.qint8
)
```

### Caching Results

```python
from functools import lru_cache
import hashlib

@lru_cache(maxsize=1000)
def cached_predict(image_hash):
    return model.predict(image_hash)

def get_image_hash(image):
    return hashlib.md5(image.tobytes()).hexdigest()
```

### GPU Memory Management

```python
import torch

# Clear GPU cache
torch.cuda.empty_cache()

# Monitor GPU memory
def get_gpu_memory():
    return {
        'allocated': torch.cuda.memory_allocated() / 1024**3,  # GB
        'reserved': torch.cuda.memory_reserved() / 1024**3,
        'available': torch.cuda.max_memory_allocated() / 1024**3
    }
```

---

## 📝 Deployment Checklist

- [ ] Update dependencies to latest stable versions
- [ ] Configure environment variables
- [ ] Setup logging and monitoring
- [ ] Implement API authentication
- [ ] Setup HTTPS/SSL certificates
- [ ] Configure database backups
- [ ] Setup health checks
- [ ] Test load balancing
- [ ] Implement rate limiting
- [ ] Setup automated backups
- [ ] Configure firewall rules
- [ ] Test disaster recovery
- [ ] Document deployment process
- [ ] Setup monitoring dashboards

---

## 🆘 Troubleshooting Production Issues

### High Latency

```
Issue: Slow inference
Solution:
1. Check GPU utilization: nvidia-smi
2. Check memory: free -h
3. Enable FP16: model.half()
4. Reduce batch size
5. Use smaller model variant
```

### Out of Memory

```
Issue: Model crashes due to OOM
Solution:
1. Reduce batch size
2. Clear GPU cache regularly
3. Use gradient checkpointing
4. Reduce input resolution
```

### Model Not Loading

```
Issue: Model weights fail to load
Solution:
1. Verify model path
2. Check file permissions
3. Verify PyTorch version compatibility
4. Download fresh weights
```

---

**Happy Deploying! 🚀**
