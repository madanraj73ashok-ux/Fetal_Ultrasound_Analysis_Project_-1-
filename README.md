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
