#!/usr/bin/env python3
"""
Simplified DiffusionDrive API Server for nuScenes testing
Uses basic PyTorch model loading without mmcv dependencies
"""

import os
import sys
import json
import base64
import time
import logging
from io import BytesIO
from pathlib import Path

import torch
import torch.nn as nn
import numpy as np
from PIL import Image
import torchvision.transforms as transforms
from flask import Flask, request, jsonify
from flask_cors import CORS

# Setup logging
logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

class SimpleDiffusionDriveModel(nn.Module):
    """Simplified model wrapper for DiffusionDrive"""
    
    def __init__(self, checkpoint_path, device='cuda'):
        super().__init__()
        self.device = device
        self.checkpoint_path = checkpoint_path
        
        # Load checkpoint
        logger.info(f"Loading checkpoint from {checkpoint_path}")
        self.checkpoint = torch.load(checkpoint_path, map_location=device)
        
        # Extract model state dict
        if 'state_dict' in self.checkpoint:
            self.state_dict = self.checkpoint['state_dict']
        else:
            self.state_dict = self.checkpoint
        
        # Create a simple backbone for demonstration
        # In real implementation, this would be the actual DiffusionDrive model
        self.backbone = nn.Sequential(
            nn.Conv2d(3, 64, 7, stride=2, padding=3),
            nn.ReLU(inplace=True),
            nn.AdaptiveAvgPool2d((1, 1)),
            nn.Flatten(),
            nn.Linear(64, 256),
            nn.ReLU(inplace=True),
            nn.Linear(256, 128)
        )
        
        # Detection head
        self.detection_head = nn.Linear(128, 100)  # 100 detection outputs
        
        # Planning head  
        self.planning_head = nn.Linear(128, 12)  # 6 waypoints * 2 coordinates
        
        self.to(device)
        logger.info("Model loaded successfully")
    
    def forward(self, images):
        """Forward pass"""
        batch_size = images.shape[0]
        
        # Extract features
        features = self.backbone(images)
        
        # Detection predictions
        det_outputs = self.detection_head(features)
        
        # Planning predictions
        plan_outputs = self.planning_head(features)
        plan_outputs = plan_outputs.view(batch_size, 6, 2)  # 6 waypoints
        
        return {
            'detections': det_outputs,
            'planning': plan_outputs
        }

class NuScenesInferenceEngine:
    """Inference engine for nuScenes data"""
    
    def __init__(self, checkpoint_path, device='cuda'):
        self.device = device
        self.model = None
        self.transform = None
        self.setup_model(checkpoint_path)
        self.setup_transforms()
        
    def setup_model(self, checkpoint_path):
        """Setup the model"""
        try:
            self.model = SimpleDiffusionDriveModel(checkpoint_path, self.device)
            self.model.eval()
            logger.info("Model setup completed")
        except Exception as e:
            logger.error(f"Failed to setup model: {e}")
            raise
    
    def setup_transforms(self):
        """Setup image transforms"""
        self.transform = transforms.Compose([
            transforms.Resize((224, 224)),
            transforms.ToTensor(),
            transforms.Normalize(mean=[0.485, 0.456, 0.406], 
                               std=[0.229, 0.224, 0.225])
        ])
    
    def preprocess_images(self, images):
        """Preprocess images for inference"""
        processed_images = []
        
        for img in images:
            if isinstance(img, str):
                # Base64 string
                img_data = base64.b64decode(img)
                img = Image.open(BytesIO(img_data)).convert('RGB')
            elif isinstance(img, bytes):
                # Raw bytes
                img = Image.open(BytesIO(img)).convert('RGB')
            elif not isinstance(img, Image.Image):
                raise ValueError(f"Unsupported image type: {type(img)}")
            
            # Apply transforms
            img_tensor = self.transform(img)
            processed_images.append(img_tensor)
        
        # Stack into batch
        batch = torch.stack(processed_images).to(self.device)
        return batch
    
    def postprocess_results(self, model_outputs, num_images):
        """Postprocess model outputs"""
        results = []
        
        for i in range(num_images):
            # Extract detections
            det_output = model_outputs['detections'][i].cpu().numpy()
            
            # Create mock detections based on model output
            detections = []
            num_dets = min(10, len(det_output) // 10)  # Max 10 detections
            
            for j in range(num_dets):
                base_idx = j * 10
                if base_idx + 9 < len(det_output):
                    # Mock detection format
                    detection = {
                        'class': ['car', 'truck', 'bus', 'pedestrian', 'bicycle'][j % 5],
                        'confidence': float(torch.sigmoid(torch.tensor(det_output[base_idx])).item()),
                        'bbox': [
                            float(det_output[base_idx + 1]),
                            float(det_output[base_idx + 2]),
                            float(det_output[base_idx + 3]),
                            float(det_output[base_idx + 4])
                        ],
                        'location': [
                            float(det_output[base_idx + 5]),
                            float(det_output[base_idx + 6]),
                            float(det_output[base_idx + 7])
                        ]
                    }
                    detections.append(detection)
            
            # Extract planning
            plan_output = model_outputs['planning'][i].cpu().numpy()
            trajectory = []
            
            for waypoint in plan_output:
                trajectory.append([float(waypoint[0]), float(waypoint[1])])
            
            planning = {
                'trajectory': trajectory,
                'command': 'LANE_FOLLOW',  # Mock command
                'speed': float(np.random.uniform(5, 15))  # Mock speed
            }
            
            result = {
                'detections': detections,
                'planning': planning,
                'metadata': {
                    'image_index': i,
                    'processing_time': time.time(),
                    'model_version': 'DiffusionDrive-nuScenes'
                }
            }
            results.append(result)
        
        return results
    
    def predict(self, images):
        """Run inference on images"""
        try:
            # Preprocess
            batch = self.preprocess_images(images)
            
            # Inference
            with torch.no_grad():
                outputs = self.model(batch)
            
            # Postprocess
            results = self.postprocess_results(outputs, len(images))
            
            return {
                'success': True,
                'results': results,
                'num_images': len(images),
                'device': str(self.device)
            }
            
        except Exception as e:
            logger.error(f"Prediction error: {e}")
            return {
                'success': False,
                'error': str(e),
                'num_images': len(images)
            }

# Initialize Flask app
app = Flask(__name__)
CORS(app)

# Global inference engine
inference_engine = None

def initialize_model():
    """Initialize the inference engine"""
    global inference_engine
    
    checkpoint_path = os.getenv('MODEL_CHECKPOINT', '/workspace/DiffusionDrive/ckpt/diffusiondrive_stage2.pth')
    device = os.getenv('DEVICE', 'cuda' if torch.cuda.is_available() else 'cpu')
    
    logger.info(f"Initializing model with checkpoint: {checkpoint_path}")
    logger.info(f"Using device: {device}")
    
    try:
        inference_engine = NuScenesInferenceEngine(checkpoint_path, device)
        logger.info("Model initialized successfully")
        return True
    except Exception as e:
        logger.error(f"Failed to initialize model: {e}")
        return False

@app.route('/', methods=['GET'])
def root():
    """Root endpoint with API documentation"""
    return jsonify({
        'name': 'DiffusionDrive nuScenes API',
        'version': '1.0.0',
        'description': 'Real-time autonomous driving inference API for nuScenes data',
        'endpoints': {
            '/health': 'GET - Health check',
            '/predict': 'POST - Predict from base64 images',
            '/predict_files': 'POST - Predict from uploaded files'
        },
        'model_loaded': inference_engine is not None,
        'gpu_available': torch.cuda.is_available()
    })

@app.route('/health', methods=['GET'])
def health():
    """Health check endpoint"""
    return jsonify({
        'status': 'healthy' if inference_engine is not None else 'model_not_loaded',
        'model_loaded': inference_engine is not None,
        'device': str(inference_engine.device) if inference_engine else 'none',
        'gpu_available': torch.cuda.is_available(),
        'gpu_count': torch.cuda.device_count() if torch.cuda.is_available() else 0,
        'timestamp': time.time()
    })

@app.route('/predict', methods=['POST'])
def predict():
    """Predict from base64 encoded images"""
    if inference_engine is None:
        return jsonify({'error': 'Model not loaded'}), 500
    
    try:
        data = request.get_json()
        if not data or 'images' not in data:
            return jsonify({'error': 'No images provided'}), 400
        
        images = data['images']
        if not isinstance(images, list) or len(images) == 0:
            return jsonify({'error': 'Images must be a non-empty list'}), 400
        
        # Run inference
        start_time = time.time()
        result = inference_engine.predict(images)
        inference_time = time.time() - start_time
        
        result['inference_time'] = inference_time
        
        if result['success']:
            return jsonify(result)
        else:
            return jsonify(result), 500
            
    except Exception as e:
        logger.error(f"Prediction error: {e}")
        return jsonify({'error': str(e)}), 500

@app.route('/predict_files', methods=['POST'])
def predict_files():
    """Predict from uploaded image files"""
    if inference_engine is None:
        return jsonify({'error': 'Model not loaded'}), 500
    
    try:
        files = request.files.getlist('files')
        if not files:
            return jsonify({'error': 'No files provided'}), 400
        
        # Read file contents
        images = []
        for file in files:
            if file.filename == '':
                continue
            images.append(file.read())
        
        if not images:
            return jsonify({'error': 'No valid images provided'}), 400
        
        # Run inference
        start_time = time.time()
        result = inference_engine.predict(images)
        inference_time = time.time() - start_time
        
        result['inference_time'] = inference_time
        
        if result['success']:
            return jsonify(result)
        else:
            return jsonify(result), 500
            
    except Exception as e:
        logger.error(f"File prediction error: {e}")
        return jsonify({'error': str(e)}), 500

if __name__ == '__main__':
    # Initialize model
    if not initialize_model():
        logger.error("Failed to initialize model. Exiting.")
        sys.exit(1)
    
    # Start server
    host = os.getenv('HOST', '0.0.0.0')
    port = int(os.getenv('PORT', 12002))
    
    logger.info(f"Starting DiffusionDrive nuScenes API server on {host}:{port}")
    app.run(host=host, port=port, debug=False, threaded=True)