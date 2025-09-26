#!/usr/bin/env python3
"""
Test script for DiffusionDrive API using real nuScenes data
"""

import os
import sys
import time
import json
import base64
import requests
from pathlib import Path
from PIL import Image
import numpy as np
import random

def load_nuscenes_images(data_dir, num_samples=5):
    """Load random nuScenes images for testing"""
    cam_dirs = [
        'CAM_FRONT', 'CAM_FRONT_LEFT', 'CAM_FRONT_RIGHT',
        'CAM_BACK', 'CAM_BACK_LEFT', 'CAM_BACK_RIGHT'
    ]
    
    images = []
    for cam_dir in cam_dirs:
        cam_path = Path(data_dir) / 'samples' / cam_dir
        if cam_path.exists():
            image_files = list(cam_path.glob('*.jpg'))
            if image_files:
                # 随机选择一些图片
                selected = random.sample(image_files, min(num_samples, len(image_files)))
                for img_file in selected:
                    images.append({
                        'path': str(img_file),
                        'camera': cam_dir,
                        'filename': img_file.name
                    })
    
    return images

def image_to_base64(image_path):
    """Convert image to base64 string"""
    with open(image_path, 'rb') as f:
        image_data = f.read()
    return base64.b64encode(image_data).decode('utf-8')

def test_api_health(api_url):
    """Test API health endpoint"""
    print("🔍 Testing API health...")
    try:
        response = requests.get(f"{api_url}/health", timeout=10)
        if response.status_code == 200:
            health_data = response.json()
            print("✅ API is healthy!")
            print(f"   Status: {health_data.get('status')}")
            print(f"   Model loaded: {health_data.get('model_loaded')}")
            print(f"   Device: {health_data.get('device')}")
            print(f"   GPU available: {health_data.get('gpu_available')}")
            return True
        else:
            print(f"❌ Health check failed: {response.status_code}")
            return False
    except Exception as e:
        print(f"❌ Health check error: {e}")
        return False

def test_single_image_prediction(api_url, image_info):
    """Test single image prediction"""
    print(f"\n🖼️  Testing single image prediction: {image_info['camera']} - {image_info['filename']}")
    
    try:
        # Convert image to base64
        img_base64 = image_to_base64(image_info['path'])
        
        # Prepare request
        payload = {
            "images": [img_base64]
        }
        
        print("   📤 Sending prediction request...")
        start_time = time.time()
        
        response = requests.post(
            f"{api_url}/predict",
            json=payload,
            timeout=60,
            headers={'Content-Type': 'application/json'}
        )
        
        end_time = time.time()
        inference_time = end_time - start_time
        
        if response.status_code == 200:
            result = response.json()
            print(f"   ✅ Prediction successful! (Time: {inference_time:.2f}s)")
            print(f"   📊 Results:")
            
            if 'results' in result and len(result['results']) > 0:
                pred_result = result['results'][0]
                
                # 显示检测结果
                if 'detections' in pred_result:
                    det_count = len(pred_result['detections'])
                    print(f"      🚗 Detections: {det_count} objects")
                    
                    # 显示前几个检测结果
                    for i, det in enumerate(pred_result['detections'][:3]):
                        if 'class' in det and 'confidence' in det:
                            print(f"         {i+1}. {det['class']}: {det['confidence']:.3f}")
                
                # 显示规划结果
                if 'planning' in pred_result:
                    planning = pred_result['planning']
                    if 'trajectory' in planning:
                        traj_len = len(planning['trajectory'])
                        print(f"      🛣️  Planning trajectory: {traj_len} waypoints")
                        
                        # 显示前几个轨迹点
                        for i, point in enumerate(planning['trajectory'][:3]):
                            if isinstance(point, (list, tuple)) and len(point) >= 2:
                                print(f"         {i+1}. ({point[0]:.2f}, {point[1]:.2f})")
                
                # 显示其他信息
                if 'metadata' in pred_result:
                    metadata = pred_result['metadata']
                    print(f"      ℹ️  Metadata: {metadata}")
            
            return True, inference_time
            
        else:
            print(f"   ❌ Prediction failed: {response.status_code}")
            print(f"   Error: {response.text}")
            return False, 0
            
    except Exception as e:
        print(f"   ❌ Prediction error: {e}")
        return False, 0

def test_multi_image_prediction(api_url, image_infos):
    """Test multi-image prediction (multi-camera)"""
    print(f"\n🎥 Testing multi-camera prediction with {len(image_infos)} images...")
    
    try:
        # Convert all images to base64
        images_base64 = []
        camera_names = []
        
        for img_info in image_infos:
            img_base64 = image_to_base64(img_info['path'])
            images_base64.append(img_base64)
            camera_names.append(img_info['camera'])
        
        # Prepare request
        payload = {
            "images": images_base64,
            "camera_names": camera_names  # 可选：指定相机名称
        }
        
        print("   📤 Sending multi-camera prediction request...")
        start_time = time.time()
        
        response = requests.post(
            f"{api_url}/predict",
            json=payload,
            timeout=120,  # 更长的超时时间
            headers={'Content-Type': 'application/json'}
        )
        
        end_time = time.time()
        inference_time = end_time - start_time
        
        if response.status_code == 200:
            result = response.json()
            print(f"   ✅ Multi-camera prediction successful! (Time: {inference_time:.2f}s)")
            print(f"   📊 Results for {len(result.get('results', []))} images:")
            
            for i, pred_result in enumerate(result.get('results', [])):
                camera = camera_names[i] if i < len(camera_names) else f"Image_{i+1}"
                print(f"      📷 {camera}:")
                
                if 'detections' in pred_result:
                    det_count = len(pred_result['detections'])
                    print(f"         🚗 {det_count} detections")
                
                if 'planning' in pred_result and 'trajectory' in pred_result['planning']:
                    traj_len = len(pred_result['planning']['trajectory'])
                    print(f"         🛣️  {traj_len} trajectory points")
            
            return True, inference_time
            
        else:
            print(f"   ❌ Multi-camera prediction failed: {response.status_code}")
            print(f"   Error: {response.text}")
            return False, 0
            
    except Exception as e:
        print(f"   ❌ Multi-camera prediction error: {e}")
        return False, 0

def test_file_upload_prediction(api_url, image_info):
    """Test file upload prediction"""
    print(f"\n📁 Testing file upload prediction: {image_info['filename']}")
    
    try:
        with open(image_info['path'], 'rb') as f:
            files = {'files': (image_info['filename'], f, 'image/jpeg')}
            
            print("   📤 Uploading file for prediction...")
            start_time = time.time()
            
            response = requests.post(
                f"{api_url}/predict_files",
                files=files,
                timeout=60
            )
            
            end_time = time.time()
            inference_time = end_time - start_time
            
            if response.status_code == 200:
                result = response.json()
                print(f"   ✅ File upload prediction successful! (Time: {inference_time:.2f}s)")
                
                if 'results' in result and len(result['results']) > 0:
                    pred_result = result['results'][0]
                    
                    if 'detections' in pred_result:
                        det_count = len(pred_result['detections'])
                        print(f"      🚗 Detections: {det_count} objects")
                    
                    if 'planning' in pred_result and 'trajectory' in pred_result['planning']:
                        traj_len = len(pred_result['planning']['trajectory'])
                        print(f"      🛣️  Planning: {traj_len} waypoints")
                
                return True, inference_time
                
            else:
                print(f"   ❌ File upload prediction failed: {response.status_code}")
                print(f"   Error: {response.text}")
                return False, 0
                
    except Exception as e:
        print(f"   ❌ File upload prediction error: {e}")
        return False, 0

def main():
    # Configuration
    API_URL = os.getenv('API_URL', 'http://localhost:12002')
    NUSCENES_DATA_DIR = '/workspace/DiffusionDrive/data/nuscenes'
    
    print("🚗 DiffusionDrive API Real Data Test")
    print("=" * 50)
    print(f"API URL: {API_URL}")
    print(f"nuScenes Data: {NUSCENES_DATA_DIR}")
    
    # Check if nuScenes data exists
    if not os.path.exists(NUSCENES_DATA_DIR):
        print(f"❌ nuScenes data not found at {NUSCENES_DATA_DIR}")
        return
    
    # Load nuScenes images
    print("\n📂 Loading nuScenes images...")
    images = load_nuscenes_images(NUSCENES_DATA_DIR, num_samples=2)
    
    if not images:
        print("❌ No nuScenes images found!")
        return
    
    print(f"✅ Loaded {len(images)} images from nuScenes dataset")
    for img in images[:5]:  # Show first 5
        print(f"   📷 {img['camera']}: {img['filename']}")
    
    # Test API
    success_count = 0
    total_tests = 0
    total_time = 0
    
    # 1. Health check
    if test_api_health(API_URL):
        success_count += 1
    total_tests += 1
    
    # 2. Single image predictions
    for i, img_info in enumerate(images[:3]):  # Test first 3 images
        success, inference_time = test_single_image_prediction(API_URL, img_info)
        if success:
            success_count += 1
            total_time += inference_time
        total_tests += 1
    
    # 3. Multi-camera prediction
    if len(images) >= 2:
        # 选择不同相机的图片
        multi_cam_images = []
        used_cameras = set()
        for img in images:
            if img['camera'] not in used_cameras and len(multi_cam_images) < 6:
                multi_cam_images.append(img)
                used_cameras.add(img['camera'])
        
        if len(multi_cam_images) >= 2:
            success, inference_time = test_multi_image_prediction(API_URL, multi_cam_images)
            if success:
                success_count += 1
                total_time += inference_time
            total_tests += 1
    
    # 4. File upload prediction
    if images:
        success, inference_time = test_file_upload_prediction(API_URL, images[0])
        if success:
            success_count += 1
            total_time += inference_time
        total_tests += 1
    
    # Summary
    print("\n" + "=" * 50)
    print("📊 Test Summary")
    print(f"✅ Successful tests: {success_count}/{total_tests}")
    print(f"⏱️  Total inference time: {total_time:.2f}s")
    if success_count > 1:  # Exclude health check
        avg_time = total_time / (success_count - 1)
        print(f"⚡ Average inference time: {avg_time:.2f}s")
    
    if success_count == total_tests:
        print("🎉 All tests passed!")
    else:
        print(f"⚠️  {total_tests - success_count} tests failed")

if __name__ == "__main__":
    main()