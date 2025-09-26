#!/usr/bin/env python3
"""
Performance test for DiffusionDrive API with nuScenes data
"""

import os
import time
import json
import base64
import requests
import statistics
from pathlib import Path
from PIL import Image
import random

def load_test_images(data_dir, num_images=20):
    """Load test images from nuScenes dataset"""
    cam_dirs = ['CAM_FRONT', 'CAM_FRONT_LEFT', 'CAM_FRONT_RIGHT', 
                'CAM_BACK', 'CAM_BACK_LEFT', 'CAM_BACK_RIGHT']
    
    all_images = []
    for cam_dir in cam_dirs:
        cam_path = Path(data_dir) / 'samples' / cam_dir
        if cam_path.exists():
            image_files = list(cam_path.glob('*.jpg'))
            for img_file in image_files:
                all_images.append({
                    'path': str(img_file),
                    'camera': cam_dir,
                    'filename': img_file.name
                })
    
    # Randomly select images
    if len(all_images) > num_images:
        all_images = random.sample(all_images, num_images)
    
    return all_images

def image_to_base64(image_path):
    """Convert image to base64"""
    with open(image_path, 'rb') as f:
        return base64.b64encode(f.read()).decode('utf-8')

def run_single_inference_test(api_url, image_info):
    """Run single image inference test"""
    try:
        img_base64 = image_to_base64(image_info['path'])
        payload = {"images": [img_base64]}
        
        start_time = time.time()
        response = requests.post(f"{api_url}/predict", json=payload, timeout=30)
        end_time = time.time()
        
        if response.status_code == 200:
            result = response.json()
            return {
                'success': True,
                'inference_time': end_time - start_time,
                'server_time': result.get('inference_time', 0),
                'num_detections': len(result['results'][0].get('detections', [])),
                'camera': image_info['camera']
            }
        else:
            return {'success': False, 'error': f"HTTP {response.status_code}"}
            
    except Exception as e:
        return {'success': False, 'error': str(e)}

def run_batch_inference_test(api_url, image_infos, batch_size):
    """Run batch inference test"""
    try:
        images_base64 = []
        cameras = []
        
        for img_info in image_infos[:batch_size]:
            img_base64 = image_to_base64(img_info['path'])
            images_base64.append(img_base64)
            cameras.append(img_info['camera'])
        
        payload = {"images": images_base64}
        
        start_time = time.time()
        response = requests.post(f"{api_url}/predict", json=payload, timeout=60)
        end_time = time.time()
        
        if response.status_code == 200:
            result = response.json()
            return {
                'success': True,
                'inference_time': end_time - start_time,
                'server_time': result.get('inference_time', 0),
                'batch_size': batch_size,
                'num_results': len(result.get('results', [])),
                'cameras': cameras
            }
        else:
            return {'success': False, 'error': f"HTTP {response.status_code}"}
            
    except Exception as e:
        return {'success': False, 'error': str(e)}

def main():
    API_URL = os.getenv('API_URL', 'http://localhost:12002')
    NUSCENES_DATA_DIR = '/workspace/DiffusionDrive/data/nuscenes'
    
    print("🚀 DiffusionDrive Performance Test")
    print("=" * 60)
    print(f"API URL: {API_URL}")
    print(f"nuScenes Data: {NUSCENES_DATA_DIR}")
    
    # Load test images
    print("\n📂 Loading test images...")
    images = load_test_images(NUSCENES_DATA_DIR, num_images=30)
    print(f"✅ Loaded {len(images)} test images")
    
    # Camera distribution
    camera_counts = {}
    for img in images:
        camera_counts[img['camera']] = camera_counts.get(img['camera'], 0) + 1
    
    print("📷 Camera distribution:")
    for camera, count in camera_counts.items():
        print(f"   {camera}: {count} images")
    
    # Test 1: Single image inference performance
    print("\n" + "=" * 60)
    print("🔥 Test 1: Single Image Inference Performance")
    print("=" * 60)
    
    single_results = []
    test_images = images[:15]  # Test first 15 images
    
    for i, img_info in enumerate(test_images):
        print(f"Testing {i+1}/{len(test_images)}: {img_info['camera']} - {img_info['filename'][:30]}...")
        result = run_single_inference_test(API_URL, img_info)
        
        if result['success']:
            single_results.append(result)
            print(f"   ✅ {result['inference_time']:.3f}s (server: {result['server_time']:.3f}s) - {result['num_detections']} detections")
        else:
            print(f"   ❌ Failed: {result['error']}")
    
    # Single inference statistics
    if single_results:
        times = [r['inference_time'] for r in single_results]
        server_times = [r['server_time'] for r in single_results]
        
        print(f"\n📊 Single Image Inference Statistics:")
        print(f"   Total tests: {len(single_results)}")
        print(f"   Success rate: {len(single_results)}/{len(test_images)} ({100*len(single_results)/len(test_images):.1f}%)")
        print(f"   Average time: {statistics.mean(times):.3f}s")
        print(f"   Median time: {statistics.median(times):.3f}s")
        print(f"   Min time: {min(times):.3f}s")
        print(f"   Max time: {max(times):.3f}s")
        print(f"   Std dev: {statistics.stdev(times):.3f}s")
        print(f"   Server avg: {statistics.mean(server_times):.3f}s")
        print(f"   Throughput: {1/statistics.mean(times):.1f} images/sec")
    
    # Test 2: Batch inference performance
    print("\n" + "=" * 60)
    print("🎯 Test 2: Batch Inference Performance")
    print("=" * 60)
    
    batch_sizes = [2, 4, 6]
    batch_results = []
    
    for batch_size in batch_sizes:
        print(f"\nTesting batch size: {batch_size}")
        
        # Run multiple batch tests
        batch_times = []
        for i in range(3):  # 3 runs per batch size
            result = run_batch_inference_test(API_URL, images, batch_size)
            
            if result['success']:
                batch_times.append(result['inference_time'])
                print(f"   Run {i+1}: {result['inference_time']:.3f}s (server: {result['server_time']:.3f}s)")
            else:
                print(f"   Run {i+1}: Failed - {result['error']}")
        
        if batch_times:
            avg_time = statistics.mean(batch_times)
            throughput = batch_size / avg_time
            batch_results.append({
                'batch_size': batch_size,
                'avg_time': avg_time,
                'throughput': throughput
            })
            print(f"   📊 Batch {batch_size}: {avg_time:.3f}s avg, {throughput:.1f} images/sec")
    
    # Test 3: Multi-camera inference (simulating real driving scenario)
    print("\n" + "=" * 60)
    print("🚗 Test 3: Multi-Camera Inference (Driving Scenario)")
    print("=" * 60)
    
    # Group images by timestamp/scene (simulate multi-camera setup)
    multi_cam_tests = []
    
    # Create multi-camera scenarios
    for i in range(3):
        scenario_images = []
        used_cameras = set()
        
        for img in images:
            if img['camera'] not in used_cameras and len(scenario_images) < 6:
                scenario_images.append(img)
                used_cameras.add(img['camera'])
        
        if len(scenario_images) >= 4:  # At least 4 cameras
            multi_cam_tests.append(scenario_images)
    
    multi_cam_results = []
    for i, scenario in enumerate(multi_cam_tests):
        print(f"\nScenario {i+1}: {len(scenario)} cameras")
        cameras = [img['camera'] for img in scenario]
        print(f"   Cameras: {', '.join(cameras)}")
        
        result = run_batch_inference_test(API_URL, scenario, len(scenario))
        
        if result['success']:
            multi_cam_results.append(result)
            fps = len(scenario) / result['inference_time']
            print(f"   ✅ {result['inference_time']:.3f}s - {fps:.1f} FPS")
        else:
            print(f"   ❌ Failed: {result['error']}")
    
    # Test 4: Stress test
    print("\n" + "=" * 60)
    print("💪 Test 4: Stress Test (Rapid Sequential Requests)")
    print("=" * 60)
    
    stress_results = []
    stress_images = images[:10]  # Use 10 images for stress test
    
    print(f"Sending {len(stress_images)} rapid sequential requests...")
    
    start_time = time.time()
    for i, img_info in enumerate(stress_images):
        result = run_single_inference_test(API_URL, img_info)
        if result['success']:
            stress_results.append(result)
        
        # Small delay to avoid overwhelming
        time.sleep(0.1)
    
    total_time = time.time() - start_time
    
    if stress_results:
        avg_inference = statistics.mean([r['inference_time'] for r in stress_results])
        total_throughput = len(stress_results) / total_time
        
        print(f"   📊 Stress Test Results:")
        print(f"   Successful requests: {len(stress_results)}/{len(stress_images)}")
        print(f"   Total time: {total_time:.2f}s")
        print(f"   Average inference: {avg_inference:.3f}s")
        print(f"   Overall throughput: {total_throughput:.1f} requests/sec")
    
    # Final Summary
    print("\n" + "=" * 60)
    print("📈 PERFORMANCE SUMMARY")
    print("=" * 60)
    
    if single_results:
        single_avg = statistics.mean([r['inference_time'] for r in single_results])
        print(f"🖼️  Single Image: {single_avg:.3f}s avg ({1/single_avg:.1f} FPS)")
    
    if batch_results:
        print(f"📦 Batch Performance:")
        for result in batch_results:
            print(f"   Batch {result['batch_size']}: {result['throughput']:.1f} images/sec")
    
    if multi_cam_results:
        multi_avg = statistics.mean([r['inference_time'] for r in multi_cam_results])
        multi_fps = statistics.mean([len(r['cameras'])/r['inference_time'] for r in multi_cam_results])
        print(f"🚗 Multi-Camera: {multi_avg:.3f}s avg ({multi_fps:.1f} FPS)")
    
    if stress_results:
        stress_avg = statistics.mean([r['inference_time'] for r in stress_results])
        print(f"💪 Stress Test: {len(stress_results)} requests, {stress_avg:.3f}s avg")
    
    print(f"\n🎯 Real-time Performance Assessment:")
    if single_results:
        single_fps = 1 / statistics.mean([r['inference_time'] for r in single_results])
        if single_fps >= 30:
            print(f"   ✅ Excellent: {single_fps:.1f} FPS (>30 FPS target)")
        elif single_fps >= 20:
            print(f"   ✅ Good: {single_fps:.1f} FPS (>20 FPS target)")
        elif single_fps >= 10:
            print(f"   ⚠️  Acceptable: {single_fps:.1f} FPS (>10 FPS target)")
        else:
            print(f"   ❌ Below target: {single_fps:.1f} FPS (<10 FPS)")
    
    print("\n🏁 Performance test completed!")

if __name__ == "__main__":
    main()