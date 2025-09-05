#!/usr/bin/env python3
"""
DiffusionDrive Inference Demo with NavSim SceneLoader Integration

This script demonstrates how to use the complete DiffusionDrive inference pipeline
to process NavSim dataset and generate trajectory predictions using SceneLoader.

Usage:
    python demo_inference_navsim.py
"""

import os
import sys
import time
from pathlib import Path

# Add the project root to Python path
sys.path.append('/workspace/DiffusionDrive')

from inference_pipeline_navsim import DiffusionDriveInferencePipeline


def main():
    """Run DiffusionDrive inference demo with NavSim SceneLoader."""
    print("=" * 80)
    print("DiffusionDrive Inference Demo with NavSim SceneLoader")
    print("=" * 80)
    
    # Configuration
    checkpoint_path = "/workspace/DiffusionDrive/checkpoints/diffusiondrive_navsim_88p1_PDMS.pth"
    dataset_type = "mini"  # Using mini dataset for demo
    data_path = "/workspace/DiffusionDrive-qiliang/data/openscene-v1.1"
    sensor_blobs_path = "/workspace/DiffusionDrive-qiliang/data/openscene-v1.1/sensor_blobs"  # For NavSim SceneLoader
    output_dir = "/workspace/DiffusionDrive-qiliang/demo_results_navsim"
    
    # Check if required files exist
    if not os.path.exists(checkpoint_path):
        print(f"⚠️ Checkpoint not found: {checkpoint_path}")
        print("Using dummy checkpoint for demo")
        checkpoint_path = "demo_checkpoint"
    
    if not os.path.exists(data_path):
        print(f"❌ Dataset not found: {data_path}")
        print("Please run download_navsim_mini.py first")
        return
    
    if not os.path.exists(sensor_blobs_path):
        print(f"⚠️ Sensor blobs not found: {sensor_blobs_path}")
        print("Will use fallback mode without SceneLoader")
        sensor_blobs_path = None
    
    print(f"✅ Checkpoint: {checkpoint_path}")
    print(f"✅ Dataset: {data_path}")
    print(f"✅ Sensor blobs: {sensor_blobs_path}")
    print(f"📁 Output directory: {output_dir}")
    print()
    
    # Initialize pipeline
    print("🚀 Initializing DiffusionDrive inference pipeline...")
    start_time = time.time()
    
    try:
        pipeline = DiffusionDriveInferencePipeline(
            checkpoint_path=checkpoint_path,
            device="cuda" if os.system("nvidia-smi > /dev/null 2>&1") == 0 else "cpu",
            dataset_type=dataset_type
        )
        init_time = time.time() - start_time
        print(f"✅ Pipeline initialized in {init_time:.2f}s")
        print()
        
    except Exception as e:
        print(f"❌ Failed to initialize pipeline: {e}")
        return
    
    # Demo 1: Single frame inference with SceneLoader
    print("📋 Demo 1: Single Frame Inference with SceneLoader")
    print("-" * 50)
    
    log_name = "2021.06.28.16.29.11_veh-38_01415_01821"
    frame_idx = 0
    
    try:
        trajectory = pipeline.run_inference(
            data_path=data_path,
            log_name=log_name,
            frame_idx=frame_idx,
            visualize=True,
            save_path=os.path.join(output_dir, f"demo_single_frame_sceneloader.png"),
            sensor_blobs_path=sensor_blobs_path
        )
        
        print(f"✅ Successfully processed {log_name}, frame {frame_idx}")
        print(f"📊 Generated trajectory with {len(trajectory)} waypoints")
        print(f"🎯 First waypoint: x={trajectory[0].x:.2f}, y={trajectory[0].y:.2f}, heading={trajectory[0].heading:.3f}")
        print()
        
    except Exception as e:
        print(f"❌ Single frame inference failed: {e}")
        print()
    
    # Demo 2: Multi-frame inference with SceneLoader
    print("📋 Demo 2: Multi-Frame Inference with SceneLoader")
    print("-" * 50)
    
    try:
        # Get available logs
        if dataset_type == 'mini':
            metadata_dirs = [
                os.path.join(data_path, 'meta_datas', 'mini'),
                os.path.join(data_path, 'mini_navsim_logs'),
            ]
        else:
            metadata_dirs = [
                os.path.join(data_path, 'meta_datas'),
                os.path.join(data_path, 'openscene_v1.1', 'meta_datas'),
            ]
        
        available_logs = []
        for metadata_dir in metadata_dirs:
            if os.path.exists(metadata_dir):
                log_files = [f for f in os.listdir(metadata_dir) if f.endswith('.pkl')]
                available_logs = [f[:-4] for f in log_files[:3]]  # Take first 3 logs
                if available_logs:
                    break
        
        print(f"📂 Processing {len(available_logs)} logs with SceneLoader...")
        
        pipeline.run_batch_inference(
            data_path=data_path,
            log_names=available_logs,
            output_dir=os.path.join(output_dir, "batch_results_sceneloader"),
            max_frames_per_log=2,
            sensor_blobs_path=sensor_blobs_path
        )
        
        print(f"✅ Batch inference with SceneLoader completed")
        print()
        
    except Exception as e:
        print(f"❌ Batch inference failed: {e}")
        print()
    
    # Demo 3: Performance comparison
    print("📋 Demo 3: Performance Comparison (SceneLoader vs Pickle)")
    print("-" * 60)
    
    try:
        # Test with SceneLoader
        print("🔄 Testing with NavSim SceneLoader...")
        start_time = time.time()
        
        trajectory_sceneloader = pipeline.run_inference(
            data_path=data_path,
            log_name=log_name,
            frame_idx=0,
            visualize=False,
            sensor_blobs_path=sensor_blobs_path
        )
        
        sceneloader_time = time.time() - start_time
        print(f"⏱️ SceneLoader inference time: {sceneloader_time:.3f}s")
        
        # Test with pickle fallback
        print("🔄 Testing with pickle fallback...")
        start_time = time.time()
        
        trajectory_pickle = pipeline.run_inference(
            data_path=data_path,
            log_name=log_name,
            frame_idx=0,
            visualize=False,
            sensor_blobs_path=None  # Force fallback
        )
        
        pickle_time = time.time() - start_time
        print(f"⏱️ Pickle fallback inference time: {pickle_time:.3f}s")
        
        # Compare results
        print(f"📊 Performance comparison:")
        print(f"   SceneLoader: {sceneloader_time:.3f}s ({len(trajectory_sceneloader)} waypoints)")
        print(f"   Pickle mode: {pickle_time:.3f}s ({len(trajectory_pickle)} waypoints)")
        
        if sceneloader_time < pickle_time:
            speedup = pickle_time / sceneloader_time
            print(f"🚀 SceneLoader is {speedup:.2f}x faster!")
        else:
            slowdown = sceneloader_time / pickle_time
            print(f"⚠️ SceneLoader is {slowdown:.2f}x slower")
        
    except Exception as e:
        print(f"❌ Performance comparison failed: {e}")
    
    print("\n" + "=" * 80)
    print("🎉 Demo completed successfully!")
    print(f"📁 Results saved to: {output_dir}")
    print("=" * 80)


if __name__ == "__main__":
    main()