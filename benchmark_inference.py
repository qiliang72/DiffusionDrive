#!/usr/bin/env python3
"""
DiffusionDrive Inference Benchmark with NavSim SceneLoader Integration

This script benchmarks the performance of the DiffusionDrive inference pipeline
with NavSim SceneLoader integration.
"""

import os
import sys
import time
import statistics
from typing import List

# Add the project root to Python path
sys.path.append('/workspace/DiffusionDrive')

from inference_pipeline_navsim import DiffusionDriveInferencePipeline


def benchmark_inference(pipeline: DiffusionDriveInferencePipeline, 
                       data_path: str, 
                       num_runs: int = 10,
                       dataset_type: str = "full",
                       sensor_blobs_path: str = None) -> dict:
    """Benchmark inference performance with SceneLoader integration."""
    
    # Test data
    log_name = "2021.06.28.16.29.11_veh-38_01415_01821"
    frame_idx = 0
    
    print(f"🔥 Benchmarking {num_runs} inference runs with SceneLoader...")
    
    # Warmup runs
    print("🔄 Warming up...")
    for _ in range(3):
        pipeline.run_inference(
            data_path=data_path,
            log_name=log_name,
            frame_idx=frame_idx,
            visualize=False,
            sensor_blobs_path=sensor_blobs_path
        )
    
    # Benchmark runs
    times = {
        'total': [],
        'sceneloader': [],
        'pickle_fallback': []
    }
    
    print("⏱️  Running SceneLoader benchmark...")
    for i in range(num_runs):
        start_time = time.time()
        
        try:
            trajectory = pipeline.run_inference(
                data_path=data_path,
                log_name=log_name,
                frame_idx=frame_idx,
                visualize=False,
                sensor_blobs_path=sensor_blobs_path
            )
            
            total_time = time.time() - start_time
            times['total'].append(total_time)
            times['sceneloader'].append(total_time)
            
            print(f"Run {i+1}/{num_runs}: {total_time:.3f}s ({len(trajectory)} waypoints)")
            
        except Exception as e:
            print(f"❌ Run {i+1} failed: {e}")
    
    # Benchmark pickle fallback
    print("⏱️  Running pickle fallback benchmark...")
    for i in range(num_runs):
        start_time = time.time()
        
        try:
            trajectory = pipeline.run_inference(
                data_path=data_path,
                log_name=log_name,
                frame_idx=frame_idx,
                visualize=False,
                sensor_blobs_path=None  # Force fallback
            )
            
            total_time = time.time() - start_time
            times['pickle_fallback'].append(total_time)
            
            print(f"Fallback run {i+1}/{num_runs}: {total_time:.3f}s ({len(trajectory)} waypoints)")
            
        except Exception as e:
            print(f"❌ Fallback run {i+1} failed: {e}")
    
    # Calculate statistics
    stats = {}
    for component, data in times.items():
        if data:
            stats[component] = {
                'mean': statistics.mean(data),
                'median': statistics.median(data),
                'std': statistics.stdev(data) if len(data) > 1 else 0.0,
                'min': min(data),
                'max': max(data),
                'count': len(data)
            }
        else:
            stats[component] = {
                'mean': 0.0, 'median': 0.0, 'std': 0.0,
                'min': 0.0, 'max': 0.0, 'count': 0
            }
    
    return stats


def benchmark_sceneloader_initialization(data_path: str, sensor_blobs_path: str) -> dict:
    """Benchmark SceneLoader initialization time."""
    print("🔄 Benchmarking SceneLoader initialization...")
    
    init_times = []
    num_runs = 5
    
    for i in range(num_runs):
        pipeline = DiffusionDriveInferencePipeline(
            checkpoint_path="demo_checkpoint",
            device="cpu",
            dataset_type="mini"
        )
        
        start_time = time.time()
        pipeline.initialize_scene_loader(data_path, sensor_blobs_path)
        init_time = time.time() - start_time
        
        init_times.append(init_time)
        print(f"Init run {i+1}/{num_runs}: {init_time:.3f}s")
    
    return {
        'mean': statistics.mean(init_times),
        'median': statistics.median(init_times),
        'std': statistics.stdev(init_times) if len(init_times) > 1 else 0.0,
        'min': min(init_times),
        'max': max(init_times),
        'count': len(init_times)
    }


def main():
    """Run benchmark."""
    print("=" * 80)
    print("DiffusionDrive Inference Benchmark with NavSim SceneLoader")
    print("=" * 80)
    
    # Configuration
    checkpoint_path = "/workspace/DiffusionDrive/checkpoints/diffusiondrive_navsim_88p1_PDMS.pth"
    data_path = "/workspace/DiffusionDrive-qiliang/data/openscene-v1.1"
    sensor_blobs_path = "/workspace/DiffusionDrive-qiliang/data/openscene-v1.1/sensor_blobs"
    dataset_type = "mini"  # Using mini dataset for benchmark
    
    # Check paths
    if not os.path.exists(data_path):
        print(f"❌ Dataset not found: {data_path}")
        return
    
    if not os.path.exists(sensor_blobs_path):
        print(f"⚠️ Sensor blobs not found: {sensor_blobs_path}")
        sensor_blobs_path = None
    
    # Initialize pipeline
    print("🚀 Initializing pipeline...")
    init_start = time.time()
    
    pipeline = DiffusionDriveInferencePipeline(
        checkpoint_path=checkpoint_path if os.path.exists(checkpoint_path) else "demo_checkpoint",
        device="cuda" if os.system("nvidia-smi > /dev/null 2>&1") == 0 else "cpu",
        dataset_type=dataset_type
    )
    
    init_time = time.time() - init_start
    print(f"✅ Pipeline initialized in {init_time:.2f}s")
    print()
    
    # Benchmark SceneLoader initialization
    if sensor_blobs_path:
        init_stats = benchmark_sceneloader_initialization(data_path, sensor_blobs_path)
        print(f"\n📊 SceneLoader Initialization Benchmark:")
        print(f"   Mean: {init_stats['mean']:.3f}s ± {init_stats['std']:.3f}s")
        print(f"   Median: {init_stats['median']:.3f}s")
        print(f"   Range: {init_stats['min']:.3f}s - {init_stats['max']:.3f}s")
        print()
    
    # Run inference benchmark
    stats = benchmark_inference(pipeline, data_path, num_runs=10, 
                               dataset_type=dataset_type, sensor_blobs_path=sensor_blobs_path)
    
    # Print results
    print("\n📊 Benchmark Results")
    print("=" * 80)
    
    # SceneLoader vs Pickle comparison
    if stats['sceneloader']['count'] > 0 and stats['pickle_fallback']['count'] > 0:
        sceneloader_mean = stats['sceneloader']['mean']
        pickle_mean = stats['pickle_fallback']['mean']
        
        print(f"\n🔥 PERFORMANCE COMPARISON:")
        print(f"   SceneLoader: {sceneloader_mean:.3f}s ± {stats['sceneloader']['std']:.3f}s")
        print(f"   Pickle mode: {pickle_mean:.3f}s ± {stats['pickle_fallback']['std']:.3f}s")
        
        if sceneloader_mean < pickle_mean:
            speedup = pickle_mean / sceneloader_mean
            print(f"   🚀 SceneLoader is {speedup:.2f}x FASTER!")
        else:
            slowdown = sceneloader_mean / pickle_mean
            print(f"   ⚠️ SceneLoader is {slowdown:.2f}x slower")
        
        print(f"\n📈 DETAILED STATISTICS:")
        
        for mode in ['sceneloader', 'pickle_fallback']:
            if stats[mode]['count'] > 0:
                mode_name = "SceneLoader" if mode == 'sceneloader' else "Pickle Fallback"
                print(f"\n{mode_name.upper()}:")
                print(f"   Mean: {stats[mode]['mean']:.3f}s")
                print(f"   Median: {stats[mode]['median']:.3f}s")
                print(f"   Std Dev: {stats[mode]['std']:.3f}s")
                print(f"   Min: {stats[mode]['min']:.3f}s")
                print(f"   Max: {stats[mode]['max']:.3f}s")
                print(f"   Runs: {stats[mode]['count']}")
    
    # Performance recommendations
    print(f"\n💡 RECOMMENDATIONS:")
    if sensor_blobs_path and stats['sceneloader']['count'] > 0:
        if stats['sceneloader']['mean'] < stats.get('pickle_fallback', {}).get('mean', float('inf')):
            print("   ✅ Use NavSim SceneLoader for better performance")
            print("   ✅ SceneLoader provides direct access to sensor data")
            print("   ✅ Eliminates pickle file I/O overhead")
        else:
            print("   ⚠️ Consider optimizing SceneLoader usage")
            print("   ⚠️ Check if sensor_blobs are on fast storage")
    else:
        print("   ⚠️ NavSim SceneLoader not available")
        print("   ⚠️ Using pickle fallback mode")
    
    print(f"\n🎯 THROUGHPUT:")
    if stats['sceneloader']['count'] > 0:
        fps_sceneloader = 1.0 / stats['sceneloader']['mean']
        print(f"   SceneLoader: {fps_sceneloader:.2f} FPS")
    
    if stats['pickle_fallback']['count'] > 0:
        fps_pickle = 1.0 / stats['pickle_fallback']['mean']
        print(f"   Pickle mode: {fps_pickle:.2f} FPS")
    
    print("\n" + "=" * 80)
    print("🏁 Benchmark completed!")
    print("=" * 80)


if __name__ == "__main__":
    main()