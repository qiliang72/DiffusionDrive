#!/usr/bin/env python3
"""
DiffusionDrive Inference Benchmark

This script benchmarks the performance of the DiffusionDrive inference pipeline.
"""

import os
import sys
import time
import statistics
from typing import List

# Add the project root to Python path
sys.path.append('/workspace/DiffusionDrive')

from inference_pipeline import DiffusionDriveInferencePipeline


def benchmark_inference(pipeline: DiffusionDriveInferencePipeline, 
                       data_path: str, 
                       num_runs: int = 10) -> dict:
    """Benchmark inference performance."""
    
    # Test data
    log_name = "2021.06.28.16.29.11_veh-38_01415_01821"
    frame_idx = 0
    
    print(f"🔥 Benchmarking {num_runs} inference runs...")
    
    # Warmup runs
    print("🔄 Warming up...")
    for _ in range(3):
        pipeline.run_inference(
            data_path=data_path,
            log_name=log_name,
            frame_idx=frame_idx,
            visualize=False
        )
    
    # Benchmark runs
    times = {
        'total': [],
        'preprocessing': [],
        'inference': [],
        'postprocessing': []
    }
    
    print("⏱️  Running benchmark...")
    for i in range(num_runs):
        start_time = time.time()
        
        # Load data
        metadata_path = os.path.join(data_path, 'meta_datas', 'mini', f'{log_name}.pkl')
        import pickle
        with open(metadata_path, 'rb') as f:
            metadata = pickle.load(f)
        frame_data = metadata[frame_idx]
        
        # Load sensor data
        sensor_data = pipeline.load_sensor_data(data_path, log_name, frame_data['token'], frame_data)
        ego_state = pipeline.load_ego_state(frame_data)
        
        # Preprocessing
        prep_start = time.time()
        features = pipeline.extract_features(sensor_data, ego_state)
        prep_time = time.time() - prep_start
        
        # Inference
        inf_start = time.time()
        predictions = pipeline.generate_trajectory(features)
        inf_time = time.time() - inf_start
        
        # Post-processing
        post_start = time.time()
        trajectory = pipeline.postprocess_trajectory(predictions, ego_state)
        post_time = time.time() - post_start
        
        total_time = time.time() - start_time
        
        times['total'].append(total_time)
        times['preprocessing'].append(prep_time)
        times['inference'].append(inf_time)
        times['postprocessing'].append(post_time)
        
        if (i + 1) % 5 == 0:
            print(f"   Completed {i + 1}/{num_runs} runs")
    
    # Calculate statistics
    stats = {}
    for key, values in times.items():
        stats[key] = {
            'mean': statistics.mean(values),
            'median': statistics.median(values),
            'std': statistics.stdev(values) if len(values) > 1 else 0,
            'min': min(values),
            'max': max(values)
        }
    
    return stats


def main():
    """Run benchmark."""
    print("=" * 80)
    print("DiffusionDrive Inference Benchmark")
    print("=" * 80)
    
    # Configuration
    checkpoint_path = "/workspace/DiffusionDrive/checkpoints/diffusiondrive_navsim_88p1_PDMS.pth"
    data_path = "/workspace/DiffusionDrive/download/openscene-v1.1"
    
    # Initialize pipeline
    print("🚀 Initializing pipeline...")
    init_start = time.time()
    
    pipeline = DiffusionDriveInferencePipeline(
        checkpoint_path=checkpoint_path,
        device="cuda" if os.system("nvidia-smi > /dev/null 2>&1") == 0 else "cpu"
    )
    
    init_time = time.time() - init_start
    print(f"✅ Pipeline initialized in {init_time:.2f}s")
    print()
    
    # Run benchmark
    stats = benchmark_inference(pipeline, data_path, num_runs=20)
    
    # Print results
    print("\n📊 Benchmark Results")
    print("=" * 80)
    
    for component, data in stats.items():
        print(f"\n{component.upper()} TIMING:")
        print(f"  Mean:   {data['mean']*1000:.1f}ms")
        print(f"  Median: {data['median']*1000:.1f}ms")
        print(f"  Std:    {data['std']*1000:.1f}ms")
        print(f"  Min:    {data['min']*1000:.1f}ms")
        print(f"  Max:    {data['max']*1000:.1f}ms")
    
    # Performance summary
    print("\n🎯 Performance Summary")
    print("-" * 40)
    print(f"📈 Throughput: {1/stats['total']['mean']:.1f} FPS")
    print(f"⚡ Inference: {stats['inference']['mean']*1000:.1f}ms avg")
    print(f"🔄 Preprocessing: {stats['preprocessing']['mean']*1000:.1f}ms avg")
    print(f"📊 Total Pipeline: {stats['total']['mean']*1000:.1f}ms avg")
    
    # Memory usage (if available)
    try:
        import torch
        if torch.cuda.is_available():
            memory_allocated = torch.cuda.memory_allocated() / 1024**3
            memory_reserved = torch.cuda.memory_reserved() / 1024**3
            print(f"💾 GPU Memory: {memory_allocated:.1f}GB allocated, {memory_reserved:.1f}GB reserved")
    except:
        pass
    
    print("\n" + "=" * 80)
    print("✅ Benchmark completed!")
    print("=" * 80)


if __name__ == "__main__":
    main()