# NavSim SceneLoader Integration for DiffusionDrive

## Overview

This document describes the integration of NavSim SceneLoader into the DiffusionDrive inference pipeline. The integration provides direct access to sensor data without relying on pickle files, potentially improving performance and reducing I/O overhead.

## Modified Files

### 1. `inference_pipeline.py`
**Main inference pipeline with NavSim SceneLoader integration**

#### Key Features:
- **NavSim SceneLoader Integration**: Direct access to sensor data through SceneLoader
- **Fallback Mechanism**: Graceful fallback to pickle loading when SceneLoader is unavailable
- **Direct Sensor Data Access**: Bypasses pickle file I/O for images and LiDAR data
- **Backward Compatibility**: Maintains compatibility with existing pickle-based workflows

#### Key Methods Added:
- `initialize_scene_loader()`: Initialize NavSim SceneLoader with proper configuration
- `_extract_frame_data_from_agent_input()`: Convert AgentInput to frame data format
- `_load_frame_data_pickle()`: Fallback method for pickle loading
- Enhanced `load_sensor_data()`: Handle direct image/LiDAR data from NavSim
- Enhanced `run_inference()`: Support sensor_blobs_path parameter

#### Configuration:
- **History Frames**: 4 frames (as used in training)
- **Future Frames**: 0 frames (not needed for inference)
- **Sensor Config**: Uses default NavSim sensor configuration
- **RGB to BGR Conversion**: Automatic conversion for OpenCV compatibility

### 2. `demo_inference.py`
**Demonstration script with SceneLoader integration**

#### Features:
- **Single Frame Demo**: Process individual frames using SceneLoader
- **Batch Processing Demo**: Process multiple logs and frames
- **Performance Comparison**: Compare SceneLoader vs pickle fallback performance
- **Error Handling**: Graceful handling of missing data or SceneLoader failures

#### Configuration:
- Uses mini dataset for faster demo execution
- Processes first 3 logs with 2 frames each
- Saves visualizations and results to `demo_results_navsim/`

### 3. `benchmark_inference.py`
**Performance benchmarking with SceneLoader**

#### Features:
- **SceneLoader Benchmark**: Measure inference performance with SceneLoader
- **Pickle Fallback Benchmark**: Compare against traditional pickle loading
- **Initialization Benchmark**: Measure SceneLoader setup time
- **Statistical Analysis**: Comprehensive performance statistics
- **Throughput Metrics**: FPS calculations for both modes

#### Metrics Collected:
- Mean, median, standard deviation
- Min/max execution times
- Throughput (FPS)
- Speedup/slowdown ratios

## Usage

### Basic Inference with SceneLoader
```bash
python inference_pipeline.py \
    --checkpoint /path/to/checkpoint.pth \
    --data_path /path/to/dataset \
    --sensor_blobs_path /path/to/sensor_blobs \
    --log_name "log_name" \
    --frame_idx 0
```

### Demo Execution
```bash
python demo_inference.py
```

### Performance Benchmarking
```bash
python benchmark_inference.py
```

## Technical Details

### SceneLoader Configuration
```python
scene_filter = SceneFilter(
    log_names=None,  # Load all available logs
    max_scenes_per_log=None,  # No limit on scenes per log
    shuffle=False,
    limit_total_scenes=None,
    timestamp_threshold_s=None,
    ego_displacement_minimum_m=None
)

scene_loader = SceneLoader(
    sensor_blobs_path=sensor_blobs_path,
    scene_filter=scene_filter,
    sensor_config=None,  # Use default sensor config
    num_history_frames=4,  # 4 history frames as used in training
    num_future_frames=0   # No future frames needed for inference
)
```

### Data Flow
1. **SceneLoader Mode**: 
   - SceneLoader → AgentInput → Frame Data → Sensor Data → Inference
2. **Fallback Mode**: 
   - Pickle Files → Frame Data → File I/O → Sensor Data → Inference

### Error Handling
- **Missing NavSim**: Graceful fallback to pickle mode
- **SceneLoader Failure**: Automatic fallback with warning messages
- **Missing Sensor Data**: Skip missing sensors with warnings
- **File Not Found**: Clear error messages with suggested solutions

## Benefits

### Performance Improvements
- **Reduced I/O**: Direct memory access instead of file I/O
- **Faster Loading**: No pickle deserialization overhead
- **Memory Efficiency**: Direct tensor operations without intermediate copies

### Development Benefits
- **Unified Interface**: Single API for both SceneLoader and pickle modes
- **Better Debugging**: Direct access to NavSim data structures
- **Future-Proof**: Ready for NavSim ecosystem updates

### Operational Benefits
- **Backward Compatibility**: Existing workflows continue to work
- **Flexible Deployment**: Can run with or without NavSim
- **Easy Migration**: Gradual transition from pickle to SceneLoader

## Requirements

### Required Packages
- `navsim` (for SceneLoader functionality)
- `nuplan-devkit` (for data structures)
- Standard DiffusionDrive dependencies

### Data Structure
```
dataset/
├── sensor_blobs/          # Required for SceneLoader
├── meta_datas/           # Fallback pickle files
└── openscene_v1.1/       # Dataset structure
```

## Migration Guide

### From Pickle to SceneLoader
1. Ensure `sensor_blobs` directory is available
2. Add `--sensor_blobs_path` parameter to existing scripts
3. Existing pickle-based workflows continue to work as fallback

### Testing Integration
```python
# Test SceneLoader availability
from inference_pipeline import DiffusionDriveInferencePipeline

pipeline = DiffusionDriveInferencePipeline(
    checkpoint_path="checkpoint.pth",
    device="cuda"
)

# Initialize SceneLoader
pipeline.initialize_scene_loader(data_path, sensor_blobs_path)

# Check if SceneLoader is available
if pipeline.scene_loader is not None:
    print("SceneLoader ready!")
else:
    print("Using fallback mode")
```

## Future Enhancements

### Planned Improvements
- **Caching**: Implement intelligent caching for frequently accessed scenes
- **Parallel Loading**: Multi-threaded sensor data loading
- **Memory Optimization**: Streaming for large datasets
- **Advanced Filtering**: More sophisticated scene filtering options

### Integration Opportunities
- **Training Pipeline**: Extend SceneLoader to training workflows
- **Evaluation Scripts**: Integrate with evaluation and metrics calculation
- **Data Augmentation**: Real-time augmentation through SceneLoader

## Troubleshooting

### Common Issues
1. **NavSim Not Available**: Install navsim package or use fallback mode
2. **Sensor Blobs Missing**: Download complete dataset or use pickle fallback
3. **Memory Issues**: Reduce batch size or use streaming mode
4. **Performance Issues**: Check storage speed and consider SSD for sensor_blobs

### Debug Mode
Set environment variable for detailed logging:
```bash
export DIFFUSIONDRIVE_DEBUG=1
python inference_pipeline.py ...
```

## Contact

For questions or issues related to NavSim SceneLoader integration, please refer to:
- NavSim documentation
- DiffusionDrive repository issues
- This integration guide