# DiffusionDrive Complete Inference Pipeline

This repository contains a complete end-to-end inference pipeline for DiffusionDrive, a state-of-the-art autonomous driving trajectory prediction model. The pipeline processes NavSim dataset and generates trajectory predictions with full visualization support.

## 🚀 Features

- **Complete End-to-End Pipeline**: From raw sensor data to trajectory predictions
- **Multi-Modal Input Processing**: Camera images and LiDAR point clouds
- **Real-time Inference**: ~0.25s per frame after model warmup
- **Batch Processing**: Support for processing multiple logs and frames
- **Rich Visualizations**: Camera views and trajectory plots
- **NavSim Dataset Support**: Direct compatibility with OpenScene format

## 📋 Pipeline Components

### 1. Data Loading
- **Metadata Processing**: Loads NavSim pickle files with frame information
- **Camera Data**: Processes 8 camera views (front, left, right, back cameras)
- **LiDAR Data**: Loads point cloud data from PCD files
- **Ego State**: Extracts vehicle dynamics and pose information

### 2. Preprocessing
- **Camera Stitching**: Combines left, front, and right cameras into panoramic view
- **Image Normalization**: ImageNet statistics normalization
- **LiDAR BEV Conversion**: Point cloud to Bird's Eye View histogram
- **Feature Engineering**: Status features from ego dynamics

### 3. Model Inference
- **DiffusionDrive Model**: Pre-trained weights (88.1% performance on NavSim)
- **Multi-Modal Fusion**: Camera and LiDAR feature fusion
- **Trajectory Generation**: 8-waypoint future trajectory prediction
- **GPU Acceleration**: CUDA support for fast inference

### 4. Post-processing
- **Coordinate Transformation**: Model output to world coordinates
- **Trajectory Smoothing**: Waypoint interpolation and validation
- **Visualization**: Camera views and trajectory plots

## 🛠 Installation

### Prerequisites
- NVIDIA GPU with CUDA support
- Miniconda/Anaconda
- Git LFS for model downloads

### Setup Environment
```bash
# Create conda environment
conda create -n navsim python=3.9
conda activate navsim

# Install PyTorch
conda install pytorch==2.0.1 torchvision==0.15.2 pytorch-cuda=11.7 -c pytorch -c nvidia

# Install dependencies
pip install -r requirements.txt
pip install open3d matplotlib tqdm diffusers einops timm

# Install DiffusionDrive
pip install -e .
```

### Download Models and Data
```bash
# Download pre-trained model (729MB)
git lfs clone https://huggingface.co/hustvl/DiffusionDrive checkpoints/DiffusionDrive

# Download NavSim mini dataset
cd download
bash download_openscene_mini.sh

# Download additional model files
wget https://github.com/hustvl/DiffusionDrive/releases/download/v1.0/kmeans_navsim_traj_20.npy -O pretrained_models/
```

## 🎯 Usage

### Quick Start
```python
from inference_pipeline import DiffusionDriveInferencePipeline

# Initialize pipeline
pipeline = DiffusionDriveInferencePipeline(
    checkpoint_path="checkpoints/diffusiondrive_navsim_88p1_PDMS.pth",
    device="cuda"
)

# Run inference on single frame
trajectory = pipeline.run_inference(
    data_path="download/openscene-v1.1",
    log_name="2021.06.28.16.29.11_veh-38_01415_01821",
    frame_idx=0,
    visualize=True
)

print(f"Generated trajectory with {len(trajectory)} waypoints")
```

### Command Line Interface
```bash
# Single frame inference
python inference_pipeline.py \
    --checkpoint checkpoints/diffusiondrive_navsim_88p1_PDMS.pth \
    --data_path download/openscene-v1.1 \
    --log_name 2021.06.28.16.29.11_veh-38_01415_01821 \
    --frame_idx 0 \
    --output_dir results

# Batch processing
python inference_pipeline.py \
    --checkpoint checkpoints/diffusiondrive_navsim_88p1_PDMS.pth \
    --data_path download/openscene-v1.1 \
    --batch \
    --output_dir batch_results
```

### Demo Script
```bash
# Run complete demo
python demo_inference.py
```

## 📊 Performance

- **Model Initialization**: ~15s (one-time cost)
- **Preprocessing**: ~0.03s per frame
- **Inference**: ~0.25s per frame (after warmup)
- **Total Pipeline**: ~0.28s per frame
- **Memory Usage**: ~4GB GPU memory
- **Accuracy**: 88.1% on NavSim benchmark

## 📁 Output Format

### Trajectory Data
```json
{
  "log_name": "2021.06.28.16.29.11_veh-38_01415_01821",
  "frame_idx": 0,
  "trajectory": [
    [x1, y1, heading1],
    [x2, y2, heading2],
    ...
  ]
}
```

### Visualizations
- `*_cameras.png`: Stitched camera view with overlays
- `*_trajectory.png`: Bird's eye view with predicted trajectory
- `trajectories.json`: All trajectory predictions in JSON format

## 🔧 Configuration

Key configuration parameters in `transfuser_config.py`:

```python
# Camera settings
camera_width: int = 1024
camera_height: int = 256

# LiDAR settings
lidar_min_x: float = -32
lidar_max_x: float = 32
pixels_per_meter: float = 4.0

# Model settings
trajectory_sampling: TrajectorySampling(time_horizon=4, interval_length=0.5)
```

## 📚 Dataset Format

The pipeline supports NavSim OpenScene format:
```
openscene-v1.1/
├── meta_datas/mini/          # Metadata pickle files
│   └── *.pkl                 # Frame information, poses, etc.
└── sensor_blobs/mini/        # Sensor data
    └── log_name/
        ├── CAM_F0/           # Front camera
        ├── CAM_L0/           # Left camera
        ├── CAM_R0/           # Right camera
        └── MergedPointCloud/ # LiDAR data
```

## 🐛 Troubleshooting

### Common Issues

1. **CUDA Out of Memory**
   - Reduce batch size or use CPU inference
   - Close other GPU applications

2. **Missing Dependencies**
   - Ensure all requirements are installed
   - Check CUDA compatibility

3. **Data Loading Errors**
   - Verify dataset path and structure
   - Check file permissions

### Debug Mode
```python
# Enable verbose logging
import logging
logging.basicConfig(level=logging.DEBUG)
```

## 📖 Technical Details

### Model Architecture
- **Backbone**: ResNet-34 for camera and LiDAR encoding
- **Fusion**: Cross-attention between modalities
- **Decoder**: Transformer-based trajectory generation
- **Diffusion**: Denoising diffusion for trajectory refinement

### Data Processing
- **Camera**: 3-camera stitching (left, front, right)
- **LiDAR**: Point cloud to 256x256 BEV histogram
- **Ego State**: Velocity, acceleration, and command features

### Coordinate Systems
- **Input**: Vehicle coordinate system
- **Processing**: Normalized coordinates
- **Output**: Global UTM coordinates

## 🤝 Contributing

1. Fork the repository
2. Create feature branch
3. Add tests for new functionality
4. Submit pull request

## 📄 License

This project is licensed under the MIT License - see the LICENSE file for details.

## 🙏 Acknowledgments

- **DiffusionDrive Team**: Original model and research
- **NavSim Dataset**: Autonomous driving simulation data
- **HuggingFace**: Model hosting and distribution

## 📞 Support

For issues and questions:
1. Check the troubleshooting section
2. Search existing GitHub issues
3. Create new issue with detailed description

---

**Note**: This inference pipeline is designed for research and development purposes. For production deployment, additional safety measures and validation are recommended.