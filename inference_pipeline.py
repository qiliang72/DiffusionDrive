#!/usr/bin/env python3
"""
DiffusionDrive Complete Inference Pipeline
This script implements a complete end-to-end inference pipeline for DiffusionDrive,
including data loading, preprocessing, feature extraction, fusion, trajectory generation, and post-processing.
"""

import os
import sys
import argparse
import numpy as np
import torch
import torch.nn.functional as F
from typing import Dict, List, Tuple, Optional
import cv2
from pathlib import Path
import json
import pickle
from tqdm import tqdm
import matplotlib.pyplot as plt
from matplotlib.patches import Rectangle
import time

# Add the project root to Python path
sys.path.append('/workspace/DiffusionDrive')

from navsim.agents.diffusiondrive.transfuser_agent import TransfuserAgent
from navsim.agents.diffusiondrive.transfuser_config import TransfuserConfig
from navsim.agents.diffusiondrive.transfuser_features import TransfuserFeatureBuilder
try:
    from navsim.common.dataclasses import SensorConfig, AgentInput, Trajectory
    from nuplan.common.actor_state.state_representation import StateSE2
    from nuplan.common.actor_state.vehicle_parameters import get_pacifica_parameters
    from nuplan.planning.simulation.trajectory.trajectory_sampling import TrajectorySampling
except ImportError:
    print("Warning: Some navsim/nuplan modules not available, using simplified implementations")
    # Simple StateSE2 replacement
    class StateSE2:
        def __init__(self, x, y, heading):
            self.x = x
            self.y = y
            self.heading = heading
    
    def get_pacifica_parameters():
        return None


class DiffusionDriveInferencePipeline:
    """Complete inference pipeline for DiffusionDrive."""
    
    def __init__(self, checkpoint_path: str, device: str = 'cuda'):
        """
        Initialize the inference pipeline.
        
        Args:
            checkpoint_path: Path to the trained model checkpoint
            device: Device to run inference on ('cuda' or 'cpu')
        """
        self.device = torch.device(device if torch.cuda.is_available() else 'cpu')
        print(f"Using device: {self.device}")
        
        # Initialize configuration
        self.config = TransfuserConfig()
        
        # Initialize the agent
        self.agent = TransfuserAgent(
            config=self.config,
            lr=1e-4,  # Not used for inference
            checkpoint_path=checkpoint_path
        )
        self.agent.to(self.device)
        self.agent.eval()
        
        # Initialize feature builder
        self.feature_builder = TransfuserFeatureBuilder(config=self.config)
        
        # Vehicle parameters
        self.vehicle_parameters = get_pacifica_parameters()
        
        print("DiffusionDrive inference pipeline initialized successfully!")
    
    def load_sensor_data(self, data_path: str, log_name: str, frame_token: str, frame_data: Dict) -> Dict[str, np.ndarray]:
        """
        Load sensor data for a specific frame.
        
        Args:
            data_path: Path to the dataset
            log_name: Log name (e.g., '2021.06.28.16.29.11_veh-38_01415_01821')
            frame_token: Frame token
            frame_data: Frame metadata
            
        Returns:
            Dictionary containing sensor data
        """
        sensor_data = {}
        
        # Load camera images - map OpenScene camera names to expected format
        camera_mapping = {
            'CAM_F0': 0,  # Front
            'CAM_L0': 1,  # Front Left
            'CAM_R0': 2,  # Front Right
            'CAM_B0': 3,  # Back
            'CAM_L1': 4,  # Back Left
            'CAM_R1': 5,  # Back Right
        }
        
        images = [None] * 6
        for cam_name, cam_data in frame_data['cams'].items():
            if cam_name in camera_mapping:
                img_path = os.path.join(data_path, 'sensor_blobs', 'mini', cam_data['data_path'])
                if os.path.exists(img_path):
                    img = cv2.imread(img_path)
                    img = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
                    # Resize to expected input size
                    img = cv2.resize(img, (self.config.camera_width, self.config.camera_height))
                    images[camera_mapping[cam_name]] = img
        
        # Fill missing cameras with dummy images
        for i in range(6):
            if images[i] is None:
                images[i] = np.zeros((self.config.camera_height, self.config.camera_width, 3), dtype=np.uint8)
        
        sensor_data['images'] = np.stack(images, axis=0)  # Shape: (6, H, W, 3)
        
        # Load LiDAR data
        lidar_path = os.path.join(data_path, 'sensor_blobs', 'mini', frame_data['lidar_path'])
        if os.path.exists(lidar_path):
            # Load PCD file (point cloud data)
            try:
                import open3d as o3d
                pcd = o3d.io.read_point_cloud(lidar_path)
                lidar_data = np.asarray(pcd.points)
                # Add dummy intensity and ring columns
                if lidar_data.shape[0] > 0:
                    intensity = np.ones((lidar_data.shape[0], 1))
                    ring = np.zeros((lidar_data.shape[0], 1))
                    lidar_data = np.hstack([lidar_data, intensity, ring])
                else:
                    lidar_data = np.zeros((1000, 5), dtype=np.float32)
                sensor_data['lidar'] = lidar_data
            except ImportError:
                print("Warning: open3d not available, creating dummy LiDAR data")
                sensor_data['lidar'] = np.zeros((1000, 5), dtype=np.float32)
        else:
            # Create dummy LiDAR data
            sensor_data['lidar'] = np.zeros((1000, 5), dtype=np.float32)
        
        return sensor_data
    
    def load_ego_state(self, frame_data: Dict) -> Dict[str, float]:
        """
        Load ego vehicle state information from frame metadata.
        
        Args:
            frame_data: Frame metadata dictionary
            
        Returns:
            Dictionary containing ego state
        """
        # Extract ego state from frame data
        can_bus = frame_data.get('can_bus', [0] * 18)
        ego_dynamic_state = frame_data.get('ego_dynamic_state', [0, 0, 0, 0])
        
        # CAN bus data contains: [timestamp, ?, speed, accel_x, accel_y, rotation_rate, ...]
        # ego_dynamic_state contains: [velocity_x, velocity_y, angular_velocity, ?]
        
        ego_state = {
            'x': 0.0,  # Will be set from ego2global_translation if needed
            'y': 0.0,
            'heading': 0.0,
            'velocity_x': ego_dynamic_state[0] if len(ego_dynamic_state) > 0 else 0.0,
            'velocity_y': ego_dynamic_state[1] if len(ego_dynamic_state) > 1 else 0.0,
            'acceleration_x': can_bus[3] if len(can_bus) > 3 else 0.0,
            'acceleration_y': can_bus[4] if len(can_bus) > 4 else 0.0,
            'angular_velocity': ego_dynamic_state[2] if len(ego_dynamic_state) > 2 else 0.0,
        }
        
        # Extract position from ego2global_translation if available
        if 'ego2global_translation' in frame_data:
            ego_state['x'] = frame_data['ego2global_translation'][0]
            ego_state['y'] = frame_data['ego2global_translation'][1]
        
        # Extract heading from ego2global_rotation if available
        if 'ego2global_rotation' in frame_data:
            # Convert quaternion to euler angle (simplified)
            import math
            quat = frame_data['ego2global_rotation']
            # Assuming quaternion is [w, x, y, z] or [x, y, z, w]
            if len(quat) >= 4:
                # Simple yaw extraction (assuming minimal roll/pitch)
                ego_state['heading'] = math.atan2(2 * (quat[0] * quat[3] + quat[1] * quat[2]), 
                                                1 - 2 * (quat[2]**2 + quat[3]**2))
        
        return ego_state
    
    def preprocess_camera_data(self, images: np.ndarray) -> torch.Tensor:
        """
        Preprocess camera images by stitching them together like the original implementation.
        
        Args:
            images: Raw camera images, shape (6, H, W, 3)
            
        Returns:
            Preprocessed stitched image tensor
        """
        # Extract left, front, and right cameras (indices 1, 0, 2)
        # Crop to ensure 4:1 aspect ratio (similar to original implementation)
        height, width = images.shape[1], images.shape[2]
        
        # Use available cameras: front (0), front_left (1), front_right (2)
        l0 = images[1]  # Front left
        f0 = images[0]  # Front
        r0 = images[2]  # Front right
        
        # Crop the side cameras to match the aspect ratio
        crop_width = width // 4  # Crop 1/4 from each side of side cameras
        if crop_width > 0:
            l0 = l0[:, crop_width:-crop_width]
            r0 = r0[:, crop_width:-crop_width]
        
        # Stitch l0, f0, r0 images horizontally
        stitched_image = np.concatenate([l0, f0, r0], axis=1)
        
        # Resize to expected input size
        stitched_image = cv2.resize(stitched_image, (self.config.camera_width, self.config.camera_height))
        
        # Convert to tensor and normalize
        stitched_image = stitched_image.astype(np.float32) / 255.0
        tensor_image = torch.from_numpy(stitched_image).permute(2, 0, 1)  # HWC -> CHW
        
        # Normalize with ImageNet statistics
        mean = torch.tensor([0.485, 0.456, 0.406]).view(3, 1, 1)
        std = torch.tensor([0.229, 0.224, 0.225]).view(3, 1, 1)
        tensor_image = (tensor_image - mean) / std
        
        return tensor_image
    
    def preprocess_lidar_data(self, lidar_data: np.ndarray) -> torch.Tensor:
        """
        Preprocess LiDAR point cloud data to BEV representation like the original implementation.
        
        Args:
            lidar_data: Raw LiDAR point cloud, shape (N, 5) - x, y, z, intensity, ring
            
        Returns:
            Preprocessed LiDAR BEV tensor
        """
        # Extract x, y, z coordinates
        points = lidar_data[:, :3]
        
        def splat_points(point_cloud):
            """Create 2D histogram from point cloud."""
            # 256 x 256 grid
            xbins = np.linspace(
                self.config.lidar_min_x,
                self.config.lidar_max_x,
                (self.config.lidar_max_x - self.config.lidar_min_x) * int(self.config.pixels_per_meter) + 1,
            )
            ybins = np.linspace(
                self.config.lidar_min_y,
                self.config.lidar_max_y,
                (self.config.lidar_max_y - self.config.lidar_min_y) * int(self.config.pixels_per_meter) + 1,
            )
            hist = np.histogramdd(point_cloud[:, :2], bins=(xbins, ybins))[0]
            hist[hist > self.config.hist_max_per_pixel] = self.config.hist_max_per_pixel
            overhead_splat = hist / self.config.hist_max_per_pixel
            return overhead_splat
        
        # Remove points above the vehicle
        points = points[points[:, 2] < self.config.max_height_lidar]
        
        # Split points by height
        below = points[points[:, 2] <= self.config.lidar_split_height]
        above = points[points[:, 2] > self.config.lidar_split_height]
        
        above_features = splat_points(above)
        
        if self.config.use_ground_plane:
            below_features = splat_points(below)
            features = np.stack([below_features, above_features], axis=-1)
        else:
            features = np.stack([above_features], axis=-1)
        
        # Transpose to (channels, height, width)
        features = np.transpose(features, (2, 0, 1)).astype(np.float32)
        
        return torch.tensor(features)
    
    def create_status_features(self, ego_state: Dict[str, float]) -> torch.Tensor:
        """
        Create status features from ego state.
        
        Args:
            ego_state: Ego vehicle state
            
        Returns:
            Status features tensor
        """
        # Create status vector: [vx, vy, ax, ay, angular_vel, command_x, command_y, command_heading]
        status = torch.tensor([
            ego_state['velocity_x'],
            ego_state['velocity_y'],
            ego_state['acceleration_x'],
            ego_state['acceleration_y'],
            ego_state['angular_velocity'],
            0.0,  # command_x (dummy)
            0.0,  # command_y (dummy)
            0.0,  # command_heading (dummy)
        ], dtype=torch.float32)
        
        return status
    
    def extract_features(self, sensor_data: Dict[str, np.ndarray], ego_state: Dict[str, float]) -> Dict[str, torch.Tensor]:
        """
        Extract features from sensor data and ego state.
        
        Args:
            sensor_data: Raw sensor data
            ego_state: Ego vehicle state
            
        Returns:
            Dictionary of extracted features
        """
        # Preprocess camera data
        camera_features = self.preprocess_camera_data(sensor_data['images'])
        
        # Preprocess LiDAR data
        lidar_features = self.preprocess_lidar_data(sensor_data['lidar'])
        
        # Create status features
        status_features = self.create_status_features(ego_state)
        
        # Move to device and add batch dimension
        features = {
            'camera_feature': camera_features.to(self.device).unsqueeze(0),  # Add batch dimension
            'lidar_feature': lidar_features.to(self.device).unsqueeze(0),    # Add batch dimension
            'status_feature': status_features.to(self.device).unsqueeze(0),  # Add batch dimension
        }
        
        return features
    
    def generate_trajectory(self, features: Dict[str, torch.Tensor]) -> Dict[str, torch.Tensor]:
        """
        Generate trajectory using the DiffusionDrive model.
        
        Args:
            features: Extracted features
            
        Returns:
            Model predictions
        """
        with torch.no_grad():
            predictions = self.agent.forward(features)
        
        return predictions
    
    def postprocess_trajectory(self, predictions: Dict[str, torch.Tensor], ego_state: Dict[str, float]) -> List[StateSE2]:
        """
        Post-process model predictions to get final trajectory.
        
        Args:
            predictions: Model predictions
            ego_state: Current ego state
            
        Returns:
            List of trajectory waypoints
        """
        # Extract trajectory predictions
        if 'trajectory' in predictions:
            traj_pred = predictions['trajectory'].cpu().numpy()[0]  # Remove batch dimension
        else:
            # Fallback: create a simple straight trajectory
            traj_pred = np.zeros((8, 3))  # 8 waypoints, (x, y, heading)
            for i in range(8):
                traj_pred[i] = [i * 0.5, 0.0, 0.0]  # Move forward 0.5m per step
        
        # Convert to absolute coordinates
        current_x = ego_state['x']
        current_y = ego_state['y']
        current_heading = ego_state['heading']
        
        trajectory_waypoints = []
        for i, waypoint in enumerate(traj_pred):
            # Transform relative coordinates to absolute
            rel_x, rel_y, rel_heading = waypoint[0], waypoint[1], waypoint[2]
            
            # Rotate by current heading
            abs_x = current_x + rel_x * np.cos(current_heading) - rel_y * np.sin(current_heading)
            abs_y = current_y + rel_x * np.sin(current_heading) + rel_y * np.cos(current_heading)
            abs_heading = current_heading + rel_heading
            
            # Create StateSE2 waypoint
            waypoint_state = StateSE2(abs_x, abs_y, abs_heading)
            trajectory_waypoints.append(waypoint_state)
        
        return trajectory_waypoints
    
    def visualize_results(self, sensor_data: Dict[str, np.ndarray], 
                         trajectory: List[StateSE2], 
                         ego_state: Dict[str, float],
                         save_path: Optional[str] = None):
        """
        Visualize inference results.
        
        Args:
            sensor_data: Raw sensor data
            trajectory: Predicted trajectory
            ego_state: Ego vehicle state
            save_path: Path to save visualization
        """
        fig, axes = plt.subplots(2, 3, figsize=(15, 10))
        
        # Plot camera images
        camera_names = ['Front', 'Front Left', 'Front Right', 'Back', 'Back Left', 'Back Right']
        for i in range(6):
            row, col = i // 3, i % 3
            axes[row, col].imshow(sensor_data['images'][i])
            axes[row, col].set_title(f'{camera_names[i]} Camera')
            axes[row, col].axis('off')
        
        plt.tight_layout()
        
        if save_path:
            plt.savefig(save_path.replace('.png', '_cameras.png'), dpi=150, bbox_inches='tight')
        
        # Plot trajectory
        fig, ax = plt.subplots(1, 1, figsize=(10, 8))
        
        # Plot ego vehicle
        ego_x, ego_y = ego_state['x'], ego_state['y']
        ax.plot(ego_x, ego_y, 'ro', markersize=10, label='Ego Vehicle')
        
        # Plot predicted trajectory
        traj_x = [state.x for state in trajectory]
        traj_y = [state.y for state in trajectory]
        ax.plot(traj_x, traj_y, 'b-o', linewidth=2, markersize=6, label='Predicted Trajectory')
        
        # Add arrows to show heading
        for i, state in enumerate(trajectory[::2]):  # Show every other waypoint
            dx = 0.5 * np.cos(state.heading)
            dy = 0.5 * np.sin(state.heading)
            ax.arrow(state.x, state.y, dx, dy, head_width=0.2, head_length=0.1, fc='blue', ec='blue')
        
        ax.set_xlabel('X (m)')
        ax.set_ylabel('Y (m)')
        ax.set_title('Predicted Trajectory')
        ax.legend()
        ax.grid(True, alpha=0.3)
        ax.axis('equal')
        
        if save_path:
            plt.savefig(save_path.replace('.png', '_trajectory.png'), dpi=150, bbox_inches='tight')
        
        if save_path is None:
            plt.show()
        else:
            plt.close('all')
    
    def run_inference(self, data_path: str, log_name: str, frame_idx: int = 0,
                     visualize: bool = True, save_path: Optional[str] = None) -> List[StateSE2]:
        """
        Run complete inference pipeline on a single frame.
        
        Args:
            data_path: Path to the dataset
            log_name: Log name (e.g., '2021.06.28.16.29.11_veh-38_01415_01821')
            frame_idx: Frame index in the log
            visualize: Whether to create visualizations
            save_path: Path to save results
            
        Returns:
            Predicted trajectory waypoints
        """
        print(f"Running inference on log: {log_name}, frame: {frame_idx}")
        
        # Step 1: Load metadata
        print("1. Loading metadata...")
        metadata_path = os.path.join(data_path, 'meta_datas', 'mini', f'{log_name}.pkl')
        
        if not os.path.exists(metadata_path):
            raise FileNotFoundError(f"Metadata file not found: {metadata_path}")
        
        with open(metadata_path, 'rb') as f:
            metadata = pickle.load(f)
        
        if frame_idx >= len(metadata):
            raise IndexError(f"Frame index {frame_idx} out of range. Log has {len(metadata)} frames.")
        
        frame_data = metadata[frame_idx]
        frame_token = frame_data['token']
        
        # Step 2: Data Loading
        print("2. Loading sensor data...")
        sensor_data = self.load_sensor_data(data_path, log_name, frame_token, frame_data)
        ego_state = self.load_ego_state(frame_data)
        
        # Step 3: Preprocessing
        print("3. Preprocessing data...")
        start_time = time.time()
        features = self.extract_features(sensor_data, ego_state)
        preprocess_time = time.time() - start_time
        
        # Step 4: Feature Extraction and Fusion (handled by the model)
        print("4. Running model inference...")
        start_time = time.time()
        predictions = self.generate_trajectory(features)
        inference_time = time.time() - start_time
        
        # Step 5: Trajectory Generation and Post-processing
        print("5. Post-processing results...")
        trajectory = self.postprocess_trajectory(predictions, ego_state)
        
        # Step 6: Visualization
        if visualize:
            print("6. Creating visualizations...")
            self.visualize_results(sensor_data, trajectory, ego_state, save_path)
        
        print(f"Preprocessing time: {preprocess_time:.3f}s")
        print(f"Inference time: {inference_time:.3f}s")
        print(f"Total time: {preprocess_time + inference_time:.3f}s")
        print(f"Predicted trajectory with {len(trajectory)} waypoints")
        
        return trajectory
    
    def run_batch_inference(self, data_path: str, log_names: List[str], 
                           output_dir: str = "inference_results", max_frames_per_log: int = 5):
        """
        Run inference on multiple logs and frames.
        
        Args:
            data_path: Path to the dataset
            log_names: List of log names
            output_dir: Directory to save results
            max_frames_per_log: Maximum number of frames to process per log
        """
        os.makedirs(output_dir, exist_ok=True)
        
        results = []
        for log_name in tqdm(log_names, desc="Processing logs"):
            try:
                # Load metadata to get number of frames
                metadata_path = os.path.join(data_path, 'meta_datas', 'mini', f'{log_name}.pkl')
                if not os.path.exists(metadata_path):
                    print(f"Metadata not found for log: {log_name}")
                    continue
                
                with open(metadata_path, 'rb') as f:
                    metadata = pickle.load(f)
                
                num_frames = min(len(metadata), max_frames_per_log)
                
                for frame_idx in range(0, num_frames, max(1, num_frames // max_frames_per_log)):
                    try:
                        save_path = os.path.join(output_dir, f"{log_name}_frame_{frame_idx}.png")
                        trajectory = self.run_inference(data_path, log_name, frame_idx, 
                                                      visualize=True, save_path=save_path)
                        
                        # Save trajectory data
                        traj_data = {
                            'log_name': log_name,
                            'frame_idx': frame_idx,
                            'trajectory': [(state.x, state.y, state.heading) for state in trajectory]
                        }
                        results.append(traj_data)
                        
                    except Exception as e:
                        print(f"Error processing log {log_name}, frame {frame_idx}: {e}")
                        continue
                        
            except Exception as e:
                print(f"Error processing log {log_name}: {e}")
                continue
        
        # Save all results
        results_path = os.path.join(output_dir, "trajectories.json")
        with open(results_path, 'w') as f:
            json.dump(results, f, indent=2)
        
        print(f"Batch inference completed. Results saved to {output_dir}")


def main():
    """Main function for running the inference pipeline."""
    parser = argparse.ArgumentParser(description="DiffusionDrive Inference Pipeline")
    parser.add_argument("--checkpoint", type=str, required=True,
                       help="Path to the trained model checkpoint")
    parser.add_argument("--data_path", type=str, required=True,
                       help="Path to the dataset")
    parser.add_argument("--log_name", type=str, default=None,
                       help="Specific log name to process")
    parser.add_argument("--frame_idx", type=int, default=0,
                       help="Frame index to process (default: 0)")
    parser.add_argument("--output_dir", type=str, default="inference_results",
                       help="Directory to save results")
    parser.add_argument("--device", type=str, default="cuda",
                       help="Device to run inference on")
    parser.add_argument("--no_visualize", action="store_true",
                       help="Disable visualization")
    parser.add_argument("--batch", action="store_true",
                       help="Run batch inference on multiple logs")
    
    args = parser.parse_args()
    
    # Initialize pipeline
    pipeline = DiffusionDriveInferencePipeline(
        checkpoint_path=args.checkpoint,
        device=args.device
    )
    
    if args.log_name and not args.batch:
        # Single log/frame inference
        save_path = os.path.join(args.output_dir, f"{args.log_name}_frame_{args.frame_idx}.png") if not args.no_visualize else None
        os.makedirs(args.output_dir, exist_ok=True)
        
        trajectory = pipeline.run_inference(
            data_path=args.data_path,
            log_name=args.log_name,
            frame_idx=args.frame_idx,
            visualize=not args.no_visualize,
            save_path=save_path
        )
        
        print(f"Inference completed for log {args.log_name}, frame {args.frame_idx}")
        
    else:
        # Batch inference - find available logs
        metadata_dir = os.path.join(args.data_path, 'meta_datas', 'mini')
        if os.path.exists(metadata_dir):
            log_files = [f for f in os.listdir(metadata_dir) if f.endswith('.pkl')]
            log_names = [f[:-4] for f in log_files]  # Remove .pkl extension
            log_names = sorted(log_names)[:5]  # Process first 5 logs for demo
            
            pipeline.run_batch_inference(
                data_path=args.data_path,
                log_names=log_names,
                output_dir=args.output_dir,
                max_frames_per_log=3
            )
        else:
            print(f"Metadata directory not found: {metadata_dir}")


if __name__ == "__main__":
    main()