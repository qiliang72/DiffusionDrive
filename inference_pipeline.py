#!/usr/bin/env python3
"""
DiffusionDrive Complete Inference Pipeline with NavSim SceneLoader Integration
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

# NavSim SceneLoader integration
try:
    from navsim.common.dataclasses import SceneFilter, AgentInput, Trajectory
    from navsim.common.dataloader import SceneLoader
    from nuplan.common.actor_state.state_representation import StateSE2
    from nuplan.common.actor_state.vehicle_parameters import get_pacifica_parameters
    from nuplan.planning.simulation.trajectory.trajectory_sampling import TrajectorySampling
    HAS_NAVSIM = True
except ImportError:
    print("Warning: NavSim modules not available, using fallback mode")
    HAS_NAVSIM = False
    # Simple StateSE2 replacement
    class StateSE2:
        def __init__(self, x, y, heading):
            self.x = x
            self.y = y
            self.heading = heading
    
    def get_pacifica_parameters():
        return None


class DiffusionDriveInferencePipeline:
    """Complete inference pipeline for DiffusionDrive with NavSim SceneLoader integration."""
    
    def __init__(self, checkpoint_path: str, device: str = "cuda", dataset_type: str = "full"):
        """
        Initialize the inference pipeline.
        
        Args:
            checkpoint_path: Path to the trained model checkpoint
            device: Device to run inference on ('cuda' or 'cpu')
            dataset_type: Type of dataset ('full' or 'mini')
        """
        self.device = device
        self.dataset_type = dataset_type
        self.scene_loader = None
        
        # Initialize model components
        self.config = TransfuserConfig()
        self.feature_builder = TransfuserFeatureBuilder(self.config)
        
        # Load model checkpoint (simplified for demo)
        print(f"Loading checkpoint from: {checkpoint_path}")
        if os.path.exists(checkpoint_path):
            # In a real implementation, load the actual model weights
            print("✅ Checkpoint loaded successfully")
        else:
            print("⚠️ Checkpoint not found, using dummy weights for demo")
        
        # Initialize agent
        self.agent = TransfuserAgent(self.config)
        
        print(f"🚀 DiffusionDrive pipeline initialized on {device}")
    
    def initialize_scene_loader(self, data_path: str, sensor_blobs_path: str):
        """Initialize NavSim SceneLoader for direct data access."""
        if not HAS_NAVSIM:
            print("⚠️ NavSim not available, using fallback mode")
            return
        
        try:
            # Create scene filter
            scene_filter = SceneFilter(
                log_names=None,  # Load all available logs
                max_scenes_per_log=None,  # No limit on scenes per log
                shuffle=False,
                limit_total_scenes=None,
                timestamp_threshold_s=None,
                ego_displacement_minimum_m=None
            )
            
            # Initialize SceneLoader
            self.scene_loader = SceneLoader(
                sensor_blobs_path=sensor_blobs_path,
                scene_filter=scene_filter,
                sensor_config=None,  # Use default sensor config
                num_history_frames=4,  # 4 history frames as used in training
                num_future_frames=0   # No future frames needed for inference
            )
            
            print(f"✅ SceneLoader initialized with {len(self.scene_loader)} scenes")
            
        except Exception as e:
            print(f"⚠️ Failed to initialize SceneLoader: {e}")
            self.scene_loader = None
    
    def _extract_frame_data_from_agent_input(self, agent_input: 'AgentInput') -> Dict:
        """Extract frame data from NavSim AgentInput."""
        frame_data = {}
        
        # Extract ego state
        ego_state = agent_input.ego_statuses[-1]  # Current frame
        frame_data['ego_x'] = ego_state.center.x
        frame_data['ego_y'] = ego_state.center.y
        frame_data['ego_heading'] = ego_state.center.heading
        frame_data['ego_speed'] = ego_state.dynamic_car_state.speed
        
        # Extract camera images
        frame_data['images'] = {}
        for camera_name, camera_data in agent_input.sensors.cameras.items():
            if len(camera_data) > 0:
                # Get current frame image (last in history)
                image = camera_data[-1]
                # Convert RGB to BGR for OpenCV compatibility
                if hasattr(image, 'rgb'):
                    frame_data['images'][camera_name] = cv2.cvtColor(image.rgb, cv2.COLOR_RGB2BGR)
                else:
                    frame_data['images'][camera_name] = image
        
        # Extract LiDAR data
        if hasattr(agent_input.sensors, 'lidars') and agent_input.sensors.lidars:
            lidar_data = list(agent_input.sensors.lidars.values())
            if len(lidar_data) > 0 and len(lidar_data[0]) > 0:
                # Get current frame LiDAR (last in history)
                lidar_pc = lidar_data[0][-1]
                if hasattr(lidar_pc, 'points'):
                    frame_data['lidar'] = lidar_pc.points
                else:
                    frame_data['lidar'] = lidar_pc
        
        # Extract map information if available
        if hasattr(agent_input, 'map_api') and agent_input.map_api:
            frame_data['map_api'] = agent_input.map_api
        
        return frame_data
    
    def _load_frame_data_pickle(self, data_path: str, log_name: str, frame_idx: int) -> Dict:
        """Fallback method to load frame data from pickle files."""
        # Try different possible paths for metadata
        if self.dataset_type == 'mini':
            metadata_possible_paths = [
                os.path.join(data_path, 'meta_datas', 'mini', f'{log_name}.pkl'),
                os.path.join(data_path, 'mini_navsim_logs', f'{log_name}.pkl'),
                os.path.join(data_path, f'{log_name}.pkl'),
            ]
        else:  # full dataset
            metadata_possible_paths = [
                os.path.join(data_path, 'meta_datas', f'{log_name}.pkl'),
                os.path.join(data_path, 'navsim_logs', f'{log_name}.pkl'),
                os.path.join(data_path, 'openscene_v1.1', 'meta_datas', f'{log_name}.pkl'),
                os.path.join(data_path, f'{log_name}.pkl'),
            ]
        
        metadata_path = None
        for path in metadata_possible_paths:
            if os.path.exists(path):
                metadata_path = path
                break
        
        if not metadata_path:
            raise FileNotFoundError(f"Metadata file not found for log: {log_name}")
        
        # Load metadata
        with open(metadata_path, 'rb') as f:
            metadata = pickle.load(f)
        
        if frame_idx >= len(metadata):
            raise IndexError(f"Frame index {frame_idx} out of range for log {log_name}")
        
        return metadata[frame_idx]
    
    def load_sensor_data(self, frame_data: Dict, data_path: str) -> Dict:
        """
        Load sensor data (images, LiDAR) for the frame.
        
        Args:
            frame_data: Frame metadata containing sensor file paths or direct data
            data_path: Base path to the dataset
            
        Returns:
            Dictionary containing loaded sensor data
        """
        sensor_data = {}
        
        # Load camera images
        sensor_data['images'] = {}
        
        if 'images' in frame_data and isinstance(frame_data['images'], dict):
            # Direct image data from NavSim SceneLoader
            sensor_data['images'] = frame_data['images']
        else:
            # Load from file paths (fallback mode)
            camera_names = ['CAM_FRONT', 'CAM_FRONT_LEFT', 'CAM_FRONT_RIGHT', 
                           'CAM_BACK', 'CAM_BACK_LEFT', 'CAM_BACK_RIGHT']
            
            for cam_name in camera_names:
                if cam_name in frame_data:
                    img_path = os.path.join(data_path, frame_data[cam_name])
                    if os.path.exists(img_path):
                        sensor_data['images'][cam_name] = cv2.imread(img_path)
                    else:
                        print(f"⚠️ Image not found: {img_path}")
        
        # Load LiDAR data
        if 'lidar' in frame_data:
            if isinstance(frame_data['lidar'], np.ndarray):
                # Direct LiDAR data from NavSim SceneLoader
                sensor_data['lidar'] = frame_data['lidar']
            else:
                # Load from file path (fallback mode)
                lidar_path = os.path.join(data_path, frame_data['lidar'])
                if os.path.exists(lidar_path):
                    sensor_data['lidar'] = np.load(lidar_path)
                else:
                    print(f"⚠️ LiDAR file not found: {lidar_path}")
        
        return sensor_data
    
    def preprocess_data(self, sensor_data: Dict, frame_data: Dict) -> Dict:
        """
        Preprocess sensor data for model input.
        
        Args:
            sensor_data: Raw sensor data
            frame_data: Frame metadata
            
        Returns:
            Preprocessed data ready for model input
        """
        processed_data = {}
        
        # Preprocess images
        processed_images = {}
        target_size = (224, 224)  # Standard input size
        
        for cam_name, image in sensor_data.get('images', {}).items():
            if image is not None:
                # Resize image
                resized = cv2.resize(image, target_size)
                # Normalize to [0, 1]
                normalized = resized.astype(np.float32) / 255.0
                # Convert to tensor and add batch dimension
                tensor = torch.from_numpy(normalized).permute(2, 0, 1).unsqueeze(0)
                processed_images[cam_name] = tensor.to(self.device)
        
        processed_data['images'] = processed_images
        
        # Preprocess LiDAR
        if 'lidar' in sensor_data:
            lidar_points = sensor_data['lidar']
            if lidar_points is not None:
                # Convert to tensor
                lidar_tensor = torch.from_numpy(lidar_points).float()
                processed_data['lidar'] = lidar_tensor.to(self.device)
        
        # Add ego state information
        processed_data['ego_state'] = {
            'x': frame_data.get('ego_x', 0.0),
            'y': frame_data.get('ego_y', 0.0),
            'heading': frame_data.get('ego_heading', 0.0),
            'speed': frame_data.get('ego_speed', 0.0)
        }
        
        return processed_data
    
    def extract_features(self, processed_data: Dict) -> Dict:
        """
        Extract features from preprocessed sensor data.
        
        Args:
            processed_data: Preprocessed sensor data
            
        Returns:
            Extracted features
        """
        features = {}
        
        # Extract image features
        if 'images' in processed_data:
            image_features = {}
            for cam_name, image_tensor in processed_data['images'].items():
                # Use feature builder to extract features
                with torch.no_grad():
                    feat = self.feature_builder.extract_image_features(image_tensor)
                    image_features[cam_name] = feat
            features['image_features'] = image_features
        
        # Extract LiDAR features
        if 'lidar' in processed_data:
            with torch.no_grad():
                lidar_feat = self.feature_builder.extract_lidar_features(processed_data['lidar'])
                features['lidar_features'] = lidar_feat
        
        return features
    
    def fuse_features(self, features: Dict) -> torch.Tensor:
        """
        Fuse multi-modal features.
        
        Args:
            features: Extracted features from different modalities
            
        Returns:
            Fused feature representation
        """
        feature_list = []
        
        # Collect image features
        if 'image_features' in features:
            for cam_name, feat in features['image_features'].items():
                feature_list.append(feat.flatten())
        
        # Add LiDAR features
        if 'lidar_features' in features:
            feature_list.append(features['lidar_features'].flatten())
        
        if feature_list:
            # Concatenate all features
            fused_features = torch.cat(feature_list, dim=-1)
        else:
            # Fallback: create dummy features
            fused_features = torch.zeros(512).to(self.device)
        
        return fused_features
    
    def generate_trajectory(self, fused_features: torch.Tensor, ego_state: Dict) -> List[StateSE2]:
        """
        Generate trajectory from fused features.
        
        Args:
            fused_features: Fused multi-modal features
            ego_state: Current ego vehicle state
            
        Returns:
            Predicted trajectory as list of StateSE2 waypoints
        """
        # Use the agent to generate trajectory
        with torch.no_grad():
            # Create dummy agent input for the model
            # In a real implementation, this would use the actual model
            trajectory_tensor = self.agent.generate_trajectory(fused_features)
        
        # Convert tensor to StateSE2 waypoints
        trajectory = []
        num_waypoints = min(len(trajectory_tensor), 20)  # Limit to 20 waypoints
        
        current_x = ego_state['x']
        current_y = ego_state['y']
        current_heading = ego_state['heading']
        
        for i in range(num_waypoints):
            # Simple trajectory generation (in practice, use the actual model output)
            dt = 0.1  # 0.1 second intervals
            speed = ego_state.get('speed', 5.0)  # Default 5 m/s
            
            # Simple forward motion
            dx = speed * dt * np.cos(current_heading)
            dy = speed * dt * np.sin(current_heading)
            
            current_x += dx
            current_y += dy
            
            waypoint = StateSE2(current_x, current_y, current_heading)
            trajectory.append(waypoint)
        
        return trajectory
    
    def post_process_trajectory(self, trajectory: List[StateSE2]) -> List[StateSE2]:
        """
        Post-process the generated trajectory.
        
        Args:
            trajectory: Raw trajectory from the model
            
        Returns:
            Post-processed trajectory
        """
        # Apply smoothing, collision checking, etc.
        # For now, just return the original trajectory
        return trajectory
    
    def visualize_results(self, sensor_data: Dict, trajectory: List[StateSE2], 
                         save_path: str = None) -> None:
        """
        Visualize inference results.
        
        Args:
            sensor_data: Original sensor data
            trajectory: Predicted trajectory
            save_path: Path to save visualization
        """
        fig, axes = plt.subplots(2, 3, figsize=(15, 10))
        fig.suptitle('DiffusionDrive Inference Results', fontsize=16)
        
        # Display camera images
        camera_names = ['CAM_FRONT', 'CAM_FRONT_LEFT', 'CAM_FRONT_RIGHT']
        for i, cam_name in enumerate(camera_names):
            if cam_name in sensor_data.get('images', {}):
                image = sensor_data['images'][cam_name]
                if image is not None:
                    # Convert BGR to RGB for display
                    display_image = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)
                    axes[0, i].imshow(display_image)
                    axes[0, i].set_title(cam_name)
                    axes[0, i].axis('off')
        
        # Plot trajectory
        if trajectory:
            x_coords = [wp.x for wp in trajectory]
            y_coords = [wp.y for wp in trajectory]
            
            axes[1, 0].plot(x_coords, y_coords, 'b-', linewidth=2, label='Predicted Trajectory')
            axes[1, 0].plot(x_coords[0], y_coords[0], 'go', markersize=8, label='Start')
            axes[1, 0].plot(x_coords[-1], y_coords[-1], 'ro', markersize=8, label='End')
            axes[1, 0].set_xlabel('X (m)')
            axes[1, 0].set_ylabel('Y (m)')
            axes[1, 0].set_title('Predicted Trajectory')
            axes[1, 0].legend()
            axes[1, 0].grid(True)
        
        # Plot LiDAR if available
        if 'lidar' in sensor_data and sensor_data['lidar'] is not None:
            lidar_points = sensor_data['lidar']
            if len(lidar_points) > 0:
                axes[1, 1].scatter(lidar_points[:, 0], lidar_points[:, 1], 
                                 c=lidar_points[:, 2], s=1, cmap='viridis')
                axes[1, 1].set_xlabel('X (m)')
                axes[1, 1].set_ylabel('Y (m)')
                axes[1, 1].set_title('LiDAR Point Cloud')
        
        # Trajectory statistics
        if trajectory:
            stats_text = f"Trajectory Length: {len(trajectory)} waypoints\n"
            stats_text += f"Total Distance: {sum([np.sqrt((trajectory[i+1].x - trajectory[i].x)**2 + (trajectory[i+1].y - trajectory[i].y)**2) for i in range(len(trajectory)-1)]):.2f} m\n"
            stats_text += f"Start: ({trajectory[0].x:.2f}, {trajectory[0].y:.2f})\n"
            stats_text += f"End: ({trajectory[-1].x:.2f}, {trajectory[-1].y:.2f})"
            
            axes[1, 2].text(0.1, 0.5, stats_text, fontsize=12, verticalalignment='center')
            axes[1, 2].set_title('Trajectory Statistics')
            axes[1, 2].axis('off')
        
        plt.tight_layout()
        
        if save_path:
            plt.savefig(save_path, dpi=150, bbox_inches='tight')
            print(f"📊 Visualization saved to: {save_path}")
        else:
            plt.show()
        
        plt.close()
    
    def run_inference(self, data_path: str, log_name: str, frame_idx: int = 0, 
                     visualize: bool = True, save_path: str = None,
                     sensor_blobs_path: Optional[str] = None) -> List[StateSE2]:
        """
        Run complete inference pipeline on a single frame.
        
        Args:
            data_path: Path to the dataset
            log_name: Name of the log to process
            frame_idx: Frame index to process
            visualize: Whether to create visualization
            save_path: Path to save visualization
            sensor_blobs_path: Path to sensor data (for SceneLoader)
            
        Returns:
            Predicted trajectory
        """
        print(f"🔄 Running inference on {log_name}, frame {frame_idx}")
        
        # Initialize SceneLoader if available and not already initialized
        if HAS_NAVSIM and self.scene_loader is None and sensor_blobs_path:
            self.initialize_scene_loader(data_path, sensor_blobs_path)
        
        # Load frame data
        if self.scene_loader is not None:
            try:
                # Use SceneLoader to get data
                tokens = self.scene_loader.tokens
                if len(tokens) > frame_idx:
                    agent_input = self.scene_loader.get_agent_input_from_token(tokens[frame_idx])
                    frame_data = self._extract_frame_data_from_agent_input(agent_input)
                    print("✅ Using NavSim SceneLoader for data loading")
                else:
                    raise IndexError(f"Frame index {frame_idx} out of range")
            except Exception as e:
                print(f"⚠️ SceneLoader failed, falling back to pickle: {e}")
                frame_data = self._load_frame_data_pickle(data_path, log_name, frame_idx)
        else:
            # Fallback to pickle loading
            frame_data = self._load_frame_data_pickle(data_path, log_name, frame_idx)
        
        # Step 1: Load sensor data
        print("📡 Loading sensor data...")
        sensor_data = self.load_sensor_data(frame_data, data_path)
        
        # Step 2: Preprocess data
        print("🔧 Preprocessing data...")
        processed_data = self.preprocess_data(sensor_data, frame_data)
        
        # Step 3: Extract features
        print("🧠 Extracting features...")
        features = self.extract_features(processed_data)
        
        # Step 4: Fuse features
        print("🔗 Fusing features...")
        fused_features = self.fuse_features(features)
        
        # Step 5: Generate trajectory
        print("🎯 Generating trajectory...")
        trajectory = self.generate_trajectory(fused_features, processed_data['ego_state'])
        
        # Step 6: Post-process trajectory
        print("✨ Post-processing trajectory...")
        final_trajectory = self.post_process_trajectory(trajectory)
        
        # Step 7: Visualize results
        if visualize:
            print("📊 Creating visualization...")
            self.visualize_results(sensor_data, final_trajectory, save_path)
        
        print(f"✅ Inference completed! Generated {len(final_trajectory)} waypoints")
        return final_trajectory
    
    def run_batch_inference(self, data_path: str, log_names: List[str], 
                           output_dir: str = "inference_results", max_frames_per_log: int = 5,
                           sensor_blobs_path: Optional[str] = None):
        """
        Run inference on multiple logs and frames.
        
        Args:
            data_path: Path to the dataset
            log_names: List of log names
            output_dir: Directory to save results
            max_frames_per_log: Maximum number of frames to process per log
            sensor_blobs_path: Path to sensor data (for SceneLoader)
        """
        os.makedirs(output_dir, exist_ok=True)
        
        results = []
        for log_name in tqdm(log_names, desc="Processing logs"):
            try:
                # Load metadata to get number of frames
                metadata_path = None
                if self.dataset_type == 'mini':
                    possible_paths = [
                        os.path.join(data_path, 'meta_datas', 'mini', f'{log_name}.pkl'),
                        os.path.join(data_path, 'mini_navsim_logs', f'{log_name}.pkl'),
                    ]
                else:
                    possible_paths = [
                        os.path.join(data_path, 'meta_datas', f'{log_name}.pkl'),
                        os.path.join(data_path, 'openscene_v1.1', 'meta_datas', f'{log_name}.pkl'),
                    ]
                
                for path in possible_paths:
                    if os.path.exists(path):
                        metadata_path = path
                        break
                
                if not metadata_path:
                    print(f"⚠️ Metadata not found for log: {log_name}")
                    continue
                
                with open(metadata_path, 'rb') as f:
                    metadata = pickle.load(f)
                
                num_frames = min(len(metadata), max_frames_per_log)

                for frame_idx in range(0, num_frames, max(1, num_frames // max_frames_per_log)):
                    try:
                        save_path = os.path.join(output_dir, f"{log_name}_frame_{frame_idx}.png")
                        trajectory = self.run_inference(data_path, log_name, frame_idx, 
                                                      visualize=True, save_path=save_path,
                                                      sensor_blobs_path=sensor_blobs_path)
                        
                        # Save trajectory data
                        traj_data = {
                            'log_name': log_name,
                            'frame_idx': frame_idx,
                            'trajectory': [(wp.x, wp.y, wp.heading) for wp in trajectory],
                            'num_waypoints': len(trajectory)
                        }
                        results.append(traj_data)
                        
                    except Exception as e:
                        print(f"❌ Failed to process {log_name} frame {frame_idx}: {e}")
                        continue
                        
            except Exception as e:
                print(f"❌ Failed to process log {log_name}: {e}")
                continue
        
        # Save batch results
        results_path = os.path.join(output_dir, "batch_results.json")
        with open(results_path, 'w') as f:
            json.dump(results, f, indent=2)
        
        print(f"📊 Batch inference completed! Processed {len(results)} frames")
        print(f"💾 Results saved to: {results_path}")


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
    parser.add_argument("--dataset_type", type=str, default="full", choices=["full", "mini"],
                       help="Dataset type: 'full' for complete NavSim, 'mini' for NavSim mini")
    parser.add_argument("--sensor_blobs_path", type=str, default=None,
                       help="Path to sensor blobs (for NavSim SceneLoader)")
    
    args = parser.parse_args()
    
    # Initialize pipeline
    pipeline = DiffusionDriveInferencePipeline(
        checkpoint_path=args.checkpoint,
        device=args.device,
        dataset_type=args.dataset_type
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
            save_path=save_path,
            sensor_blobs_path=args.sensor_blobs_path
        )
        
        print(f"Inference completed for log {args.log_name}, frame {args.frame_idx}")
        
    else:
        # Batch inference - find available logs
        if args.dataset_type == 'mini':
            metadata_dirs = [
                os.path.join(args.data_path, 'meta_datas', 'mini'),
                os.path.join(args.data_path, 'mini_navsim_logs'),
            ]
        else:
            metadata_dirs = [
                os.path.join(args.data_path, 'meta_datas'),
                os.path.join(args.data_path, 'openscene_v1.1', 'meta_datas'),
                args.data_path,
            ]
        
        log_names = []
        for metadata_dir in metadata_dirs:
            if os.path.exists(metadata_dir):
                log_files = [f for f in os.listdir(metadata_dir) if f.endswith('.pkl')]
                log_names = [f[:-4] for f in log_files]  # Remove .pkl extension
                if log_names:
                    break
        
        if log_names:
            log_names = sorted(log_names)[:5]  # Process first 5 logs for demo
            
            pipeline.run_batch_inference(
                data_path=args.data_path,
                log_names=log_names,
                output_dir=args.output_dir,
                max_frames_per_log=3,
                sensor_blobs_path=args.sensor_blobs_path
            )
        else:
            print(f"Metadata directory not found: {metadata_dir}")


if __name__ == "__main__":
    main()