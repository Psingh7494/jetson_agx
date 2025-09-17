#!/usr/bin/env python3
"""
Dual Sensor Video Generator
Creates videos from captured Intel RealSense D435 and Velodyne HDL32E data

This script creates:
1. LiDAR Point Cloud Video: Each scan becomes a frame showing 3D point cloud
2. RealSense Depth Video: Sequential frames from depth camera
3. RealSense Color Video: Sequential frames from color camera
4. Combined Videos: Side-by-side or overlay presentations

Features:
- Configurable video parameters (fps, resolution, codec)
- Multiple visualization modes for LiDAR data
- Automatic frame synchronization
- Progress tracking and status updates
- Optimized for Jetson AGX Xavier

Requirements:
- opencv-python
- matplotlib
- numpy
- pandas
- ffmpeg (system dependency)

Usage:
    python create_sensor_videos.py --input dual_sensor_data/session_folder --output videos/
"""

import os
import sys
import argparse
import json
import glob
import cv2
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use('Agg')  # Non-interactive backend for Jetson
import matplotlib.pyplot as plt
from mpl_toolkits.mplot3d import Axes3D
import time
from datetime import datetime
import threading
from queue import Queue
import gc

class DualSensorVideoGenerator:
    """
    Generate videos from dual sensor recording data.
    """
    
    def __init__(self, input_folder, output_folder, fps=10, resolution=(1920, 1080)):
        self.input_folder = input_folder
        self.output_folder = output_folder
        self.fps = fps
        self.resolution = resolution
        
        # Video settings
        self.fourcc = cv2.VideoWriter_fourcc(*'mp4v')
        
        # Data paths
        self.realsense_folder = os.path.join(input_folder, "realsense")
        self.velodyne_folder = os.path.join(input_folder, "velodyne")
        self.individual_scans_folder = os.path.join(self.velodyne_folder, "individual_scans")
        
        # Session info
        self.session_info = self.load_session_info()
        
        # Create output directory
        if not os.path.exists(output_folder):
            os.makedirs(output_folder)
        
        print(f"🎬 Dual Sensor Video Generator")
        print(f"Input folder: {input_folder}")
        print(f"Output folder: {output_folder}")
        print(f"Video settings: {fps} FPS, {resolution[0]}x{resolution[1]}")
        print(f"Session info loaded: {self.session_info is not None}")
    
    def load_session_info(self):
        """Load session summary for metadata"""
        summary_path = os.path.join(self.input_folder, "session_summary.json")
        if os.path.exists(summary_path):
            with open(summary_path, 'r') as f:
                return json.load(f)
        return None
    
    def get_lidar_scan_files(self):
        """Get all LiDAR batch CSV files and extract individual scans from them"""
        # Try new format first (files directly in velodyne folder)
        batch_pattern = os.path.join(self.velodyne_folder, "velodyne_batch_*.csv")
        batch_files = sorted(glob.glob(batch_pattern))
        
        # If no files found, try old format (files in batches subfolder)
        if not batch_files:
            velodyne_batches_folder = os.path.join(self.velodyne_folder, "batches")
            if os.path.exists(velodyne_batches_folder):
                batch_pattern = os.path.join(velodyne_batches_folder, "velodyne_batch_*_scans.csv")
                batch_files = sorted(glob.glob(batch_pattern))
        
        if not batch_files:
            print("⚠ No Velodyne batch CSV files found")
            return []
        
        # Sort batch files by batch number
        def extract_batch_number(filename):
            basename = os.path.basename(filename)
            # Extract number from "velodyne_batch_001_scans.csv"
            try:
                return int(basename.split('_')[2])
            except:
                return 0
        
        batch_files.sort(key=extract_batch_number)
        
        # Extract scan information from batch files
        scan_info_list = []
        
        for batch_file in batch_files:
            try:
                # Read the batch CSV
                df = pd.read_csv(batch_file)
                
                if 'scan_in_batch' not in df.columns or 'global_scan_id' not in df.columns:
                    print(f"⚠ Batch file {batch_file} missing scan identifier columns")
                    continue
                
                # Get unique scans in this batch
                unique_scans = df['scan_in_batch'].unique()
                
                for scan_in_batch in sorted(unique_scans):
                    # Get global scan ID for this scan
                    scan_data = df[df['scan_in_batch'] == scan_in_batch]
                    if len(scan_data) > 0:
                        global_scan_id = scan_data['global_scan_id'].iloc[0]
                        
                        scan_info = {
                            'batch_file': batch_file,
                            'scan_in_batch': scan_in_batch,
                            'global_scan_id': global_scan_id,
                            'point_count': len(scan_data)
                        }
                        scan_info_list.append(scan_info)
            
            except Exception as e:
                print(f"⚠ Error reading batch file {batch_file}: {e}")
                continue
        
        # Sort by global scan ID
        scan_info_list.sort(key=lambda x: x['global_scan_id'])
        
        print(f"📊 Found {len(scan_info_list)} individual scans across {len(batch_files)} batch files")
        return scan_info_list
    
    def get_realsense_frame_files(self):
        """Get RealSense frame files in order"""
        color_folder = os.path.join(self.realsense_folder, "color")
        depth_folder = os.path.join(self.realsense_folder, "depth")
        
        if not os.path.exists(color_folder) or not os.path.exists(depth_folder):
            print("⚠ RealSense folders not found")
            return [], []
        
        # Get color frames
        color_pattern = os.path.join(color_folder, "frame_*.png")
        color_files = glob.glob(color_pattern)
        color_files.sort()
        
        # Get depth frames
        depth_pattern = os.path.join(depth_folder, "frame_*.png")
        depth_files = glob.glob(depth_pattern)
        depth_files.sort()
        
        print(f"📷 Found {len(color_files)} color frames, {len(depth_files)} depth frames")
        return color_files, depth_files
    
    def create_lidar_point_cloud_frame(self, scan_info, frame_size=(1920, 1080)):
        """Create a single frame from LiDAR scan data using scan info"""
        try:
            # Load the batch CSV file
            df = pd.read_csv(scan_info['batch_file'])
            
            # Filter to get only this specific scan
            scan_df = df[df['scan_in_batch'] == scan_info['scan_in_batch']]
            
            if len(scan_df) == 0:
                return np.zeros((frame_size[1], frame_size[0], 3), dtype=np.uint8)
            
            # Create 3D plot
            fig = plt.figure(figsize=(frame_size[0]/100, frame_size[1]/100), dpi=100)
            ax = fig.add_subplot(111, projection='3d')
            
            # Sample points if too many (for performance)
            if len(scan_df) > 50000:
                scan_df_sampled = scan_df.sample(n=50000)
            else:
                scan_df_sampled = scan_df
            
            # Create scatter plot colored by intensity
            scatter = ax.scatter(scan_df_sampled['x'], scan_df_sampled['y'], scan_df_sampled['z'], 
                               c=scan_df_sampled['intensity'], cmap='viridis', 
                               s=0.5, alpha=0.6)
            
            # Set labels and title
            ax.set_xlabel('X (m)')
            ax.set_ylabel('Y (m)')
            ax.set_zlabel('Z (m)')
            
            # Get batch and scan info
            batch_file = os.path.basename(scan_info['batch_file'])
            batch_num = batch_file.split('_')[2]
            
            ax.set_title(f'LiDAR Scan {scan_info["global_scan_id"]} (Batch {batch_num}, Scan {scan_info["scan_in_batch"]}) - {len(scan_df):,} points', 
                        fontsize=14, pad=20)
            
            # Set consistent view limits
            ax.set_xlim([-50, 50])
            ax.set_ylim([-50, 50])
            ax.set_zlim([-10, 30])
            
            # Set viewing angle
            ax.view_init(elev=20, azim=45)
            
            # Add colorbar
            plt.colorbar(scatter, ax=ax, shrink=0.5, aspect=30, label='Intensity')
            
            # Convert to image
            fig.canvas.draw()
            img_array = np.frombuffer(fig.canvas.tostring_rgb(), dtype=np.uint8)
            img_array = img_array.reshape(fig.canvas.get_width_height()[::-1] + (3,))
            
            # Convert RGB to BGR for OpenCV
            img_bgr = cv2.cvtColor(img_array, cv2.COLOR_RGB2BGR)
            
            # Resize if needed
            if img_bgr.shape[:2] != (frame_size[1], frame_size[0]):
                img_bgr = cv2.resize(img_bgr, frame_size)
            
            plt.close(fig)
            gc.collect()
            
            return img_bgr
            
        except Exception as e:
            print(f"⚠ Error creating LiDAR frame from {scan_info}: {e}")
            # Return black frame on error
            return np.zeros((frame_size[1], frame_size[0], 3), dtype=np.uint8)
    
    def create_lidar_video(self, output_path="lidar_scans.mp4"):
        """Create video from LiDAR scan sequence"""
        print(f"\n🎥 Creating LiDAR point cloud video...")
        
        scan_files = self.get_lidar_scan_files()
        if not scan_files:
            print("❌ No LiDAR scan files found")
            return False
        
        output_full_path = os.path.join(self.output_folder, output_path)
        
        # Initialize video writer
        writer = cv2.VideoWriter(output_full_path, self.fourcc, self.fps, self.resolution)
        
        if not writer.isOpened():
            print(f"❌ Failed to open video writer for {output_full_path}")
            return False
        
        print(f"📝 Processing {len(scan_files)} LiDAR scans...")
        start_time = time.time()
        
        for i, scan_info in enumerate(scan_files):
            # Create frame from scan
            frame = self.create_lidar_point_cloud_frame(scan_info, self.resolution)
            
            # Write frame
            writer.write(frame)
            
            # Progress update
            if (i + 1) % 10 == 0 or i == len(scan_files) - 1:
                elapsed = time.time() - start_time
                progress = (i + 1) / len(scan_files) * 100
                eta = elapsed / (i + 1) * (len(scan_files) - i - 1)
                print(f"   Progress: {progress:.1f}% ({i+1}/{len(scan_files)}) - ETA: {eta:.1f}s")
        
        writer.release()
        
        total_time = time.time() - start_time
        print(f"✅ LiDAR video created: {output_path}")
        print(f"   Frames: {len(scan_files)}, Duration: {len(scan_files)/self.fps:.1f}s, Processing time: {total_time:.1f}s")
        
        return True
    
    def create_realsense_video(self, video_type="depth", output_path=None):
        """Create video from RealSense frame sequence"""
        if output_path is None:
            output_path = f"realsense_{video_type}.mp4"
        
        print(f"\n📹 Creating RealSense {video_type} video...")
        
        color_files, depth_files = self.get_realsense_frame_files()
        
        if video_type == "color":
            frame_files = color_files
        elif video_type == "depth":
            frame_files = depth_files
        else:
            print(f"❌ Unknown video type: {video_type}")
            return False
        
        if not frame_files:
            print(f"❌ No {video_type} frames found")
            return False
        
        output_full_path = os.path.join(self.output_folder, output_path)
        
        # Read first frame to get dimensions
        first_frame = cv2.imread(frame_files[0])
        if first_frame is None:
            print(f"❌ Could not read first frame: {frame_files[0]}")
            return False
        
        frame_height, frame_width = first_frame.shape[:2]
        
        # Initialize video writer
        writer = cv2.VideoWriter(output_full_path, self.fourcc, self.fps, (frame_width, frame_height))
        
        if not writer.isOpened():
            print(f"❌ Failed to open video writer for {output_full_path}")
            return False
        
        print(f"📝 Processing {len(frame_files)} {video_type} frames...")
        start_time = time.time()
        
        for i, frame_file in enumerate(frame_files):
            # Read frame
            frame = cv2.imread(frame_file)
            if frame is None:
                print(f"⚠ Could not read frame: {frame_file}")
                continue
            
            # Write frame
            writer.write(frame)
            
            # Progress update
            if (i + 1) % 100 == 0 or i == len(frame_files) - 1:
                elapsed = time.time() - start_time
                progress = (i + 1) / len(frame_files) * 100
                eta = elapsed / (i + 1) * (len(frame_files) - i - 1)
                print(f"   Progress: {progress:.1f}% ({i+1}/{len(frame_files)}) - ETA: {eta:.1f}s")
        
        writer.release()
        
        total_time = time.time() - start_time
        print(f"✅ RealSense {video_type} video created: {output_path}")
        print(f"   Frames: {len(frame_files)}, Duration: {len(frame_files)/self.fps:.1f}s, Processing time: {total_time:.1f}s")
        
        return True
    
    def create_combined_video(self, output_path="combined_sensors.mp4"):
        """Create side-by-side video combining LiDAR and RealSense data"""
        print(f"\n🎬 Creating combined sensor video...")
        
        scan_files = self.get_lidar_scan_files()
        color_files, depth_files = self.get_realsense_frame_files()
        
        if not scan_files:
            print("❌ No LiDAR scan files found")
            return False
        
        if not depth_files:
            print("❌ No RealSense depth frames found")
            return False
        
        # Determine frame count (use minimum of both sensors)
        min_frames = min(len(scan_files), len(depth_files))
        print(f"📝 Creating combined video with {min_frames} frames")
        
        # Calculate frame dimensions (side by side)
        lidar_width, lidar_height = self.resolution
        
        # Read first depth frame to get dimensions
        first_depth = cv2.imread(depth_files[0])
        if first_depth is None:
            print("❌ Could not read first depth frame")
            return False
        
        depth_height, depth_width = first_depth.shape[:2]
        
        # Calculate combined dimensions
        combined_width = lidar_width + depth_width
        combined_height = max(lidar_height, depth_height)
        
        output_full_path = os.path.join(self.output_folder, output_path)
        writer = cv2.VideoWriter(output_full_path, self.fourcc, self.fps, (combined_width, combined_height))
        
        if not writer.isOpened():
            print(f"❌ Failed to open video writer for {output_full_path}")
            return False
        
        print(f"📝 Processing {min_frames} combined frames...")
        start_time = time.time()
        
        for i in range(min_frames):
            # Create LiDAR frame
            lidar_frame = self.create_lidar_point_cloud_frame(scan_files[i], (lidar_width, lidar_height))
            
            # Read depth frame
            depth_frame = cv2.imread(depth_files[i])
            if depth_frame is None:
                continue
            
            # Resize depth frame to match height
            if depth_frame.shape[0] != combined_height:
                depth_frame = cv2.resize(depth_frame, (depth_width, combined_height))
            
            # Resize LiDAR frame to match height
            if lidar_frame.shape[0] != combined_height:
                lidar_frame = cv2.resize(lidar_frame, (lidar_width, combined_height))
            
            # Combine frames side by side
            combined_frame = np.hstack([lidar_frame, depth_frame])
            
            # Add labels
            cv2.putText(combined_frame, f"LiDAR Scan {i+1}", (10, 30), 
                       cv2.FONT_HERSHEY_SIMPLEX, 1, (255, 255, 255), 2)
            cv2.putText(combined_frame, f"RealSense Depth {i+1}", (lidar_width + 10, 30), 
                       cv2.FONT_HERSHEY_SIMPLEX, 1, (255, 255, 255), 2)
            
            writer.write(combined_frame)
            
            # Progress update
            if (i + 1) % 10 == 0 or i == min_frames - 1:
                elapsed = time.time() - start_time
                progress = (i + 1) / min_frames * 100
                eta = elapsed / (i + 1) * (min_frames - i - 1)
                print(f"   Progress: {progress:.1f}% ({i+1}/{min_frames}) - ETA: {eta:.1f}s")
        
        writer.release()
        
        total_time = time.time() - start_time
        print(f"✅ Combined video created: {output_path}")
        print(f"   Frames: {min_frames}, Duration: {min_frames/self.fps:.1f}s, Processing time: {total_time:.1f}s")
        
        return True
    
    def create_lidar_top_down_video(self, output_path="lidar_topdown.mp4"):
        """Create top-down view video of LiDAR scans"""
        print(f"\n🗺️ Creating LiDAR top-down view video...")
        
        scan_files = self.get_lidar_scan_files()
        if not scan_files:
            print("❌ No LiDAR scan files found")
            return False
        
        output_full_path = os.path.join(self.output_folder, output_path)
        writer = cv2.VideoWriter(output_full_path, self.fourcc, self.fps, self.resolution)
        
        if not writer.isOpened():
            print(f"❌ Failed to open video writer for {output_full_path}")
            return False
        
        print(f"📝 Processing {len(scan_files)} LiDAR scans for top-down view...")
        start_time = time.time()
        
        for i, scan_info in enumerate(scan_files):
            frame = self.create_lidar_topdown_frame(scan_info, self.resolution)
            writer.write(frame)
            
            if (i + 1) % 10 == 0 or i == len(scan_files) - 1:
                elapsed = time.time() - start_time
                progress = (i + 1) / len(scan_files) * 100
                eta = elapsed / (i + 1) * (len(scan_files) - i - 1)
                print(f"   Progress: {progress:.1f}% ({i+1}/{len(scan_files)}) - ETA: {eta:.1f}s")
        
        writer.release()
        
        total_time = time.time() - start_time
        print(f"✅ LiDAR top-down video created: {output_path}")
        print(f"   Frames: {len(scan_files)}, Duration: {len(scan_files)/self.fps:.1f}s, Processing time: {total_time:.1f}s")
        
        return True
    
    def create_lidar_topdown_frame(self, scan_info, frame_size=(1920, 1080)):
        """Create top-down view frame from LiDAR scan using scan info"""
        try:
            # Load the batch CSV file
            df = pd.read_csv(scan_info['batch_file'])
            
            # Filter to get only this specific scan
            scan_df = df[df['scan_in_batch'] == scan_info['scan_in_batch']]
            
            if len(scan_df) == 0:
                return np.zeros((frame_size[1], frame_size[0], 3), dtype=np.uint8)
            
            # Create 2D plot (top-down view)
            fig = plt.figure(figsize=(frame_size[0]/100, frame_size[1]/100), dpi=100)
            ax = fig.add_subplot(111)
            
            # Sample points if too many
            if len(scan_df) > 30000:
                scan_df_sampled = scan_df.sample(n=30000)
            else:
                scan_df_sampled = scan_df
            
            # Create scatter plot (X vs Y, colored by Z height)
            scatter = ax.scatter(scan_df_sampled['x'], scan_df_sampled['y'], 
                               c=scan_df_sampled['z'], cmap='terrain', 
                               s=1, alpha=0.7)
            
            # Set labels and title
            ax.set_xlabel('X (m)')
            ax.set_ylabel('Y (m)')
            
            # Get batch and scan info
            batch_file = os.path.basename(scan_info['batch_file'])
            batch_num = batch_file.split('_')[2]
            
            ax.set_title(f'LiDAR Top-Down View - Scan {scan_info["global_scan_id"]} (Batch {batch_num}, Scan {scan_info["scan_in_batch"]}) - {len(scan_df):,} points', 
                        fontsize=14, pad=20)
            
            # Set consistent limits
            ax.set_xlim([-50, 50])
            ax.set_ylim([-50, 50])
            ax.set_aspect('equal')
            
            # Add colorbar for height
            plt.colorbar(scatter, ax=ax, label='Height Z (m)')
            
            # Add grid
            ax.grid(True, alpha=0.3)
            
            # Convert to image
            fig.canvas.draw()
            img_array = np.frombuffer(fig.canvas.tostring_rgb(), dtype=np.uint8)
            img_array = img_array.reshape(fig.canvas.get_width_height()[::-1] + (3,))
            
            # Convert RGB to BGR for OpenCV
            img_bgr = cv2.cvtColor(img_array, cv2.COLOR_RGB2BGR)
            
            # Resize if needed
            if img_bgr.shape[:2] != (frame_size[1], frame_size[0]):
                img_bgr = cv2.resize(img_bgr, frame_size)
            
            plt.close(fig)
            gc.collect()
            
            return img_bgr
            
        except Exception as e:
            print(f"⚠ Error creating top-down frame from {scan_info}: {e}")
            return np.zeros((frame_size[1], frame_size[0], 3), dtype=np.uint8)
    
    def generate_video_summary(self):
        """Generate a summary of created videos"""
        summary_path = os.path.join(self.output_folder, "video_summary.json")
        
        video_files = glob.glob(os.path.join(self.output_folder, "*.mp4"))
        
        summary = {
            'generation_time': datetime.now().isoformat(),
            'input_folder': self.input_folder,
            'output_folder': self.output_folder,
            'video_settings': {
                'fps': self.fps,
                'resolution': self.resolution,
                'codec': 'mp4v'
            },
            'session_info': self.session_info,
            'generated_videos': []
        }
        
        for video_file in video_files:
            video_name = os.path.basename(video_file)
            file_size = os.path.getsize(video_file)
            
            summary['generated_videos'].append({
                'filename': video_name,
                'path': video_file,
                'size_mb': round(file_size / (1024 * 1024), 2)
            })
        
        with open(summary_path, 'w') as f:
            json.dump(summary, f, indent=4)
        
        print(f"📄 Video summary saved: video_summary.json")
        return summary

def main():
    """Main function with command-line interface"""
    parser = argparse.ArgumentParser(
        description='Create videos from dual sensor recording data',
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""
Video Types:
  lidar           - 3D point cloud visualization
  lidar-topdown   - Top-down 2D view of LiDAR scans
  realsense-depth - Depth camera video
  realsense-color - Color camera video
  combined        - Side-by-side LiDAR and depth
  all             - Generate all video types

Examples:
  # Create all videos from a session
  python create_sensor_videos.py --input data/session_folder --output videos/ --type all
  
  # Create only LiDAR 3D video at 15 FPS
  python create_sensor_videos.py --input data/session_folder --type lidar --fps 15
  
  # Create combined video with custom resolution
  python create_sensor_videos.py --input data/session_folder --type combined --resolution 1280 720
        """
    )
    
    # Input arguments
    parser.add_argument('-i', '--input', type=str, required=False, default=None,
                       help='Input folder containing sensor data (auto-detects most recent if not specified)')
    
    # Optional arguments
    parser.add_argument('-o', '--output', type=str, default=None,
                       help='Output folder for videos (default: input_folder/videos)')
    
    parser.add_argument('-t', '--type', type=str, default='all',
                       choices=['lidar', 'lidar-topdown', 'realsense-depth', 'realsense-color', 'combined', 'all'],
                       help='Type of video to generate (default: all)')
    
    parser.add_argument('--fps', type=int, default=10,
                       help='Video frame rate (default: 10)')
    
    parser.add_argument('--resolution', type=int, nargs=2, default=[1920, 1080],
                       help='Video resolution as width height (default: 1920 1080)')
    
    # Parse arguments
    args = parser.parse_args()
    
    # Auto-detect input folder if not specified
    if args.input is None:
        # Look for the most recent session in dual_sensor_data
        data_folder = "dual_sensor_data"
        if os.path.exists(data_folder):
            session_folders = [
                os.path.join(data_folder, f) 
                for f in os.listdir(data_folder) 
                if os.path.isdir(os.path.join(data_folder, f)) and f.startswith('dual_sensor_recording_')
            ]
            if session_folders:
                # Sort by modification time to get the most recent
                args.input = max(session_folders, key=os.path.getmtime)
                print(f"🔍 Auto-detected input folder: {args.input}")
            else:
                print(f"❌ No recording sessions found in {data_folder}/")
                print("Expected folder names starting with 'dual_sensor_recording_'")
                return 1
        else:
            print(f"❌ No dual_sensor_data folder found in current directory")
            print("Please specify input folder with -i/--input")
            return 1
    
    # Validate input folder
    if not os.path.exists(args.input):
        print(f"❌ Input folder does not exist: {args.input}")
        return 1
    
    # Set output folder
    if args.output is None:
        args.output = os.path.join(args.input, "videos")
    
    # Validate arguments
    if args.fps <= 0 or args.fps > 60:
        print("❌ FPS must be between 1 and 60")
        return 1
    
    if args.resolution[0] <= 0 or args.resolution[1] <= 0:
        print("❌ Resolution must be positive")
        return 1
    
    # Check for required data
    realsense_folder = os.path.join(args.input, "realsense")
    velodyne_folder = os.path.join(args.input, "velodyne")
    
    has_realsense = os.path.exists(realsense_folder)
    has_velodyne = os.path.exists(velodyne_folder)
    
    if not has_realsense and not has_velodyne:
        print(f"❌ No sensor data found in {args.input}")
        print("Expected folders: realsense/ and/or velodyne/")
        return 1
    
    print(f"\n🎬 Dual Sensor Video Generator")
    print(f"{'='*50}")
    print(f"Input: {args.input}")
    print(f"Output: {args.output}")
    print(f"Video type: {args.type}")
    print(f"Settings: {args.fps} FPS, {args.resolution[0]}x{args.resolution[1]}")
    print(f"Data available: RealSense={has_realsense}, Velodyne={has_velodyne}")
    
    # Create video generator
    generator = DualSensorVideoGenerator(
        input_folder=args.input,
        output_folder=args.output,
        fps=args.fps,
        resolution=tuple(args.resolution)
    )
    
    # Generate requested videos
    success_count = 0
    total_count = 0
    
    try:
        if args.type == 'all':
            # Generate all video types
            video_types = []
            if has_velodyne:
                video_types.extend(['lidar', 'lidar-topdown'])
            if has_realsense:
                video_types.extend(['realsense-depth', 'realsense-color'])
            if has_velodyne and has_realsense:
                video_types.append('combined')
        else:
            video_types = [args.type]
        
        for video_type in video_types:
            total_count += 1
            
            if video_type == 'lidar':
                if has_velodyne and generator.create_lidar_video():
                    success_count += 1
            elif video_type == 'lidar-topdown':
                if has_velodyne and generator.create_lidar_top_down_video():
                    success_count += 1
            elif video_type == 'realsense-depth':
                if has_realsense and generator.create_realsense_video('depth'):
                    success_count += 1
            elif video_type == 'realsense-color':
                if has_realsense and generator.create_realsense_video('color'):
                    success_count += 1
            elif video_type == 'combined':
                if has_velodyne and has_realsense and generator.create_combined_video():
                    success_count += 1
        
        # Generate summary
        summary = generator.generate_video_summary()
        
        print(f"\n🎉 Video generation complete!")
        print(f"Success rate: {success_count}/{total_count}")
        print(f"Videos saved in: {args.output}")
        
        return 0 if success_count > 0 else 1
        
    except KeyboardInterrupt:
        print(f"\n⚠ Video generation interrupted by user")
        return 0
    except Exception as e:
        print(f"❌ Error during video generation: {e}")
        import traceback
        traceback.print_exc()
        return 1

if __name__ == "__main__":
    exit_code = main()
    sys.exit(exit_code)