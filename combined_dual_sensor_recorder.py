#!/usr/bin/env python3
"""
Combined Intel RealSense D435 + Velodyne HDL32E Dual Sensor Recorder
Jetson AGX Xavier Optimized - Duration-based Recording with LiDAR Scan Batching

This script simultaneously captures:
1. Intel RealSense D435: Depth + Color frames (continuous)
2. Velodyne HDL32E: Point cloud data in 5-scan batches

Features:
- Duration-based recording control
- Threaded capture for non-blocking operation
- LiDAR data saved in 5-scan CSV batches
- RealSense frames saved continuously
- Unified session management
- Jetson AGX Xavier optimizations
- System resource monitoring

Requirements:
- pyrealsense2
- velodyne-decoder
- numpy
- pandas
- opencv-python
- psutil

Usage:
    python combined_dual_sensor_recorder.py --duration 60 --output dual_data
"""

import socket
import numpy as np
import cv2
import pandas as pd
import pyrealsense2 as rs
import threading
import time
import pickle
import sys
import os
import gc
import psutil
import signal
import argparse
import json
from datetime import datetime, timedelta
from multiprocessing import cpu_count
from queue import Queue, Empty

# Import velodyne decoder
try:
    from velodyne_decoder import VelodynePacket, ScanDecoder, PacketVector
    print("✓ Velodyne decoder loaded successfully")
    VELODYNE_AVAILABLE = True
except ImportError:
    print("⚠ WARNING: velodyne-decoder not found! Velodyne capture disabled.")
    print("Install with: conda install -c conda-forge velodyne-decoder")
    VELODYNE_AVAILABLE = False

class DualSensorRecorder:
    """
    Combined Intel RealSense D435 + Velodyne HDL32E recorder for Jetson AGX Xavier.
    Records for a specified duration with LiDAR data batched in 5-scan groups.
    """
    
    def __init__(self, duration_seconds, output_folder="dual_sensor_data", 
                 scans_per_batch=5, preview_mode=True):
        
        # Recording parameters
        self.duration_seconds = duration_seconds
        self.output_folder = output_folder
        self.scans_per_batch = scans_per_batch
        self.preview_mode = preview_mode
        
        # Session management
        self.session_folder = None
        self.start_time = None
        self.end_time = None
        self.recording_active = False
        self.interrupted = False
        
        # Threading control
        self.realsense_thread = None
        self.velodyne_thread = None
        self.monitor_thread = None
        self.shutdown_event = threading.Event()
        
        # Data tracking
        self.realsense_frame_count = 0
        self.velodyne_scan_count = 0
        self.velodyne_batch_count = 0
        
        # RealSense components
        self.rs_pipeline = None
        self.rs_config = None
        self.rs_align = None
        
        # Velodyne components
        self.velodyne_decoder = None
        self.velodyne_socket = None
        self.lidar_ip = "192.168.1.201"
        self.lidar_port = 2368
        
        # Thread communication
        self.status_queue = Queue()
        
        # System monitoring
        self.initial_resources = None
        
        # Signal handlers
        signal.signal(signal.SIGINT, self.signal_handler)
        signal.signal(signal.SIGTERM, self.signal_handler)
        
        print(f"🚀 Dual Sensor Recorder - Jetson AGX Xavier")
        print(f"Duration: {duration_seconds} seconds ({duration_seconds/60:.1f} minutes)")
        print(f"LiDAR batching: {scans_per_batch} scans per batch")
        print(f"Preview mode: {'Enabled' if preview_mode else 'Disabled'}")
        print(f"Output folder: {output_folder}")
        
        # Initialize components
        self.setup_session_directory()
        self.print_system_info()
        if VELODYNE_AVAILABLE:
            self.setup_velodyne()
        self.setup_realsense()
    
    def signal_handler(self, signum, frame):
        """Handle interrupt signals for graceful shutdown"""
        print(f"\n⚠ Received interrupt signal. Initiating graceful shutdown...")
        self.interrupted = True
        self.shutdown_event.set()
    
    def setup_session_directory(self):
        """Create timestamped session directory structure"""
        if not os.path.exists(self.output_folder):
            os.makedirs(self.output_folder)
        
        timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
        session_name = f"dual_sensor_recording_{timestamp}"
        self.session_folder = os.path.join(self.output_folder, session_name)
        
        # Create main session directory
        os.makedirs(self.session_folder)
        
        # Create sensor-specific subdirectories
        os.makedirs(os.path.join(self.session_folder, "realsense"))
        os.makedirs(os.path.join(self.session_folder, "realsense", "color"))
        os.makedirs(os.path.join(self.session_folder, "realsense", "depth"))
        os.makedirs(os.path.join(self.session_folder, "realsense", "depth_raw"))
        
        if VELODYNE_AVAILABLE:
            os.makedirs(os.path.join(self.session_folder, "velodyne"))
            os.makedirs(os.path.join(self.session_folder, "velodyne", "batches"))
        
        print(f"✓ Session directory created: {self.session_folder}")
    
    def print_system_info(self):
        """Print Jetson system information"""
        print("\n🤖 Jetson AGX Xavier System Info:")
        print(f"   CPU cores: {cpu_count()}")
        memory = psutil.virtual_memory()
        print(f"   Available memory: {memory.available / (1024**3):.1f} GB")
        print(f"   Total memory: {memory.total / (1024**3):.1f} GB")
        print(f"   CPU usage: {psutil.cpu_percent(interval=1):.1f}%")
        
        # GPU info if available
        try:
            import subprocess
            result = subprocess.run(['nvidia-smi', '--query-gpu=memory.free,memory.total', 
                                   '--format=csv,noheader,nounits'], 
                                  capture_output=True, text=True, timeout=5)
            if result.returncode == 0:
                memory_info = result.stdout.strip().split(',')
                free_mem = int(memory_info[0]) / 1024
                total_mem = int(memory_info[1]) / 1024
                print(f"   GPU memory: {free_mem:.1f} GB free / {total_mem:.1f} GB total")
        except:
            print("   GPU info: Not available")
        
        # Store initial resources
        self.initial_resources = {
            'cpu_percent': psutil.cpu_percent(),
            'memory_percent': memory.percent,
            'memory_available_gb': memory.available / (1024**3)
        }
        print()
    
    def setup_realsense(self):
        """Initialize Intel RealSense D435 pipeline"""
        try:
            print("🔧 Setting up Intel RealSense D435...")
            
            self.rs_pipeline = rs.pipeline()
            self.rs_config = rs.config()
            
            # Check for RGB camera
            pipeline_wrapper = rs.pipeline_wrapper(self.rs_pipeline)
            pipeline_profile = self.rs_config.resolve(pipeline_wrapper)
            device = pipeline_profile.get_device()
            device_product_line = str(device.get_info(rs.camera_info.product_line))
            
            found_rgb = False
            for s in device.sensors:
                if s.get_info(rs.camera_info.name) == 'RGB Camera':
                    found_rgb = True
                    break
            
            if not found_rgb:
                raise RuntimeError("RealSense camera with RGB sensor required")
            
            # Configure streams (Jetson optimized)
            self.rs_config.enable_stream(rs.stream.depth, 640, 480, rs.format.z16, 30)
            if device_product_line == 'L500':
                self.rs_config.enable_stream(rs.stream.color, 960, 540, rs.format.bgr8, 30)
            else:
                self.rs_config.enable_stream(rs.stream.color, 640, 480, rs.format.bgr8, 30)
            
            # Setup alignment
            self.rs_align = rs.align(rs.stream.color)
            
            print("✓ RealSense D435 configured successfully")
            
        except Exception as e:
            print(f"✗ ERROR: RealSense setup failed: {e}")
            raise
    
    def setup_velodyne(self):
        """Initialize Velodyne HDL32E decoder"""
        if not VELODYNE_AVAILABLE:
            print("⚠ Skipping Velodyne setup - decoder not available")
            return
        
        try:
            print("🔧 Setting up Velodyne HDL32E...")
            self.velodyne_decoder = ScanDecoder()
            print("✓ Velodyne HDL32E decoder initialized")
        except Exception as e:
            print(f"✗ ERROR: Velodyne setup failed: {e}")
            raise
    
    def cleanup_velodyne(self):
        """Clean up Velodyne resources to prevent memory leaks"""
        if hasattr(self, 'velodyne_decoder') and self.velodyne_decoder is not None:
            try:
                # Explicitly delete the decoder
                del self.velodyne_decoder
                self.velodyne_decoder = None
                print("✓ Velodyne decoder cleaned up")
            except Exception as e:
                print(f"⚠ Velodyne cleanup warning: {e}")
        
        # Force garbage collection
        gc.collect()
    
    def realsense_capture_thread(self):
        """RealSense D435 capture thread - continuous frame recording"""
        try:
            print("🎥 Starting RealSense capture thread...")
            
            # Start pipeline
            profile = self.rs_pipeline.start(self.rs_config)
            
            # Configure bag recording
            bag_filename = os.path.join(self.session_folder, "realsense", f"realsense_recording_{datetime.now().strftime('%Y%m%d_%H%M%S')}.bag")
            self.rs_config.enable_record_to_file(bag_filename)
            
            frame_count = 0
            last_status_time = time.time()
            
            while self.recording_active and not self.shutdown_event.is_set():
                try:
                    # Check if recording time exceeded
                    if time.time() >= self.end_time:
                        break
                    
                    # Wait for frames with timeout
                    frames = self.rs_pipeline.wait_for_frames(timeout_ms=1000)
                    
                    # Align frames
                    aligned_frames = self.rs_align.process(frames)
                    aligned_depth_frame = aligned_frames.get_depth_frame()
                    color_frame = aligned_frames.get_color_frame()
                    
                    if not aligned_depth_frame or not color_frame:
                        continue
                    
                    # Convert to numpy arrays
                    depth_image = np.asanyarray(aligned_depth_frame.get_data())
                    color_image = np.asanyarray(color_frame.get_data())
                    
                    # Save frame data
                    self.save_realsense_frame(color_image, depth_image, aligned_depth_frame, frame_count)
                    
                    frame_count += 1
                    self.realsense_frame_count = frame_count
                    
                    # Status update every 5 seconds
                    current_time = time.time()
                    if current_time - last_status_time >= 5.0:
                        elapsed = current_time - self.start_time
                        remaining = max(0, self.end_time - current_time)
                        self.status_queue.put({
                            'type': 'realsense_status',
                            'frames': frame_count,
                            'elapsed': elapsed,
                            'remaining': remaining
                        })
                        last_status_time = current_time
                    
                    # Memory cleanup every 300 frames
                    if frame_count % 300 == 0:
                        gc.collect()
                
                except Exception as e:
                    if self.recording_active:
                        print(f"⚠ RealSense frame error: {e}")
                    break
            
            print(f"✓ RealSense capture completed: {frame_count} frames")
            
        except Exception as e:
            print(f"✗ RealSense capture thread error: {e}")
        finally:
            try:
                self.rs_pipeline.stop()
            except:
                pass
    
    def save_realsense_frame(self, color_image, depth_image, aligned_depth_frame, frame_count):
        """Save individual RealSense frame data"""
        frame_name = f"frame_{frame_count:06d}"
        
        # Save color image
        color_path = os.path.join(self.session_folder, "realsense", "color", f"{frame_name}.png")
        cv2.imwrite(color_path, color_image)
        
        # Save depth colormap
        depth_colormap = cv2.applyColorMap(cv2.convertScaleAbs(depth_image, alpha=0.03), cv2.COLORMAP_JET)
        depth_path = os.path.join(self.session_folder, "realsense", "depth", f"{frame_name}.png")
        cv2.imwrite(depth_path, depth_colormap)
        
        # Save raw depth data
        depth_raw_path = os.path.join(self.session_folder, "realsense", "depth_raw", f"{frame_name}.npy")
        np.save(depth_raw_path, depth_image)
        
        # Save frame metadata every 30 frames
        if frame_count % 30 == 0:
            frame_metadata = {
                "frame_number": frame_count,
                "timestamp": datetime.now().isoformat(),
                "time_since_start": time.time() - self.start_time,
                "depth_scale": aligned_depth_frame.get_units()
            }
            
            metadata_path = os.path.join(self.session_folder, "realsense", f"metadata_frame_{frame_count:06d}.json")
            with open(metadata_path, 'w') as f:
                json.dump(frame_metadata, f, indent=4)
    
    def velodyne_capture_thread(self):
        """Velodyne HDL32E capture thread - batch-based scan recording"""
        if not VELODYNE_AVAILABLE:
            print("⚠ Velodyne capture skipped - decoder not available")
            return
        
        try:
            print("📡 Starting Velodyne capture thread...")
            
            batch_count = 0
            total_scans = 0
            batch_size = 50  # Packets per scan
            
            while self.recording_active and not self.shutdown_event.is_set():
                try:
                    # Check if recording time exceeded
                    if time.time() >= self.end_time:
                        break
                    
                    # Capture one batch (5 scans)
                    batch_result = self.capture_velodyne_batch()
                    
                    if batch_result and len(batch_result) == 2:
                        batch_points, batch_metadata = batch_result
                        
                        if batch_points and len(batch_points) > 0:
                            batch_count += 1
                            total_scans += len(batch_metadata)  # Use actual scan count from metadata
                            self.velodyne_batch_count = batch_count
                            self.velodyne_scan_count = total_scans
                            
                            # Save batch with metadata
                            self.save_velodyne_batch(batch_points, batch_metadata, batch_count)
                        
                            # Update status
                            elapsed = time.time() - self.start_time
                            remaining = max(0, self.end_time - time.time())
                            self.status_queue.put({
                                'type': 'velodyne_status',
                                'batches': batch_count,
                                'scans': total_scans,
                                'points': len(batch_points),
                                'scans_in_batch': len(batch_metadata),
                                'elapsed': elapsed,
                                'remaining': remaining
                            })
                            
                            print(f"📊 Velodyne batch {batch_count}: {len(batch_points):,} points from {len(batch_metadata)} scans")
                        else:
                            print("⚠ Velodyne batch capture failed - no points")
                            time.sleep(1)
                    else:
                        print("⚠ Velodyne batch capture failed - invalid result")
                        time.sleep(1)
                
                except Exception as e:
                    if self.recording_active:
                        print(f"⚠ Velodyne batch error: {e}")
                    break
            
            print(f"✓ Velodyne capture completed: {batch_count} batches ({total_scans} scans)")
            
        except Exception as e:
            print(f"✗ Velodyne capture thread error: {e}")
    
    def capture_velodyne_batch(self):
        """Capture exactly 5 scans of Velodyne data with distinct scan tracking in single batch"""
        all_points = []
        scans_captured = 0
        batch_metadata = []  # Store metadata for each scan in batch
        
        # Set up UDP socket
        sock = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
        sock.setsockopt(socket.SOL_SOCKET, socket.SO_RCVBUF, 1024 * 1024)  # 1MB buffer
        sock.settimeout(2.0)  # Shorter timeout for responsiveness
        
        try:
            sock.bind(('', self.lidar_port))
            
            while scans_captured < self.scans_per_batch and self.recording_active:
                # Check time limit
                if time.time() >= self.end_time:
                    break
                
                # Create new PacketVector for this scan
                packet_vector = PacketVector()
                packets_in_scan = 0
                scan_start_time = time.time()
                
                try:
                    # Collect 50 packets per scan (typical for full scan)
                    for i in range(50):
                        if not self.recording_active or time.time() >= self.end_time:
                            break
                        
                        data, addr = sock.recvfrom(2412)  # HDL-32E packet size
                        packets_in_scan += 1
                        
                        # Convert to packet format
                        data_as_ints = list(data)
                        packet = VelodynePacket(time.time(), data_as_ints)
                        packet_vector.append(packet)
                    
                    # Decode the scan
                    if packets_in_scan > 0:
                        timestamp, points = self.velodyne_decoder.decode(packet_vector)
                        scans_captured += 1
                        scan_points_count = 0
                        
                        if points is not None and len(points) > 0:
                            # Process points for this scan
                            for point in points:
                                x, y, z = float(point[0]), float(point[1]), float(point[2])
                                intensity = float(point[3])
                                ring = int(point[5])
                                
                                point_data = {
                                    'x': np.float32(x),
                                    'y': np.float32(y),
                                    'z': np.float32(z),
                                    'intensity': np.float32(intensity),
                                    'ring': np.int16(ring),
                                    'scan_in_batch': np.int32(scans_captured),  # 1-5 within this batch
                                    'global_scan_id': np.int32(self.velodyne_scan_count + scans_captured),  # Global scan number
                                    'timestamp': timestamp.host,
                                    'scan_start_time': scan_start_time
                                }
                                
                                all_points.append(point_data)
                                scan_points_count += 1
                        
                        # Store scan metadata
                        scan_metadata = {
                            'scan_in_batch': scans_captured,
                            'global_scan_id': self.velodyne_scan_count + scans_captured,
                            'point_count': scan_points_count,
                            'timestamp': timestamp.host,
                            'scan_start_time': scan_start_time,
                            'packets_received': packets_in_scan
                        }
                        batch_metadata.append(scan_metadata)
                    
                    # Explicitly clean up PacketVector and packets to help with memory management
                    try:
                        packet_vector.clear()
                        del packet_vector
                    except:
                        pass
                    
                    # Force garbage collection periodically
                    if scans_captured % 2 == 0:
                        gc.collect()
                
                except socket.timeout:
                    if self.recording_active:
                        print(f"⚠ Velodyne timeout on scan {scans_captured + 1}")
                    break
                except Exception as e:
                    if self.recording_active:
                        print(f"⚠ Velodyne packet error: {e}")
                    break
        
        finally:
            sock.close()
            # Final cleanup
            gc.collect()
        
        return all_points, batch_metadata
    
    def save_velodyne_batch(self, batch_points, batch_metadata, batch_number):
        """Save Velodyne batch data to single CSV with scan distinction"""
        if not batch_points:
            return
        
        # Convert to DataFrame
        df = pd.DataFrame(batch_points)
        
        # Optimize data types
        df['x'] = df['x'].astype(np.float32)
        df['y'] = df['y'].astype(np.float32)
        df['z'] = df['z'].astype(np.float32)
        df['intensity'] = df['intensity'].astype(np.float32)
        df['ring'] = df['ring'].astype(np.int16)
        df['scan_in_batch'] = df['scan_in_batch'].astype(np.int32)
        df['global_scan_id'] = df['global_scan_id'].astype(np.int32)
        
        # Save single CSV file with all scans
        csv_filename = f"velodyne_batch_{batch_number:03d}_scans.csv"
        csv_path = os.path.join(self.session_folder, "velodyne", "batches", csv_filename)
        df.to_csv(csv_path, index=False, float_format='%.3f')
        
        # Create comprehensive batch summary
        batch_summary = {
            'batch_number': batch_number,
            'total_points': len(batch_points),
            'scans_in_batch': len(batch_metadata),
            'scans_per_batch_target': self.scans_per_batch,
            'csv_file': csv_filename,
            'coordinate_ranges': {
                'x_min': float(df['x'].min()), 'x_max': float(df['x'].max()),
                'y_min': float(df['y'].min()), 'y_max': float(df['y'].max()),
                'z_min': float(df['z'].min()), 'z_max': float(df['z'].max())
            },
            'intensity_range': {
                'min': float(df['intensity'].min()), 
                'max': float(df['intensity'].max())
            },
            'capture_timestamp': time.time(),
            'time_since_start': time.time() - self.start_time,
            'scan_details': []
        }
        
        # Add details for each scan in the batch
        for scan_meta in batch_metadata:
            # Get points for this specific scan
            scan_df = df[df['scan_in_batch'] == scan_meta['scan_in_batch']]
            
            scan_detail = {
                'scan_in_batch': scan_meta['scan_in_batch'],
                'global_scan_id': scan_meta['global_scan_id'],
                'point_count': len(scan_df),
                'timestamp': scan_meta['timestamp'],
                'scan_start_time': scan_meta['scan_start_time'],
                'packets_received': scan_meta['packets_received'],
                'coordinate_ranges': {
                    'x_min': float(scan_df['x'].min()) if len(scan_df) > 0 else 0,
                    'x_max': float(scan_df['x'].max()) if len(scan_df) > 0 else 0,
                    'y_min': float(scan_df['y'].min()) if len(scan_df) > 0 else 0,
                    'y_max': float(scan_df['y'].max()) if len(scan_df) > 0 else 0,
                    'z_min': float(scan_df['z'].min()) if len(scan_df) > 0 else 0,
                    'z_max': float(scan_df['z'].max()) if len(scan_df) > 0 else 0,
                },
                'intensity_range': {
                    'min': float(scan_df['intensity'].min()) if len(scan_df) > 0 else 0,
                    'max': float(scan_df['intensity'].max()) if len(scan_df) > 0 else 0
                }
            }
            batch_summary['scan_details'].append(scan_detail)
        
        # Save batch summary
        summary_filename = f"velodyne_batch_{batch_number:03d}_summary.json"
        summary_path = os.path.join(self.session_folder, "velodyne", "batches", summary_filename)
        with open(summary_path, 'w') as f:
            json.dump(batch_summary, f, indent=4)
        
        # Clean up DataFrame
        del df
        gc.collect()
        
        print(f"💾 Saved batch {batch_number}: {csv_filename} ({len(batch_points):,} points in {len(batch_metadata)} scans)")
        
        return {
            'csv': csv_filename,
            'summary': summary_filename,
            'batch_number': batch_number,
            'total_points': len(batch_points),
            'scans_count': len(batch_metadata)
        }
    
    def monitoring_thread(self):
        """System resource monitoring and status display thread"""
        try:
            print("📊 Starting system monitoring thread...")
            last_status_time = time.time()
            
            while self.recording_active and not self.shutdown_event.is_set():
                try:
                    current_time = time.time()
                    
                    # Update every 10 seconds
                    if current_time - last_status_time >= 10.0:
                        elapsed = current_time - self.start_time
                        remaining = max(0, self.end_time - current_time)
                        
                        # Get system resources
                        resources = self.get_system_resources()
                        
                        # Print comprehensive status
                        print(f"\n📊 Recording Status - {elapsed:.1f}s elapsed, {remaining:.1f}s remaining")
                        print(f"   RealSense: {self.realsense_frame_count:,} frames")
                        if VELODYNE_AVAILABLE:
                            print(f"   Velodyne: {self.velodyne_batch_count} batches ({self.velodyne_scan_count} scans)")
                        print(f"   CPU: {resources['cpu_percent']:.1f}% | Memory: {resources['memory_percent']:.1f}% "
                              f"({resources['memory_available_gb']:.1f} GB free)")
                        
                        # Check for high resource usage
                        if resources['memory_percent'] > 85:
                            print(f"   ⚠ HIGH MEMORY USAGE: {resources['memory_percent']:.1f}%")
                        if resources['cpu_percent'] > 90:
                            print(f"   ⚠ HIGH CPU USAGE: {resources['cpu_percent']:.1f}%")
                        
                        last_status_time = current_time
                    
                    # Process status messages from capture threads
                    while not self.status_queue.empty():
                        try:
                            status = self.status_queue.get_nowait()
                            # Status messages are already handled by individual threads
                        except Empty:
                            break
                    
                    time.sleep(1)  # Check every second
                
                except Exception as e:
                    if self.recording_active:
                        print(f"⚠ Monitoring error: {e}")
                    break
            
            print("✓ System monitoring completed")
            
        except Exception as e:
            print(f"✗ Monitoring thread error: {e}")
    
    def get_system_resources(self):
        """Get current system resource usage"""
        cpu_percent = psutil.cpu_percent(interval=0.1)
        memory = psutil.virtual_memory()
        
        return {
            'cpu_percent': cpu_percent,
            'memory_percent': memory.percent,
            'memory_available_gb': memory.available / (1024**3)
        }
    
    def create_session_summary(self):
        """Create comprehensive session summary"""
        total_duration = time.time() - self.start_time
        final_resources = self.get_system_resources()
        
        summary = {
            'session_info': {
                'start_time': datetime.fromtimestamp(self.start_time).isoformat(),
                'end_time': datetime.now().isoformat(),
                'planned_duration_seconds': self.duration_seconds,
                'actual_duration_seconds': round(total_duration, 2),
                'interrupted': self.interrupted,
                'platform': 'Jetson AGX Xavier',
                'session_folder': self.session_folder
            },
            'realsense_data': {
                'total_frames': self.realsense_frame_count,
                'average_fps': round(self.realsense_frame_count / total_duration, 2) if total_duration > 0 else 0,
                'data_folder': 'realsense/',
                'formats': ['PNG (color/depth)', 'NPY (raw depth)', 'BAG (raw data)']
            },
            'velodyne_data': {
                'enabled': VELODYNE_AVAILABLE,
                'total_batches': self.velodyne_batch_count if VELODYNE_AVAILABLE else 0,
                'total_scans': self.velodyne_scan_count if VELODYNE_AVAILABLE else 0,
                'scans_per_batch': self.scans_per_batch,
                'data_folder': 'velodyne/batches/',
                'formats': ['CSV (point clouds)', 'JSON (metadata)']
            },
            'system_performance': {
                'initial_cpu_percent': self.initial_resources['cpu_percent'],
                'final_cpu_percent': final_resources['cpu_percent'],
                'initial_memory_percent': self.initial_resources['memory_percent'],
                'final_memory_percent': final_resources['memory_percent'],
                'final_memory_available_gb': final_resources['memory_available_gb']
            },
            'optimizations_applied': [
                'Threaded sensor capture for parallel operation',
                'Memory-efficient data types (float32, int16)',
                'Periodic garbage collection',
                'UDP socket buffer optimization (1MB)',
                'Batch-based LiDAR processing',
                'System resource monitoring'
            ]
        }
        
        summary_path = os.path.join(self.session_folder, "session_summary.json")
        with open(summary_path, 'w') as f:
            json.dump(summary, f, indent=4)
        
        print(f"✓ Session summary saved: session_summary.json")
        return summary
    
    def start_recording(self):
        """Start the dual sensor recording session"""
        try:
            print(f"\n🚀 Starting dual sensor recording session...")
            print(f"Duration: {self.duration_seconds} seconds")
            print(f"Session folder: {self.session_folder}")
            print("=" * 60)
            
            # Set timing
            self.start_time = time.time()
            self.end_time = self.start_time + self.duration_seconds
            self.recording_active = True
            
            # Start capture threads
            print("🎬 Starting capture threads...")
            
            # RealSense thread
            self.realsense_thread = threading.Thread(target=self.realsense_capture_thread, daemon=True)
            self.realsense_thread.start()
            print("✓ RealSense thread started")
            
            # Velodyne thread (only if available)
            if VELODYNE_AVAILABLE:
                self.velodyne_thread = threading.Thread(target=self.velodyne_capture_thread, daemon=True)
                self.velodyne_thread.start()
                print("✓ Velodyne thread started")
            else:
                print("⚠ Velodyne thread skipped - decoder not available")
            
            # Monitoring thread
            self.monitor_thread = threading.Thread(target=self.monitoring_thread, daemon=True)
            self.monitor_thread.start()
            print("✓ Monitoring thread started")
            
            print(f"\n🎥 Recording in progress...")
            print(f"Will record until: {datetime.fromtimestamp(self.end_time).strftime('%H:%M:%S')}")
            print("Press CTRL+C to stop early")
            
            # Wait for recording to complete or be interrupted
            while self.recording_active and not self.shutdown_event.is_set():
                # Check if duration exceeded
                if time.time() >= self.end_time:
                    print(f"\n⏰ Recording duration completed ({self.duration_seconds}s)")
                    break
                
                time.sleep(0.5)  # Check every 500ms
            
            # Stop recording
            self.stop_recording()
            
        except Exception as e:
            print(f"✗ Recording error: {e}")
            self.stop_recording()
    
    def stop_recording(self):
        """Stop the recording session and cleanup"""
        print(f"\n🛑 Stopping recording session...")
        
        # Signal all threads to stop
        self.recording_active = False
        self.shutdown_event.set()
        
        # Wait for threads to complete (with timeout)
        threads_to_join = [
            (self.realsense_thread, "RealSense"),
            (self.velodyne_thread, "Velodyne"),
            (self.monitor_thread, "Monitoring")
        ]
        
        for thread, name in threads_to_join:
            if thread and thread.is_alive():
                print(f"⏳ Waiting for {name} thread to complete...")
                thread.join(timeout=5.0)
                if thread.is_alive():
                    print(f"⚠ {name} thread did not complete within timeout")
                else:
                    print(f"✓ {name} thread completed")
        
        # Clean up Velodyne resources
        if VELODYNE_AVAILABLE:
            self.cleanup_velodyne()
        
        # Create session summary
        summary = self.create_session_summary()
        
        # Final status
        total_duration = time.time() - self.start_time
        print(f"\n🎉 Recording session completed!")
        print(f"Total duration: {total_duration:.1f} seconds")
        print(f"RealSense frames: {self.realsense_frame_count:,}")
        if VELODYNE_AVAILABLE:
            print(f"Velodyne batches: {self.velodyne_batch_count} ({self.velodyne_scan_count} scans)")
        print(f"Data saved in: {self.session_folder}")
        print(f"Session summary: {os.path.join(self.session_folder, 'session_summary.json')}")
        
        # Final memory cleanup
        gc.collect()
        
        # Additional cleanup for nanobind issues
        if VELODYNE_AVAILABLE:
            print("🧹 Performing additional memory cleanup for Velodyne components...")
            # Try to force cleanup of any remaining references
            import sys
            if hasattr(sys, 'getrefcount'):
                gc.collect()  # Run garbage collection twice
                gc.collect()
            time.sleep(0.5)  # Brief pause to allow cleanup

def main():
    """Main function with command-line interface"""
    parser = argparse.ArgumentParser(
        description='Combined Intel RealSense D435 + Velodyne HDL32E Dual Sensor Recorder',
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""
Examples:
  # Record for 60 seconds with default settings
  python combined_dual_sensor_recorder.py --duration 60
  
  # Record for 5 minutes with custom output folder
  python combined_dual_sensor_recorder.py --duration 300 --output /data/sensors
  
  # Record for 30 seconds with 10 scans per LiDAR batch
  python combined_dual_sensor_recorder.py --duration 30 --scans-per-batch 10
  
  # Record in headless mode (no preview)
  python combined_dual_sensor_recorder.py --duration 120 --headless

Requirements:
  - Intel RealSense D435 camera connected
  - Velodyne HDL32E LiDAR on network (192.168.1.201:2368)
  - pyrealsense2, velodyne-decoder, opencv-python, pandas, numpy, psutil
        """
    )
    
    # Required arguments
    parser.add_argument('-d', '--duration', type=int, required=True,
                       help='Recording duration in seconds (required)')
    
    # Optional arguments
    parser.add_argument('-o', '--output', type=str, default='dual_sensor_data',
                       help='Output folder for recordings (default: dual_sensor_data)')
    
    parser.add_argument('-s', '--scans-per-batch', type=int, default=5,
                       help='Number of LiDAR scans per batch (default: 5)')
    
    parser.add_argument('--headless', action='store_true',
                       help='Run without preview (headless mode)')
    
    parser.add_argument('--lidar-ip', type=str, default='192.168.1.201',
                       help='Velodyne LiDAR IP address (default: 192.168.1.201)')
    
    parser.add_argument('--lidar-port', type=int, default=2368,
                       help='Velodyne LiDAR UDP port (default: 2368)')
    
    # Parse arguments
    args = parser.parse_args()
    
    # Validate arguments
    if args.duration <= 0:
        print("Error: Duration must be greater than 0 seconds")
        return 1
    
    if args.duration > 7200:  # 2 hours
        print("Warning: Recording duration is longer than 2 hours")
        confirm = input("Continue? (y/n): ").strip().lower()
        if confirm != 'y':
            return 0
    
    if args.scans_per_batch < 1 or args.scans_per_batch > 20:
        print("Error: Scans per batch must be between 1 and 20")
        return 1
    
    # Check for required libraries
    missing_libs = []
    
    try:
        import pyrealsense2 as rs
    except ImportError:
        missing_libs.append("pyrealsense2")
    
    try:
        import cv2
    except ImportError:
        missing_libs.append("opencv-python")
    
    try:
        import pandas as pd
    except ImportError:
        missing_libs.append("pandas")
    
    if missing_libs:
        print(f"Error: Missing required libraries: {', '.join(missing_libs)}")
        print("Install with: pip install " + " ".join(missing_libs))
        return 1
    
    if not VELODYNE_AVAILABLE:
        print("Warning: velodyne-decoder not available - LiDAR capture will be disabled")
        confirm = input("Continue with RealSense only? (y/n): ").strip().lower()
        if confirm != 'y':
            return 0
    
    # Display configuration
    print(f"\n🚀 Combined Dual Sensor Recorder - Jetson AGX Xavier")
    print(f"{'='*60}")
    print(f"Configuration:")
    print(f"  Duration: {args.duration} seconds ({args.duration/60:.1f} minutes)")
    print(f"  Output folder: {args.output}")
    print(f"  LiDAR scans per batch: {args.scans_per_batch}")
    print(f"  LiDAR address: {args.lidar_ip}:{args.lidar_port}")
    print(f"  Mode: {'Headless' if args.headless else 'With preview'}")
    print(f"  RealSense: Enabled")
    print(f"  Velodyne: {'Enabled' if VELODYNE_AVAILABLE else 'Disabled (decoder not found)'}")
    
    # Give user time to review
    print(f"\nStarting in 3 seconds...")
    try:
        time.sleep(3)
    except KeyboardInterrupt:
        print("\nCancelled by user")
        return 0
    
    # Create and run recorder with proper cleanup
    recorder = None
    try:
        recorder = DualSensorRecorder(
            duration_seconds=args.duration,
            output_folder=args.output,
            scans_per_batch=args.scans_per_batch,
            preview_mode=not args.headless
        )
        
        # Update LiDAR settings if provided
        recorder.lidar_ip = args.lidar_ip
        recorder.lidar_port = args.lidar_port
        
        # Start recording
        recorder.start_recording()
        
        return 0
        
    except KeyboardInterrupt:
        print(f"\n⚠ Recording interrupted by user")
        return 0
    except Exception as e:
        print(f"✗ ERROR: {e}")
        import traceback
        traceback.print_exc()
        return 1
    finally:
        # Ensure cleanup happens even if there's an error
        if recorder and VELODYNE_AVAILABLE:
            try:
                recorder.cleanup_velodyne()
                print("🧹 Final Velodyne cleanup completed")
            except:
                pass
        
        # Additional cleanup for memory leaks
        if VELODYNE_AVAILABLE:
            print("🧹 Performing final memory cleanup...")
            gc.collect()
            gc.collect()  # Run twice
            time.sleep(0.5)  # Brief pause

if __name__ == "__main__":
    exit_code = main()
    sys.exit(exit_code)