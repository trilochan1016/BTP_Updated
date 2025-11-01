"""
1_DataPreprocessing_Spatial.py
Spatial Domain Data Preparation - Frame Extraction from Videos
Extracts frames at regular intervals from FaceForensics++ videos
"""

import os
import shutil
import cv2
import numpy as np
from tqdm import tqdm
import warnings
warnings.filterwarnings('ignore')

# ==== CONFIGURATION ====
input_root = './Data/FaceForensics++_C23'
output_root = './Output/Images/'
interval_ms = 1000  # Extract 1 frame per second
subfolders = ['original', 'Face2Face', 'FaceShifter', 'FaceSwap', 'NeuralTextures']
video_extensions = ('.mp4', '.avi', '.mkv', '.mov')


def extract_frames_from_video(video_path, output_folder, video_index, interval_ms):
    """Extract frames using time interval"""
    try:
        vidcap = cv2.VideoCapture(video_path)
        if not vidcap.isOpened():
            print(f"✗ Failed to open video {video_path}")
            return 0
        
        fps = vidcap.get(cv2.CAP_PROP_FPS)
        if fps == 0:
            print(f"⚠️ Skipping invalid video: {video_path}")
            vidcap.release()
            return 0
        
        frame_interval = int((fps * interval_ms) / 1000)
        if frame_interval == 0:
            frame_interval = 1
        
        frame_count = 0
        saved_count = 0
        
        while True:
            ret, frame = vidcap.read()
            if not ret:
                break
            
            if frame_count % frame_interval == 0:
                saved_count += 1
                frame_filename = f"Video_{video_index:05d}_Frame_{saved_count:06d}.jpg"
                frame_path = os.path.join(output_folder, frame_filename)
                cv2.imwrite(frame_path, frame, [cv2.IMWRITE_JPEG_QUALITY, 95])
            
            frame_count += 1
        
        vidcap.release()
        return saved_count
    
    except Exception as e:
        print(f"✗ Error processing video {video_path}: {e}")
        return 0

def process_all_videos():
    """Process all videos and extract frames"""
    print("=" * 80)
    print("SPATIAL DOMAIN PREPROCESSING - FRAME EXTRACTION")
    print("=" * 80)
    
    for subfolder in subfolders:
        input_folder = os.path.join(input_root, subfolder)
        output_folder = os.path.join(output_root, subfolder)
        
        if not os.path.exists(input_folder):
            print(f"⚠️ Warning: Input folder not found: {input_folder}")
            continue
        
        os.makedirs(output_folder, exist_ok=True)
        
        video_files = sorted([f for f in os.listdir(input_folder)
                            if f.lower().endswith(video_extensions)])
        
        print(f"\n📂 Processing {len(video_files)} videos in '{subfolder}'...")
        
        for idx, video_file in enumerate(video_files, start=1):
            video_path = os.path.join(input_folder, video_file)
            frames_saved = extract_frames_from_video(video_path, output_folder, idx, interval_ms)
            if frames_saved > 0:
                print(f"✅ Video {idx}/{len(video_files)}: {video_file} → {frames_saved} frames")
        
        print(f"✅ Completed frame extraction for '{subfolder}'")
    
    print("\n✅ All spatial domain data prepared!")

# ==================== MAIN EXECUTION ====================
if __name__ == "__main__":
    print("\n" + "=" * 80)
    print("SPATIAL DOMAIN DATA PREPARATION PIPELINE")
    print("=" * 80)
    
    try:
        process_all_videos()
    except Exception as e:
        print(f"\n❌ CRITICAL ERROR: {e}")
        import traceback
        traceback.print_exc()
