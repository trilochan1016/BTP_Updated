"""
5_DataPreprocessing_Temporal_Hybrid.py
Temporal Domain Data Preparation using Optical Flow (Hybrid CPU/GPU)

- Flow calculation (cv2.calcOpticalFlowFarneback) remains on CPU (highly optimized).
- Flow visualization (cartToPolar, HSV conversion, normalization) is moved to GPU (PyTorch).
"""

import os
import cv2
import numpy as np
from tqdm import tqdm
import warnings
import torch # Import PyTorch
warnings.filterwarnings('ignore')

# ==== CONFIGURATION ====
input_root = './Data/FaceForensics++_C23'
output_root = './Output/Temporal/'
subfolders = ['original', 'Face2Face', 'FaceShifter', 'FaceSwap', 'NeuralTextures']
video_extensions = ('.mp4', '.avi', '.mkv', '.mov')
SKIP_FRAMES = 24

# Setup PyTorch Device
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
print(f"PyTorch will use device: {device}")

# --- Core Flow Processing Function (Hybrid) ---

def compute_optical_flow_hybrid(frame1_gray_np, frame2_gray_np):
    """
    Compute optical flow (CPU) and visualize it (GPU).
    frame1_gray_np and frame2_gray_np are HxW uint8 NumPy arrays (grayscale).
    """
    
    # 1. Compute Optical Flow (CPU/OpenCV - the most optimized Farneback available)
    # The output 'flow' is a HxWx2 float32 NumPy array.
    flow = cv2.calcOpticalFlowFarneback(
        frame1_gray_np, frame2_gray_np, None,
        pyr_scale=0.5, levels=3, winsize=15,
        iterations=3, poly_n=5, poly_sigma=1.2, flags=0
    )
    
    # --- GPU Acceleration Starts Here ---
    
    # 2. Convert Flow (NumPy) to PyTorch Tensor and Send to GPU
    flow_tensor = torch.from_numpy(flow).to(device).float() # (H, W, 2)
    
    # 3. CartToPolar (GPU) - Similar to cv2.cartToPolar
    u = flow_tensor[..., 0]
    v = flow_tensor[..., 1]
    
    magnitude = torch.sqrt(u**2 + v**2) # (H, W)
    angle = torch.atan2(v, u)           # (H, W) - Angle in radians [-pi, pi]
    
    # 4. HSV Channel Calculation (GPU)
    H, W = frame1_gray_np.shape
    hsv_tensor = torch.zeros((H, W, 3), device=device, dtype=torch.float32)
    
    # H channel: angle * 180 / pi / 2. Scale angle from [-pi, pi] to [0, 180]
    hsv_tensor[..., 0] = (angle + np.pi) * (90.0 / np.pi) 
    
    # S channel: full saturation (255)
    hsv_tensor[..., 1] = 255.0
    
    # V channel: magnitude normalization (0-255)
    min_mag = magnitude.min()
    max_mag = magnitude.max()
    
    if max_mag > min_mag:
        # Scale magnitude from [min_mag, max_mag] to [0, 255]
        hsv_tensor[..., 2] = (magnitude - min_mag) / (max_mag - min_mag) * 255.0
    else:
        hsv_tensor[..., 2] = 0.0
        
    # 5. Move back to CPU and convert to uint8 NumPy array
    hsv_np = hsv_tensor.cpu().numpy().astype(np.uint8)
    
    # 6. Convert to BGR (CPU/OpenCV)
    flow_rgb = cv2.cvtColor(hsv_np, cv2.COLOR_HSV2BGR)
    return flow_rgb

# ----------------------------------------------------------------------

def extract_temporal_from_video(video_path, output_folder, video_index):
    """Extract optical flow from video"""
    try:
        vidcap = cv2.VideoCapture(video_path)
        if not vidcap.isOpened():
            return 0
        
        frames = [] # List to store grayscale NumPy arrays
        frame_idx = 0
        saved_sequences = 0
        
        while True:
            ret, frame = vidcap.read()
            if not ret:
                break
            
            if frame_idx % SKIP_FRAMES == 0:
                # Convert to grayscale (CPU)
                gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
                frames.append(gray)
                
                if len(frames) >= 2:
                    # Compute Flow (Hybrid CPU/GPU)
                    flow_img = compute_optical_flow_hybrid(frames[-2], frames[-1])
                    
                    # Keep only the last frame for the next computation
                    frames.pop(0) 

                    saved_sequences += 1
                    flow_name = f"Video_{video_index:05d}_Flow_{saved_sequences:06d}.jpg"
                    flow_path = os.path.join(output_folder, flow_name)
                    # Write image (CPU)
                    cv2.imwrite(flow_path, flow_img, [cv2.IMWRITE_JPEG_QUALITY, 95])
            
            frame_idx += 1
        
        vidcap.release()
        return saved_sequences
        
    except Exception as e:
        print(f"✗ Error processing video {video_path}: {e}")
        return 0

def extract_all_temporal_features():
    """Extract temporal features from all videos"""
    print("=" * 80)
    print("TEMPORAL DOMAIN PREPROCESSING - OPTICAL FLOW (HYBRID CPU/GPU)")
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
        
        print(f"\n📂 Processing {len(video_files)} videos in '{subfolder}' on {device}...")
        
        for idx, video_file in enumerate(video_files, start=1):
            tqdm.write(f"Processing Video {idx}/{len(video_files)}: {video_file}...")
            video_path = os.path.join(input_folder, video_file)
            flows = extract_temporal_from_video(video_path, output_folder, idx)
            if flows > 0:
                tqdm.write(f"✅ Video {idx}: {video_file} → {flows} flows")
        
        print(f"✅ Completed temporal extraction for '{subfolder}'")
    
    print("\n✅ All temporal domain data prepared!")

# ==================== MAIN EXECUTION ====================
if __name__ == "__main__":
    print("\n" + "=" * 80)
    print("TEMPORAL DOMAIN DATA PREPARATION PIPELINE")
    print("=" * 80)
    
    try:
        extract_all_temporal_features()
    except Exception as e:
        print(f"\n❌ CRITICAL ERROR: {e}")
        import traceback
        traceback.print_exc()