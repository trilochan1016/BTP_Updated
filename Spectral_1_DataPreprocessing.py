"""
3_DataPreprocessing_Spectral_GPU.py
Spectral Domain Data Preparation using 2D FFT (GPU Accelerated)
Converts spatial frames to frequency domain using PyTorch/CUDA
"""

import os
import cv2
import numpy as np
from tqdm import tqdm
import warnings
import torch # Import PyTorch
warnings.filterwarnings('ignore')

# ==== CONFIGURATION ====
input_root = './Output/Images/'
output_root = './Output/Spectral/'
subfolders = ['original', 'Face2Face', 'FaceShifter', 'FaceSwap', 'NeuralTextures']

# 1. Setup PyTorch Device (CUDA/GPU if available, otherwise CPU)
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
print(f"PyTorch will use device: {device}")

def compute_fft_magnitude_spectrum_gpu(image_np):
    """
    Compute 2D FFT and return magnitude spectrum using PyTorch on GPU.
    Accepts a NumPy array (image), returns a NumPy array (spectral image).
    """
    # 1. Convert to grayscale (CPU/OpenCV)
    gray = cv2.cvtColor(image_np, cv2.COLOR_BGR2GRAY)
    
    # 2. Convert to PyTorch Tensor and send to GPU/Device
    # Scale to float and unsqueeze to add a channel dimension (H, W) -> (1, H, W)
    # Note: torch.fft.fft2 expects the image dimensions to be the last two.
    tensor = torch.from_numpy(gray).to(device).float()
    
    # 3. Apply 2D FFT (GPU)
    # The output is a complex tensor
    f_transform = torch.fft.fft2(tensor)
    
    # 4. Shift zero-frequency component to the center (GPU)
    f_shift = torch.fft.fftshift(f_transform)
    
    # 5. Compute magnitude spectrum (GPU)
    magnitude_spectrum = torch.abs(f_shift)
    magnitude_spectrum = torch.log(magnitude_spectrum + 1) # Log scale for better visualization
    
    # 6. Normalize to 0-255 (GPU)
    # Scale the floating-point tensor to the 0-255 range
    min_val = magnitude_spectrum.min()
    max_val = magnitude_spectrum.max()
    
    if max_val > min_val:
        # Scale to 0-1, then to 0-255
        magnitude_spectrum = (magnitude_spectrum - min_val) / (max_val - min_val) * 255
    else:
        # Handle case of constant image (will be black)
        magnitude_spectrum = torch.zeros_like(magnitude_spectrum)
        
    # 7. Move back to CPU and convert to uint8 NumPy array
    # .cpu() moves data back, .numpy() converts tensor to np array
    magnitude_spectrum_np = magnitude_spectrum.cpu().numpy().astype(np.uint8)
    
    # 8. Convert to 3-channel (CPU/OpenCV)
    magnitude_spectrum_rgb = cv2.cvtColor(magnitude_spectrum_np, cv2.COLOR_GRAY2BGR)
    
    return magnitude_spectrum_rgb

# ----------------------------------------------------------------------

def process_all_frames_to_spectral():
    """Convert all spatial frames to spectral domain"""
    print("=" * 80)
    print("SPECTRAL DOMAIN PREPROCESSING - FFT TRANSFORMATION (GPU ACCELERATED)")
    print("=" * 80)
    
    for subfolder in subfolders:
        input_folder = os.path.join(input_root, subfolder)
        output_folder = os.path.join(output_root, subfolder)
        
        if not os.path.exists(input_folder):
            print(f"⚠️ Warning: Input folder not found: {input_folder}")
            continue
        
        os.makedirs(output_folder, exist_ok=True)
        
        image_files = [f for f in os.listdir(input_folder) 
                       if f.lower().endswith(('.jpg', '.jpeg', '.png', '.bmp'))]
        
        print(f"\n📂 Processing {len(image_files)} images from '{subfolder}' on {device}...")
        
        for img_file in tqdm(image_files, desc=f"Converting {subfolder}"):
            try:
                img_path = os.path.join(input_folder, img_file)
                # Read image (CPU)
                image = cv2.imread(img_path)
                
                if image is None:
                    continue
                
                # Core computation (GPU)
                spectral_image = compute_fft_magnitude_spectrum_gpu(image)
                
                # Write image (CPU)
                output_path = os.path.join(output_folder, img_file)
                cv2.imwrite(output_path, spectral_image, [cv2.IMWRITE_JPEG_QUALITY, 95])
                
            except Exception as e:
                print(f"⚠️ Error processing {img_file}: {e}")
        
        print(f"✅ Completed spectral conversion for '{subfolder}'")
    
    print("\n✅ All spectral domain data prepared!")

# ==================== MAIN EXECUTION ====================
if __name__ == "__main__":
    print("\n" + "=" * 80)
    print("SPECTRAL DOMAIN DATA PREPARATION PIPELINE")
    print("=" * 80)
    
    try:
        process_all_frames_to_spectral()
    except Exception as e:
        print(f"\n❌ CRITICAL ERROR: {e}")
        import traceback
        traceback.print_exc()