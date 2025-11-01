import os
import cv2
import numpy as np
from tqdm import tqdm
import torch
import random
import math
import warnings
warnings.filterwarnings('ignore')

# ==== CONFIGURATION ====
# The input/output root is now the location where the spectral images were saved
spectral_root = './Output/Spectral/' 
target_subfolder = 'original' 

# 1. Setup PyTorch Device (CUDA/GPU if available, otherwise CPU)
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
print(f"PyTorch will use device: {device}")

# --- AUGMENTATION CORE FUNCTIONS (GPU) ---

def apply_magnitude_perturbation(tensor_magnitude, noise_scale=0.05):
    """
    Adds small, random Gaussian noise to the magnitude tensor.
    tensor_magnitude: PyTorch tensor (log-scaled magnitude spectrum)
    """
    # Create noise tensor on the same device
    # Scale is slightly randomized to introduce more variation
    noise = torch.randn_like(tensor_magnitude) * random.uniform(noise_scale * 0.8, noise_scale * 1.2)
    return tensor_magnitude + noise

def apply_frequency_masking(tensor_magnitude, mask_rate=0.01):
    """
    Randomly masks (sets to zero) a small percentage of frequency magnitudes.
    tensor_magnitude: PyTorch tensor (log-scaled magnitude spectrum)
    """
    # Create a random mask where 'mask_rate' percent of elements are False (masked)
    # Rate is slightly randomized
    rate = random.uniform(mask_rate * 0.8, mask_rate * 1.2)
    mask = torch.rand_like(tensor_magnitude) > rate
    return tensor_magnitude * mask

def augment_spectral_image(image_np, augmentation_type):
    """
    Converts spectral image (BGR numpy array) back to a PyTorch tensor, 
    applies augmentation, and returns a new normalized BGR numpy array.
    """
    # 1. Convert to grayscale (CPU/OpenCV)
    gray = cv2.cvtColor(image_np, cv2.COLOR_BGR2GRAY)
    
    # 2. Convert to PyTorch Tensor and send to GPU/Device
    # Scale back to float for augmentation (assuming 0-255 input)
    tensor = torch.from_numpy(gray).to(device).float()
    
    # 3. Apply selected augmentation (GPU)
    if augmentation_type == 'perturbation':
        augmented_tensor = apply_magnitude_perturbation(tensor, noise_scale=0.05)
    elif augmentation_type == 'masking':
        augmented_tensor = apply_frequency_masking(tensor, mask_rate=0.01)
    else:
        # If no specific type, return a copy of the original tensor
        augmented_tensor = tensor 

    # 4. Re-normalize to 0-255 (GPU)
    min_val = augmented_tensor.min()
    max_val = augmented_tensor.max()
    
    if max_val > min_val:
        re_normalized_tensor = (augmented_tensor - min_val) / (max_val - min_val) * 255
    else:
        # Handle case of constant image
        re_normalized_tensor = torch.zeros_like(augmented_tensor)
        
    # 5. Move back to CPU and convert to uint8 NumPy array
    augmented_np = re_normalized_tensor.cpu().numpy().astype(np.uint8)
    
    # 6. Convert to 3-channel (CPU/OpenCV)
    augmented_rgb = cv2.cvtColor(augmented_np, cv2.COLOR_GRAY2BGR)
    
    return augmented_rgb

# ----------------------------------------------------------------------

def perform_spectral_augmentation_in_place():
    """Manages the image loading, augmentation, and saving process directly to the source folder."""
    print("=" * 80)
    print(f"SPECTRAL DATA AUGMENTATION (IN-PLACE) FOR: '{target_subfolder}'")
    print("=" * 80)

    # Input and Output folder are the same
    source_folder = os.path.join(spectral_root, target_subfolder)
    
    if not os.path.exists(source_folder):
        print(f"❌ Error: Spectral input folder not found: {source_folder}")
        return

    # Get all image files to be augmented
    image_files = [f for f in os.listdir(source_folder) 
                   if f.lower().endswith(('.jpg', '.jpeg', '.png', '.bmp'))]
    
    # Filter out any files that appear to be already augmented (to prevent re-augmenting)
    initial_images = [f for f in image_files if not any(aug_tag in f for aug_tag in ['_perturbation_', '_masking_'])]
    
    total_images = len(initial_images)
    
    # --- AUGMENTATION COUNT LOGIC ---
    # Target: 49,994 new images from 19,198 initial images.
    
    # 11,598 images will be augmented 3 times.
    # 7,600 images will be augmented 2 times.
    
    num_3x = 11598
    num_2x = 7600
    
    if total_images < 19198:
         print(f"⚠️ Warning: Found only {total_images} unique images. Target augmentation of 49,994 may not be exact.")
         # If fewer than 19198 images exist, the target of 49,994 will be approximated 
         # by cycling through the available images.
         
    # Create the augmentation plan
    augmentation_plan = []
    
    # Augment images: 3x for 11598 files, 2x for 7600 files
    # The image index wraps around if total_images is less than required count.
    
    # 3x Augmentations (Total 34,794)
    for i in range(num_3x):
        file_idx = i % total_images
        img_file = initial_images[file_idx]
        augmentation_plan.extend([
            (img_file, 'perturbation', 1), # Aug 1
            (img_file, 'masking', 2),      # Aug 2
            (img_file, 'perturbation', 3)  # Aug 3
        ])
        
    # 2x Augmentations (Total 15,200)
    for i in range(num_2x):
        file_idx = (i + num_3x) % total_images
        img_file = initial_images[file_idx]
        augmentation_plan.extend([
            (img_file, 'masking', 1), # Aug 1
            (img_file, 'perturbation', 2) # Aug 2
        ])
        
    final_plan_size = len(augmentation_plan)
    print(f"\n✨ Planning to create **{final_plan_size}** new augmented images from **{total_images}** source images.")

    # Process all augmentations
    for img_file, aug_type, aug_index in tqdm(augmentation_plan, desc=f"Augmenting {target_subfolder}"):
        try:
            img_path = os.path.join(source_folder, img_file)
            # Read spectral image (CPU)
            image = cv2.imread(img_path)
            
            if image is None:
                continue
            
            # Core augmentation (GPU)
            augmented_image = augment_spectral_image(image, aug_type)
            
            # Construct new filename: original_name_AUGTYPE_INDEX.ext
            base_name, ext = os.path.splitext(img_file)
            output_filename = f"{base_name}_{aug_type}_{aug_index}{ext}"
            output_path = os.path.join(source_folder, output_filename)
            
            # Write augmented image (CPU)
            cv2.imwrite(output_path, augmented_image, [cv2.IMWRITE_JPEG_QUALITY, 95])
            
        except Exception as e:
            print(f"⚠️ Error processing augmentation for {img_file} ({aug_type}_{aug_index}): {e}")

    print(f"\n✅ Completed: {final_plan_size} augmented images saved to {source_folder}")

# ==================== MAIN EXECUTION ====================
if __name__ == "__main__":
    try:
        perform_spectral_augmentation_in_place()
    except Exception as e:
        print(f"\n❌ CRITICAL ERROR DURING AUGMENTATION: {e}")
        import traceback
        traceback.print_exc()