import os
import cv2
import numpy as np
import torch
from tqdm import tqdm
import warnings

warnings.filterwarnings('ignore')

# ==== CONFIGURATION ====
IO_FOLDER = './Output/Temporal/original/'
# We need 74106 total images (20675 base + 53431 augmentation)
# Current total is 62025. Remaining needed: 74106 - 62025 = 12081
REMAINING_IMAGES_NEEDED = 12081 

# Setup PyTorch Device
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
print(f"PyTorch will use device: {device}")

# --- Core Augmentation Functions (GPU Accelerated) ---

def apply_random_shift_augmentation(hsv_tensor):
    """
    Simulates a small random temporal shift by introducing a small,
    normally distributed noise to the magnitude (V channel).
    """
    hsv_tensor_aug = hsv_tensor.clone()
    v_channel = hsv_tensor_aug[..., 2]

    # Create Gaussian noise (mean 0, std 10) scaled to the V channel range [0, 255]
    # Small std dev ensures a 'small' shift
    noise = torch.randn_like(v_channel) * 10.0
    
    # Add noise and clamp values between 0 and 255
    new_v = torch.clamp(v_channel + noise, min=0.0, max=255.0)
    
    hsv_tensor_aug[..., 2] = new_v
    
    return hsv_tensor_aug

def process_and_save(hsv_tensor, original_filename, augmentation_index, io_folder):
    """Convert GPU tensor to BGR image and save (CPU/OpenCV)."""
    # 1. Move back to CPU and convert to uint8 NumPy array
    hsv_np = hsv_tensor.cpu().numpy().astype(np.uint8)
    
    # 2. Convert to BGR (CPU/OpenCV)
    flow_rgb = cv2.cvtColor(hsv_np, cv2.COLOR_HSV2BGR)
    
    # 3. Write image (CPU) with a new, unique suffix
    # We use _RND2_ to indicate the second batch of Random Shift augmentations
    aug_filename = original_filename.replace(".jpg", f"_RND2_{augmentation_index:04d}.jpg")
    aug_path = os.path.join(io_folder, aug_filename)
    cv2.imwrite(aug_path, flow_rgb, [cv2.IMWRITE_JPEG_QUALITY, 95])


def augment_flow_images():
    """Main function to load, augment, and save the remaining images."""
    
    if not os.path.exists(IO_FOLDER):
        print(f"❌ Error: Input/Output folder not found: {IO_FOLDER}")
        return

    # Filter to process ONLY the original flow images (no _REV or _RND suffixes)
    flow_images = sorted([f for f in os.listdir(IO_FOLDER)
                          if f.lower().endswith(('.jpg', '.jpeg')) 
                          and "_Flow_" in f 
                          and "_REV" not in f 
                          and "_RND" not in f])
    
    base_count = len(flow_images)
    print(f"\nFound **{base_count}** base images in '{IO_FOLDER}' (ignoring existing augmentations).")
    print(f"Targeting **{REMAINING_IMAGES_NEEDED}** additional Random Shift augmentations.")

    # Select a random subset of the base images equal to the remaining needed count
    if REMAINING_IMAGES_NEEDED > base_count:
        print(f"⚠️ Warning: Requested {REMAINING_IMAGES_NEEDED} augmentations exceeds base count {base_count}. Using base count.")
        augment_indices = np.random.choice(base_count, size=base_count, replace=False)
        target_count = base_count
    else:
        # Select the exact number of base images needed for augmentation
        augment_indices = np.random.choice(base_count, size=REMAINING_IMAGES_NEEDED, replace=False)
        target_count = REMAINING_IMAGES_NEEDED
    
    total_augmented_saved = 0
    
    # --- Processing Loop (Only iterates over selected base images) ---
    print(f"Processing a subset of {target_count} original images...")
    
    # Use tqdm only for the subset of images we are actually processing
    for aug_idx, base_index in enumerate(tqdm(augment_indices, desc="Generating Remaining Images")):
        
        filename = flow_images[base_index]
        input_path = os.path.join(IO_FOLDER, filename)
        
        # 1. Read BGR image (CPU) and convert to HSV
        flow_bgr = cv2.imread(input_path)
        if flow_bgr is None:
            continue
            
        flow_hsv = cv2.cvtColor(flow_bgr, cv2.COLOR_BGR2HSV)
        
        # 2. Convert to GPU Tensor
        hsv_tensor = torch.from_numpy(flow_hsv).to(device).float()
        
        # --- Random Shift Augmentation (The Second Batch) ---
        aug_tensor = apply_random_shift_augmentation(hsv_tensor)
        
        # 3. Process and Save with unique _RND2_ suffix
        process_and_save(aug_tensor, filename, aug_idx, IO_FOLDER)
        total_augmented_saved += 1
            
    # --- Final Summary ---
    final_total_images = 62025 + total_augmented_saved
    print(f"\n✅ Successfully generated and saved **{total_augmented_saved}** additional Random Shift images.")
    print(f"The final total dataset size in '{IO_FOLDER}' is now: **{final_total_images}** images.")
    
# ==================== MAIN EXECUTION ====================
if __name__ == "__main__":
    print("\n" + "=" * 80)
    print("SECOND BATCH AUGMENTATION PIPELINE (IN-PLACE, HYBRID CPU/GPU)")
    print("=" * 80)
    
    try:
        augment_flow_images()
    except Exception as e:
        print(f"\n❌ CRITICAL ERROR: {e}")
        import traceback
        traceback.print_exc()