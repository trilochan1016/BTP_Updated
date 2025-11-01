import os
import cv2
import random
import numpy as np
from tqdm import tqdm
import albumentations as A
import warnings
warnings.filterwarnings('ignore')

# ==== CONFIGURATION ====
# The root folder where your extracted images are located
OUTPUT_ROOT = './Output/Images/' 
# The specific folder to augment (where the 19,198 images are)
ORIGINAL_FOLDER = 'original'
INPUT_DIR = os.path.join(OUTPUT_ROOT, ORIGINAL_FOLDER)
# Target number of EXTRA augmented images to generate
TARGET_AUGMENTED_COUNT = 49994 

# The GPU leverage is primarily enabled by using highly optimized libraries 
# like Albumentations and OpenCV, which are efficient and can be fed directly 
# into a PyTorch/TensorFlow DataLoader for actual GPU training.

# ==== AUGMENTATION PIPELINE (Mentor Suggested Techniques) ====
# Define a set of robust augmentations:
# 1. Horizontal Flip (Flipping)
# 2. RandomBrightnessContrast (Brightness variation)
# 3. ShiftScaleRotate (Rotation, Scaling, Cropping/Shifting variation)
augmentor = A.Compose([
    A.HorizontalFlip(p=0.5), # 50% chance of horizontal flip
    A.ShiftScaleRotate(
        shift_limit=0.05, 
        scale_limit=0.05, 
        rotate_limit=10, # Up to 10 degrees rotation
        p=0.5, 
        border_mode=cv2.BORDER_CONSTANT, 
        value=0
    ),
    A.RandomBrightnessContrast(
        brightness_limit=0.2, 
        contrast_limit=0.2, 
        p=0.5
    ),
    # You can add more techniques here like A.RandomSizedCrop if needed
])

# ==== AUGMENTATION FUNCTION ====
def augment_original_images():
    """Reads original images, applies augmentation, and saves new images."""
    print("=" * 80)
    print("SPATIAL DOMAIN DATA AUGMENTATION")
    print("=" * 80)
    
    if not os.path.exists(INPUT_DIR):
        print(f"❌ Error: Input directory not found: {INPUT_DIR}")
        return

    # Get all image file names
    image_files = sorted([f for f in os.listdir(INPUT_DIR) if f.lower().endswith(('.jpg', '.jpeg', '.png'))])
    initial_image_count = len(image_files)

    print(f"🖼️ Found **{initial_image_count}** images in '{ORIGINAL_FOLDER}'.")
    print(f"🎯 Target extra images to generate: **{TARGET_AUGMENTED_COUNT}**")
    
    if initial_image_count == 0:
        print("No images found to augment. Exiting.")
        return

    augmented_count = 0
    
    # We use a while loop to continue augmenting until the target is met
    # and use the original images in a round-robin fashion.
    with tqdm(total=TARGET_AUGMENTED_COUNT, desc="Generating Augmented Images") as pbar:
        while augmented_count < TARGET_AUGMENTED_COUNT:
            # Select an image randomly from the original set
            original_filename = random.choice(image_files)
            original_path = os.path.join(INPUT_DIR, original_filename)

            # Read the image using OpenCV (BGR format)
            image = cv2.imread(original_path)
            
            if image is None:
                # Skip if the image can't be read
                print(f"⚠️ Warning: Could not read image: {original_filename}")
                continue

            # Apply the defined augmentation pipeline
            augmented_image_dict = augmentor(image=image)
            augmented_image = augmented_image_dict['image']

            # Create the new augmented file name
            # The format will be Original_Video_{index}_Frame_{count}_Aug_{number}.jpg
            # To preserve the original filename structure, we'll append an '_Aug_{idx}' suffix
            base_name, ext = os.path.splitext(original_filename)
            aug_filename = f"{base_name}_Aug_{augmented_count+1:05d}{ext}"
            aug_path = os.path.join(INPUT_DIR, aug_filename)

            # Save the augmented image
            # Using JPEG quality 95 for consistency with the extraction code
            cv2.imwrite(aug_path, augmented_image, [cv2.IMWRITE_JPEG_QUALITY, 95])

            augmented_count += 1
            pbar.update(1)

    print(f"\n✅ Successfully generated **{augmented_count}** extra augmented images.")
    print(f"Total images now in '{ORIGINAL_FOLDER}': {initial_image_count + augmented_count}")
    print("✅ Augmentation complete.")

# ==================== MAIN EXECUTION ====================
if __name__ == "__main__":
    try:
        augment_original_images()
    except Exception as e:
        print(f"\n❌ CRITICAL ERROR during augmentation: {e}")
        import traceback
        traceback.print_exc()