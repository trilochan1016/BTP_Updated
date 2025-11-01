import torch
import torch.optim as optim
from torchvision import transforms
import torch.nn.functional as F
from torch.utils.data import Dataset, DataLoader
import torch.nn as nn
from PIL import Image
import numpy as np
import random
import os
import gc
import tqdm
import time
import pickle
import time
from sklearn.model_selection import train_test_split
from sklearn.metrics import (classification_report, confusion_matrix, accuracy_score,
                              f1_score, precision_score, recall_score, roc_curve, auc,
                              precision_recall_curve, average_precision_score)
from itertools import cycle
from MultiDomain_Model import MultiBranchFusionModel
from MultiDomain_Model import MultiDomainDataset


# ==================== GLOBAL CONFIGURATION ====================
CONFIG = {
    'batch_size': 32,  # Reduced for memory efficiency with 3 branches
    'learning_rate': 0.0001,
    'epochs': 50,
    'device': torch.device('cuda' if torch.cuda.is_available() else 'cpu'),
    'num_classes': 2,
    'image_size': 224,  # Unified size as requested
    'num_workers': 12,
    'pin_memory': True,
    'early_stopping_patience': 7,
    'gradient_clip': 1.0,
    'dropout_rate': 0.3,
    'fusion_type': 'concatenate',  # Options: 'concatenate', 'average', 'weighted'
}

CLASSES = ['original', 'Face2Face', 'FaceShifter', 'FaceSwap', 'NeuralTextures']
LABELS = {
    'original': 0,
    'Face2Face': 1,
    'FaceShifter': 1,
    'FaceSwap': 1,
    'NeuralTextures': 1
}
REAL_LABEL_NAME = 'original'

os.makedirs('./Output/Joint_Models', exist_ok=True)

# ==================== FOCAL LOSS ====================
class FocalLoss(nn.Module):
    """Focal Loss for handling class imbalance"""
    def __init__(self, alpha=0.25, gamma=2.0, weight=None):
        super().__init__()
        self.alpha = alpha
        self.gamma = gamma
        self.weight = weight
    
    def forward(self, inputs, targets):
        ce_loss = F.cross_entropy(inputs, targets, reduction='none', weight=self.weight)
        pt = torch.exp(-ce_loss)
        focal_loss = self.alpha * (1 - pt) ** self.gamma * ce_loss
        return focal_loss.mean()

# ==================== BUILD JOINT SAMPLE LIST ====================
def build_joint_sample_list(base_dir='./Output'):
    """
    Build sample list using ALL images with cycled temporal matching
    Ensures maximum data utilization
    """
    samples = []
    
    spatial_base = os.path.join(base_dir, 'Images')
    spectral_base = os.path.join(base_dir, 'Spectral')
    temporal_base = os.path.join(base_dir, 'Temporal')
    
    if not (os.path.isdir(spatial_base) and os.path.isdir(spectral_base) and os.path.isdir(temporal_base)):
        print("❌ ERROR: One or more base directories not found.")
        return samples
    
    print("\n" + "=" * 80)
    print("📂 BUILDING JOINT SAMPLE LIST")
    print("=" * 80)
    print("-> Collecting files per class...")
    
    total_samples_per_class = {}
    
    for subfolder in tqdm(CLASSES, desc="Processing classes"):
        sp_dir = os.path.join(spatial_base, subfolder)
        freq_dir = os.path.join(spectral_base, subfolder)
        temp_dir = os.path.join(temporal_base, subfolder)
        
        if not (os.path.isdir(sp_dir) and os.path.isdir(freq_dir) and os.path.isdir(temp_dir)):
            print(f"   ⚠️ Skipping class {subfolder}: missing folders.")
            continue
        
        # Get all files
        sp_files = sorted([os.path.join(sp_dir, f) for f in os.listdir(sp_dir) 
                          if f.lower().endswith(('.jpg', '.png', '.jpeg', '.bmp'))])
        freq_files = sorted([os.path.join(freq_dir, f) for f in os.listdir(freq_dir) 
                            if f.lower().endswith(('.jpg', '.png', '.jpeg', '.bmp'))])
        temp_files_all = [os.path.join(temp_dir, f) for f in os.listdir(temp_dir) 
                         if f.lower().endswith(('.jpg', '.png', '.jpeg', '.bmp'))]
        
        n_ref = len(sp_files)
        n_temp = len(temp_files_all)
        
        if n_ref == 0 or n_temp == 0:
            print(f"   ⚠️ Skipping class {subfolder}: Reference={n_ref}, Temporal={n_temp}")
            continue
        
        if n_ref != len(freq_files):
            print(f"   ⚠️ WARNING: Spatial/Spectral mismatch in {subfolder}. Skipping.")
            continue
        
        label = LABELS[subfolder]
        
        # Shuffle temporal files and create cycle iterator
        random.shuffle(temp_files_all)
        temp_iterator = cycle(temp_files_all)
        
        # Create samples with cycled temporal files
        for i in range(n_ref):
            samples.append({
                'spatial': sp_files[i],
                'spectral': freq_files[i],
                'temporal': next(temp_iterator),
                'label': label,
                'subfolder': subfolder
            })
        
        total_samples_per_class[subfolder] = n_ref
        print(f"   ✅ Class {subfolder}: Created {n_ref} samples (Spatial={n_ref}, Spectral={len(freq_files)}, Temporal={n_temp})")
    
    # Shuffle all samples
    random.shuffle(samples)
    
    print("\n📊 Sample Collection Summary:")
    print(f"   Total samples: {len(samples)}")
    for cls, count in total_samples_per_class.items():
        print(f"   {cls}: {count} samples")
    
    return samples

# ==================== TRAINING FUNCTION ====================
def train_joint_model():
    """
    Main training function for joint multi-domain model
    """
    print("\n" + "=" * 80)
    print("🚀 JOINT MULTI-DOMAIN DEEPFAKE DETECTION TRAINING")
    print("=" * 80)
    print(f"Device: {CONFIG['device']}")
    print(f"Image Size: {CONFIG['image_size']}x{CONFIG['image_size']}")
    print(f"Fusion Type: {CONFIG['fusion_type']}")
    
    # Build joint sample list using ALL images
    samples = build_joint_sample_list(base_dir='./Output')
    
    if len(samples) == 0:
        raise ValueError("No samples found! Check your data directories.")
    
    # Extract labels for stratification
    labels = [s['label'] for s in samples]
    
    # Compute class weights
    unique, counts = np.unique(labels, return_counts=True)
    total_samples = len(labels)
    class_weights = torch.tensor(total_samples / (len(unique) * counts),
                                   dtype=torch.float32).to(CONFIG['device'])
    print(f"\n⚖️ Class weights: Real={class_weights[0]:.4f}, Fake={class_weights[1]:.4f}")
    
    # Split data: 70% train, 15% val, 15% test
    train_samples, test_samples = train_test_split(
        samples, test_size=0.15, stratify=labels, random_state=42
    )
    train_labels_temp = [s['label'] for s in train_samples]
    train_samples, val_samples = train_test_split(
        train_samples, test_size=0.176, stratify=train_labels_temp, random_state=42
    )
    
    print(f"\n📊 Dataset Split:")
    print(f"   Train: {len(train_samples)} samples")
    print(f"   Val: {len(val_samples)} samples")
    print(f"   Test: {len(test_samples)} samples")
    
    # Data transforms (domain-specific)
    train_transforms = {
        'spatial': transforms.Compose([
            transforms.Resize((CONFIG['image_size'], CONFIG['image_size'])),
            transforms.RandomHorizontalFlip(p=0.5),
            transforms.RandomRotation(degrees=10),
            transforms.ColorJitter(brightness=0.2, contrast=0.2),
            transforms.ToTensor(),
            transforms.Normalize(mean=[0.5, 0.5, 0.5], std=[0.5, 0.5, 0.5])
        ]),
        'spectral': transforms.Compose([
            transforms.Resize((CONFIG['image_size'], CONFIG['image_size'])),
            transforms.RandomHorizontalFlip(p=0.5),
            transforms.ToTensor(),
            transforms.Normalize(mean=[0.5, 0.5, 0.5], std=[0.5, 0.5, 0.5])
        ]),
        'temporal': transforms.Compose([
            transforms.Resize((CONFIG['image_size'], CONFIG['image_size'])),
            transforms.RandomHorizontalFlip(p=0.5),
            transforms.ToTensor(),
            transforms.Normalize(mean=[0.5, 0.5, 0.5], std=[0.5, 0.5, 0.5])
        ])
    }
    
    val_transforms = {
        'spatial': transforms.Compose([
            transforms.Resize((CONFIG['image_size'], CONFIG['image_size'])),
            transforms.ToTensor(),
            transforms.Normalize(mean=[0.5, 0.5, 0.5], std=[0.5, 0.5, 0.5])
        ]),
        'spectral': transforms.Compose([
            transforms.Resize((CONFIG['image_size'], CONFIG['image_size'])),
            transforms.ToTensor(),
            transforms.Normalize(mean=[0.5, 0.5, 0.5], std=[0.5, 0.5, 0.5])
        ]),
        'temporal': transforms.Compose([
            transforms.Resize((CONFIG['image_size'], CONFIG['image_size'])),
            transforms.ToTensor(),
            transforms.Normalize(mean=[0.5, 0.5, 0.5], std=[0.5, 0.5, 0.5])
        ])
    }
    
    # Create datasets
    train_dataset = MultiDomainDataset(train_samples, train_transforms)
    val_dataset = MultiDomainDataset(val_samples, val_transforms)
    test_dataset = MultiDomainDataset(test_samples, val_transforms)
    
    # Create dataloaders
    train_loader = DataLoader(train_dataset, batch_size=CONFIG['batch_size'],
                               shuffle=True, num_workers=CONFIG['num_workers'],
                               pin_memory=CONFIG['pin_memory'], drop_last=True)
    val_loader = DataLoader(val_dataset, batch_size=CONFIG['batch_size'],
                             shuffle=False, num_workers=CONFIG['num_workers'],
                             pin_memory=CONFIG['pin_memory'])
    test_loader = DataLoader(test_dataset, batch_size=CONFIG['batch_size'],
                              shuffle=False, num_workers=CONFIG['num_workers'],
                              pin_memory=CONFIG['pin_memory'])
    
    # Build model
    print("\n🏗️ Building Multi-Branch Fusion Model...")
    model = MultiBranchFusionModel(
        num_classes=CONFIG['num_classes'],
        fusion_type=CONFIG['fusion_type'],
        dropout_rate=CONFIG['dropout_rate']
    ).to(CONFIG['device'])
    
    total_params = sum(p.numel() for p in model.parameters())
    trainable_params = sum(p.numel() for p in model.parameters() if p.requires_grad)
    print(f"📊 Total parameters: {total_params:,}")
    print(f"📊 Trainable parameters: {trainable_params:,}")
    
    # Loss and optimizer
    criterion = FocalLoss(alpha=0.25, gamma=2.0, weight=class_weights)
    optimizer = optim.AdamW(model.parameters(), lr=CONFIG['learning_rate'], weight_decay=0.01)
    scheduler = optim.lr_scheduler.ReduceLROnPlateau(optimizer, mode='max', factor=0.5, patience=5)
    
    # Training tracking
    train_losses, val_losses = [], []
    train_accuracies, val_accuracies = [], []
    f1_scores_history = []
    lr_history = []
    epoch_times = []
    best_val_f1 = 0.0
    patience_counter = 0
    
    class_names = ['Real', 'Fake']
    
    print("\n🔥 Starting joint training...\n")
    training_start_time = time.time()
    
    # Training loop
    for epoch in range(CONFIG['epochs']):
        epoch_start_time = time.time()
        
        # ========== TRAINING PHASE ==========
        model.train()
        train_loss, train_correct, train_total = 0.0, 0, 0
        
        train_pbar = tqdm(train_loader, desc=f"Epoch {epoch+1}/{CONFIG['epochs']} [Train]", ncols=120)
        for spatial, spectral, temporal, labels_batch in train_pbar:
            spatial = spatial.to(CONFIG['device'])
            spectral = spectral.to(CONFIG['device'])
            temporal = temporal.to(CONFIG['device'])
            labels_batch = labels_batch.to(CONFIG['device'])
            
            optimizer.zero_grad()
            outputs, _, _, _ = model(spatial, spectral, temporal)
            loss = criterion(outputs, labels_batch)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), CONFIG['gradient_clip'])
            optimizer.step()
            
            train_loss += loss.item()
            _, predicted = torch.max(outputs, 1)
            train_total += labels_batch.size(0)
            train_correct += (predicted == labels_batch).sum().item()
            
            train_pbar.set_postfix({
                'loss': f'{loss.item():.4f}',
                'acc': f'{100 * train_correct / train_total:.2f}%'
            })
        
        # ========== VALIDATION PHASE ==========
        model.eval()
        val_loss, val_correct, val_total = 0.0, 0, 0
        val_preds, val_labels_list = [], []
        
        with torch.no_grad():
            for spatial, spectral, temporal, labels_batch in val_loader:
                spatial = spatial.to(CONFIG['device'])
                spectral = spectral.to(CONFIG['device'])
                temporal = temporal.to(CONFIG['device'])
                labels_batch = labels_batch.to(CONFIG['device'])
                
                outputs, _, _, _ = model(spatial, spectral, temporal)
                loss = criterion(outputs, labels_batch)
                
                val_loss += loss.item()
                _, predicted = torch.max(outputs, 1)
                val_total += labels_batch.size(0)
                val_correct += (predicted == labels_batch).sum().item()
                
                val_preds.extend(predicted.cpu().numpy())
                val_labels_list.extend(labels_batch.cpu().numpy())
        
        # Calculate metrics
        train_acc = 100 * train_correct / train_total
        val_acc = 100 * val_correct / val_total
        val_f1 = f1_score(val_labels_list, val_preds, average='macro')
        val_precision = precision_score(val_labels_list, val_preds, average='macro')
        val_recall = recall_score(val_labels_list, val_preds, average='macro')
        
        avg_train_loss = train_loss / len(train_loader)
        avg_val_loss = val_loss / len(val_loader)
        
        train_losses.append(avg_train_loss)
        val_losses.append(avg_val_loss)
        train_accuracies.append(train_acc)
        val_accuracies.append(val_acc)
        f1_scores_history.append(val_f1)
        lr_history.append(optimizer.param_groups[0]['lr'])
        
        epoch_time = time.time() - epoch_start_time
        epoch_times.append(epoch_time)
        
        scheduler.step(val_f1)
        
        # Print epoch summary
        print(f'\n{"="*80}')
        print(f'Epoch {epoch+1}/{CONFIG["epochs"]} Summary:')
        print(f'{"="*80}')
        print(f'Train Loss: {avg_train_loss:.4f} | Train Acc: {train_acc:.2f}%')
        print(f'Val Loss: {avg_val_loss:.4f} | Val Acc: {val_acc:.2f}%')
        print(f'Val F1: {val_f1:.4f} | Val Precision: {val_precision:.4f} | Val Recall: {val_recall:.4f}')
        print(f'Time: {epoch_time:.1f}s | LR: {optimizer.param_groups[0]["lr"]:.6f}')
        
        # Save best model
        if val_f1 > best_val_f1:
            best_val_f1 = val_f1
            patience_counter = 0
            torch.save({
                'epoch': epoch,
                'model_state_dict': model.state_dict(),
                'optimizer_state_dict': optimizer.state_dict(),
                'val_f1': val_f1,
                'val_acc': val_acc,
                'config': CONFIG,
            }, './Output/Joint_Models/best_joint_model.pth')
            
            # Save class names
            with open('./Output/Joint_Models/class_names.pkl', 'wb') as f:
                pickle.dump(class_names, f)
            
            print(f'✅ New best model saved! Val F1: {val_f1:.4f}')
        else:
            patience_counter += 1
            print(f'⏳ Patience: {patience_counter}/{CONFIG["early_stopping_patience"]}')
        
        # Early stopping
        if patience_counter >= CONFIG['early_stopping_patience']:
            print(f'\n⚠️ Early stopping triggered at epoch {epoch + 1}')
            break
        
        # Periodic memory cleanup
        if (epoch + 1) % 5 == 0:
            torch.cuda.empty_cache()
            gc.collect()
    
    total_training_time = time.time() - training_start_time
    
    # ==================== FINAL TEST EVALUATION ====================
    print("\n" + "=" * 80)
    print("🧪 FINAL TEST SET EVALUATION")
    print("=" * 80)
    
    # Load best model
    checkpoint = torch.load('./Output/Joint_Models/best_joint_model.pth')
    model.load_state_dict(checkpoint['model_state_dict'])
    model.eval()
    
    all_preds = []
    all_labels_test = []
    all_scores = []
    
    with torch.no_grad():
        for spatial, spectral, temporal, labels_batch in tqdm(test_loader, desc="Testing", ncols=100):
            spatial = spatial.to(CONFIG['device'])
            spectral = spectral.to(CONFIG['device'])
            temporal = temporal.to(CONFIG['device'])
            labels_batch = labels_batch.to(CONFIG['device'])
            
            outputs, _, _, _ = model(spatial, spectral, temporal)
            probabilities = F.softmax(outputs, dim=1)
            _, predicted = torch.max(outputs, 1)
            
            all_preds.extend(predicted.cpu().numpy())
            all_labels_test.extend(labels_batch.cpu().numpy())
            all_scores.extend(probabilities[:, 1].cpu().numpy())
    
    # Calculate final metrics
    test_acc = accuracy_score(all_labels_test, all_preds)
    test_f1 = f1_score(all_labels_test, all_preds, average='macro')
    test_precision = precision_score(all_labels_test, all_preds, average='macro')
    test_recall = recall_score(all_labels_test, all_preds, average='macro')
    
    print("\n" + "=" * 80)
    print("📊 FINAL TEST RESULTS - JOINT MULTI-DOMAIN MODEL")
    print("=" * 80)
    print(f"🎯 Test Accuracy: {test_acc * 100:.2f}%")
    print(f"🎯 Test F1 Score: {test_f1:.4f}")
    print(f"🎯 Test Precision: {test_precision:.4f}")
    print(f"🎯 Test Recall: {test_recall:.4f}")
    print(f"🏆 Best Validation F1: {best_val_f1:.4f}")

# ==================== MAIN ====================
if __name__ == "__main__":
    print("\n" + "=" * 80)
    print("JOINT MULTI-DOMAIN DEEPFAKE DETECTION")
    print("Spatial (XceptionNet) + Spectral (FrequencyNet) + Temporal (ConvLSTM)")
    print("=" * 80)
    
    import sys
    sys.setrecursionlimit(3000)
    
    try:
        # Set random seeds for reproducibility
        torch.manual_seed(42)
        np.random.seed(42)
        random.seed(42)
        if torch.cuda.is_available():
            torch.cuda.manual_seed_all(42)
            torch.backends.cudnn.deterministic = False
            torch.backends.cudnn.benchmark = True
        
        # Train model
        model, class_names = train_joint_model()
        
        print("\n" + "=" * 80)
        print("🎉 ALL PROCESSES COMPLETED SUCCESSFULLY!")
        print("=" * 80)
        
    except KeyboardInterrupt:
        print("\n⚠️ Training interrupted by user")
    except Exception as e:
        print(f"\n❌ ERROR: {e}")
        import traceback
        traceback.print_exc()
    finally:
        # Cleanup
        if torch.cuda.is_available():
            torch.cuda.empty_cache()
        gc.collect()
        print("\n🧹 Cleanup completed")
