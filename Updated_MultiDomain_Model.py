"""
MultiDomain_Model.py

Multi-Branch Joint Training Pipeline for Deepfake Detection
Combines Spatial (XceptionNet), Spectral (FrequencyNet), and Temporal (ConvLSTM) models
Uses ALL images with cycled temporal matching
Updated for BALANCED dataset (equal real and fake samples)
"""

import os
import gc
import random
import cv2
import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import torch.optim as optim
import torch.nn.functional as F
from torch.utils.data import Dataset, DataLoader
from sklearn.model_selection import train_test_split
from sklearn.metrics import (classification_report, confusion_matrix, accuracy_score,
                              f1_score, precision_score, recall_score, roc_curve, auc,
                              precision_recall_curve, average_precision_score)
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import seaborn as sns
from torchvision import transforms
from PIL import Image
import warnings
import pickle
from tqdm import tqdm
import time
from itertools import cycle
warnings.filterwarnings('ignore')

# Import architectures from files
from Spatial_Model import XceptionNet
from Spectral_Model import FrequencyNet
from Temporal_Model import TemporalConvLSTM

# Set style
sns.set_style('whitegrid')
plt.rcParams['figure.dpi'] = 300
plt.rcParams['savefig.dpi'] = 300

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
    'label_smoothing': 0.1,  # Label smoothing for balanced dataset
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

# Create output directories
os.makedirs('./Output/Joint_Training_Plots', exist_ok=True)
os.makedirs('./Output/Joint_Models', exist_ok=True)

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

# ==================== MULTI-DOMAIN DATASET ====================
class MultiDomainDataset(Dataset):
    """
    Dataset that loads images from all three domains (Spatial, Spectral, Temporal)
    """
    def __init__(self, samples, transform=None):
        """
        Args:
            samples: List of sample dictionaries with 'spatial', 'spectral', 'temporal', 'label' keys
            transform: Dictionary with transforms for each domain
        """
        self.samples = samples
        self.transform = transform if transform else {}
        
    def __len__(self):
        return len(self.samples)
    
    def __getitem__(self, idx):
        try:
            sample = self.samples[idx]
            spatial_path = sample['spatial']
            spectral_path = sample['spectral']
            temporal_path = sample['temporal']
            label = sample['label']
            
            # Load Spatial image
            spatial_img = self.load_and_transform(spatial_path, 'spatial')
            
            # Load Spectral image
            spectral_img = self.load_and_transform(spectral_path, 'spectral')
            
            # Load Temporal image
            temporal_img = self.load_and_transform(temporal_path, 'temporal')
            
            label_tensor = torch.tensor(int(label), dtype=torch.long)
            
            return spatial_img, spectral_img, temporal_img, label_tensor
            
        except Exception as e:
            print(f"Error loading sample {idx}: {e}")
            # Return zero tensors as fallback
            return (torch.zeros(3, CONFIG['image_size'], CONFIG['image_size']),
                    torch.zeros(3, CONFIG['image_size'], CONFIG['image_size']),
                    torch.zeros(3, CONFIG['image_size'], CONFIG['image_size']),
                    torch.tensor(0, dtype=torch.long))
    
    def load_and_transform(self, img_path, domain):
        """Load and transform image for specific domain"""
        image = cv2.imread(img_path)
        if image is None:
            raise ValueError(f"Failed to load image: {img_path}")
        
        image = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)
        image = Image.fromarray(image)
        
        # Apply domain-specific transform
        if domain in self.transform:
            image = self.transform[domain](image)
        else:
            # Default transform
            transform = transforms.Compose([
                transforms.Resize((CONFIG['image_size'], CONFIG['image_size'])),
                transforms.ToTensor(),
                transforms.Normalize(mean=[0.5, 0.5, 0.5], std=[0.5, 0.5, 0.5])
            ])
            image = transform(image)
        
        return image

# ==================== MULTI-BRANCH FUSION MODEL ====================
class MultiBranchFusionModel(nn.Module):
    """
    Multi-branch architecture that jointly trains on Spatial, Spectral, and Temporal domains
    Each branch extracts domain-specific embeddings which are fused for final classification
    """
    def __init__(self, num_classes=2, fusion_type='concatenate', dropout_rate=0.3):
        super(MultiBranchFusionModel, self).__init__()
        
        self.fusion_type = fusion_type
        
        # Branch 1: Spatial (XceptionNet) - Extract features before final FC
        self.spatial_branch = XceptionNet(num_classes=num_classes, dropout_rate=dropout_rate)
        # Remove final classification layer to get embeddings
        self.spatial_embedding_dim = 512
        
        # Branch 2: Spectral (FrequencyNet)
        self.spectral_branch = FrequencyNet(num_classes=num_classes, dropout_rate=dropout_rate)
        self.spectral_embedding_dim = 256
        
        # Branch 3: Temporal (ConvLSTM)
        self.temporal_branch = TemporalConvLSTM(num_classes=num_classes, dropout_rate=dropout_rate)
        self.temporal_embedding_dim = 128
        
        # Fusion layer
        if fusion_type == 'concatenate':
            fusion_input_dim = self.spatial_embedding_dim + self.spectral_embedding_dim + self.temporal_embedding_dim
            self.fusion_layer = nn.Sequential(
                nn.Linear(fusion_input_dim, 512),
                nn.BatchNorm1d(512),
                nn.ReLU(inplace=True),
                nn.Dropout(0.4),
                nn.Linear(512, 256),
                nn.BatchNorm1d(256),
                nn.ReLU(inplace=True),
                nn.Dropout(0.3),
                nn.Linear(256, num_classes)
            )
        elif fusion_type == 'weighted':
            # Learnable fusion weights
            self.spatial_weight = nn.Parameter(torch.tensor(1.0))
            self.spectral_weight = nn.Parameter(torch.tensor(1.0))
            self.temporal_weight = nn.Parameter(torch.tensor(1.0))
            
            fusion_input_dim = self.spatial_embedding_dim + self.spectral_embedding_dim + self.temporal_embedding_dim
            self.fusion_layer = nn.Sequential(
                nn.Linear(fusion_input_dim, 256),
                nn.BatchNorm1d(256),
                nn.ReLU(inplace=True),
                nn.Dropout(0.3),
                nn.Linear(256, num_classes)
            )
        
        self._initialize_weights()
    
    def _initialize_weights(self):
        for m in self.fusion_layer.modules():
            if isinstance(m, nn.Linear):
                nn.init.kaiming_normal_(m.weight, mode='fan_out', nonlinearity='relu')
                if m.bias is not None:
                    nn.init.constant_(m.bias, 0)
    
    def forward(self, spatial_input, spectral_input, temporal_input):
        """
        Forward pass through all branches and fusion
        """
        # Extract embeddings from each branch (before final classification)
        
        # Spatial branch embedding
        x_spatial = self.spatial_branch.conv1(spatial_input)
        x_spatial = self.spatial_branch.bn1(x_spatial)
        x_spatial = self.spatial_branch.relu1(x_spatial)
        x_spatial = self.spatial_branch.conv2(x_spatial)
        x_spatial = self.spatial_branch.bn2(x_spatial)
        x_spatial = self.spatial_branch.relu2(x_spatial)
        x_spatial = self.spatial_branch.block1(x_spatial)
        x_spatial = self.spatial_branch.block2(x_spatial)
        x_spatial = self.spatial_branch.block3(x_spatial)
        x_spatial = self.spatial_branch.block4(x_spatial)
        x_spatial = self.spatial_branch.block5(x_spatial)
        x_spatial = self.spatial_branch.block6(x_spatial)
        x_spatial = self.spatial_branch.block7(x_spatial)
        x_spatial = self.spatial_branch.block8(x_spatial)
        x_spatial = self.spatial_branch.block9(x_spatial)
        x_spatial = self.spatial_branch.block10(x_spatial)
        x_spatial = self.spatial_branch.block11(x_spatial)
        x_spatial = self.spatial_branch.block12(x_spatial)
        x_spatial = self.spatial_branch.conv3(x_spatial)
        x_spatial = self.spatial_branch.bn3(x_spatial)
        x_spatial = self.spatial_branch.relu3(x_spatial)
        x_spatial = self.spatial_branch.conv4(x_spatial)
        x_spatial = self.spatial_branch.bn4(x_spatial)
        x_spatial = self.spatial_branch.relu4(x_spatial)
        x_spatial = self.spatial_branch.avgpool(x_spatial)
        x_spatial = x_spatial.view(x_spatial.size(0), -1)
        x_spatial = self.spatial_branch.dropout(x_spatial)
        x_spatial = self.spatial_branch.fc1(x_spatial)
        x_spatial = self.spatial_branch.bn_fc1(x_spatial)
        x_spatial = self.spatial_branch.relu_fc1(x_spatial)
        spatial_embedding = self.spatial_branch.dropout_fc1(x_spatial)
        
        # Spectral branch embedding
        x_spectral = self.spectral_branch.block1(spectral_input)
        x_spectral = self.spectral_branch.block2(x_spectral)
        x_spectral = self.spectral_branch.block3(x_spectral)
        x_spectral = self.spectral_branch.block4(x_spectral)
        x_spectral = self.spectral_branch.block5(x_spectral)
        x_spectral = self.spectral_branch.avgpool(x_spectral)
        x_spectral = x_spectral.view(x_spectral.size(0), -1)
        x_spectral = self.spectral_branch.dropout(x_spectral)
        x_spectral = self.spectral_branch.fc1(x_spectral)
        x_spectral = self.spectral_branch.bn_fc1(x_spectral)
        x_spectral = self.spectral_branch.relu_fc1(x_spectral)
        spectral_embedding = self.spectral_branch.dropout_fc1(x_spectral)
        
        # Temporal branch embedding
        batch_size = temporal_input.size(0)
        features = self.temporal_branch.feature_extractor(temporal_input)
        _, _, h, w = features.size()
        h_state, c_state = self.temporal_branch.convlstm.init_hidden(batch_size, (h, w))
        h_state, c_state = self.temporal_branch.convlstm(features, (h_state, c_state))
        output = self.temporal_branch.post_lstm(h_state)
        output = output.view(output.size(0), -1)
        output = self.temporal_branch.dropout(output)
        output = self.temporal_branch.fc1(output)
        output = self.temporal_branch.bn_fc1(output)
        output = self.temporal_branch.relu_fc1(output)
        temporal_embedding = self.temporal_branch.dropout_fc1(output)
        
        # Fusion
        if self.fusion_type == 'concatenate':
            fused = torch.cat([spatial_embedding, spectral_embedding, temporal_embedding], dim=1)
        elif self.fusion_type == 'weighted':
            # Weighted concatenation
            spatial_weighted = spatial_embedding * torch.sigmoid(self.spatial_weight)
            spectral_weighted = spectral_embedding * torch.sigmoid(self.spectral_weight)
            temporal_weighted = temporal_embedding * torch.sigmoid(self.temporal_weight)
            fused = torch.cat([spatial_weighted, spectral_weighted, temporal_weighted], dim=1)
        
        # Final classification
        output = self.fusion_layer(fused)
        
        return output, spatial_embedding, spectral_embedding, temporal_embedding

# ==================== VISUALIZATION FUNCTIONS ====================
def plot_training_curves(train_losses, val_losses, train_accs, val_accs, save_dir):
    """Plot 1: Training curves"""
    fig, axes = plt.subplots(1, 2, figsize=(16, 6))
    epochs = range(1, len(train_losses) + 1)
    
    # Loss
    axes[0].plot(epochs, train_losses, 'b-o', label='Train Loss', linewidth=2, markersize=5)
    axes[0].plot(epochs, val_losses, 'r-s', label='Val Loss', linewidth=2, markersize=5)
    axes[0].set_title('Training and Validation Loss', fontsize=14, fontweight='bold')
    axes[0].set_xlabel('Epoch', fontsize=12)
    axes[0].set_ylabel('Loss', fontsize=12)
    axes[0].legend(fontsize=11)
    axes[0].grid(True, alpha=0.3)
    
    # Accuracy
    axes[1].plot(epochs, train_accs, 'b-o', label='Train Acc', linewidth=2, markersize=5)
    axes[1].plot(epochs, val_accs, 'r-s', label='Val Acc', linewidth=2, markersize=5)
    axes[1].set_title('Training and Validation Accuracy', fontsize=14, fontweight='bold')
    axes[1].set_xlabel('Epoch', fontsize=12)
    axes[1].set_ylabel('Accuracy (%)', fontsize=12)
    axes[1].legend(fontsize=11)
    axes[1].grid(True, alpha=0.3)
    
    plt.tight_layout()
    plt.savefig(f'{save_dir}/01_training_curves.png', dpi=300, bbox_inches='tight')
    plt.close()
    print("✅ Saved: 01_training_curves.png")

def plot_confusion_matrices(y_true, y_pred, class_names, save_dir):
    """Plot 2 & 3: Confusion matrices"""
    cm = confusion_matrix(y_true, y_pred)
    
    # Counts
    fig, axes = plt.subplots(1, 2, figsize=(16, 6))
    
    sns.heatmap(cm, annot=True, fmt='d', cmap='Blues', xticklabels=class_names,
                yticklabels=class_names, ax=axes[0], cbar_kws={'label': 'Count'})
    axes[0].set_title('Confusion Matrix (Counts)', fontsize=14, fontweight='bold')
    axes[0].set_ylabel('True Label', fontsize=12)
    axes[0].set_xlabel('Predicted Label', fontsize=12)
    
    # Normalized
    cm_norm = cm.astype('float') / cm.sum(axis=1)[:, np.newaxis]
    sns.heatmap(cm_norm, annot=True, fmt='.2%', cmap='RdYlGn', xticklabels=class_names,
                yticklabels=class_names, ax=axes[1], cbar_kws={'label': 'Percentage'})
    axes[1].set_title('Confusion Matrix (Normalized)', fontsize=14, fontweight='bold')
    axes[1].set_ylabel('True Label', fontsize=12)
    axes[1].set_xlabel('Predicted Label', fontsize=12)
    
    plt.tight_layout()
    plt.savefig(f'{save_dir}/02_confusion_matrices.png', dpi=300, bbox_inches='tight')
    plt.close()
    print("✅ Saved: 02_confusion_matrices.png")

def plot_roc_curve(y_true, y_scores, save_dir):
    """Plot 3: ROC curve"""
    fpr, tpr, _ = roc_curve(y_true, y_scores)
    roc_auc = auc(fpr, tpr)
    
    plt.figure(figsize=(10, 8))
    plt.plot(fpr, tpr, color='darkorange', lw=3, label=f'ROC curve (AUC = {roc_auc:.4f})')
    plt.plot([0, 1], [0, 1], color='navy', lw=2, linestyle='--', label='Random')
    plt.xlim([0.0, 1.0])
    plt.ylim([0.0, 1.05])
    plt.xlabel('False Positive Rate', fontsize=12)
    plt.ylabel('True Positive Rate', fontsize=12)
    plt.title('ROC Curve - Joint Multi-Domain Model', fontsize=14, fontweight='bold')
    plt.legend(loc="lower right", fontsize=11)
    plt.grid(True, alpha=0.3)
    plt.tight_layout()
    plt.savefig(f'{save_dir}/03_roc_curve.png', dpi=300, bbox_inches='tight')
    plt.close()
    print("✅ Saved: 03_roc_curve.png")
    
    return roc_auc

def plot_precision_recall_curve(y_true, y_scores, save_dir):
    """Plot 4: Precision-Recall curve"""
    precision, recall, _ = precision_recall_curve(y_true, y_scores)
    avg_precision = average_precision_score(y_true, y_scores)
    
    plt.figure(figsize=(10, 8))
    plt.plot(recall, precision, color='blue', lw=3, label=f'PR curve (AP = {avg_precision:.4f})')
    plt.xlabel('Recall', fontsize=12)
    plt.ylabel('Precision', fontsize=12)
    plt.title('Precision-Recall Curve - Joint Multi-Domain Model', fontsize=14, fontweight='bold')
    plt.legend(loc="lower left", fontsize=11)
    plt.grid(True, alpha=0.3)
    plt.xlim([0.0, 1.0])
    plt.ylim([0.0, 1.05])
    plt.tight_layout()
    plt.savefig(f'{save_dir}/04_precision_recall_curve.png', dpi=300, bbox_inches='tight')
    plt.close()
    print("✅ Saved: 04_precision_recall_curve.png")

def plot_per_class_metrics(y_true, y_pred, class_names, save_dir):
    """Plot 5: Per-class metrics"""
    precision = precision_score(y_true, y_pred, average=None)
    recall = recall_score(y_true, y_pred, average=None)
    f1 = f1_score(y_true, y_pred, average=None)
    
    x = np.arange(len(class_names))
    width = 0.25
    
    plt.figure(figsize=(12, 7))
    plt.bar(x - width, precision, width, label='Precision', color='skyblue')
    plt.bar(x, recall, width, label='Recall', color='lightcoral')
    plt.bar(x + width, f1, width, label='F1-Score', color='lightgreen')
    plt.xlabel('Class', fontsize=12)
    plt.ylabel('Score', fontsize=12)
    plt.title('Per-Class Performance Metrics', fontsize=14, fontweight='bold')
    plt.xticks(x, class_names)
    plt.ylim([0, 1.1])
    plt.legend(fontsize=11)
    plt.grid(True, alpha=0.3, axis='y')
    plt.tight_layout()
    plt.savefig(f'{save_dir}/05_per_class_metrics.png', dpi=300, bbox_inches='tight')
    plt.close()
    print("✅ Saved: 05_per_class_metrics.png")

def plot_f1_and_learning_rate(f1_scores, lr_history, save_dir):
    """Plot 6: F1 score and learning rate progression"""
    fig, axes = plt.subplots(1, 2, figsize=(16, 6))
    epochs = range(1, len(f1_scores) + 1)
    
    # F1 Score
    axes[0].plot(epochs, f1_scores, 'g-o', label='Val F1 Score', linewidth=2, markersize=5)
    axes[0].axhline(y=max(f1_scores), color='r', linestyle='--', label=f'Best: {max(f1_scores):.4f}')
    axes[0].set_title('F1 Score Progression', fontsize=14, fontweight='bold')
    axes[0].set_xlabel('Epoch', fontsize=12)
    axes[0].set_ylabel('F1 Score', fontsize=12)
    axes[0].legend(fontsize=11)
    axes[0].grid(True, alpha=0.3)
    
    # Learning Rate
    axes[1].plot(epochs, lr_history, 'b-o', linewidth=2, markersize=5)
    axes[1].set_title('Learning Rate Schedule', fontsize=14, fontweight='bold')
    axes[1].set_xlabel('Epoch', fontsize=12)
    axes[1].set_ylabel('Learning Rate', fontsize=12)
    axes[1].set_yscale('log')
    axes[1].grid(True, alpha=0.3)
    
    plt.tight_layout()
    plt.savefig(f'{save_dir}/06_f1_and_lr.png', dpi=300, bbox_inches='tight')
    plt.close()
    print("✅ Saved: 06_f1_and_lr.png")

def plot_training_time_analysis(epoch_times, save_dir):
    """Plot 7: Training time analysis"""
    fig, axes = plt.subplots(1, 2, figsize=(16, 6))
    epochs = range(1, len(epoch_times) + 1)
    
    # Per-epoch time
    axes[0].plot(epochs, epoch_times, 'purple', linewidth=2, marker='o', markersize=5)
    axes[0].set_title('Per-Epoch Training Time', fontsize=14, fontweight='bold')
    axes[0].set_xlabel('Epoch', fontsize=12)
    axes[0].set_ylabel('Time (seconds)', fontsize=12)
    axes[0].grid(True, alpha=0.3)
    
    # Cumulative time
    cumulative_time = np.cumsum(epoch_times)
    axes[1].plot(epochs, cumulative_time, 'orange', linewidth=2, marker='s', markersize=5)
    axes[1].set_title('Cumulative Training Time', fontsize=14, fontweight='bold')
    axes[1].set_xlabel('Epoch', fontsize=12)
    axes[1].set_ylabel('Time (seconds)', fontsize=12)
    axes[1].grid(True, alpha=0.3)
    
    plt.tight_layout()
    plt.savefig(f'{save_dir}/07_training_time.png', dpi=300, bbox_inches='tight')
    plt.close()
    print("✅ Saved: 07_training_time.png")

def plot_overfitting_analysis(train_accs, val_accs, train_losses, val_losses, save_dir):
    """Plot 8: Overfitting analysis"""
    fig, axes = plt.subplots(1, 2, figsize=(16, 6))
    epochs = range(1, len(train_accs) + 1)
    
    # Accuracy gap
    acc_gap = np.array(train_accs) - np.array(val_accs)
    axes[0].plot(epochs, acc_gap, 'red', linewidth=2, marker='o', markersize=5)
    axes[0].axhline(y=0, color='black', linestyle='--', alpha=0.5)
    axes[0].set_title('Train-Val Accuracy Gap (Overfitting Indicator)', fontsize=14, fontweight='bold')
    axes[0].set_xlabel('Epoch', fontsize=12)
    axes[0].set_ylabel('Accuracy Gap (%)', fontsize=12)
    axes[0].grid(True, alpha=0.3)
    
    # Loss gap
    loss_gap = np.array(val_losses) - np.array(train_losses)
    axes[1].plot(epochs, loss_gap, 'brown', linewidth=2, marker='s', markersize=5)
    axes[1].axhline(y=0, color='black', linestyle='--', alpha=0.5)
    axes[1].set_title('Val-Train Loss Gap', fontsize=14, fontweight='bold')
    axes[1].set_xlabel('Epoch', fontsize=12)
    axes[1].set_ylabel('Loss Gap', fontsize=12)
    axes[1].grid(True, alpha=0.3)
    
    plt.tight_layout()
    plt.savefig(f'{save_dir}/08_overfitting_analysis.png', dpi=300, bbox_inches='tight')
    plt.close()
    print("✅ Saved: 08_overfitting_analysis.png")

def plot_class_distribution(train_labels, val_labels, test_labels, class_names, save_dir):
    """Plot 9: Class distribution across splits"""
    fig, axes = plt.subplots(1, 3, figsize=(18, 5))
    
    for ax, labels, title in zip(axes, [train_labels, val_labels, test_labels], 
                                   ['Training Set', 'Validation Set', 'Test Set']):
        unique, counts = np.unique(labels, return_counts=True)
        ax.bar([class_names[i] for i in unique], counts, color=['green', 'red'])
        ax.set_title(title, fontsize=14, fontweight='bold')
        ax.set_ylabel('Count', fontsize=12)
        ax.grid(True, alpha=0.3, axis='y')
        
        # Add count labels on bars
        for i, (u, c) in enumerate(zip(unique, counts)):
            ax.text(i, c, str(c), ha='center', va='bottom', fontsize=10, fontweight='bold')
    
    plt.tight_layout()
    plt.savefig(f'{save_dir}/09_class_distribution.png', dpi=300, bbox_inches='tight')
    plt.close()
    print("✅ Saved: 09_class_distribution.png")

def plot_prediction_confidence(y_scores, y_true, save_dir):
    """Plot 10: Prediction confidence distribution"""
    fig, axes = plt.subplots(1, 2, figsize=(16, 6))
    
    # Separate by true class
    real_scores = y_scores[np.array(y_true) == 0]
    fake_scores = y_scores[np.array(y_true) == 1]
    
    # Histogram
    axes[0].hist(real_scores, bins=30, alpha=0.6, label='Real', color='green', edgecolor='black')
    axes[0].hist(fake_scores, bins=30, alpha=0.6, label='Fake', color='red', edgecolor='black')
    axes[0].set_title('Prediction Confidence Distribution', fontsize=14, fontweight='bold')
    axes[0].set_xlabel('Fake Class Probability', fontsize=12)
    axes[0].set_ylabel('Frequency', fontsize=12)
    axes[0].legend(fontsize=11)
    axes[0].grid(True, alpha=0.3)
    
    # Box plot
    axes[1].boxplot([real_scores, fake_scores], labels=['Real', 'Fake'], 
                     patch_artist=True, 
                     boxprops=dict(facecolor='lightblue'),
                     medianprops=dict(color='red', linewidth=2))
    axes[1].set_title('Confidence Score Box Plot', fontsize=14, fontweight='bold')
    axes[1].set_ylabel('Fake Class Probability', fontsize=12)
    axes[1].grid(True, alpha=0.3)
    
    plt.tight_layout()
    plt.savefig(f'{save_dir}/10_prediction_confidence.png', dpi=300, bbox_inches='tight')
    plt.close()
    print("✅ Saved: 10_prediction_confidence.png")

def plot_comprehensive_dashboard(metrics_dict, save_dir):
    """Plot 11: Comprehensive training dashboard"""
    fig = plt.figure(figsize=(20, 12))
    gs = fig.add_gridspec(3, 4, hspace=0.3, wspace=0.3)
    
    fig.suptitle('Joint Multi-Domain Training - Comprehensive Dashboard', 
                 fontsize=18, fontweight='bold', y=0.98)
    
    epochs = range(1, len(metrics_dict['train_losses']) + 1)
    
    # 1. Loss curves
    ax1 = fig.add_subplot(gs[0, :2])
    ax1.plot(epochs, metrics_dict['train_losses'], 'b-', label='Train', linewidth=2)
    ax1.plot(epochs, metrics_dict['val_losses'], 'r-', label='Val', linewidth=2)
    ax1.set_title('Loss Curves')
    ax1.set_xlabel('Epoch')
    ax1.set_ylabel('Loss')
    ax1.legend()
    ax1.grid(True, alpha=0.3)
    
    # 2. Accuracy curves
    ax2 = fig.add_subplot(gs[1, :2])
    ax2.plot(epochs, metrics_dict['train_accs'], 'b-', label='Train', linewidth=2)
    ax2.plot(epochs, metrics_dict['val_accs'], 'r-', label='Val', linewidth=2)
    ax2.set_title('Accuracy Curves')
    ax2.set_xlabel('Epoch')
    ax2.set_ylabel('Accuracy (%)')
    ax2.legend()
    ax2.grid(True, alpha=0.3)
    
    # 3. F1 score
    ax3 = fig.add_subplot(gs[2, :2])
    ax3.plot(epochs, metrics_dict['f1_scores'], 'g-', label='Val F1', linewidth=2)
    ax3.axhline(y=max(metrics_dict['f1_scores']), color='r', linestyle='--')
    ax3.set_title('F1 Score Progression')
    ax3.set_xlabel('Epoch')
    ax3.set_ylabel('F1 Score')
    ax3.legend()
    ax3.grid(True, alpha=0.3)
    
    # 4. Test metrics (text)
    ax4 = fig.add_subplot(gs[0, 2:])
    ax4.axis('off')
    test_text = f"""
    FINAL TEST METRICS
    
    Accuracy: {metrics_dict['test_acc']:.4f} ({metrics_dict['test_acc']*100:.2f}%)
    Precision: {metrics_dict['test_precision']:.4f}
    Recall: {metrics_dict['test_recall']:.4f}
    F1 Score: {metrics_dict['test_f1']:.4f}
    ROC AUC: {metrics_dict['roc_auc']:.4f}
    
    Best Val F1: {max(metrics_dict['f1_scores']):.4f}
    """
    ax4.text(0.1, 0.5, test_text, fontsize=11, verticalalignment='center',
             bbox=dict(boxstyle='round', facecolor='lightblue', alpha=0.7),
             fontfamily='monospace')
    
    # 5. Training config (text)
    ax5 = fig.add_subplot(gs[1, 2:])
    ax5.axis('off')
    config_text = f"""
    TRAINING CONFIGURATION
    
    Model: Multi-Branch Fusion
    Branches: Spatial + Spectral + Temporal
    Fusion: {CONFIG['fusion_type']}
    Loss: CrossEntropy (Balanced Dataset)
    
    Epochs: {len(epochs)}
    Batch Size: {CONFIG['batch_size']}
    Learning Rate: {CONFIG['learning_rate']}
    Label Smoothing: {CONFIG['label_smoothing']}
    Image Size: {CONFIG['image_size']}x{CONFIG['image_size']}
    
    Total Time: {metrics_dict['total_time']:.1f}s
    Avg Epoch Time: {np.mean(metrics_dict['epoch_times']):.1f}s
    """
    ax5.text(0.1, 0.5, config_text, fontsize=10, verticalalignment='center',
             bbox=dict(boxstyle='round', facecolor='lightgreen', alpha=0.7),
             fontfamily='monospace')
    
    # 6. Dataset info (text)
    ax6 = fig.add_subplot(gs[2, 2:])
    ax6.axis('off')
    dataset_text = f"""
    DATASET INFORMATION
    
    Total Samples: {metrics_dict['total_samples']}
    Train: {metrics_dict['train_samples']}
    Val: {metrics_dict['val_samples']}
    Test: {metrics_dict['test_samples']}
    
    Classes: Real, Fake (BALANCED)
    Real/Fake Ratio: 1:1
    """
    ax6.text(0.1, 0.5, dataset_text, fontsize=10, verticalalignment='center',
             bbox=dict(boxstyle='round', facecolor='lightyellow', alpha=0.7),
             fontfamily='monospace')
    
    plt.savefig(f'{save_dir}/11_comprehensive_dashboard.png', dpi=300, bbox_inches='tight')
    plt.close()
    print("✅ Saved: 11_comprehensive_dashboard.png")

def plot_metrics_comparison_table(metrics_dict, save_dir):
    """Plot 12: Metrics comparison table"""
    fig, ax = plt.subplots(figsize=(10, 6))
    ax.axis('tight')
    ax.axis('off')
    
    table_data = [
        ['Metric', 'Value'],
        ['Test Accuracy', f"{metrics_dict['test_acc']*100:.2f}%"],
        ['Test Precision', f"{metrics_dict['test_precision']:.4f}"],
        ['Test Recall', f"{metrics_dict['test_recall']:.4f}"],
        ['Test F1 Score', f"{metrics_dict['test_f1']:.4f}"],
        ['ROC AUC', f"{metrics_dict['roc_auc']:.4f}"],
        ['Best Val F1', f"{max(metrics_dict['f1_scores']):.4f}"],
        ['Total Epochs', f"{len(metrics_dict['train_losses'])}"],
        ['Training Time', f"{metrics_dict['total_time']:.1f}s"],
    ]
    
    table = ax.table(cellText=table_data, cellLoc='left', loc='center',
                     colWidths=[0.5, 0.5])
    table.auto_set_font_size(False)
    table.set_fontsize(11)
    table.scale(1, 2)
    
    # Style header row
    for i in range(2):
        table[(0, i)].set_facecolor('#4CAF50')
        table[(0, i)].set_text_props(weight='bold', color='white')
    
    # Alternate row colors
    for i in range(1, len(table_data)):
        for j in range(2):
            if i % 2 == 0:
                table[(i, j)].set_facecolor('#f1f1f2')
    
    plt.title('Final Metrics Summary Table', fontsize=14, fontweight='bold', pad=20)
    plt.savefig(f'{save_dir}/12_metrics_table.png', dpi=300, bbox_inches='tight')
    plt.close()
    print("✅ Saved: 12_metrics_table.png")

# ==================== TRAINING FUNCTION ====================
def train_joint_model():
    """
    Main training function for joint multi-domain model
    Uses standard CrossEntropyLoss with label smoothing for balanced dataset
    """
    print("\n" + "=" * 80)
    print("🚀 JOINT MULTI-DOMAIN DEEPFAKE DETECTION TRAINING")
    print("=" * 80)
    print(f"Device: {CONFIG['device']}")
    print(f"Image Size: {CONFIG['image_size']}x{CONFIG['image_size']}")
    print(f"Fusion Type: {CONFIG['fusion_type']}")
    print(f"Loss Function: CrossEntropyLoss (Balanced Dataset)")
    print(f"Label Smoothing: {CONFIG['label_smoothing']}")
    
    # Build joint sample list using ALL images
    samples = build_joint_sample_list(base_dir='./Output')
    
    if len(samples) == 0:
        raise ValueError("No samples found! Check your data directories.")
    
    # Extract labels for stratification
    labels = [s['label'] for s in samples]
    
    # Check class balance
    unique, counts = np.unique(labels, return_counts=True)
    total_samples = len(labels)
    print(f"\n⚖️ Class Distribution:")
    for cls_idx, count in zip(unique, counts):
        cls_name = 'Real' if cls_idx == 0 else 'Fake'
        percentage = (count / total_samples) * 100
        print(f"   {cls_name}: {count} samples ({percentage:.2f}%)")
    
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
    
    # Loss and optimizer - Using CrossEntropyLoss with label smoothing for balanced dataset
    criterion = nn.CrossEntropyLoss(label_smoothing=CONFIG['label_smoothing'])
    optimizer = optim.AdamW(model.parameters(), lr=CONFIG['learning_rate'], weight_decay=0.01)
    scheduler = optim.lr_scheduler.ReduceLROnPlateau(optimizer, mode='max', factor=0.5, patience=5)
    
    print(f"\n💡 Loss Function: CrossEntropyLoss with label smoothing={CONFIG['label_smoothing']}")
    print(f"💡 Optimizer: AdamW (lr={CONFIG['learning_rate']}, weight_decay=0.01)")
    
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
    
    print("\n📋 Classification Report:")
    print(classification_report(all_labels_test, all_preds, target_names=class_names, digits=4))
    
    # Per-class accuracy
    print("\n📊 Per-Class Test Accuracy:")
    for class_idx, class_name in enumerate(class_names):
        mask = np.array(all_labels_test) == class_idx
        if mask.sum() > 0:
            class_acc = (np.array(all_preds)[mask] == np.array(all_labels_test)[mask]).mean() * 100
            class_samples = mask.sum()
            print(f"   {class_name}: {class_acc:.2f}% ({class_samples} samples)")
    
    # ==================== GENERATE VISUALIZATIONS ====================
    print("\n" + "=" * 80)
    print("📊 GENERATING VISUALIZATION PLOTS FOR REPORT")
    print("=" * 80)
    
    save_dir = './Output/Joint_Training_Plots'
    
    # Extract train/val/test labels for class distribution
    train_labels = [s['label'] for s in train_samples]
    val_labels = [s['label'] for s in val_samples]
    test_labels = [s['label'] for s in test_samples]
    
    print("\n📈 Generating plots...")
    plot_training_curves(train_losses, val_losses, train_accuracies, val_accuracies, save_dir)
    plot_confusion_matrices(all_labels_test, all_preds, class_names, save_dir)
    roc_auc = plot_roc_curve(all_labels_test, all_scores, save_dir)
    plot_precision_recall_curve(all_labels_test, all_scores, save_dir)
    plot_per_class_metrics(all_labels_test, all_preds, class_names, save_dir)
    plot_f1_and_learning_rate(f1_scores_history, lr_history, save_dir)
    plot_training_time_analysis(epoch_times, save_dir)
    plot_overfitting_analysis(train_accuracies, val_accuracies, train_losses, val_losses, save_dir)
    plot_class_distribution(train_labels, val_labels, test_labels, class_names, save_dir)
    plot_prediction_confidence(all_scores, all_labels_test, save_dir)
    
    # Comprehensive dashboard
    fake_count = sum(1 for l in labels if l == 1)
    real_count = sum(1 for l in labels if l == 0)
    class_ratio = fake_count / real_count if real_count > 0 else 1.0
    
    metrics_dict = {
        'train_losses': train_losses,
        'val_losses': val_losses,
        'train_accs': train_accuracies,
        'val_accs': val_accuracies,
        'f1_scores': f1_scores_history,
        'test_acc': test_acc,
        'test_precision': test_precision,
        'test_recall': test_recall,
        'test_f1': test_f1,
        'roc_auc': roc_auc,
        'total_time': total_training_time,
        'epoch_times': epoch_times,
        'total_samples': len(samples),
        'train_samples': len(train_samples),
        'val_samples': len(val_samples),
        'test_samples': len(test_samples),
        'class_ratio': class_ratio,
    }
    
    plot_comprehensive_dashboard(metrics_dict, save_dir)
    plot_metrics_comparison_table(metrics_dict, save_dir)
    
    print("\n✅ ALL VISUALIZATIONS GENERATED!")
    print(f"📁 Plots saved in: {save_dir}")
    
    print("\n" + "=" * 80)
    print("✅ JOINT TRAINING COMPLETED SUCCESSFULLY!")
    print("=" * 80)
    print(f"💾 Best model saved: ./Output/Joint_Models/best_joint_model.pth")
    print(f"💾 Class names saved: ./Output/Joint_Models/class_names.pkl")
    print(f"⏱️ Total training time: {total_training_time:.1f}s ({total_training_time/60:.1f} minutes)")
    print(f"📊 Final Test Accuracy: {test_acc * 100:.2f}%")
    print(f"📊 Final Test F1 Score: {test_f1:.4f}")
    
    return model, class_names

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
