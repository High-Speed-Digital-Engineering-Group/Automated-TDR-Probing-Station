import os
import cv2
import glob
import numpy as np
import torch
import torch.nn as nn
import torch.optim as optim
import xml.etree.ElementTree as ET
import albumentations as A
from albumentations.pytorch import ToTensorV2
from torch.utils.data import Dataset, DataLoader
import segmentation_models_pytorch as smp
from sklearn.model_selection import GroupShuffleSplit

# ==========================================
# MAX QUALITY CONFIGURATION
# ==========================================
CONFIG = {
    'img_dir': './images',           
    'xml_path': './annotations.xml', 
    
    # 1. RESOLUTION: 1024x1024
    # Max safe size for Jetson Nano RAM (inference) & RTX 3090 VRAM (training)
    'input_size': 1024,               
    
    # 2. BATCH SIZE: 8
    # Fits 1024px images into 24GB VRAM
    'batch_size': 8,                
    
    'epochs': 300,                   
    'learning_rate': 1e-4,
    'device': 'cuda',
    'num_classes': 2,
    
    # 3. DOT SIZE: Radius 10
    # Matches your 20-30px physical dots at 4K resolution
    'dot_radius': 10                 
}

# ==========================================
# HELPER: GAUSSIAN GENERATOR
# ==========================================
def draw_gaussian(heatmap, center, radius, k=1):
    diameter = 2 * radius + 1
    gaussian = gaussian2D((diameter, diameter), sigma=diameter / 4)
    
    x, y = int(center[0]), int(center[1])
    height, width = heatmap.shape[0:2]
    
    left, right = min(x, radius), min(width - x, radius + 1)
    top, bottom = min(y, radius), min(height - y, radius + 1)

    masked_heatmap  = heatmap[y - top:y + bottom, x - left:x + right]
    masked_gaussian = gaussian[radius - top:radius + bottom, radius - left:radius + right]
    
    if min(masked_gaussian.shape) > 0 and min(masked_heatmap.shape) > 0:
        np.maximum(masked_heatmap, masked_gaussian * k, out=masked_heatmap)
    return heatmap

def gaussian2D(shape, sigma=1):
    m, n = [(ss - 1.) / 2. for ss in shape]
    y, x = np.ogrid[-m:m+1,-n:n+1]
    h = np.exp(-(x * x + y * y) / (2 * sigma * sigma))
    h[h < np.finfo(h.dtype).eps * h.max()] = 0
    return h

# ==========================================
# DATA LOADING (Recursive & Robust)
# ==========================================
def load_dataset_metadata(img_dir, xml_path):
    print("Scanning for images (recursively)...")
    extensions = ['**/*.jpg', '**/*.jpeg', '**/*.png', '**/*.JPG', '**/*.PNG']
    all_img_paths = []
    for ext in extensions:
        all_img_paths.extend(glob.glob(os.path.join(img_dir, ext), recursive=True))
    all_img_paths = sorted(list(set(all_img_paths)))
    
    annotations = {}
    if os.path.exists(xml_path):
        tree = ET.parse(xml_path)
        root = tree.getroot()
        for image_tag in root.findall('image'):
            fname = os.path.basename(image_tag.get('name'))
            keypoints = []
            labels = []
            for points_tag in image_tag.findall('points'):
                label_str = points_tag.get('label')
                label_id = 0 if 'circle' in label_str else 1 if 'square' in label_str else -1
                if label_id == -1: continue
                try:
                    for pt in points_tag.get('points').split(';'):
                        x, y = map(float, pt.split(','))
                        keypoints.append((x, y))
                        labels.append(label_id)
                except ValueError: continue
            annotations[fname] = {'points': keypoints, 'labels': labels}
    
    dataset_list = []
    for img_path in all_img_paths:
        fname = os.path.basename(img_path)
        entry = {
            'path': img_path,
            'keypoints': [],
            'labels': [],
            'group_id': 'negative'
        }
        if fname in annotations:
            entry['keypoints'] = annotations[fname]['points']
            entry['labels'] = annotations[fname]['labels']
            entry['group_id'] = fname.split('_image')[0] if '_image' in fname else fname
        dataset_list.append(entry)
        
    print(f"Total Images: {len(dataset_list)}")
    print(f"Positives: {len([d for d in dataset_list if d['keypoints']])}")
    print(f"Negatives: {len([d for d in dataset_list if not d['keypoints']])}")
    return dataset_list

# ==========================================
# DATASET & AUGMENTATION
# ==========================================
class PCBDataset(Dataset):
    def __init__(self, data_list, transform=None):
        self.data = data_list
        self.transform = transform

    def __len__(self):
        return len(self.data)

    def __getitem__(self, idx):
        item = self.data[idx]
        image = cv2.imread(item['path'])
        if image is None: raise ValueError(f"Error loading {item['path']}")
        image = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)
        
        if self.transform:
            augmented = self.transform(image=image, keypoints=item['keypoints'], class_labels=item['labels'])
            image = augmented['image']
            keypoints = augmented['keypoints']
            labels = augmented['class_labels']
        else:
            keypoints, labels = item['keypoints'], item['labels']

        _, H, W = image.shape
        mask = np.zeros((CONFIG['num_classes'], H, W), dtype=np.float32)
        
        for (cx, cy), label_id in zip(keypoints, labels):
            if 0 <= cx < W and 0 <= cy < H:
                draw_gaussian(mask[int(label_id)], (cx, cy), radius=CONFIG['dot_radius'])
        
        return image, torch.from_numpy(mask)

def get_transforms():
    return A.Compose([
        A.Perspective(scale=(0.02, 0.05), p=0.3),
        
        # BORDER_CONSTANT is critical for 1024px rotations to avoid artifacts
        A.ShiftScaleRotate(shift_limit=0.05, scale_limit=0.1, rotate_limit=15, 
                           border_mode=cv2.BORDER_CONSTANT, value=0, p=0.7),
                           
        A.RandomCrop(width=CONFIG['input_size'], height=CONFIG['input_size']),
        A.HorizontalFlip(p=0.5),
        A.VerticalFlip(p=0.5),
        A.RandomRotate90(p=0.5),
        
        A.OneOf([
            A.RandomBrightnessContrast(p=1.0),
            A.CLAHE(clip_limit=4.0, p=1.0), # Stronger CLAHE for metal textures
            A.HueSaturationValue(p=1.0),
        ], p=0.8),
        
        A.OneOf([
            A.GaussNoise(var_limit=(10.0, 50.0), p=1.0),
            A.GaussianBlur(blur_limit=(3, 5), p=1.0),
            A.ImageCompression(quality_range=(60, 95), p=1.0),
        ], p=0.3),
        
        A.CoarseDropout(num_holes_range=(4, 10), hole_height_range=(8, 20), hole_width_range=(8, 20), p=0.2),

        A.Normalize(),
        ToTensorV2()
    ], keypoint_params=A.KeypointParams(format='xy', label_fields=['class_labels'], remove_invisible=True))

# ==========================================
# MAIN TRAINING LOOP
# ==========================================
def main():
    print(f"--- INITIALIZING MAX QUALITY TRAINING (ResNet34 @ 1024px) ---")
    
    full_data = load_dataset_metadata(CONFIG['img_dir'], CONFIG['xml_path'])
    groups = [d['group_id'] for d in full_data]
    
    if len(set(groups)) > 1:
        gss = GroupShuffleSplit(n_splits=1, train_size=0.9, random_state=42)
        train_idx, val_idx = next(gss.split(full_data, groups=groups))
    else:
        indices = np.arange(len(full_data))
        np.random.shuffle(indices)
        split = int(0.9 * len(full_data))
        train_idx, val_idx = indices[:split], indices[split:]

    train_ds = PCBDataset([full_data[i] for i in train_idx], transform=get_transforms())
    val_ds = PCBDataset([full_data[i] for i in val_idx], transform=get_transforms())
    
    # 6 Workers to feed the hungry GPU
    train_loader = DataLoader(train_ds, batch_size=CONFIG['batch_size'], shuffle=True, num_workers=6, pin_memory=True)
    val_loader = DataLoader(val_ds, batch_size=CONFIG['batch_size'], shuffle=False, num_workers=2)
    
    # MODEL UPGRADE: ResNet34
    # Slower than ResNet18, but smarter at distinguishing textures (Rails vs Pads)
    model = smp.Unet(
        encoder_name="resnet34", 
        encoder_weights="imagenet",
        in_channels=3,
        classes=CONFIG['num_classes'],
        activation=None
    ).to(CONFIG['device'])
    
    criterion = nn.MSELoss()
    optimizer = optim.Adam(model.parameters(), lr=CONFIG['learning_rate'])
    scheduler = optim.lr_scheduler.ReduceLROnPlateau(optimizer, mode='min', factor=0.5, patience=10, verbose=True)

    best_loss = float('inf')
    
    for epoch in range(CONFIG['epochs']):
        model.train()
        train_loss = 0
        for imgs, masks in train_loader:
            imgs, masks = imgs.to(CONFIG['device']), masks.to(CONFIG['device'])
            optimizer.zero_grad()
            outputs = model(imgs)
            loss = criterion(outputs, masks) * 1000.0 
            loss.backward()
            optimizer.step()
            train_loss += loss.item()
            
        model.eval()
        val_loss = 0
        with torch.no_grad():
            for imgs, masks in val_loader:
                imgs, masks = imgs.to(CONFIG['device']), masks.to(CONFIG['device'])
                loss = criterion(model(imgs), masks) * 1000.0
                val_loss += loss.item()
        
        avg_val = val_loss / len(val_loader)
        scheduler.step(avg_val)
        
        print(f"Epoch {epoch+1}/{CONFIG['epochs']} | Train: {train_loss/len(train_loader):.4f} | Val: {avg_val:.4f}")
        
        if avg_val < best_loss:
            best_loss = avg_val
            torch.save(model.state_dict(), "best_pcb_model.pth")

    print("\nExporting ONNX...")
    model.load_state_dict(torch.load("best_pcb_model.pth"))
    model.eval()
    
    dummy = torch.randn(1, 3, CONFIG['input_size'], CONFIG['input_size']).to(CONFIG['device'])
    torch.onnx.export(
        model, dummy, "pcb_model_max.onnx",
        input_names=['input'], output_names=['output'],
        opset_version=11,
        dynamic_axes={'input': {0: 'batch_size'}, 'output': {0: 'batch_size'}} 
    )
    print("✅ SUCCESS: pcb_model_max.onnx created.")

if __name__ == "__main__":
    main()