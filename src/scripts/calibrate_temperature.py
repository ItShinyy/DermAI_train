"""
src/scripts/calibrate_temperature.py — Offline script to learn Temperature (T) from Validation Set
"""

import os
import glob
import json
import time
import argparse
import numpy as np
import torch
import cv2
from datetime import datetime
from torch import optim, nn

# Add project root to path for imports
import sys
sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), '..', '..')))

from dotenv import load_dotenv
load_dotenv()

from src.models.inference import MedicalClassifier

def compute_nll(logits: torch.Tensor, labels: torch.Tensor):
    criterion = nn.CrossEntropyLoss()
    return criterion(logits, labels).item()

def learn_temperature(val_dir: str, model_path: str, output_file: str):
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    print(f"Loading MedicalClassifier from {model_path} on {device}")
    classifier = MedicalClassifier(model_path, device)
    
    # In a real scenario, the val_dir should be structured with subfolders as class names.
    # E.g., val_dir/chickenpox/img1.jpg, val_dir/measles/img2.jpg
    class_names = classifier.class_names
    # class_names is a dict {idx: 'name'} in ultralytics
    if isinstance(class_names, dict):
        class_to_idx = {name: idx for idx, name in class_names.items()}
    else:
        class_to_idx = {name: i for i, name in enumerate(class_names)}
    
    logits_list = []
    labels_list = []
    
    print(f"Scanning {val_dir} for validation images...")
    
    for cls_name, cls_idx in class_to_idx.items():
        cls_dir = os.path.join(val_dir, cls_name)
        if not os.path.isdir(cls_dir):
            continue
            
        for ext in ['jpg', 'jpeg', 'png', 'JPG', 'JPEG', 'PNG']:
            for img_path in glob.glob(os.path.join(cls_dir, f"*.{ext}")):
                img_bgr = cv2.imread(img_path)
                if img_bgr is None:
                    continue
                img_rgb = cv2.cvtColor(img_bgr, cv2.COLOR_BGR2RGB)
                
                try:
                    result = classifier.predict(img_rgb)
                    logits_list.append(result.logits)
                    labels_list.append(cls_idx)
                except Exception as e:
                    print(f"Failed to process {img_path}: {e}")
                    
    if not logits_list:
        print("No validation data found. Make sure val_dir is organized by class subfolders.")
        return
        
    logits_tensor = torch.tensor(np.array(logits_list), dtype=torch.float32, device=device)
    labels_tensor = torch.tensor(np.array(labels_list), dtype=torch.long, device=device)
    
    # Calculate pre-calibration NLL
    before_nll = compute_nll(logits_tensor, labels_tensor)
    print(f"Pre-calibration NLL: {before_nll:.4f}")
    
    # Optimize Temperature
    temperature = nn.Parameter(torch.ones(1, device=device) * 1.5)
    criterion = nn.CrossEntropyLoss()
    optimizer = optim.LBFGS([temperature], lr=0.01, max_iter=50)
    
    def eval():
        optimizer.zero_grad()
        loss = criterion(logits_tensor / temperature, labels_tensor)
        loss.backward()
        return loss
        
    optimizer.step(eval)
    
    optimal_t = temperature.item()
    after_nll = compute_nll(logits_tensor / optimal_t, labels_tensor)
    
    print(f"Optimal Temperature: {optimal_t:.4f}")
    print(f"Post-calibration NLL: {after_nll:.4f}")
    
    metadata = {
        "temperature": optimal_t,
        "dataset_name": os.path.basename(os.path.normpath(val_dir)),
        "model_version": os.path.basename(model_path),
        "timestamp": datetime.now().isoformat(),
        "nll": after_nll,
        "ece": 0.0 # Placeholder for Expected Calibration Error (could be implemented later)
    }
    
    with open(output_file, "w") as f:
        json.dump(metadata, f, indent=4)
        
    print(f"Saved calibration data to {output_file}")

if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Learn Temperature for Calibration")
    parser.add_argument("--val_dir", type=str, required=True, help="Path to validation dataset folder (organized by class)")
    parser.add_argument("--model_path", type=str, default=os.getenv("MODEL_WEIGHTS_PATH", "runs/classify/YOLO26s_Redata/weights/best.pt"), help="Path to YOLO weights")
    parser.add_argument("--output_file", type=str, default="temperature.json", help="Output JSON file")
    
    args = parser.parse_args()
    learn_temperature(args.val_dir, args.model_path, args.output_file)
