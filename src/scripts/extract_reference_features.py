"""
src/scripts/extract_reference_features.py — Offline script to extract training features for Stage 4
"""

import os
import glob
import time
import argparse
import numpy as np
import torch
import cv2
from datetime import datetime

# Add project root to path for imports
import sys
sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), '..', '..')))

from dotenv import load_dotenv
load_dotenv()

from src.models.inference import MedicalClassifier

def extract_features(data_dir: str, model_path: str, output_file: str, percentile_threshold: float = 99.0):
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    print(f"Loading MedicalClassifier from {model_path} on {device}")
    classifier = MedicalClassifier(model_path, device)
    
    image_paths = []
    # Support standard image formats
    for ext in ['jpg', 'jpeg', 'png']:
        image_paths.extend(glob.glob(os.path.join(data_dir, '**', f'*.{ext}'), recursive=True))
        image_paths.extend(glob.glob(os.path.join(data_dir, '**', f'*.{ext.upper()}'), recursive=True))
        
    if not image_paths:
        print(f"No images found in {data_dir}. Cannot extract features.")
        return
        
    print(f"Found {len(image_paths)} images. Beginning extraction...")
    
    features_list = []
    
    for i, path in enumerate(image_paths):
        img_bgr = cv2.imread(path)
        if img_bgr is None:
            continue
            
        img_rgb = cv2.cvtColor(img_bgr, cv2.COLOR_BGR2RGB)
        
        try:
            # We bypass the complex Denoise/DullRazor here unless the model was explicitly trained with it.
            # Assuming training data is raw RGB.
            result = classifier.predict(img_rgb)
            features_list.append(result.feature_vector)
            
            if (i + 1) % 100 == 0:
                print(f"Processed {i + 1}/{len(image_paths)}")
                
        except Exception as e:
            print(f"Failed to process {path}: {e}")
            
    if not features_list:
        print("No features extracted. Exiting.")
        return
        
    # Stack features into (N, D) matrix
    X = np.stack(features_list)
    N, D = X.shape
    print(f"\nExtracted {N} feature vectors of dimension {D}.")
    
    print("Computing Mean and Covariance (Precision Matrix)...")
    mu = np.mean(X, axis=0)
    
    # Use numpy to compute empirical covariance and precision (pseudo-inverse)
    cov = np.cov(X, rowvar=False)
    
    # Use pseudo-inverse for numerical stability in case of singular matrices
    precision = np.linalg.pinv(cov)
    
    print("Calculating Mahalanobis distances for the training set to determine threshold...")
    # Mahalanobis distance squared: (x - mu)^T * precision * (x - mu)
    diff = X - mu
    # Efficient computation of diag(diff @ precision @ diff.T)
    distances = np.sum(np.dot(diff, precision) * diff, axis=1)
    
    # Auto-determine threshold based on specified percentile
    threshold = float(np.percentile(distances, percentile_threshold))
    print(f"Auto-learned Threshold ({percentile_threshold}th percentile): {threshold:.4f}")
    
    metadata = {
        "feature_dim": D,
        "mean_vector": mu,
        "covariance_matrix": cov,
        "precision_matrix": precision,
        "threshold": threshold,
        "percentile_used": percentile_threshold,
        "model_version": os.path.basename(model_path),
        "dataset_name": os.path.basename(os.path.normpath(data_dir)),
        "timestamp": datetime.now().isoformat(),
        "num_samples": N
    }
    
    np.savez(output_file, **metadata)
    print(f"Saved reference features to {output_file}")

if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Extract reference features for OOD detection")
    parser.add_argument("--data_dir", type=str, required=True, help="Path to training dataset folder")
    parser.add_argument("--model_path", type=str, default=os.getenv("MODEL_WEIGHTS_PATH", "runs/classify/YOLO26s_Redata/weights/best.pt"), help="Path to YOLO weights")
    parser.add_argument("--output_file", type=str, default="reference_features.npz", help="Output .npz file")
    parser.add_argument("--percentile", type=float, default=99.0, help="Percentile of training distances to use as OOD threshold")
    
    args = parser.parse_args()
    extract_features(args.data_dir, args.model_path, args.output_file, args.percentile)
