"""
src/models/inference.py — Stage 3: Medical Disease Classification Pipeline
"""

import time
import logging
import cv2
import numpy as np
import torch
import torch.nn as nn
from torchvision import transforms
from dataclasses import dataclass
from typing import Dict

logger = logging.getLogger(__name__)

@dataclass
class InferenceResult:
    class_idx: int
    class_name: str
    logits: np.ndarray
    probabilities: np.ndarray
    feature_vector: np.ndarray
    inference_time_ms: float
    all_scores: Dict[str, float]


class MedicalClassifier:
    """
    Encapsulates YOLO26 classification logic.
    Provides structured outputs: logits, probabilities, and extracted feature vectors.
    """
    def __init__(self, model_path: str, device: torch.device):
        logger.info(f"[MedicalClassifier] Loading model from {model_path} on {device}")
        
        try:
            from ultralytics import YOLO
            self.yolo = YOLO(model_path)
            self.model = self.yolo.model.to(device)
            self.model.eval()
        except Exception as e:
            logger.error(f"[MedicalClassifier] Failed to load YOLO model: {e}")
            raise

        self.device = device
        self.class_names = self.yolo.names
        
        self.features = None
        self._expected_feature_dim = None
        self._hook_handle = None
        
        self._register_feature_hook()
        
    def _register_feature_hook(self):
        """Dynamically finds the final Linear layer and attaches a forward hook."""
        target_layer = None
        
        # YOLOv8 Classification head typically ends with a Linear layer
        for module in self.model.modules():
            if isinstance(module, nn.Linear):
                target_layer = module
                
        if target_layer is None:
            raise ValueError("[MedicalClassifier] Could not find nn.Linear layer for feature extraction.")
            
        def hook(module, input, output):
            # Input to the linear layer is the pooled 1D feature vector
            feat = input[0].detach()
            if feat.dim() > 1:
                feat = feat.view(feat.size(0), -1)
            else:
                feat = feat.view(-1)
            self.features = feat[0] # Grab first batch item
            
            # Output of the linear layer is the true raw logits
            out = output.detach()
            if out.dim() > 1:
                out = out.view(out.size(0), -1)
            self.raw_logits = out[0]
            
        self._hook_handle = target_layer.register_forward_hook(hook)
        logger.info(f"[MedicalClassifier] Successfully registered hook on {target_layer}")

    def __del__(self):
        """Ensure the hook is cleanly removed when the object is destroyed."""
        if self._hook_handle is not None:
            self._hook_handle.remove()

    @torch.inference_mode()
    def predict(self, img_rgb: np.ndarray, img_size: int = 224) -> InferenceResult:
        """
        Runs the image through the PyTorch model to extract logits, probs, and features.
        """
        start_time = time.time()
        
        # Prepare tensor (Standard YOLO classification input)
        transform = transforms.Compose([
            transforms.ToPILImage(),
            transforms.Resize((img_size, img_size)),
            transforms.ToTensor(),
        ])
        
        img_tensor = transform(img_rgb).unsqueeze(0).to(self.device)
        
        # Reset features and logits
        self.features = None
        self.raw_logits = None
        
        # Forward pass (in eval mode, YOLO returns probabilities, but our hook captures true logits)
        _ = self.model(img_tensor)
        
        if self.features is None or self.raw_logits is None:
            raise RuntimeError("[MedicalClassifier] Feature hook did not trigger.")
            
        feat_numpy = self.features.cpu().numpy()
        
        # Validate feature dimension consistency
        if self._expected_feature_dim is None:
            self._expected_feature_dim = feat_numpy.shape[0]
            logger.info(f"[MedicalClassifier] Feature vector dimension locked to {self._expected_feature_dim}")
        elif feat_numpy.shape[0] != self._expected_feature_dim:
            raise ValueError(f"Feature dimension mismatch: expected {self._expected_feature_dim}, got {feat_numpy.shape[0]}")
            
        # Use true raw logits from the hook
        logits_numpy = self.raw_logits.cpu().numpy()
        
        # Compute uncalibrated probabilities for reference
        probs_tensor = torch.softmax(self.raw_logits.unsqueeze(0), dim=1).squeeze(0)
        probs = probs_tensor.cpu().numpy()
        
        class_idx = int(np.argmax(probs))
        class_name = self.class_names[class_idx]
        
        all_scores = {self.class_names[i]: float(probs[i]) for i in range(len(self.class_names))}
        
        inference_time = (time.time() - start_time) * 1000
        
        logger.info(f"[MedicalClassifier] Inference completed in {inference_time:.1f}ms. "
                    f"Extracted feature dim: {self._expected_feature_dim}. Class: {class_name}")
        
        return InferenceResult(
            class_idx=class_idx,
            class_name=class_name,
            logits=logits_numpy,
            probabilities=probs,
            feature_vector=feat_numpy,
            inference_time_ms=inference_time,
            all_scores=all_scores
        )
