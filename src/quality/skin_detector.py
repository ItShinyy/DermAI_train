"""
src/quality/skin_detector.py — Stage 2: Skin / Non-Skin Validation
"""

import os
import logging
import cv2
import numpy as np
import torch
from typing import Dict, Any

logger = logging.getLogger(__name__)

class SkinValidator:
    """
    Validates whether an image contains human skin/lesions vs non-skin objects.
    Uses a dedicated binary YOLO classification model.
    """
    def __init__(self, config: dict):
        self.config = config.get("skin_validation", {})
        self.model_path = self.config.get("model_path", "")
        self.threshold = self.config.get("threshold", 0.85)
        
        self.disabled = False
        self.model = None
        self.device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
        
        self._initialize_model()

    def _initialize_model(self):
        if not self.model_path or not os.path.exists(self.model_path):
            logger.warning(
                f"[SkinValidator] Model path '{self.model_path}' is invalid or missing. "
                "Skin/Non-Skin validation is DISABLED. Skipping this stage."
            )
            self.disabled = True
            return
            
        try:
            from ultralytics import YOLO
            self.model = YOLO(self.model_path)
            logger.info(f"[SkinValidator] Successfully loaded model from {self.model_path}")
        except Exception as e:
            logger.error(f"[SkinValidator] Failed to load YOLO model: {e}")
            self.disabled = True

    def validate(self, img_bgr: np.ndarray) -> Dict[str, Any]:
        """
        Runs the binary classification to ensure the image is Skin.
        Returns a structured dictionary matching the validation standard.
        """
        if self.disabled:
            # Safely skip this stage
            return {
                "passed": True,
                "reason": None,
                "score": 1.0,
                "metrics": {"status": "disabled", "skin_prob": 1.0}
            }
            
        try:
            img_rgb = cv2.cvtColor(img_bgr, cv2.COLOR_BGR2RGB)
            results = self.model.predict(source=img_rgb, verbose=False)[0]
            
            # Assuming class 0 is "Non-Skin" and class 1 is "Skin"
            # Or we look for 'skin' in the class names.
            # We will abstract this by finding the probability of the positive class.
            
            # For robustness, we check the highest probability. If it predicts 'non_skin', we fail.
            top_class_idx = int(results.probs.top1)
            class_name = results.names[top_class_idx].lower()
            confidence = float(results.probs.top1conf)
            
            is_skin = ("skin" in class_name and "non" not in class_name)
            
            if not is_skin:
                passed = False
            else:
                passed = confidence >= self.threshold
                
            return {
                "passed": passed,
                "reason": "NotSkinDetected" if not passed else None,
                "score": confidence,
                "metrics": {
                    "status": "enabled",
                    "skin_prob": confidence if is_skin else 1.0 - confidence,
                    "predicted_class": class_name
                }
            }
            
        except Exception as e:
            logger.error(f"[SkinValidator] Inference failed: {e}")
            # Fail-safe: if inference crashes, don't blindly pass
            return {
                "passed": False,
                "reason": "InferenceError",
                "score": 0.0,
                "metrics": {"error": str(e)}
            }
