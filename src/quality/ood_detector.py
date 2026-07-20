"""
src/quality/ood_detector.py — Stage 4: Feature-based Mahalanobis OOD Detection
"""

import os
import logging
import numpy as np
from typing import Dict, Any

logger = logging.getLogger(__name__)

class MahalanobisOODDetector:
    """
    Detects Out-Of-Distribution (OOD) images using Mahalanobis distance
    in the feature space of the YOLO backbone.
    """
    def __init__(self, config: dict):
        self.config = config.get("ood_detection", {})
        self.reference_file = self.config.get("reference_file", "reference_features.npz")
        self.override_threshold = self.config.get("override_threshold", None)
        
        self.disabled = False
        self.metadata = {}
        self.mu = None
        self.precision = None
        self.threshold = None
        self.feature_dim = None
        
        self._load_reference_data()

    def _load_reference_data(self):
        if not self.reference_file or not os.path.exists(self.reference_file):
            logger.warning(
                f"[OODDetector] Reference file '{self.reference_file}' not found. "
                "Feature-based OOD protection is DISABLED. Please run extract_reference_features.py."
            )
            self.disabled = True
            return
            
        try:
            data = np.load(self.reference_file, allow_pickle=True)
            self.feature_dim = int(data["feature_dim"])
            self.mu = data["mean_vector"]
            self.precision = data["precision_matrix"]
            
            # Use override threshold if provided, else auto-learned
            self.threshold = float(self.override_threshold) if self.override_threshold else float(data["threshold"])
            
            self.metadata = {
                "dataset_name": str(data["dataset_name"]),
                "model_version": str(data["model_version"]),
                "timestamp": str(data["timestamp"]),
                "num_samples": int(data["num_samples"]),
                "auto_threshold": float(data["threshold"])
            }
            
            logger.info(f"[OODDetector] Loaded reference data. Threshold: {self.threshold:.4f}. Dim: {self.feature_dim}")
        except Exception as e:
            logger.error(f"[OODDetector] Failed to load reference data from {self.reference_file}: {e}")
            self.disabled = True

    def detect(self, feature_vector: np.ndarray) -> Dict[str, Any]:
        """
        Calculates Mahalanobis distance for the incoming feature vector.
        """
        if self.disabled:
            return {
                "passed": True,
                "ood_score": 0.0,
                "threshold": 0.0,
                "reason": "OODDisabled",
                "metadata": {"status": "disabled"}
            }
            
        # Validate dimension compatibility
        if feature_vector.shape[0] != self.feature_dim:
            logger.error(
                f"[OODDetector] Feature dimension mismatch! Expected {self.feature_dim}, got {feature_vector.shape[0]}. "
                "This indicates the model has changed since reference features were extracted. Disabling OOD."
            )
            return {
                "passed": True,
                "ood_score": 0.0,
                "threshold": self.threshold,
                "reason": "FeatureDimMismatch",
                "metadata": {"status": "disabled_due_to_mismatch"}
            }
            
        try:
            diff = feature_vector - self.mu
            # Mahalanobis distance squared
            distance = np.dot(np.dot(diff, self.precision), diff)
            distance = float(distance)
            
            passed = distance <= self.threshold
            
            logger.info(f"[OODDetector] Mahalanobis Distance: {distance:.4f} / {self.threshold:.4f} -> Passed: {passed}")
            
            return {
                "passed": passed,
                "ood_score": distance,
                "threshold": self.threshold,
                "reason": "FeatureOOD" if not passed else None,
                "metadata": {
                    "status": "enabled",
                    "distance": distance,
                    "threshold_used": self.threshold
                }
            }
            
        except Exception as e:
            logger.error(f"[OODDetector] Detection failed during calculation: {e}")
            return {
                "passed": False,
                "ood_score": 0.0,
                "threshold": self.threshold,
                "reason": "OODCalculationError",
                "metadata": {"error": str(e)}
            }
