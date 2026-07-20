"""
src/calibration/temperature.py — Stages 5 & 6: Temperature Scaling and Confidence Thresholding
"""

import os
import json
import logging
import numpy as np
import torch
from typing import Dict, Any

logger = logging.getLogger(__name__)

class TemperatureCalibrator:
    """
    Stage 5: Applies Temperature Scaling to raw logits to produce calibrated probabilities.
    """
    def __init__(self, config: dict):
        self.config = config.get("calibration", {})
        self.file_path = self.config.get("file_path", "temperature.json")
        
        self.temperature = 1.0
        self.disabled = False
        self.metadata = {}
        
        self._load_calibration()

    def _load_calibration(self):
        if not self.file_path or not os.path.exists(self.file_path):
            logger.warning(
                f"[TemperatureCalibrator] Calibration file '{self.file_path}' not found. "
                "Calibration is DISABLED. Falling back to uncalibrated T=1.0."
            )
            self.disabled = True
            return
            
        try:
            with open(self.file_path, "r") as f:
                data = json.load(f)
                
            self.temperature = float(data.get("temperature", 1.0))
            self.metadata = {
                "dataset_name": data.get("dataset_name", "unknown"),
                "model_version": data.get("model_version", "unknown"),
                "timestamp": data.get("timestamp", "unknown"),
                "nll": data.get("nll", 0.0),
                "ece": data.get("ece", 0.0)
            }
            logger.info(f"[TemperatureCalibrator] Successfully loaded T={self.temperature:.4f}")
        except Exception as e:
            logger.error(f"[TemperatureCalibrator] Failed to parse calibration file: {e}")
            self.disabled = True
            self.temperature = 1.0

    def calibrate(self, logits: np.ndarray) -> np.ndarray:
        """
        Applies temperature scaling to the logits and returns softmax probabilities.
        """
        logits_tensor = torch.from_numpy(logits)
        
        # P = softmax(Logits / T)
        scaled_logits = logits_tensor / self.temperature
        calibrated_probs = torch.softmax(scaled_logits, dim=0).numpy()
        
        return calibrated_probs


class ConfidenceThresholder:
    """
    Stage 6: Makes the final abstention decision based on the calibrated confidence.
    """
    def __init__(self, config: dict):
        self.config = config.get("thresholding", {})
        self.threshold = self.config.get("confidence_threshold", 0.60)
        
    def evaluate(self, class_idx: int, class_name: str, uncalibrated_probs: np.ndarray, calibrated_probs: np.ndarray, calibrator: TemperatureCalibrator) -> Dict[str, Any]:
        """
        Evaluates the calibrated probabilities and generates the final structured result.
        """
        raw_confidence = float(uncalibrated_probs[class_idx])
        calibrated_confidence = float(calibrated_probs[class_idx])
        
        passed = calibrated_confidence >= self.threshold
        reason = "LowConfidence" if not passed else None
        
        logger.info(
            f"[ConfidenceThresholder] Class: {class_name} | Raw Conf: {raw_confidence:.4f} | "
            f"Calibrated Conf: {calibrated_confidence:.4f} | Threshold: {self.threshold:.2f} -> Accepted: {passed}"
        )
        
        return {
            "predicted_class": class_name,
            "raw_confidence": raw_confidence,
            "calibrated_confidence": calibrated_confidence,
            "temperature": calibrator.temperature,
            "threshold": self.threshold,
            "accepted": passed,
            "reason": reason,
            "metadata": {
                "calibration_status": "enabled" if not calibrator.disabled else "disabled"
            }
        }
