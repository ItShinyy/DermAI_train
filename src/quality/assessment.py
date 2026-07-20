"""
src/quality/assessment.py — Modular OpenCV-based Image Quality Assessment (IQA)
"""

import cv2
import numpy as np
import yaml
import logging
from typing import Dict, Any, List

logger = logging.getLogger(__name__)

# ==========================================
# 1. Resolution Check
# ==========================================
def check_resolution(image: np.ndarray, config: dict) -> Dict[str, Any]:
    h, w = image.shape[:2]
    min_w = config.get("min_width", 224)
    min_h = config.get("min_height", 224)
    
    passed = w >= min_w and h >= min_h
    return {
        "passed": passed,
        "reason": "ResolutionTooLow" if not passed else None,
        "recommendation": f"Please provide an image with at least {min_w}x{min_h} resolution.",
        "metrics": {"width": int(w), "height": int(h), "resolution": [int(w), int(h)]}
    }

# ==========================================
# 2. Aspect Ratio Check
# ==========================================
def check_aspect_ratio(image: np.ndarray, config: dict) -> Dict[str, Any]:
    h, w = image.shape[:2]
    aspect_ratio = float(w) / float(h) if h > 0 else 0.0
    min_ar = config.get("min_aspect_ratio", 0.5)
    max_ar = config.get("max_aspect_ratio", 2.0)
    
    passed = min_ar <= aspect_ratio <= max_ar
    return {
        "passed": passed,
        "reason": "AspectRatioInvalid" if not passed else None,
        "recommendation": "Crop the image to focus on the lesion instead of using a panoramic or ultra-wide format.",
        "metrics": {"aspect_ratio": aspect_ratio}
    }

# ==========================================
# 3. Blur Detection
# ==========================================
def check_blur(image: np.ndarray, config: dict) -> Dict[str, Any]:
    gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
    variance = float(cv2.Laplacian(gray, cv2.CV_64F).var())
    min_var = config.get("min_blur_variance", 80.0)
    
    passed = variance >= min_var
    return {
        "passed": passed,
        "reason": "BlurDetected" if not passed else None,
        "recommendation": "Hold the camera steady and ensure the lesion is in focus.",
        "metrics": {"blur_variance": variance}
    }

# ==========================================
# 4. Brightness Check
# ==========================================
def check_brightness(image: np.ndarray, config: dict) -> Dict[str, Any]:
    hsv = cv2.cvtColor(image, cv2.COLOR_BGR2HSV)
    v_channel = hsv[:, :, 2]
    brightness = float(np.mean(v_channel))
    
    min_b = config.get("min_brightness", 20.0)
    max_b = config.get("max_brightness", 240.0)
    
    if brightness < min_b:
        passed = False
        reason = "LowBrightness"
        rec = "Retake the image with better lighting."
    elif brightness > max_b:
        passed = False
        reason = "HighBrightness"
        rec = "Avoid direct glare or flash that washes out the image."
    else:
        passed = True
        reason = None
        rec = ""
        
    return {
        "passed": passed,
        "reason": reason,
        "recommendation": rec,
        "metrics": {"brightness": brightness}
    }

# ==========================================
# 5. Contrast Check
# ==========================================
def check_contrast(image: np.ndarray, config: dict) -> Dict[str, Any]:
    gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
    contrast = float(np.std(gray))
    min_c = config.get("min_contrast", 20.0)
    
    passed = contrast >= min_c
    return {
        "passed": passed,
        "reason": "LowContrast" if not passed else None,
        "recommendation": "Ensure there is adequate contrast between the lesion and the surrounding skin.",
        "metrics": {"contrast": contrast}
    }

# ==========================================
# 6. Saturation Check
# ==========================================
def check_saturation(image: np.ndarray, config: dict) -> Dict[str, Any]:
    hsv = cv2.cvtColor(image, cv2.COLOR_BGR2HSV)
    saturation = float(np.mean(hsv[:, :, 1]))
    min_s = config.get("min_saturation", 15.0)
    
    passed = saturation >= min_s
    return {
        "passed": passed,
        "reason": "LowSaturation" if not passed else None,
        "recommendation": "Image is too grayscale or bland. Ensure proper color capturing.",
        "metrics": {"saturation": saturation}
    }

# ==========================================
# 7. Exposure Check (Over/Under)
# ==========================================
def check_exposure(image: np.ndarray, config: dict) -> Dict[str, Any]:
    hsv = cv2.cvtColor(image, cv2.COLOR_BGR2HSV)
    v_channel = hsv[:, :, 2]
    total_pixels = v_channel.size
    
    # Check pixels near 0 (underexposed) and 255 (overexposed) using V-channel
    underexposed_ratio = float(np.sum(v_channel < 20)) / total_pixels
    overexposed_ratio = float(np.sum(v_channel > 240)) / total_pixels
    
    max_under = config.get("max_underexposed_ratio", 0.1)
    max_over = config.get("max_overexposed_ratio", 0.1)
    
    passed = underexposed_ratio <= max_under and overexposed_ratio <= max_over
    
    if underexposed_ratio > max_under:
        reason = "SevereUnderexposure"
        rec = "Too many dark areas. Improve lighting."
    elif overexposed_ratio > max_over:
        reason = "SevereOverexposure"
        rec = "Too many bright/glare areas. Diffuse the light source."
    else:
        reason = None
        rec = ""
        
    return {
        "passed": passed,
        "reason": reason,
        "recommendation": rec,
        "metrics": {
            "underexposed_ratio": underexposed_ratio,
            "overexposed_ratio": overexposed_ratio
        }
    }

# ==========================================
# 8. Orchestrator
# ==========================================
def assess_quality(image: np.ndarray, config: dict) -> Dict[str, Any]:
    """
    Orchestrates all physical quality checks based on config.
    Returns a structured dictionary with all detected issues, recommendations, and a normalized score.
    """
    qual_config = config.get("quality", {})
    
    results = [
        check_resolution(image, qual_config),
        check_aspect_ratio(image, qual_config),
        check_blur(image, qual_config),
        check_brightness(image, qual_config),
        check_contrast(image, qual_config),
        check_saturation(image, qual_config),
        check_exposure(image, qual_config)
    ]
    
    reasons = []
    recommendations = []
    metrics = {}
    passed_count = 0
    
    for res in results:
        if res["passed"]:
            passed_count += 1
        else:
            if res["reason"]:
                reasons.append(res["reason"])
            if res["recommendation"]:
                recommendations.append(res["recommendation"])
        
        # Merge metrics
        metrics.update(res["metrics"])
        
    quality_score = float(passed_count) / len(results)
    
    logger.info(f"Image Quality Metrics: {metrics}")
    if not (len(reasons) == 0):
        logger.warning(f"Image Quality Check Failed: {reasons}")
    
    return {
        "passed": len(reasons) == 0,
        "quality_score": round(quality_score, 2),
        "reasons": reasons,
        "recommendation": recommendations,
        "metrics": metrics
    }
