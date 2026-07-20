"""
src/xai/visualization.py — Helper utilities for XAI visualizations
===================================================================
Contains common visual formatting utilities like heatmap overlays.
"""

import cv2
import numpy as np


def overlay_heatmap(img_rgb: np.ndarray, heatmap: np.ndarray, alpha: float = 0.4) -> np.ndarray:
    """
    Overlays a generated heatmap (like EigenCAM) on an RGB image.
    
    Args:
        img_rgb: Original image in RGB format (numpy uint8 array).
        heatmap: 2D numpy array [0, 1] representing the heatmap.
        alpha: Transparency factor for the heatmap overlay.
        
    Returns:
        RGB image with the heatmap overlaid.
    """
    if heatmap.shape[:2] != img_rgb.shape[:2]:
        heatmap = cv2.resize(heatmap, (img_rgb.shape[1], img_rgb.shape[0]))

    # Convert [0, 1] heatmap to 8-bit color map
    heatmap_bgr = cv2.applyColorMap(np.uint8(255 * heatmap), cv2.COLORMAP_JET)
    heatmap_rgb = cv2.cvtColor(heatmap_bgr, cv2.COLOR_BGR2RGB)

    # Blend images
    blended = (
        alpha * heatmap_rgb.astype(np.float32) / 255.0
        + (1.0 - alpha) * img_rgb.astype(np.float32) / 255.0
    )
    blended = blended / (blended.max() + 1e-8)
    return np.uint8(255 * blended)
