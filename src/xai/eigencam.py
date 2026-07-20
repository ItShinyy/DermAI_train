"""
src/xai/eigencam.py — EigenCAM for CNN Spatial Attention
===================================================================
EigenCAM requires no gradient computation and no backward passes.
It extracts the principal component of the raw 2D convolutional activations.
Implemented natively using PyTorch to minimize CPU/GPU transfers.
"""

import torch
import torch.nn as nn
import numpy as np


class EigenCAMExplainer:
    """
    EigenCAM for the YOLO backbone conv layers.
    """

    def __init__(self, model: nn.Module, target_layer=None):
        self.model = model
        self.activations = None
        
        # Automatic target layer detection if None or 'auto'
        if target_layer is None or target_layer == 'auto':
            self.target_layer = self._find_target_layer()
        else:
            self.target_layer = target_layer

        self._fwd_handle = self.target_layer.register_forward_hook(self._save_activation)

    def _find_target_layer(self):
        """Finds the deepest Conv/C2f/SPPF block in the YOLO architecture."""
        target = None
        for module in self.model.modules():
            mod_type = type(module).__name__
            if mod_type in ['Conv', 'C2f', 'SPPF', 'C3']:
                target = module
        if target is None:
            raise RuntimeError("Could not automatically detect target layer for EigenCAM.")
        return target

    def _save_activation(self, module, input, output):
        # We must clone/detach to avoid retaining computation graph
        self.activations = output.detach()

    @torch.no_grad()
    def generate(self, img_tensor: torch.Tensor, device: torch.device) -> np.ndarray:
        """
        Generate EigenCAM heatmap.
        Uses torch.linalg.svd to avoid CPU/GPU transfers.
        """
        img_tensor = img_tensor.to(device)

        # Forward pass
        _ = self.model(img_tensor)

        if self.activations is None:
            raise RuntimeError("EigenCAM failed to capture activations. Forward hook didn't fire.")

        # Activations shape: (1, C, H, W)
        acts = self.activations[0] # (C, H, W)
        
        # Reshape for SVD: (H*W, C)
        C, H, W = acts.shape
        reshaped_acts = acts.view(C, -1).t()
        
        # Center the activations (crucial for correct SVD sign)
        reshaped_acts = reshaped_acts - reshaped_acts.mean(dim=0)
        
        # SVD using PyTorch natively on GPU
        # full_matrices=False is critical for performance
        U, S, Vh = torch.linalg.svd(reshaped_acts, full_matrices=False)
        
        # Principal component projection
        projection = torch.matmul(reshaped_acts, Vh[0, :])
        
        # Reshape back to spatial dimensions
        cam = projection.view(H, W).cpu().numpy()
        
        # ReLU-like truncation
        cam = np.maximum(cam, 0)
        
        # Min-max normalization
        cam_min, cam_max = cam.min(), cam.max()
        if cam_max - cam_min > 1e-8:
            cam = (cam - cam_min) / (cam_max - cam_min)
        else:
            cam = np.zeros_like(cam)
            
        self.activations = None
        return cam

    def __del__(self):
        if hasattr(self, '_fwd_handle'):
            self._fwd_handle.remove()
