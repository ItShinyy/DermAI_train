import cv2
import numpy as np

def resize_if_needed(img, max_dim=800):
    """
    Resizes image if its longest side exceeds max_dim.
    Ensures consistent morphological kernel effects for high-res mobile photos
    and prevents cv2.inpaint from freezing on huge images.
    """
    h, w = img.shape[:2]
    if max(h, w) > max_dim:
        scale = max_dim / float(max(h, w))
        img = cv2.resize(img, (int(w * scale), int(h * scale)), interpolation=cv2.INTER_AREA)
    return img

def apply_dullrazor(img):
    """
    Improved DullRazor algorithm for mobile captures.
    Uses CLAHE for lighting normalization and robust morphological filtering.
    """
    gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
    
    # 1. Contrast Equalization (CLAHE) to handle uneven mobile lighting
    clahe = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(8,8))
    enhanced_gray = clahe.apply(gray)
    
    # 2. Morphological black-hat filtering
    # Elliptical kernel is more rotation-invariant than cross for hair detection
    kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (15, 15))
    blackhat = cv2.morphologyEx(enhanced_gray, cv2.MORPH_BLACKHAT, kernel)
    
    # 3. Mask creation
    blurred = cv2.GaussianBlur(blackhat, (7, 7), 0)
    # Use Otsu's thresholding combined with a minimum base threshold
    # Otsu adapts to the specific image's hair darkness
    _, mask_otsu = cv2.threshold(blurred, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
    _, mask_fixed = cv2.threshold(blurred, 15, 255, cv2.THRESH_BINARY)
    # Combine them (must pass fixed threshold to avoid noise being boosted by Otsu)
    mask = cv2.bitwise_and(mask_otsu, mask_fixed)
    
    # Dilate mask slightly to cover the entire hair shaft during inpainting
    dilate_kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (3, 3))
    mask = cv2.dilate(mask, dilate_kernel, iterations=1)
    
    # 4. Safety Check: If mask is too dense, we are likely destroying skin texture
    density = np.mean(mask == 255)
    if density > 0.15:
        # Fallback 1: Try a much stricter threshold
        _, mask = cv2.threshold(blurred, 40, 255, cv2.THRESH_BINARY)
        mask = cv2.dilate(mask, dilate_kernel, iterations=1)
        density = np.mean(mask == 255)
        if density > 0.15:
            # Fallback 2: Skip inpainting entirely to preserve shape & details
            return img
            
    # 5. Inpainting using the generated mask
    img_inpainted = cv2.inpaint(img, mask, 3, cv2.INPAINT_TELEA)
    return img_inpainted

def preprocess_image(img: np.ndarray, apply_denoising=True, apply_dullrazor_hair=True) -> np.ndarray:
    """
    Master preprocessing pipeline: Resolution Normalization -> Denoising -> DullRazor.
    """
    # 0. Normalize resolution for consistent performance and morphology sizes
    out = resize_if_needed(img.copy(), max_dim=800)
    
    # 1. Edge-preserving Denoising
    if apply_denoising:
        # Spatially Adaptive Mask-Guided Denoising:
        gray_img = cv2.cvtColor(out, cv2.COLOR_BGR2GRAY)
        blur_img = cv2.GaussianBlur(gray_img, (5, 5), 0)
        _, mask_seg = cv2.threshold(blur_img, 0, 255, cv2.THRESH_BINARY_INV + cv2.THRESH_OTSU)
        
        # Smooth mask boundaries
        mask_blurred = cv2.GaussianBlur(mask_seg, (15, 15), 0).astype(np.float32) / 255.0
        mask_3d = np.expand_dims(mask_blurred, axis=2)
        
        # Strong denoise for healthy background skin
        bg_denoised = cv2.medianBlur(out, 3)
        bg_denoised = cv2.bilateralFilter(bg_denoised, 7, 65.0, 65.0)
        
        # Mild denoise for lesion area to preserve tiny details (vesicles, scaling)
        fg_denoised = cv2.bilateralFilter(out, 5, 15.0, 15.0)
        
        out = (mask_3d * fg_denoised + (1.0 - mask_3d) * bg_denoised).astype(np.uint8)
        
    # 2. DullRazor Hair Removal
    if apply_dullrazor_hair:
        out = apply_dullrazor(out)
        
    return out
