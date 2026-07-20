import os
import yaml
import torch
from ultralytics import YOLO

def load_config(path="config.yaml"):
    with open(path, "r", encoding="utf-8") as f:
        return yaml.safe_load(f)

def get_albumentations_wrapper(orig_transform, aug_config):
    """
    Wraps the original Ultralytics/Torchvision transform with Albumentations.
    This is the least invasive approach, utilizing the Callback API without subclassing.
    """
    import albumentations as A
    import numpy as np
    from PIL import Image

    # Build Albumentations pipeline from config
    transforms = []
    
    # RandomResizedCrop is handled natively by YOLO's scale param, but we can add more specific ones:
    if aug_config.get("horizontal_flip", {}).get("p", 0) > 0:
        transforms.append(A.HorizontalFlip(p=aug_config["horizontal_flip"]["p"]))
        
    if aug_config.get("affine", {}).get("p", 0) > 0:
        aff = aug_config["affine"]
        transforms.append(A.Affine(
            scale=aff.get("scale", [0.8, 1.2]),
            translate_percent=aff.get("translate_percent", 0.1),
            rotate=aff.get("rotate", 15),
            p=aff["p"]
        ))
        
    if aug_config.get("color_jitter", {}).get("p", 0) > 0:
        cj = aug_config["color_jitter"]
        transforms.append(A.ColorJitter(
            brightness=cj.get("brightness", 0.2),
            contrast=cj.get("contrast", 0.2),
            saturation=cj.get("saturation", 0.2),
            hue=cj.get("hue", 0.05),
            p=cj["p"]
        ))
        
    if aug_config.get("gaussian_blur", {}).get("p", 0) > 0:
        gb = aug_config["gaussian_blur"]
        transforms.append(A.GaussianBlur(
            blur_limit=gb.get("blur_limit", [3, 5]),
            p=gb["p"]
        ))
        
    if aug_config.get("gauss_noise", {}).get("p", 0) > 0:
        gn = aug_config["gauss_noise"]
        transforms.append(A.GaussNoise(
            var_limit=gn.get("var_limit", [10.0, 50.0]),
            p=gn["p"]
        ))

    albu_pipeline = A.Compose(transforms)

    def new_transform(img):
        # ImageFolder typically returns PIL Image
        # Convert to numpy for albumentations
        img_np = np.array(img)
        
        # Apply albumentations
        augmented = albu_pipeline(image=img_np)['image']
        
        # Convert back to PIL for original YOLO torchvision transforms
        img_pil = Image.fromarray(augmented)
        
        return orig_transform(img_pil)

    return new_transform


def main():
    config = load_config()
    train_cfg = config.get("training", {})
    aug_cfg = config.get("augmentation", {})
    hw_cfg = config.get("hardware", {})
    dataset_cfg = config.get("dataset", {})
    log_cfg = config.get("logging", {})

    # Auto-detect Hardware (CUDA vs CPU)
    if hw_cfg.get("device", "auto") == "auto":
        device = 0 if torch.cuda.is_available() else "cpu"
    else:
        device = hw_cfg.get("device")
        
    # Auto-detect AMP (Enable if CUDA, disable if purely CPU to prevent weird casting bugs)
    amp = train_cfg.get("amp", "auto")
    if amp == "auto":
        amp = True if device == 0 or torch.cuda.is_available() else False

    print(f"--- Training Initialization ---")
    print(f"Device: {device}")
    print(f"AMP Enabled: {amp}")
    print(f"Dataset: {dataset_cfg.get('path', 'skin_cls')}")
    
    model = YOLO("yolo26s-cls.pt")

    # Inject Albumentations via Callback
    def on_train_start(trainer):
        if aug_cfg.get("enabled", False) and hasattr(trainer, 'train_loader'):
            print(">>> Injecting Albumentations into Training DataLoader...")
            try:
                # trainer.train_loader.dataset is typically a classification dataset wrapper
                orig_transform = trainer.train_loader.dataset.torch_transforms
                trainer.train_loader.dataset.torch_transforms = get_albumentations_wrapper(orig_transform, aug_cfg)
                print(">>> Albumentations injection successful!")
            except Exception as e:
                print(f">>> Warning: Failed to inject Albumentations. Reason: {e}")

    model.add_callback("on_train_start", on_train_start)

    # Launch Native Ultralytics Training
    model.train(
        data=dataset_cfg.get("path", "skin_cls"),
        imgsz=dataset_cfg.get("img_size", 224),
        
        # Training mechanics
        epochs=train_cfg.get("epochs", 50),
        patience=train_cfg.get("patience", 20),
        batch=train_cfg.get("batch_size", 8),
        device=device,
        workers=hw_cfg.get("workers", 0),
        
        # Optimizer & Scheduler
        optimizer=train_cfg.get("optimizer", "AdamW"),
        lr0=train_cfg.get("lr0", 0.001),
        cos_lr=train_cfg.get("cos_lr", True),
        warmup_epochs=train_cfg.get("warmup_epochs", 3),
        amp=amp,
        deterministic=train_cfg.get("deterministic", True),
        seed=train_cfg.get("seed", 42),
        
        # Hardware optimization
        # Note: pin_memory is internal to Ultralytics, typically defaults to True, we pass it safely if supported
        
        # Disable native augmentations if Albumentations is enabled to prevent double-augmentation
        # (Though we can leave them if they complement each other. We zero them out to strictly use Albumentations)
        fliplr=0.0,
        hsv_h=0.0,
        hsv_s=0.0,
        hsv_v=0.0,
        scale=0.0,
        translate=0.0,
        
        # Save & Logging
        project=train_cfg.get("project", "runs/classify"),
        name=train_cfg.get("name", "skin_yolo_run"),
        plots=log_cfg.get("plots", True),
        save=log_cfg.get("save", True),
        verbose=log_cfg.get("verbose", True),
        exist_ok=False
    )

if __name__ == "__main__":
    main()