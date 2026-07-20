import os
import cv2
import json
import yaml
import hashlib
import pandas as pd
from collections import defaultdict

# Add project root to path
import sys
sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), '..', '..')))

from src.quality.assessment import assess_quality

def get_image_hash(image_path):
    with open(image_path, "rb") as f:
        return hashlib.md5(f.read()).hexdigest()

def clean_dataset():
    with open("config.yaml", "r") as f:
        config = yaml.safe_load(f)
        
    dataset_path = config.get("dataset", {}).get("path", "skin_cls")
    
    report = []
    class_counts = defaultdict(int)
    hash_dict = {}
    
    print(f"Scanning dataset at {dataset_path}...\n")
    
    if not os.path.exists(dataset_path):
        print(f"Error: {dataset_path} does not exist.")
        return
        
    for split in ["train", "val", "test"]:
        split_dir = os.path.join(dataset_path, split)
        if not os.path.exists(split_dir):
            continue
            
        classes = [d for d in os.listdir(split_dir) if os.path.isdir(os.path.join(split_dir, d))]
        if not classes:
            print(f"Warning: Empty folder {split_dir}")
            
        for cls in classes:
            cls_dir = os.path.join(split_dir, cls)
            files = os.listdir(cls_dir)
            
            # Check empty folders
            if not files:
                report.append({"file": cls_dir.replace("\\", "/"), "split": split, "class": cls, "issue": "Empty Folder"})
                continue
                
            for file in files:
                filepath = os.path.join(cls_dir, file).replace("\\", "/")
                
                # Check invalid format
                if not file.lower().endswith(('.png', '.jpg', '.jpeg')):
                    report.append({"file": filepath, "split": split, "class": cls, "issue": "Invalid Format"})
                    continue
                    
                class_counts[cls] += 1
                
                # Check readability
                img = cv2.imread(filepath)
                if img is None:
                    report.append({"file": filepath, "split": split, "class": cls, "issue": "Unreadable/Corrupted"})
                    continue
                    
                # Check exact duplicates
                img_hash = get_image_hash(filepath)
                if img_hash in hash_dict:
                    report.append({"file": filepath, "split": split, "class": cls, "issue": f"Exact Duplicate of {hash_dict[img_hash]}"})
                    continue
                hash_dict[img_hash] = filepath
                
                # Reuse quality assessment
                quality_res = assess_quality(img, config)
                if not quality_res["passed"]:
                    for reason in quality_res["reasons"]:
                        report.append({"file": filepath, "split": split, "class": cls, "issue": reason})

    # Generate Statistics
    total_images = sum(class_counts.values())
    imbalance_report = {}
    if total_images > 0:
        for cls, count in class_counts.items():
            ratio = count / total_images
            imbalance_report[cls] = {"count": count, "ratio": round(ratio, 3)}
            if ratio < (1.0 / len(class_counts)) * 0.5:
                imbalance_report[cls]["warning"] = "Severe Under-representation"
            elif ratio > (1.0 / len(class_counts)) * 2.0:
                imbalance_report[cls]["warning"] = "Severe Over-representation"
    
    # Save outputs
    df_report = pd.DataFrame(report)
    df_report.to_csv("cleaning_report.csv", index=False)
    
    summary = {
        "total_images_scanned": total_images,
        "total_issues_found": len(report),
        "class_distribution": imbalance_report
    }
    
    with open("dataset_report.json", "w", encoding="utf-8") as f:
        json.dump(summary, f, indent=4, ensure_ascii=False)
        
    print("=== Dataset Cleaning Report ===")
    print(f"Total images scanned: {total_images}")
    print(f"Total issues found: {len(report)}")
    print("\nClass Distribution:")
    for cls, stats in imbalance_report.items():
        print(f"  {cls}: {stats['count']} images ({stats['ratio']*100:.1f}%) {stats.get('warning', '')}")
        
    print("\nDetailed issue report saved to cleaning_report.csv")
    print("Summary saved to dataset_report.json")
    print("\nNOTE: No files were deleted automatically. Review the CSV and delete manually if needed.")

if __name__ == "__main__":
    clean_dataset()
