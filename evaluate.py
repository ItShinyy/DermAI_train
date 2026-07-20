import os
from dotenv import load_dotenv
load_dotenv()
import argparse
import pandas as pd
import matplotlib.pyplot as plt

from ultralytics import YOLO
from sklearn.metrics import (
    accuracy_score,
    precision_recall_fscore_support,
    confusion_matrix,
    classification_report,
    cohen_kappa_score
)

def evaluate_model(model_path, val_dir, output_dir, model_name):
    os.makedirs(output_dir, exist_ok=True)

    print(f"\nLoading model {model_name} from {model_path}...")
    model = YOLO(model_path)

    classes = sorted([
        d for d in os.listdir(val_dir)
        if os.path.isdir(os.path.join(val_dir, d))
    ])

    y_true = []
    y_pred = []

    print("Evaluating validation set...")

    for class_id, class_name in enumerate(classes):
        folder = os.path.join(val_dir, class_name)
        for img_name in os.listdir(folder):
            img_path = os.path.join(folder, img_name)
            result = model.predict(source=img_path, verbose=False)[0]
            pred = int(result.probs.top1)
            
            y_true.append(class_id)
            y_pred.append(pred)

    accuracy = accuracy_score(y_true, y_pred)
    precision_w, recall_w, f1_w, _ = precision_recall_fscore_support(y_true, y_pred, average="weighted", zero_division=0)
    precision_m, recall_m, f1_m, _ = precision_recall_fscore_support(y_true, y_pred, average="macro", zero_division=0)
    qwk = cohen_kappa_score(y_true, y_pred, weights="quadratic")

    print(f"\n========== KẾT QUẢ {model_name.upper()} ==========\n")
    print(f"Số ảnh: {len(y_true)}")
    print(f"Accuracy: {accuracy*100:.2f}%")
    print(f"Precision weighted: {precision_w*100:.2f}%")
    print(f"Recall weighted: {recall_w*100:.2f}%")
    print(f"F1 weighted: {f1_w*100:.2f}%")
    print(f"Precision macro: {precision_m*100:.2f}%")
    print(f"Recall macro: {recall_m*100:.2f}%")
    print(f"F1 macro: {f1_m*100:.2f}%")
    print(f"QWK: {qwk:.6f}")

    summary = pd.DataFrame([{
        "Model": model_name,
        "Images": len(y_true),
        "Accuracy": accuracy,
        "Precision_weighted": precision_w,
        "Recall_weighted": recall_w,
        "F1_weighted": f1_w,
        "Precision_macro": precision_m,
        "Recall_macro": recall_m,
        "F1_macro": f1_m,
        "QWK": qwk
    }])

    # Use forward slashes for output paths
    summary.to_csv(os.path.join(output_dir, "summary.csv").replace("\\", "/"), index=False)
    summary.to_excel(os.path.join(output_dir, "summary.xlsx").replace("\\", "/"), index=False)

    report = classification_report(y_true, y_pred, target_names=classes, output_dict=True, zero_division=0)
    df_report = pd.DataFrame(report).transpose()
    df_report.to_csv(os.path.join(output_dir, "classification_report.csv").replace("\\", "/"))
    df_report.to_excel(os.path.join(output_dir, "classification_report.xlsx").replace("\\", "/"))

    cm = confusion_matrix(y_true, y_pred)
    plt.figure(figsize=(6,5))
    plt.imshow(cm, cmap='Blues')
    plt.title(f"Confusion Matrix - {model_name}")
    plt.xlabel("Predicted")
    plt.ylabel("True")
    plt.xticks(range(len(classes)), classes, rotation=45)
    plt.yticks(range(len(classes)), classes)

    for i in range(len(classes)):
        for j in range(len(classes)):
            plt.text(j, i, cm[i, j], ha="center", va="center", 
                     color="white" if cm[i, j] > cm.max()/2 else "black")

    plt.tight_layout()
    plt.savefig(os.path.join(output_dir, "confusion_matrix.png").replace("\\", "/"), dpi=300)
    plt.close()

    print("\n=====================================")
    print("Saved to:", output_dir.replace("\\", "/"))
    print("=====================================")

if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--model_path", type=str, default=os.getenv("MODEL_WEIGHTS_PATH"), help="Path to best.pt")
    parser.add_argument("--val_dir", type=str, default="skin_cls/val", help="Path to validation directory")
    parser.add_argument("--output_dir", type=str, required=True, help="Output directory")
    parser.add_argument("--model_name", type=str, required=True, help="Name of the model for titles")
    
    args = parser.parse_args()
    evaluate_model(args.model_path, args.val_dir, args.output_dir, args.model_name)