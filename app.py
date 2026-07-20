"""
=============================================================================
app.py — Streamlit Inference UI for YOLO26s_V2
=============================================================================
"""

import os
import cv2
import torch
import numpy as np
import streamlit as st
from datetime import datetime
import torchvision.transforms as transforms
from dotenv import load_dotenv

load_dotenv()

import yaml
from src.utils.static_cleaner import preprocess_image
from src.xai.eigencam import EigenCAMExplainer
from src.xai.visualization import overlay_heatmap
from src.quality.assessment import assess_quality
from src.quality.skin_detector import SkinValidator
from src.quality.ood_detector import MahalanobisOODDetector
from src.calibration.temperature import TemperatureCalibrator, ConfidenceThresholder
from src.models.inference import MedicalClassifier

@st.cache_resource(show_spinner=False)
def load_config():
    with open("config.yaml", "r") as f:
        return yaml.safe_load(f)

@st.cache_resource(show_spinner=False)
def load_skin_validator(_config):
    """Load the binary Skin/Non-Skin validator model."""
    return SkinValidator(_config)

@st.cache_resource(show_spinner=False)
def load_ood_detector(_config):
    """Load the Mahalanobis OOD Detector."""
    return MahalanobisOODDetector(_config)

@st.cache_resource(show_spinner=False)
def load_calibrator(_config):
    return TemperatureCalibrator(_config)

@st.cache_resource(show_spinner=False)
def load_thresholder(_config):
    return ConfidenceThresholder(_config)

@st.cache_resource(show_spinner=False)
def load_classifier(_config):
    """Load the MedicalClassifier which wraps YOLO and handles hook extraction."""
    app_config = _config.get("app", {})
    model_path = os.getenv("MODEL_WEIGHTS_PATH")
    if not model_path:
        model_path = app_config.get("model_path", "runs/classify/YOLO26s_Redata/weights/best.pt")
            
    if not os.path.exists(model_path):
        st.error(f"Model file not found. Place model weights at {model_path}")
        st.stop()
        
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    classifier = MedicalClassifier(model_path, device)
    return classifier

def run_inference(img_bgr, classifier, config, apply_denoise=False, apply_dullrazor=False):
    """
    Run the preprocessing and MedicalClassifier inference.
    """
    # Preprocess image (Denoising + DullRazor)
    cleaned_bgr = preprocess_image(img_bgr, apply_denoising=apply_denoise, apply_dullrazor_hair=apply_dullrazor)
    cleaned_rgb = cv2.cvtColor(cleaned_bgr, cv2.COLOR_BGR2RGB)
    
    img_size = config.get("app", {}).get("img_size", 224)
    
    # Run Advanced Prediction (Extracts logits, probs, and features)
    result = classifier.predict(cleaned_rgb, img_size=img_size)
    
    # Prepare tensor for EigenCAM
    transform = transforms.Compose([
        transforms.ToPILImage(),
        transforms.Resize((img_size, img_size)),
        transforms.ToTensor(),
    ])
    img_tensor = transform(cleaned_rgb).unsqueeze(0)
    
    return {
        "class_name": result.class_name,
        "confidence": float(result.probabilities[result.class_idx]),
        "all_scores": result.all_scores,
        "pred_class_idx": result.class_idx,
        "feature_vector": result.feature_vector,
        "logits": result.logits,
        "probabilities": result.probabilities,
        "cleaned_bgr": cleaned_bgr,
        "img_tensor": img_tensor,
        "inference_time_ms": result.inference_time_ms
    }

def main():
    st.set_page_config(page_title="Skin Lesion Analysis System", page_icon="🩺", layout="wide")

    config = load_config()
    skin_validator = load_skin_validator(config)
    ood_detector = load_ood_detector(config)
    calibrator = load_calibrator(config)
    thresholder = load_thresholder(config)
    classifier = load_classifier(config)
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')

    if "history" not in st.session_state:
        st.session_state.history = []

    # --- Sidebar ---
    with st.sidebar:
        st.header("⚙️ Model Information")
        st.metric("Model Type", "MedicalClassifier (YOLO26s_v2)")
        st.metric("Classes", len(classifier.class_names))

        st.divider()
        st.subheader("🛠️ Preprocessing Options")
        apply_dullrazor = st.checkbox("Enable DullRazor (Hair Removal)", value=False, help="Removes hair from the image before prediction. May cause blurriness.")
        apply_denoise = st.checkbox("Enable Denoising", value=False, help="Smooths image to remove noise. May remove fine details.")

        st.divider()
        st.subheader("📋 Assessment History")
        if st.session_state.history:
            for entry in reversed(st.session_state.history[-10:]):
                st.text(f"✅ {entry['time']} — {entry['result']}")
        else:
            st.caption("No assessments yet.")

    # --- Main Content ---
    st.title("🩺 Skin Lesion Analysis System")
    st.warning(
        "⚕️ **Disclaimer:** This tool provides model confidence scores for "
        "**research and educational purposes only**. It does **NOT** provide "
        "medical diagnosis. Always consult a qualified healthcare professional."
    )

    uploaded_file = st.file_uploader("Upload a skin lesion image", type=["jpg", "jpeg", "png"])

    if uploaded_file is not None:
        file_bytes = np.frombuffer(uploaded_file.read(), dtype=np.uint8)
        img_bgr = cv2.imdecode(file_bytes, cv2.IMREAD_COLOR)

        if img_bgr is None:
            st.error("Could not read the uploaded image. Please try a different file.")
            return

        img_rgb = cv2.cvtColor(img_bgr, cv2.COLOR_BGR2RGB)
        col_img, col_result = st.columns([1, 1])

        with col_img:
            st.subheader("📷 Uploaded Image")
            st.image(img_rgb, use_container_width=True)

        # --- Quality & Object Validation ---
        validation_results = assess_quality(img_bgr, config)
        
        if not validation_results["passed"]:
            with col_result:
                st.subheader("🔍 Image Validation Failed")
                st.error("The image did not pass our quality checks.")
                
                for reason in validation_results["reasons"]:
                    st.warning(f"⚠️ Issue: {reason}")
                
                st.markdown("**Recommendations:**")
                for rec in validation_results["recommendation"]:
                    st.info(f"💡 {rec}")
                    
                st.caption(f"Quality Score: {validation_results['quality_score']:.2f}")

            st.session_state.history.append({
                "time": datetime.now().strftime("%H:%M:%S"),
                "result": f"Rejected: {', '.join(validation_results['reasons'])}",
            })
            return

        # --- Stage 2: Skin / Non-Skin Validation ---
        with st.spinner("Validating image content..."):
            skin_results = skin_validator.validate(img_bgr)
            
        if not skin_results["passed"]:
            with col_result:
                st.subheader("🔍 Relevance Check Failed")
                st.error("The image does not appear to be human skin.")
                st.warning("⚠️ Issue: " + skin_results["reason"])
                st.info("💡 Please upload a clear photo of a skin lesion.")
                st.caption(f"Skin Probability: {skin_results['score']:.1%}")
                
            st.session_state.history.append({
                "time": datetime.now().strftime("%H:%M:%S"),
                "result": "Rejected: NotSkinDetected",
            })
            return

        with st.spinner("Analyzing image..."):
            result = run_inference(img_bgr, classifier, config, apply_denoise, apply_dullrazor)
            
        # --- Stage 4: Feature-based OOD Detection ---
        with st.spinner("Checking feature distribution..."):
            ood_results = ood_detector.detect(result["feature_vector"])
            
        if ood_results["metadata"].get("status") == "disabled":
            st.warning("⚠️ Feature-based OOD protection is currently unavailable.")
            
        elif not ood_results["passed"]:
            with col_result:
                st.subheader("🔍 Relevance Check Failed (OOD)")
                st.error("The image has unusual structural features and falls outside the known medical distribution.")
                st.warning(f"⚠️ Issue: {ood_results['reason']}")
                st.caption(f"Mahalanobis Distance: {ood_results['ood_score']:.2f} (Threshold: {ood_results['threshold']:.2f})")
                
            st.session_state.history.append({
                "time": datetime.now().strftime("%H:%M:%S"),
                "result": f"Rejected: {ood_results['reason']}",
            })
            return

        # --- Stage 5: Temperature Scaling (Calibration) ---
        calibrated_probs = calibrator.calibrate(result["logits"])
        
        # --- Stage 6: Confidence Thresholding ---
        decision = thresholder.evaluate(
            class_idx=result["pred_class_idx"],
            class_name=result["class_name"],
            uncalibrated_probs=result["probabilities"],
            calibrated_probs=calibrated_probs,
            calibrator=calibrator
        )

        with col_result:
            st.subheader("📊 Assessment Results")
            
            if calibrator.disabled:
                st.warning("⚠️ Calibration file missing. Falling back to uncalibrated confidence (T=1.0).")
                
            if not decision["accepted"]:
                st.error("Insufficient evidence for reliable prediction.")
                st.info("The model is not confident enough to make a safe assessment.")
                st.caption(f"Max Calibrated Confidence: {decision['calibrated_confidence']:.1%} (Threshold: {decision['threshold']:.1%})")
                
                st.session_state.history.append({
                    "time": datetime.now().strftime("%H:%M:%S"),
                    "result": "Rejected: LowConfidence",
                })
                return
            else:
                st.success(f"**Assessment: {decision['predicted_class']}**")
                st.metric("Model Calibrated Confidence Score", f"{decision['calibrated_confidence']:.1%}")
                
                # Replace the raw scores chart with calibrated scores
                calibrated_scores_dict = {
                    classifier.class_names[i]: float(calibrated_probs[i])
                    for i in range(len(classifier.class_names))
                }
                st.bar_chart(calibrated_scores_dict)

            st.session_state.history.append({
                "time": datetime.now().strftime("%H:%M:%S"),
                "result": f"{decision['predicted_class']} ({decision['calibrated_confidence']:.1%})",
            })

        # --- Explainability Section ---
        st.divider()
        st.subheader("🔬 Explainability")
        
        exp_col1, exp_col2 = st.columns([1, 1])

        with exp_col1:
            st.markdown("**Preprocessed Image (OpenCV DullRazor)**")
            st.image(cv2.cvtColor(result['cleaned_bgr'], cv2.COLOR_BGR2RGB), use_container_width=True)

        with exp_col2:
            st.markdown("**EigenCAM — Where the model is looking**")
            try:
                # classifier.model is the PyTorch model backing ultralytics.YOLO
                explainer = EigenCAMExplainer(classifier.model, "auto")
                heatmap = explainer.generate(result["img_tensor"], device)
                
                cleaned_rgb = cv2.cvtColor(result['cleaned_bgr'], cv2.COLOR_BGR2RGB)
                overlay = overlay_heatmap(cleaned_rgb, heatmap, alpha=0.4)
                st.image(overlay, caption="EigenCAM Heatmap Overlay", use_container_width=True)
            except Exception as e:
                st.info(f"EigenCAM unavailable: {e}")

    st.divider()
    st.caption("🔬 Powered by YOLO26s_V2 | For research and educational use only.")

if __name__ == "__main__":
    main()
