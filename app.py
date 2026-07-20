import streamlit as st
import torch
import torch.nn as nn
from torchvision import transforms, models
from PIL import Image

st.set_page_config(page_title="HeartAttackCDSS - BUTH", layout="wide")

st.markdown("""
    <style>
    .main-header { font-size: 28px; font-weight: bold; background-color: #7f8c8d; color: white; padding: 15px; border-radius: 5px; text-align: center; margin-bottom: 20px;}
    .section-header { font-size: 20px; font-weight: bold; color: #2c3e50; border-bottom: 2px solid #bdc3c7; padding-bottom: 5px; margin-bottom: 15px;}
    .patient-text { font-size: 16px; color: #34495e; margin-bottom: 5px; }
    </style>
""", unsafe_allow_html=True)

st.markdown('<div class="main-header">CDSS — Clinical Decision Support System Dashboard</div>', unsafe_allow_html=True)

@st.cache_resource
def load_model():
    # Render downloads the 240MB base model instantly from PyTorch
    model = models.alexnet(weights=models.AlexNet_Weights.DEFAULT)
    model.classifier[6] = nn.Linear(4096, 4)
    # Render loads your custom 65KB genius layer
    model.classifier[6].load_state_dict(torch.load('tiny_brain.pth', map_location=torch.device('cpu'), weights_only=True))
    model.eval()
    return model

model = load_model()

def predict_ecg(image_file):
    transform = transforms.Compose([
        transforms.Resize((224, 224)),
        transforms.ToTensor(),
        transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225])
    ])
    img = Image.open(image_file).convert('RGB')
    img_t = transform(img).unsqueeze(0)

    with torch.no_grad():
        outputs = model(img_t)
        probs = torch.softmax(outputs, dim=1)[0] * 100
        confidence, predicted = torch.max(probs, 0)

    classes = ["NORMAL", "ABNORMAL HEART BEAT", "MYOCARDIAL INFARCTION", "HISTORY OF MI (PMI)"]
    return classes[predicted.item()], confidence.item(), probs.tolist()

col1, col2 = st.columns(2, gap="large")

with col1:
    st.markdown('<div class="section-header">Patient Information</div>', unsafe_allow_html=True)
    st.markdown('<div class="patient-text"><b>Patient ID:</b> BUTH-2025-0471</div>', unsafe_allow_html=True)
    st.markdown('<div class="patient-text"><b>Age:</b> 58 | <b>Gender:</b> Male | <b>Weight:</b> 82kg</div>', unsafe_allow_html=True)
    st.markdown('<div class="patient-text"><b>Risk Factors:</b> Hypertension, Smoker</div>', unsafe_allow_html=True)
    
    st.markdown("<br>", unsafe_allow_html=True)
    st.markdown('<div class="section-header">ECG Lead Visualization</div>', unsafe_allow_html=True)
    
    uploaded_file = st.file_uploader("Upload Patient ECG Scan (.jpg, .png)", type=["jpg", "jpeg", "png"])
    
    if uploaded_file is not None:
        st.image(uploaded_file, caption="12-Lead Segmented Output", use_column_width=True)

with col2:
    st.markdown('<div class="section-header">Prediction Result</div>', unsafe_allow_html=True)
    
    if uploaded_file is None:
        st.info("AWAITING SCAN\n\nPlease upload an ECG image to generate a prediction.")
        st.markdown('<div class="section-header">Class Probability Distribution</div>', unsafe_allow_html=True)
        st.progress(0.0, text="Normal (NP) - 0%")
        st.progress(0.0, text="Abnormal HB - 0%")
        st.progress(0.0, text="Hist. MI (PMI) - 0%")
        st.progress(0.0, text="MI (ACTIVE) - 0%")
    else:
        prediction, confidence, probs = predict_ecg(uploaded_file)
        
        if "NORMAL" in prediction:
            st.success(f"### ⚕️ {prediction}")
            st.write(f"**Confidence:** {confidence:.1f}% | **Risk Level:** LOW")
            st.write("**Action:** No immediate action required")
        elif "INFARCTION" in prediction:
            st.error(f"### ⚠ {prediction}")
            st.write(f"**Confidence:** {confidence:.1f}% | **Risk Level:** CRITICAL")
            st.write("**Action:** Immediate cardiology consult recommended")
        else:
            st.warning(f"### ⚠ {prediction}")
            st.write(f"**Confidence:** {confidence:.1f}% | **Risk Level:** MODERATE")
            st.write("**Action:** Schedule follow-up evaluation")
            
        st.markdown("<br>", unsafe_allow_html=True)
        st.markdown('<div class="section-header">Class Probability Distribution</div>', unsafe_allow_html=True)
        
        st.progress(probs[0]/100, text=f"Normal (NP) - {probs[0]:.1f}%")
        st.progress(probs[1]/100, text=f"Abnormal HB - {probs[1]:.1f}%")
        st.progress(probs[3]/100, text=f"Hist. MI (PMI) - {probs[3]:.1f}%")
        st.progress(probs[2]/100, text=f"MI (ACTIVE) - {probs[2]:.1f}%")