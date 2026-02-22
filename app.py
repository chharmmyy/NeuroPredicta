import streamlit as st
import pandas as pd
import numpy as np
import joblib
import os
import time

# Page Configuration
st.set_page_config(
    page_title="NeuroPredicta | AI-Powered Neurological Diagnosis",
    page_icon="🧠",
    layout="wide",
    initial_sidebar_state="expanded"
)

# --- Modern UI Aesthetics (CSS) ---
st.markdown("""
    <style>
    @import url('https://fonts.googleapis.com/css2?family=Outfit:wght@300;400;600;700&display=swap');

    /* Main App Customization */
    .stApp {
        background-image: radial-gradient(circle at center, #1e293b 0%, #0f172a 100%);
    }
    
    .stApp::before {
        content: "";
        position: fixed;
        top: 0; left: 0; width: 100%; height: 100%;
        background-image: url("https://www.transparenttextures.com/patterns/hexellence.png");
        opacity: 0.1;
        mask-image: radial-gradient(circle at center, transparent 10%, black 80%);
        -webkit-mask-image: radial-gradient(circle at center, transparent 10%, black 80%);
        pointer-events: none;
    }

    /* Hero Section */
    .hero-container {
        padding: 3rem 2rem;
        background: radial-gradient(circle at center, rgba(30, 41, 59, 0.3) 0%, rgba(15, 23, 42, 0.7) 100%); /* Reduced opacity */
        border-radius: 24px;
        border: 1px solid rgba(255, 255, 255, 0.08); /* Minimal border */
        backdrop-filter: blur(10px);
        text-align: center;
        margin-bottom: 3rem;
        animation: fadeIn 1.5s ease-out;
    }

    .hero-title {
        font-size: 3.5rem;
        font-weight: 800;
        color: white;
        margin-bottom: 1.75rem; /* Further increased spacing */
        letter-spacing: -0.02em;
        text-shadow: 0 0 15px rgba(56, 189, 248, 0.08); /* Reduced glow */
    }

    .hero-subtitle {
        font-size: 1.15rem;
        color: rgba(255, 255, 255, 0.7);
        max-width: 600px;
        margin: 0 auto !important;
        line-height: 1.6;
        text-align: center;
        opacity: 0.82; /* Balanced opacity */
    }

    /* Card Styling */
    .st-emotion-cache-1r6slb0 {
        background-color: rgba(30, 41, 59, 0.5) !important;
        border: 1px solid rgba(255, 255, 255, 0.1) !important;
        border-radius: 16px !important;
    }

    /* Buttons */
    .stButton>button {
        background: linear-gradient(90deg, #0ea5e9, #6366f1);
        color: white;
        border: none;
        padding: 0.75rem 1.5rem;
        border-radius: 12px;
        font-weight: 600;
        transition: all 0.3s ease;
        text-transform: uppercase;
        letter-spacing: 1px;
    }

    .stButton>button:hover {
        transform: translateY(-2px);
        box-shadow: 0 10px 20px -10px #6366f1;
        background: linear-gradient(90deg, #0ea5e9, #4f46e5);
    }

    /* Form Labels */
    .stMarkdown p {
        color: #e2e8f0;
    }

    /* Result Section */
    .result-card {
        padding: 2rem;
        border-radius: 20px;
        margin-top: 2rem;
        text-align: center;
        border: 2px solid;
        animation: slideUp 0.8s ease-out;
    }

    .result-high {
        background: rgba(220, 38, 38, 0.1);
        border-color: #dc2626;
        color: #fca5a5;
    }

    .result-low {
        background: rgba(56, 189, 248, 0.1);
        border-color: #38bdf8;
        color: #bae6fd;
    }

    /* Transparency Section / Module Cards */
    .transparency-box {
        background: rgba(18, 26, 51, 0.4);
        padding: 1.5rem;
        border-radius: 12px;
        border: 1px solid rgba(255, 255, 255, 0.05);
        border-left: 2px solid #38bdf8;
        margin-top: 2rem;
        height: 100%;
        transition: all 0.3s ease;
    }

    .transparency-box:hover {
        transform: translateY(-2px);
        border-color: rgba(56, 189, 248, 0.3);
        box-shadow: 0 10px 30px -10px rgba(56, 189, 248, 0.15);
    }

    .transparency-box h4 {
        margin-top: 0;
        color: white;
        font-weight: 700;
        font-size: 1.1rem;
        margin-bottom: 10px;
    }

    .transparency-box p {
        color: rgba(255, 255, 255, 0.75);
        font-size: 0.9rem;
        line-height: 1.5;
    }

    @keyframes fadeIn {
        from { opacity: 0; }
        to { opacity: 1; }
    }

    @keyframes slideUp {
        from { transform: translateY(30px); opacity: 0; }
        to { transform: translateY(0); opacity: 1; }
    }
    /* Sidebar Navigation Enhancement */
    [data-testid="stSidebar"] {
        background-color: #0f172a !important;
        background-image: url("https://www.transparenttextures.com/patterns/cubes.png"); /* Subtle pattern */
        background-blend-mode: overlay;
    }

    [data-testid="stSidebarNav"] {
        background-color: transparent !important;
    }

    div[role="radiogroup"] > label {
        padding: 12px 18px !important;
        border-radius: 4px !important;
        margin-bottom: 2px !important;
        transition: all 0.2s ease !important;
        border-left: 3px solid transparent !important;
        color: #94a3b8 !important;
    }

    div[role="radiogroup"] > label[data-selected="true"] {
        background-color: rgba(56, 189, 248, 0.08) !important;
        border-left: 3px solid #38bdf8 !important;
        color: #38bdf8 !important;
        font-weight: 700 !important;
    }

    /* AGGRESSIVELY HIDE THE DEFAULT RED RADIO DOTS */
    div[role="radiogroup"] [data-testid="stWidgetLabel"] + div,
    div[role="radiogroup"] label > div:first-child {
        display: none !important;
    }

    div[role="radiogroup"] > label:hover {
        background-color: rgba(255, 255, 255, 0.05) !important;
    }

    [data-testid="stSidebar"] {
        --primary-color: #38bdf8;
    }
    /* Neural Engine Card Styling */
    .engine-card {
        background-color: #121a33;
        border: 1px solid #1e293b;
        border-radius: 12px;
        padding: 20px;
        box-shadow: 0 4px 6px -1px rgba(0, 0, 0, 0.1), 0 2px 4px -1px rgba(0, 0, 0, 0.06);
        color: white;
        margin-top: 20px;
    }

    .engine-title {
        font-size: 0.95rem;
        font-weight: 600;
        letter-spacing: 0.025em;
        margin-bottom: 8px;
        color: #f8fafc;
    }

    .engine-divider {
        height: 1px;
        background-color: #1e293b;
        margin-bottom: 12px;
    }

    .engine-status {
        font-size: 0.85rem;
        display: flex;
        align-items: center;
        gap: 8px;
        margin-bottom: 4px;
    }

    .status-dot {
        width: 8px;
        height: 8px;
        background-color: #15803d; /* Softened green */
        border-radius: 50%;
    }

    .status-text {
        font-weight: 800;
        color: #166534; /* More muted, desaturated green */
        text-transform: uppercase;
        letter-spacing: 0.05em;
    }

    .engine-subtitle {
        font-size: 0.75rem;
        color: #94a3b8;
        font-weight: 400;
        line-height: 1.4;
        margin-top: 18px; /* High-precision clinical spacing */
    }

    /* Clinical Input Styling */
    .stNumberInput, .stSelectbox, .stSlider {
        margin-bottom: 20px !important;
    }

    .stNumberInput div[data-baseweb="input"], .stSelectbox div[data-baseweb="select"] {
        background-color: rgba(15, 23, 42, 0.6) !important;
        border-radius: 10px !important;
        border: 1px solid rgba(255, 255, 255, 0.1) !important;
    }

    /* Slider Polish (Cyan Theme) */
    div[data-testid="stSlider"] [data-baseweb="slider"] > div > div {
        background-color: #38bdf8 !important;
    }
    
    div[data-testid="stSlider"] [data-baseweb="slider"] [role="slider"] {
        background-color: #38bdf8 !important;
        border: 2px solid #0f172a !important;
        box-shadow: 0 0 10px rgba(56, 189, 248, 0.4) !important;
    }

    /* Diagnostic Button Enhancement */
    div.stForm submit button, div.stButton > button {
        background: linear-gradient(90deg, #0ea5e9, #6366f1) !important;
        border: 1px solid rgba(56, 189, 248, 0.3) !important;
        padding: 0.8rem 2rem !important;
        box-shadow: 0 0 15px rgba(56, 189, 248, 0.1) !important;
        transition: all 0.3s ease !important;
    }

    div.stButton > button:hover {
        transform: translateY(-2px) !important;
        box-shadow: 0 5px 20px rgba(99, 102, 241, 0.25) !important;
        border-color: #38bdf8 !important;
    }

    .section-label {
        font-size: 0.8rem;
        font-weight: 700;
        text-transform: uppercase;
        color: #64748b;
        letter-spacing: 0.1em;
        margin-bottom: 12px;
        margin-top: 5px;
        display: block;
    }

    .clinical-subtitle {
        font-size: 0.9rem;
        color: rgba(148, 163, 184, 0.85);
        margin-bottom: 25px;
        font-weight: 400;
        margin-top: -10px;
    }

    /* Header Anchor Suppression (Ensures clinical aesthetic) */
    .header-anchor {
        display: none !important;
    }
    [data-testid="stHeaderActionElements"] {
        display: none !important;
    }
    h1 a, h2 a, h3 a, h4 a, h5 a, h6 a {
        display: none !important;
    }
    </style>
""", unsafe_allow_html=True)

# --- Helper Functions ---
@st.cache_resource
def load_assets():
    models = {}
    scalers = {}
    encoders = {}
    
    paths = {
        'parkinsons': ("models/parkinsons_model.pkl", "models/parkinsons_scaler.pkl", ['gender']),
        'alzheimers': ("models/alzheimers_model.pkl", "models/alzheimers_scaler.pkl", ['gender', 'sleep_quality', 'depression_level', 'family_history']),
        'epilepsy': ("models/epilepsy_model.pkl", "models/epilepsy_scaler.pkl", ['gender', 'trigger_stress', 'sleep_deprivation', 'medication_adherence', 'brain_injury_history'])
    }
    
    try:
        for key, (m_path, s_path, cat_cols) in paths.items():
            if os.path.exists(m_path):
                models[key] = joblib.load(m_path)
                scalers[key] = joblib.load(s_path)
                for col in cat_cols:
                    enc_path = f"models/{key}_le_{col}.pkl"
                    if os.path.exists(enc_path):
                        encoders[f"{key}_{col}"] = joblib.load(enc_path)
        return models, scalers, encoders
    except Exception as e:
        st.error(f"Error loading models: {e}")
        return None, None, None

models, scalers, encoders = load_assets()

# --- Sidebar Navigation ---
with st.sidebar:
    st.markdown("### NeuroPredicta")
    st.markdown("<p style='margin-top: -15px; color: #94a3b8; font-size: 0.85rem; font-weight: 600; letter-spacing: 0.5px;'>NEURAL RISK INTELLIGENCE</p>", unsafe_allow_html=True)
    st.image("https://img.icons8.com/nolan/128/brain.png", width=60)
    
    st.markdown("<br>", unsafe_allow_html=True)
    navigation = st.radio("Clinical Modules", 
        ["Executive Summary", "Parkinson's Assessment", "Alzheimer's Assessment", "Epilepsy Assessment"])
    
    st.markdown("""
        <div class="engine-card">
            <div class="engine-title">Neural Engine</div>
            <div class="engine-divider"></div>
            <div class="engine-status">
                <div class="status-dot"></div>
                <span class="status-text">Active</span>
            </div>
            <div class="engine-subtitle">Live Predictive Processing Enabled</div>
        </div>
    """, unsafe_allow_html=True)
    
    st.markdown("<br><br><br>", unsafe_allow_html=True)
    st.markdown("""
        <div style='opacity: 0.4; font-size: 0.65rem; text-align: center; line-height: 1.2;'>
            NeuroPredicta AI<br>
            Version 1.0<br>
            Secure Clinical Environment
        </div>
    """, unsafe_allow_html=True)

# --- Page Routing ---

if models is None:
    st.error("AI Models are not initialized. Please ensure the training script `train_models.py` has been executed successfully and the `models/` directory contains the required `.pkl` files.")
    st.stop()

# 1. Executive Summary (Hero Section)
if navigation == "Executive Summary":
    st.markdown("""
        <div class="hero-container">
            <h1 class="hero-title">NeuroPredicta</h1>
            <p class="hero-subtitle">AI-driven early detection and risk stratification of neurological conditions, enabling structured and proactive clinical intervention.</p>
        </div>
    """, unsafe_allow_html=True)
    
    col1, col2, col3 = st.columns(3)
    
    with col1:
        st.markdown("""
            <div class="transparency-box">
                <h4>Parkinson's</h4>
                <p>Detection based on motor telemetry and vocal biometrics.</p>
            </div>
        """, unsafe_allow_html=True)
        
    with col2:
        st.markdown("""
            <div class="transparency-box">
                <h4>Alzheimer's</h4>
                <p>Cognitive impairment tracing and structural brain analysis.</p>
            </div>
        """, unsafe_allow_html=True)
        
    with col3:
        st.markdown("""
            <div class="transparency-box">
                <h4>Epilepsy</h4>
                <p>EEG spectral analysis and trigger susceptibility mapping.</p>
            </div>
        """, unsafe_allow_html=True)

# 2. Parkinson's Page
elif navigation == "Parkinson's Assessment":
    st.title("Parkinson's Clinical Assessment")
    st.markdown('<p class="clinical-subtitle">Detection based on motor telemetry and vocal biometrics.</p>', unsafe_allow_html=True)
    
    if 'parkinsons' not in models:
        st.warning("Assessment model not found. Ensure training is complete.")
    else:
        with st.form("p_form"):
            c1, c2 = st.columns(2, gap="large")
            with c1:
                st.markdown('<span class="section-label">Clinical Inputs</span>', unsafe_allow_html=True)
                age = st.number_input("Age", 1, 100, 60)
                gender = st.selectbox("Gender", ["Male", "Female"])
                tremor = st.slider("Tremor Severity", 0.0, 5.0, 0.0)
                rigidity = st.slider("Rigidity Score", 0.0, 5.0, 0.0)
                brady = st.slider("Bradykinesia", 0.0, 5.0, 0.0)
            with c2:
                st.markdown('<span class="section-label">Biometric Indicators</span>', unsafe_allow_html=True)
                freq = st.number_input("Average Voice Frequency (Hz)", 50.0, 400.0, 180.0)
                jitter = st.number_input("Vocal Jitter (%)", 0.0, 1.0, 0.1)
                shimmer = st.number_input("Vocal Shimmer (%)", 0.0, 1.0, 0.1)
                posture = st.slider("Postural Instability", 0.0, 5.0, 0.0)
                dopamine = st.number_input("Dopamine Transporter Score", 0.0, 150.0, 70.0)
            
            submit = st.form_submit_button("Initiate AI Diagnostics")
            
        if submit:
            with st.spinner("Analyzing biometric signatures..."):
                time.sleep(1.5)
                gen_enc = encoders['parkinsons_gender'].transform([gender])[0]
                feat = np.array([[age, gen_enc, tremor, rigidity, brady, freq, jitter, shimmer, posture, dopamine]])
                feat_sc = scalers['parkinsons'].transform(feat)
                
                prob = models['parkinsons'].predict_proba(feat_sc)[0][1]
                
                if prob > 0.5:
                    st.markdown(f"""<div class="result-card result-high"><h2>High Risk Signal Detected</h2><p>Risk Quotient: {prob:.2%}</p></div>""", unsafe_allow_html=True)
                else:
                    st.markdown(f"""<div class="result-card result-low"><h2>Low Risk Signal</h2><p>Risk Quotient: {prob:.2%}</p></div>""", unsafe_allow_html=True)

# 3. Alzheimer's Page
elif navigation == "Alzheimer's Assessment":
    st.title("Alzheimer's Clinical Assessment")
    st.markdown('<p class="clinical-subtitle">Cognitive impairment tracing and structural brain analysis.</p>', unsafe_allow_html=True)
    
    if 'alzheimers' not in models:
        st.warning("Assessment model not found.")
    else:
        with st.form("a_form"):
            c1, c2 = st.columns(2)
            with c1:
                age = st.number_input("Age", 1, 110, 75)
                gender = st.selectbox("Gender", ["Male", "Female"])
                edu = st.number_input("Education (Years)", 0, 30, 12)
                memory = st.slider("Memory Compliance Score", 0, 100, 70)
                cog = st.slider("Cognitive Index", 0, 100, 65)
                mmse = st.number_input("MMSE Score", 0, 30, 24)
            with c2:
                daily = st.slider("Daily Activity Capability", 0, 100, 80)
                sleep = st.selectbox("Sleep Quality", ["Good", "Average", "Poor"])
                dep = st.selectbox("Depression Level", ["Low", "Medium", "High"])
                brain = st.number_input("Estimated Brain Volume (cm³)", 800.0, 1600.0, 1150.0)
                hist = st.selectbox("Family Clinical History", ["No", "Yes"])
                
            submit = st.form_submit_button("Initiate AI Diagnostics")

        if submit:
            with st.spinner("Processing cognitive benchmarks..."):
                time.sleep(1.5)
                # Encodings
                g_e = encoders['alzheimers_gender'].transform([gender])[0]
                s_e = encoders['alzheimers_sleep_quality'].transform([sleep])[0]
                d_e = encoders['alzheimers_depression_level'].transform([dep])[0]
                h_e = encoders['alzheimers_family_history'].transform([hist])[0]
                
                feat = np.array([[age, g_e, edu, memory, cog, mmse, daily, s_e, d_e, brain, h_e]])
                feat_sc = scalers['alzheimers'].transform(feat)
                
                prob = models['alzheimers'].predict_proba(feat_sc)[0][1]
                
                if prob > 0.5:
                    st.markdown(f"""<div class="result-card result-high"><h2>High Risk Profiling Detected</h2><p>Probability: {prob:.2%}</p></div>""", unsafe_allow_html=True)
                else:
                    st.markdown(f"""<div class="result-card result-low"><h2>Standard Risk Profile</h2><p>Probability: {prob:.2%}</p></div>""", unsafe_allow_html=True)

# 4. Epilepsy Page
elif navigation == "Epilepsy Assessment":
    st.title("Epilepsy Clinical Assessment")
    st.markdown('<p class="clinical-subtitle">EEG spectral analysis and trigger susceptibility mapping.</p>', unsafe_allow_html=True)
    
    if 'epilepsy' not in models:
        st.warning("Assessment model not found.")
    else:
        with st.form("e_form"):
            c1, c2 = st.columns(2)
            with c1:
                age = st.number_input("Age", 1, 100, 30)
                gender = st.selectbox("Gender", ["Male", "Female"])
                alpha = st.number_input("EEG Alpha Band Performance", 0.0, 150.0, 60.0)
                beta = st.number_input("EEG Beta Band Performance", 0.0, 150.0, 45.0)
                gamma = st.number_input("EEG Gamma Band Performance", 0.0, 150.0, 30.0)
            with c2:
                freq = st.number_input("Seizure Event Frequency (Monthly)", 0, 100, 1)
                dur = st.number_input("Avg Seizure Duration (Seconds)", 0, 1800, 30)
                stress = st.selectbox("Trigger Stress Sensitivity", ["No", "Yes"])
                sleep_d = st.selectbox("Sleep Deprivation Impact", ["No", "Yes"])
                meds = st.selectbox("Medication Adherence", ["Good", "Poor"])
                injury = st.selectbox("Structural Brain Injury History", ["No", "Yes"])

            submit = st.form_submit_button("Initiate AI Diagnostics")

        if submit:
            with st.spinner("Decoding EEG spectral patterns..."):
                time.sleep(1.5)
                g_e = encoders['epilepsy_gender'].transform([gender])[0]
                st_e = encoders['epilepsy_trigger_stress'].transform([stress])[0]
                sl_e = encoders['epilepsy_sleep_deprivation'].transform([sleep_d])[0]
                md_e = encoders['epilepsy_medication_adherence'].transform([meds])[0]
                ij_e = encoders['epilepsy_brain_injury_history'].transform([injury])[0]
                
                feat = np.array([[age, g_e, alpha, beta, gamma, freq, dur, st_e, sl_e, md_e, ij_e]])
                feat_sc = scalers['epilepsy'].transform(feat)
                
                prob = models['epilepsy'].predict_proba(feat_sc)[0][1]
                
                if prob > 0.5:
                    st.markdown(f"""<div class="result-card result-high"><h2>Elevated Seizure Susceptibility</h2><p>Risk Intelligence: {prob:.2%}</p></div>""", unsafe_allow_html=True)
                else:
                    st.markdown(f"""<div class="result-card result-low"><h2>Normal Threshold Detected</h2><p>Risk Intelligence: {prob:.2%}</p></div>""", unsafe_allow_html=True)
