# -*- coding: utf-8 -*-
import streamlit as st
import numpy as np
import tensorflow as tf
import librosa
import os
from datetime import datetime
import config
import pandas as pd
import json
import matplotlib.pyplot as plt
import matplotlib
matplotlib.use('Agg')
plt.style.use('dark_background')

# Page configuration
st.set_page_config(
    page_title="Instrument AI",
    page_icon="🎵",
    layout="wide",
    initial_sidebar_state="expanded"
)

# Premium UI CSS - Dark elegant theme
st.markdown("""
<style>
@import url('https://fonts.googleapis.com/css2?family=Inter:wght@300;400;500;600;700;800&display=swap');

:root {
    --bg-primary: #0a0a0f;
    --bg-secondary: #12121a;
    --bg-card: #1a1a24;
    --bg-hover: #22222e;
    --accent-primary: #6366f1;
    --accent-secondary: #8b5cf6;
    --accent-tertiary: #a78bfa;
    --text-primary: #ffffff;
    --text-secondary: #a1a1aa;
    --text-muted: #71717a;
    --border-color: #27272a;
    --success: #10b981;
    --warning: #f59e0b;
    --error: #ef4444;
    --gradient-1: linear-gradient(135deg, #6366f1 0%, #8b5cf6 50%, #a78bfa 100%);
    --gradient-2: linear-gradient(135deg, #3b82f6 0%, #6366f1 100%);
    --glow: 0 0 40px rgba(99, 102, 241, 0.15);
}

* {
    font-family: 'Inter', -apple-system, BlinkMacSystemFont, sans-serif;
}

.stApp {
    background: var(--bg-primary);
}

.main .block-container {
    padding-top: 2rem;
    max-width: 1400px;
}

/* Sidebar Styling */
section[data-testid="stSidebar"] {
    background: var(--bg-secondary);
    border-right: 1px solid var(--border-color);
}

section[data-testid="stSidebar"] .stMarkdown {
    color: var(--text-secondary);
}

/* Headers */
.premium-header {
    text-align: center;
    padding: 2rem 0 1rem 0;
}

.premium-header h1 {
    font-size: 3.5rem;
    font-weight: 800;
    background: var(--gradient-1);
    -webkit-background-clip: text;
    -webkit-text-fill-color: transparent;
    background-clip: text;
    margin-bottom: 0.5rem;
    letter-spacing: -0.02em;
}

.premium-header p {
    color: var(--text-secondary);
    font-size: 1.1rem;
    font-weight: 400;
}

/* Cards */
.glass-card {
    background: var(--bg-card);
    border: 1px solid var(--border-color);
    border-radius: 16px;
    padding: 1.5rem;
    margin: 1rem 0;
    transition: all 0.3s cubic-bezier(0.4, 0, 0.2, 1);
}

.glass-card:hover {
    border-color: var(--accent-primary);
    box-shadow: var(--glow);
    transform: translateY(-2px);
}

/* Metric Cards */
.metric-card {
    background: var(--bg-card);
    border: 1px solid var(--border-color);
    border-radius: 16px;
    padding: 1.5rem;
    text-align: center;
    transition: all 0.3s ease;
}

.metric-card:hover {
    border-color: var(--accent-primary);
    box-shadow: var(--glow);
}

.metric-card .value {
    font-size: 2.5rem;
    font-weight: 700;
    background: var(--gradient-1);
    -webkit-background-clip: text;
    -webkit-text-fill-color: transparent;
    background-clip: text;
}

.metric-card .label {
    color: var(--text-muted);
    font-size: 0.85rem;
    text-transform: uppercase;
    letter-spacing: 0.1em;
    margin-top: 0.5rem;
}

/* Prediction Result */
.prediction-result {
    background: var(--bg-card);
    border: 1px solid var(--border-color);
    border-radius: 20px;
    padding: 2.5rem;
    text-align: center;
    margin: 2rem 0;
    position: relative;
    overflow: hidden;
}

.prediction-result::before {
    content: '';
    position: absolute;
    top: 0;
    left: 0;
    right: 0;
    height: 4px;
    background: var(--gradient-1);
}

.prediction-result .instrument-name {
    font-size: 3rem;
    font-weight: 800;
    color: var(--text-primary);
    margin: 1rem 0;
    letter-spacing: -0.02em;
}

.prediction-result .confidence-label {
    color: var(--text-muted);
    font-size: 0.9rem;
    text-transform: uppercase;
    letter-spacing: 0.15em;
}

/* Confidence Badge */
.confidence-badge {
    display: inline-block;
    padding: 0.75rem 2rem;
    border-radius: 50px;
    font-weight: 600;
    font-size: 1.1rem;
    margin-top: 1rem;
}

.confidence-high {
    background: rgba(16, 185, 129, 0.15);
    color: #10b981;
    border: 1px solid rgba(16, 185, 129, 0.3);
}

.confidence-medium {
    background: rgba(245, 158, 11, 0.15);
    color: #f59e0b;
    border: 1px solid rgba(245, 158, 11, 0.3);
}

.confidence-low {
    background: rgba(239, 68, 68, 0.15);
    color: #ef4444;
    border: 1px solid rgba(239, 68, 68, 0.3);
}

/* Progress Bar */
.progress-container {
    background: var(--bg-secondary);
    border-radius: 10px;
    height: 12px;
    margin: 1.5rem 0;
    overflow: hidden;
}

.progress-bar {
    height: 100%;
    background: var(--gradient-1);
    border-radius: 10px;
    transition: width 1s ease-out;
}

/* Section Headers */
.section-header {
    color: var(--text-primary);
    font-size: 1.5rem;
    font-weight: 600;
    margin: 2rem 0 1rem 0;
    padding-bottom: 0.5rem;
    border-bottom: 1px solid var(--border-color);
}

/* File Uploader */
div[data-testid="stFileUploadDropzone"] {
    background: var(--bg-card) !important;
    border: 2px dashed var(--border-color) !important;
    border-radius: 16px !important;
    padding: 2rem !important;
    transition: all 0.3s ease !important;
}

div[data-testid="stFileUploadDropzone"]:hover {
    border-color: var(--accent-primary) !important;
    background: var(--bg-hover) !important;
}

div[data-testid="stFileUploadDropzone"] span {
    color: var(--text-secondary) !important;
}

/* Tabs */
.stTabs [data-baseweb="tab-list"] {
    background: var(--bg-card);
    border-radius: 12px;
    padding: 0.5rem;
    gap: 0.5rem;
    border: 1px solid var(--border-color);
}

.stTabs [data-baseweb="tab"] {
    background: transparent;
    color: var(--text-secondary);
    border-radius: 8px;
    padding: 0.75rem 1.5rem;
    font-weight: 500;
}

.stTabs [aria-selected="true"] {
    background: var(--gradient-1) !important;
    color: white !important;
}

/* Buttons */
.stButton > button {
    background: var(--gradient-1) !important;
    color: white !important;
    border: none !important;
    border-radius: 10px !important;
    padding: 0.75rem 1.5rem !important;
    font-weight: 600 !important;
    transition: all 0.3s ease !important;
}

.stButton > button:hover {
    transform: translateY(-2px) !important;
    box-shadow: 0 10px 30px rgba(99, 102, 241, 0.3) !important;
}

/* Download Buttons */
.stDownloadButton > button {
    background: var(--bg-card) !important;
    color: var(--text-primary) !important;
    border: 1px solid var(--border-color) !important;
    border-radius: 10px !important;
}

.stDownloadButton > button:hover {
    border-color: var(--accent-primary) !important;
    background: var(--bg-hover) !important;
}

/* Info/Success/Warning boxes */
.stAlert {
    background: var(--bg-card) !important;
    border: 1px solid var(--border-color) !important;
    border-radius: 12px !important;
    color: var(--text-secondary) !important;
}

/* Audio Player */
audio {
    width: 100%;
    border-radius: 12px;
}

/* Spinner */
.stSpinner > div {
    border-top-color: var(--accent-primary) !important;
}

/* Text colors */
h1, h2, h3, h4, h5, h6 {
    color: var(--text-primary) !important;
}

p, span, label {
    color: var(--text-secondary);
}

/* Plotly charts background */
.js-plotly-plot .plotly .main-svg {
    background: var(--bg-card) !important;
}

/* Sidebar content */
.sidebar-section {
    background: var(--bg-card);
    border: 1px solid var(--border-color);
    border-radius: 12px;
    padding: 1rem;
    margin: 0.5rem 0;
}

.sidebar-section h4 {
    color: var(--text-primary);
    font-size: 0.9rem;
    font-weight: 600;
    margin-bottom: 0.75rem;
    text-transform: uppercase;
    letter-spacing: 0.05em;
}

.sidebar-section p {
    color: var(--text-muted);
    font-size: 0.85rem;
    line-height: 1.6;
}

/* Status indicator */
.status-dot {
    display: inline-block;
    width: 8px;
    height: 8px;
    border-radius: 50%;
    margin-right: 8px;
    animation: pulse 2s infinite;
}

.status-dot.active {
    background: var(--success);
    box-shadow: 0 0 10px var(--success);
}

@keyframes pulse {
    0%, 100% { opacity: 1; }
    50% { opacity: 0.5; }
}

/* Footer */
.footer {
    text-align: center;
    padding: 2rem;
    margin-top: 3rem;
    border-top: 1px solid var(--border-color);
    color: var(--text-muted);
}

.footer a {
    color: var(--accent-primary);
    text-decoration: none;
}

/* Confidence bars in results */
.confidence-row {
    display: flex;
    align-items: center;
    padding: 0.75rem 0;
    border-bottom: 1px solid var(--border-color);
}

.confidence-row:last-child {
    border-bottom: none;
}

.confidence-row .name {
    flex: 1;
    color: var(--text-primary);
    font-weight: 500;
}

.confidence-row .bar-container {
    flex: 2;
    background: var(--bg-secondary);
    border-radius: 6px;
    height: 8px;
    margin: 0 1rem;
    overflow: hidden;
}

.confidence-row .bar {
    height: 100%;
    background: var(--gradient-1);
    border-radius: 6px;
}

.confidence-row .value {
    color: var(--text-muted);
    font-size: 0.9rem;
    min-width: 60px;
    text-align: right;
}
</style>
""", unsafe_allow_html=True)


@st.cache_resource
def load_model():
    """Load the trained model"""
    model_dir = config.MODEL_DIR
    model_files = [f for f in os.listdir(model_dir) if f.endswith('.h5')]
    if not model_files:
        return None
    latest_model = max(model_files, key=lambda x: os.path.getmtime(os.path.join(model_dir, x)))
    model_path = os.path.join(model_dir, latest_model)
    model = tf.keras.models.load_model(model_path)
    return model, latest_model


def extract_melspectrogram(audio_path, sr=16000, n_mels=128, hop_length=512):
    """Extract mel-spectrogram from audio file"""
    try:
        y, sr = librosa.load(audio_path, sr=sr, duration=4.0)
        if len(y) < sr * 4:
            y = np.pad(y, (0, sr * 4 - len(y)), mode='constant')
        
        mel_spec = librosa.feature.melspectrogram(y=y, sr=sr, n_mels=n_mels, hop_length=hop_length)
        mel_spec_db = librosa.power_to_db(mel_spec, ref=np.max)
        
        if mel_spec_db.shape[1] < 128:
            mel_spec_db = np.pad(mel_spec_db, ((0, 0), (0, 128 - mel_spec_db.shape[1])), mode='constant')
        else:
            mel_spec_db = mel_spec_db[:, :128]
        
        mel_spec_db = (mel_spec_db - mel_spec_db.mean()) / (mel_spec_db.std() + 1e-8)
        mel_spec_db = mel_spec_db.reshape(1, 128, 128, 1)
        
        return mel_spec_db, y, sr
    except Exception as e:
        st.error(f"Error processing audio: {str(e)}")
        return None, None, None


def create_waveform_chart(y, sr):
    """Create waveform visualization"""
    time = np.linspace(0, len(y) / sr, len(y))
    
    fig, ax = plt.subplots(figsize=(10, 3), facecolor='#1a1a24')
    ax.set_facecolor('#1a1a24')
    ax.plot(time, y, color='#6366f1', linewidth=0.8, alpha=0.9)
    ax.fill_between(time, y, alpha=0.3, color='#6366f1')
    ax.set_xlabel('Time (s)', color='#94a3b8', fontsize=10)
    ax.set_ylabel('Amplitude', color='#94a3b8', fontsize=10)
    ax.set_title('Waveform', color='#e2e8f0', fontsize=12, pad=10)
    ax.tick_params(colors='#94a3b8', labelsize=9)
    ax.grid(True, alpha=0.15, linestyle='--', linewidth=0.5)
    ax.spines['top'].set_visible(False)
    ax.spines['right'].set_visible(False)
    ax.spines['left'].set_color('#475569')
    ax.spines['bottom'].set_color('#475569')
    plt.tight_layout()
    return fig


def create_spectrogram_chart(mel_spec):
    """Create spectrogram visualization"""
    fig, ax = plt.subplots(figsize=(10, 3), facecolor='#1a1a24')
    ax.set_facecolor('#1a1a24')
    im = ax.imshow(mel_spec[0, :, :, 0], aspect='auto', origin='lower', cmap='viridis')
    ax.set_xlabel('Time', color='#94a3b8', fontsize=10)
    ax.set_ylabel('Mel Bins', color='#94a3b8', fontsize=10)
    ax.set_title('Mel Spectrogram', color='#e2e8f0', fontsize=12, pad=10)
    ax.tick_params(colors='#94a3b8', labelsize=9)
    cbar = plt.colorbar(im, ax=ax, pad=0.01)
    cbar.set_label('dB', color='#94a3b8', fontsize=9)
    cbar.ax.tick_params(colors='#94a3b8', labelsize=8)
    ax.spines['top'].set_visible(False)
    ax.spines['right'].set_visible(False)
    ax.spines['left'].set_color('#475569')
    ax.spines['bottom'].set_color('#475569')
    plt.tight_layout()
    return fig


def create_confidence_chart(predictions, families):
    """Create horizontal bar chart for confidence scores"""
    sorted_idx = np.argsort(predictions)[::-1]
    sorted_families = [families[i] for i in sorted_idx]
    sorted_conf = predictions[sorted_idx] * 100
    
    colors = ['#6366f1' if i == 0 else '#475569' for i in range(len(sorted_families))]
    
    fig, ax = plt.subplots(figsize=(10, 6), facecolor='#1a1a24')
    ax.set_facecolor('#1a1a24')
    bars = ax.barh(sorted_families, sorted_conf, color=colors, alpha=0.9)
    ax.set_xlabel('Confidence (%)', color='#94a3b8', fontsize=10)
    ax.set_title('Confidence Scores', color='#e2e8f0', fontsize=12, pad=10)
    ax.set_xlim(0, 110)
    ax.tick_params(colors='#94a3b8', labelsize=9)
    ax.grid(axis='x', alpha=0.15, linestyle='--', linewidth=0.5)
    
    # Add percentage labels
    for i, (bar, conf) in enumerate(zip(bars, sorted_conf)):
        ax.text(conf + 2, bar.get_y() + bar.get_height()/2, f'{conf:.1f}%',
                va='center', color='#94a3b8', fontsize=9)
    
    ax.spines['top'].set_visible(False)
    ax.spines['right'].set_visible(False)
    ax.spines['left'].set_color('#475569')
    ax.spines['bottom'].set_color('#475569')
    plt.tight_layout()
    return fig


def create_radar_chart(predictions, families):
    """Create radar chart for confidence visualization"""
    angles = np.linspace(0, 2 * np.pi, len(families), endpoint=False).tolist()
    values = (predictions * 100).tolist()
    
    # Close the plot
    angles += angles[:1]
    values += values[:1]
    
    fig, ax = plt.subplots(figsize=(7, 7), subplot_kw=dict(projection='polar'), facecolor='#1a1a24')
    ax.set_facecolor('#1a1a24')
    ax.plot(angles, values, 'o-', linewidth=2, color='#6366f1', markersize=6)
    ax.fill(angles, values, alpha=0.25, color='#6366f1')
    ax.set_xticks(angles[:-1])
    ax.set_xticklabels(families, color='#e2e8f0', fontsize=9)
    ax.set_ylim(0, 100)
    ax.set_yticks([25, 50, 75, 100])
    ax.set_yticklabels(['25%', '50%', '75%', '100%'], color='#94a3b8', fontsize=8)
    ax.grid(True, alpha=0.3, linestyle='--', linewidth=0.5)
    ax.set_title('Confidence Radar', color='#e2e8f0', fontsize=12, pad=20)
    plt.tight_layout()
    return fig


def main():
    # Header
    st.markdown("""
    <div class="premium-header">
        <h1>Instrument AI</h1>
        <p>Neural Network Powered Musical Instrument Recognition</p>
    </div>
    """, unsafe_allow_html=True)
    
    # Load model
    model_data = load_model()
    if model_data is None:
        st.error("No trained model found. Please train a model first.")
        st.stop()
    
    model, model_name = model_data
    
    # Sidebar
    with st.sidebar:
        st.markdown("""
        <div class="sidebar-section">
            <h4>System Status</h4>
            <p><span class="status-dot active"></span>Model Active</p>
        </div>
        """, unsafe_allow_html=True)
        
        st.markdown(f"""
        <div class="sidebar-section">
            <h4>Model Info</h4>
            <p><strong>Architecture:</strong> CNN</p>
            <p><strong>Input:</strong> 128x128 Mel-Spec</p>
            <p><strong>Classes:</strong> {len(config.INSTRUMENT_FAMILIES)}</p>
            <p><strong>Sample Rate:</strong> 16 kHz</p>
        </div>
        """, unsafe_allow_html=True)
        
        st.markdown("""
        <div class="sidebar-section">
            <h4>Instruments</h4>
        </div>
        """, unsafe_allow_html=True)
        
        for inst in config.INSTRUMENT_FAMILIES:
            st.markdown(f"<p style='color: #a1a1aa; margin: 0.25rem 0; padding-left: 1rem;'>{inst.title()}</p>", unsafe_allow_html=True)
    
    # Main content tabs
    tab1, tab2, tab3 = st.tabs(["Analyze", "Statistics", "About"])
    
    with tab1:
        st.markdown('<h3 class="section-header">Upload Audio</h3>', unsafe_allow_html=True)
        
        uploaded_file = st.file_uploader(
            "Drop your audio file here",
            type=['wav'],
            label_visibility="collapsed"
        )
        
        if uploaded_file:
            temp_path = f"temp_{datetime.now().strftime('%Y%m%d_%H%M%S')}.wav"
            with open(temp_path, 'wb') as f:
                f.write(uploaded_file.getbuffer())
            
            st.audio(uploaded_file, format='audio/wav')
            
            start_time = datetime.now()
            with st.spinner("Processing..."):
                mel_spec, y, sr = extract_melspectrogram(temp_path)
            proc_time = (datetime.now() - start_time).total_seconds()
            
            if mel_spec is not None:
                predictions = model.predict(mel_spec, verbose=0)[0]
                pred_class = np.argmax(predictions)
                pred_instrument = config.INSTRUMENT_FAMILIES[pred_class]
                confidence = predictions[pred_class]
                
                # Confidence class
                if confidence > 0.8:
                    conf_class = "confidence-high"
                    conf_text = "High Confidence"
                elif confidence > 0.5:
                    conf_class = "confidence-medium"
                    conf_text = "Medium Confidence"
                else:
                    conf_class = "confidence-low"
                    conf_text = "Low Confidence"
                
                # Result card
                st.markdown(f"""
                <div class="prediction-result">
                    <p class="confidence-label">Detected Instrument</p>
                    <h2 class="instrument-name">{pred_instrument.upper()}</h2>
                    <div class="progress-container">
                        <div class="progress-bar" style="width: {confidence*100}%"></div>
                    </div>
                    <span class="confidence-badge {conf_class}">{conf_text} - {confidence*100:.1f}%</span>
                </div>
                """, unsafe_allow_html=True)
                
                # Metrics
                col1, col2, col3 = st.columns(3)
                with col1:
                    st.markdown(f"""
                    <div class="metric-card">
                        <div class="value">{confidence*100:.1f}%</div>
                        <div class="label">Confidence</div>
                    </div>
                    """, unsafe_allow_html=True)
                with col2:
                    st.markdown(f"""
                    <div class="metric-card">
                        <div class="value">{proc_time:.2f}s</div>
                        <div class="label">Processing</div>
                    </div>
                    """, unsafe_allow_html=True)
                with col3:
                    st.markdown(f"""
                    <div class="metric-card">
                        <div class="value">{len(config.INSTRUMENT_FAMILIES)}</div>
                        <div class="label">Classes</div>
                    </div>
                    """, unsafe_allow_html=True)
                
                # Visualizations
                st.markdown('<h3 class="section-header">Audio Analysis</h3>', unsafe_allow_html=True)
                
                col1, col2 = st.columns(2)
                with col1:
                    fig1 = create_waveform_chart(y, sr)
                    st.pyplot(fig1)
                    plt.close(fig1)
                with col2:
                    fig2 = create_spectrogram_chart(mel_spec)
                    st.pyplot(fig2)
                    plt.close(fig2)
                
                # Confidence analysis
                st.markdown('<h3 class="section-header">Confidence Analysis</h3>', unsafe_allow_html=True)
                
                col1, col2 = st.columns(2)
                with col1:
                    fig3 = create_confidence_chart(predictions, config.INSTRUMENT_FAMILIES)
                    st.pyplot(fig3)
                    plt.close(fig3)
                with col2:
                    fig4 = create_radar_chart(predictions, config.INSTRUMENT_FAMILIES)
                    st.pyplot(fig4)
                    plt.close(fig4)
                
                # Export
                st.markdown('<h3 class="section-header">Export Results</h3>', unsafe_allow_html=True)
                
                col1, col2 = st.columns(2)
                with col1:
                    results = {
                        "timestamp": datetime.now().isoformat(),
                        "prediction": pred_instrument,
                        "confidence": float(confidence),
                        "all_scores": {config.INSTRUMENT_FAMILIES[i]: float(predictions[i]) for i in range(len(config.INSTRUMENT_FAMILIES))}
                    }
                    st.download_button("Download JSON", json.dumps(results, indent=2), f"result_{datetime.now().strftime('%H%M%S')}.json", "application/json")
                
                with col2:
                    df = pd.DataFrame({'Instrument': config.INSTRUMENT_FAMILIES, 'Confidence': predictions * 100})
                    st.download_button("Download CSV", df.to_csv(index=False), f"result_{datetime.now().strftime('%H%M%S')}.csv", "text/csv")
            
            if os.path.exists(temp_path):
                os.remove(temp_path)
        
        else:
            st.markdown("""
            <div class="glass-card" style="text-align: center; padding: 3rem;">
                <p style="font-size: 3rem; margin-bottom: 1rem;">🎵</p>
                <p style="color: #ffffff; font-size: 1.2rem; margin-bottom: 0.5rem;">Drop your audio file above</p>
                <p style="color: #71717a;">Supported format: WAV (up to 10 seconds)</p>
            </div>
            """, unsafe_allow_html=True)
    
    with tab2:
        st.markdown('<h3 class="section-header">Model Performance</h3>', unsafe_allow_html=True)
        
        col1, col2, col3, col4 = st.columns(4)
        metrics = [
            ("~85%", "Accuracy"),
            ("1.5K", "Samples"),
            ("~500K", "Parameters"),
            ("<1s", "Inference")
        ]
        for col, (value, label) in zip([col1, col2, col3, col4], metrics):
            with col:
                st.markdown(f"""
                <div class="metric-card">
                    <div class="value">{value}</div>
                    <div class="label">{label}</div>
                </div>
                """, unsafe_allow_html=True)
    
    with tab3:
        st.markdown('<h3 class="section-header">About</h3>', unsafe_allow_html=True)
        
        st.markdown("""
        <div class="glass-card">
            <h4 style="color: #ffffff; margin-bottom: 1rem;">Technology Stack</h4>
            <p><strong style="color: #ffffff;">ML Framework:</strong> TensorFlow / Keras</p>
            <p><strong style="color: #ffffff;">Audio Processing:</strong> Librosa</p>
            <p><strong style="color: #ffffff;">Visualization:</strong> Plotly</p>
            <p><strong style="color: #ffffff;">Frontend:</strong> Streamlit</p>
        </div>
        """, unsafe_allow_html=True)
    
    # Footer
    st.markdown("""
    <div class="footer">
        <p>Built with TensorFlow & Streamlit</p>
    </div>
    """, unsafe_allow_html=True)


if __name__ == "__main__":
    main()
