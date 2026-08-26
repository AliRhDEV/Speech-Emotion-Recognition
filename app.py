import os
os.environ["TF_CPP_MIN_LOG_LEVEL"] = "2"

from pathlib import Path
import io
import time

import numpy as np
import pandas as pd
import streamlit as st
import matplotlib.pyplot as plt
import librosa
import librosa.display
import sounddevice as sd
import soundfile as sf
import tensorflow as tf


# ============================================================
# PAGE CONFIGURATION
# ============================================================
st.set_page_config(
    page_title="Speech Emotion Recognition",
    page_icon="🎙️",
    layout="wide",
    initial_sidebar_state="expanded"
)


# ============================================================
# PROJECT CONSTANTS - DO NOT CHANGE THESE SETTINGS
# ============================================================
SAMPLE_RATE = 16000
DURATION = 3.0
TARGET_LENGTH = int(SAMPLE_RATE * DURATION)
N_MFCC = 40
EXPECTED_TIME_STEPS = 94
EXPECTED_FEATURE_SHAPE = (40, 94, 3)
EXPECTED_INPUT_SHAPE = (1, 40, 94, 3)

ROOT_DIR = Path(__file__).resolve().parent
MODEL_PATH = ROOT_DIR / "models" / "emotion_model.h5"
MEAN_PATH = ROOT_DIR / "models" / "mfcc_mean.npy"
STD_PATH = ROOT_DIR / "models" / "mfcc_std.npy"
LABEL_PATH = ROOT_DIR / "dataset" / "label_classes.npy"
RECORDED_AUDIO_DIR = ROOT_DIR / "recorded_audio"
RECORDED_AUDIO_PATH = RECORDED_AUDIO_DIR / "streamlit_live_recording.wav"

DISPLAY_CLASSES = [
    "Neutral", "Calm", "Happy", "Sad", "Angry", "Fearful", "Disgust", "Surprised"
]

EMOTION_ICONS = {
    "Neutral": "😐",
    "Calm": "🙂",
    "Happy": "😄",
    "Sad": "😔",
    "Angry": "😠",
    "Fearful": "😨",
    "Disgust": "🤢",
    "Surprised": "😮",
}


# ============================================================
# CUSTOM CSS DESIGN
# ============================================================
st.markdown(
    """
    <style>
        :root {
            --bg-dark: #0f172a;
            --bg-card: rgba(255, 255, 255, 0.08);
            --bg-card-strong: rgba(255, 255, 255, 0.12);
            --text-main: #f8fafc;
            --text-muted: #cbd5e1;
            --accent: #38bdf8;
            --accent-2: #a78bfa;
            --success: #22c55e;
            --warning: #f59e0b;
            --danger: #ef4444;
            --border: rgba(255, 255, 255, 0.16);
        }

        .stApp {
            background:
                radial-gradient(circle at top left, rgba(56,189,248,0.22), transparent 32%),
                radial-gradient(circle at top right, rgba(167,139,250,0.22), transparent 35%),
                linear-gradient(135deg, #020617 0%, #0f172a 48%, #111827 100%);
            color: var(--text-main);
        }

        section[data-testid="stSidebar"] {
            background: linear-gradient(180deg, rgba(15,23,42,0.98), rgba(2,6,23,0.98));
            border-right: 1px solid rgba(255,255,255,0.12);
        }

        section[data-testid="stSidebar"] * {
            color: #e5e7eb;
        }

        .block-container {
            padding-top: 2rem;
            padding-bottom: 3rem;
            max-width: 1400px;
        }

        .hero-card {
            padding: 2.2rem;
            border-radius: 28px;
            background: linear-gradient(135deg, rgba(56,189,248,0.20), rgba(167,139,250,0.16));
            border: 1px solid rgba(255,255,255,0.18);
            box-shadow: 0 24px 80px rgba(0,0,0,0.35);
            margin-bottom: 1.3rem;
        }

        .hero-kicker {
            display: inline-flex;
            align-items: center;
            gap: 0.45rem;
            padding: 0.35rem 0.7rem;
            border-radius: 999px;
            background: rgba(255,255,255,0.10);
            border: 1px solid rgba(255,255,255,0.14);
            color: #dbeafe;
            font-size: 0.88rem;
            font-weight: 700;
            letter-spacing: 0.02rem;
            margin-bottom: 1rem;
        }

        .hero-title {
            font-size: clamp(2.2rem, 5vw, 4.6rem);
            line-height: 0.95;
            font-weight: 900;
            letter-spacing: -0.08rem;
            margin: 0;
            color: #ffffff;
        }

        .hero-title span {
            background: linear-gradient(90deg, #38bdf8, #a78bfa, #f0abfc);
            -webkit-background-clip: text;
            -webkit-text-fill-color: transparent;
        }

        .hero-subtitle {
            color: #dbeafe;
            font-size: 1.1rem;
            line-height: 1.75;
            max-width: 860px;
            margin-top: 1.1rem;
        }

        .pill-row {
            display: flex;
            gap: 0.65rem;
            flex-wrap: wrap;
            margin-top: 1.3rem;
        }

        .pill {
            padding: 0.55rem 0.8rem;
            border-radius: 999px;
            background: rgba(15,23,42,0.55);
            border: 1px solid rgba(255,255,255,0.14);
            color: #e0f2fe;
            font-weight: 700;
            font-size: 0.9rem;
        }

        .glass-card {
            padding: 1.35rem;
            border-radius: 22px;
            background: rgba(255,255,255,0.075);
            border: 1px solid rgba(255,255,255,0.13);
            box-shadow: 0 18px 55px rgba(0,0,0,0.22);
            margin-bottom: 1rem;
        }

        .small-card {
            padding: 1rem 1.1rem;
            border-radius: 18px;
            background: rgba(255,255,255,0.075);
            border: 1px solid rgba(255,255,255,0.13);
            height: 100%;
        }

        .card-label {
            color: #cbd5e1;
            font-size: 0.82rem;
            text-transform: uppercase;
            letter-spacing: 0.08rem;
            font-weight: 800;
            margin-bottom: 0.45rem;
        }

        .card-value {
            color: #ffffff;
            font-size: 1.35rem;
            font-weight: 900;
            line-height: 1.2;
        }

        .section-title {
            font-size: 1.55rem;
            font-weight: 900;
            color: #ffffff;
            margin: 0.2rem 0 0.55rem 0;
        }

        .section-copy {
            color: #cbd5e1;
            line-height: 1.7;
            margin-bottom: 1rem;
        }

        .prediction-card {
            padding: 1.6rem;
            border-radius: 26px;
            background: linear-gradient(135deg, rgba(14,165,233,0.18), rgba(168,85,247,0.14));
            border: 1px solid rgba(255,255,255,0.18);
            box-shadow: 0 24px 70px rgba(0,0,0,0.30);
            margin: 1rem 0 1.25rem 0;
        }

        .emotion-badge {
            display: inline-flex;
            align-items: center;
            gap: 0.65rem;
            padding: 0.55rem 0.9rem;
            border-radius: 999px;
            background: rgba(34,197,94,0.14);
            border: 1px solid rgba(34,197,94,0.35);
            color: #bbf7d0;
            font-weight: 900;
            margin-bottom: 0.85rem;
        }

        .emotion-main {
            font-size: clamp(2.1rem, 4vw, 3.4rem);
            font-weight: 950;
            letter-spacing: -0.05rem;
            color: #ffffff;
            margin: 0;
        }

        .confidence-main {
            font-size: clamp(1.85rem, 3vw, 2.75rem);
            font-weight: 950;
            color: #bae6fd;
            margin: 0;
        }

        .confidence-caption {
            color: #cbd5e1;
            font-weight: 700;
            margin-top: 0.25rem;
        }

        .warning-box {
            padding: 1rem 1.1rem;
            border-radius: 18px;
            background: rgba(245,158,11,0.14);
            border: 1px solid rgba(245,158,11,0.36);
            color: #fde68a;
            line-height: 1.6;
            margin: 1rem 0;
        }

        .success-box {
            padding: 1rem 1.1rem;
            border-radius: 18px;
            background: rgba(34,197,94,0.12);
            border: 1px solid rgba(34,197,94,0.32);
            color: #bbf7d0;
            line-height: 1.6;
            margin: 1rem 0;
        }

        .info-box {
            padding: 1rem 1.1rem;
            border-radius: 18px;
            background: rgba(59,130,246,0.12);
            border: 1px solid rgba(59,130,246,0.32);
            color: #bfdbfe;
            line-height: 1.6;
            margin: 1rem 0;
        }

        div[data-testid="stTabs"] button {
            font-weight: 800;
            font-size: 1rem;
        }

        div.stButton > button:first-child {
            border-radius: 16px;
            padding: 0.85rem 1.3rem;
            font-weight: 900;
            border: 1px solid rgba(255,255,255,0.20);
            background: linear-gradient(90deg, #0284c7, #7c3aed);
            color: white;
            box-shadow: 0 16px 35px rgba(2,132,199,0.25);
            transition: all 0.2s ease;
        }

        div.stButton > button:first-child:hover {
            transform: translateY(-2px);
            box-shadow: 0 20px 45px rgba(124,58,237,0.30);
            border: 1px solid rgba(255,255,255,0.35);
        }

        [data-testid="stFileUploader"] {
            background: rgba(255,255,255,0.065);
            border: 1px dashed rgba(125,211,252,0.55);
            border-radius: 22px;
            padding: 1rem;
        }

        .stDataFrame, .stTable {
            border-radius: 18px;
            overflow: hidden;
        }

        h1, h2, h3, h4, h5, h6, p, li, label, span {
            color: inherit;
        }
    </style>
    """,
    unsafe_allow_html=True
)


# ============================================================
# RESOURCE LOADING
# ============================================================
def require_file(path: Path, friendly_name: str):
    if not path.exists():
        st.error(f"Missing required file: {friendly_name}\n\nExpected path: {path}")
        st.stop()


@st.cache_resource
def load_trained_model():
    require_file(MODEL_PATH, "models/emotion_model.h5")
    try:
        return tf.keras.models.load_model(MODEL_PATH)
    except Exception as error:
        st.error(
            "TensorFlow could not load the trained model. "
            "Make sure the model file is valid and your TensorFlow/Keras version is compatible."
        )
        st.exception(error)
        st.stop()


@st.cache_data
def load_normalization_files():
    require_file(MEAN_PATH, "models/mfcc_mean.npy")
    require_file(STD_PATH, "models/mfcc_std.npy")
    try:
        mean = np.load(MEAN_PATH)
        std = np.load(STD_PATH)
        return mean, std
    except Exception as error:
        st.error("Could not load the saved MFCC normalization files.")
        st.exception(error)
        st.stop()


@st.cache_data
def load_label_classes():
    require_file(LABEL_PATH, "dataset/label_classes.npy")
    try:
        classes = np.load(LABEL_PATH, allow_pickle=True)
        return np.array([str(label) for label in classes])
    except Exception as error:
        st.error("Could not load label_classes.npy.")
        st.exception(error)
        st.stop()


model = load_trained_model()
mfcc_mean, mfcc_std = load_normalization_files()
label_classes = load_label_classes()


# ============================================================
# AUDIO PREPROCESSING - MUST MATCH TRAINING / STEP 4 / STEP 7 / STEP 8
# ============================================================
def fix_audio_length(audio: np.ndarray, target_length: int = TARGET_LENGTH) -> np.ndarray:
    if len(audio) < target_length:
        audio = np.pad(audio, (0, target_length - len(audio)), mode="constant")
    else:
        audio = audio[:target_length]
    return audio.astype(np.float32)


def preprocess_audio(audio: np.ndarray, sr: int):
    try:
        if audio.ndim > 1:
            audio = np.mean(audio, axis=1)

        audio = audio.astype(np.float32)

        if sr != SAMPLE_RATE:
            audio = librosa.resample(audio, orig_sr=sr, target_sr=SAMPLE_RATE)

        audio = fix_audio_length(audio, TARGET_LENGTH)

        mfcc = librosa.feature.mfcc(y=audio, sr=SAMPLE_RATE, n_mfcc=N_MFCC)
        delta = librosa.feature.delta(mfcc)
        delta_delta = librosa.feature.delta(mfcc, order=2)

        features = np.stack([mfcc, delta, delta_delta], axis=-1)

        if features.shape != EXPECTED_FEATURE_SHAPE:
            st.error(
                f"Feature shape error. Expected {EXPECTED_FEATURE_SHAPE}, but got {features.shape}. "
                "This usually means the audio duration, sample rate, or MFCC settings do not match training."
            )
            st.stop()

        features = (features - mfcc_mean) / mfcc_std
        features = np.expand_dims(features, axis=0)

        if features.shape != EXPECTED_INPUT_SHAPE:
            st.error(
                f"Prediction input shape error. Expected {EXPECTED_INPUT_SHAPE}, but got {features.shape}. "
                "Do not add another channel dimension. The feature is already (40, 94, 3)."
            )
            st.stop()

        return features, audio, mfcc

    except Exception as error:
        st.error("Audio preprocessing failed. Please try another WAV file or check the microphone recording.")
        st.exception(error)
        st.stop()


# ============================================================
# PREDICTION
# ============================================================
def predict_emotion(features: np.ndarray):
    probabilities = model.predict(features, verbose=0)[0]
    top_indices = np.argsort(probabilities)[::-1][:3]
    predicted_index = int(np.argmax(probabilities))
    predicted_label = str(label_classes[predicted_index])
    confidence = float(probabilities[predicted_index])
    return predicted_label, confidence, probabilities, top_indices


def build_top3_dataframe(probabilities: np.ndarray, top_indices: np.ndarray):
    rows = []
    for rank, idx in enumerate(top_indices, start=1):
        rows.append({
            "Rank": rank,
            "Emotion": str(label_classes[idx]),
            "Confidence": float(probabilities[idx] * 100),
        })
    return pd.DataFrame(rows)


# ============================================================
# VISUALIZATIONS
# ============================================================
def render_waveform(audio: np.ndarray):
    fig, ax = plt.subplots(figsize=(11, 3.2))
    fig.patch.set_alpha(0)
    ax.set_facecolor("#0f172a")
    librosa.display.waveshow(audio, sr=SAMPLE_RATE, ax=ax, color="#38bdf8")
    ax.set_title("Waveform", color="white", fontweight="bold", pad=12)
    ax.set_xlabel("Time (seconds)", color="#cbd5e1")
    ax.set_ylabel("Amplitude", color="#cbd5e1")
    ax.tick_params(colors="#cbd5e1")
    for spine in ax.spines.values():
        spine.set_color("#334155")
    ax.grid(alpha=0.18)
    st.pyplot(fig, use_container_width=True)


def render_mfcc(mfcc: np.ndarray):
    fig, ax = plt.subplots(figsize=(11, 3.6))
    fig.patch.set_alpha(0)
    ax.set_facecolor("#0f172a")
    image = librosa.display.specshow(mfcc, sr=SAMPLE_RATE, x_axis="time", ax=ax, cmap="magma")
    ax.set_title("MFCC Feature Map", color="white", fontweight="bold", pad=12)
    ax.set_xlabel("Time (seconds)", color="#cbd5e1")
    ax.set_ylabel("MFCC Coefficients", color="#cbd5e1")
    ax.tick_params(colors="#cbd5e1")
    colorbar = fig.colorbar(image, ax=ax)
    colorbar.ax.yaxis.set_tick_params(color="#cbd5e1")
    plt.setp(plt.getp(colorbar.ax.axes, "yticklabels"), color="#cbd5e1")
    for spine in ax.spines.values():
        spine.set_color("#334155")
    st.pyplot(fig, use_container_width=True)


def render_spectrogram(audio: np.ndarray):
    fig, ax = plt.subplots(figsize=(11, 3.6))
    fig.patch.set_alpha(0)
    ax.set_facecolor("#0f172a")
    spectrogram = librosa.amplitude_to_db(np.abs(librosa.stft(audio)), ref=np.max)
    image = librosa.display.specshow(
        spectrogram,
        sr=SAMPLE_RATE,
        x_axis="time",
        y_axis="hz",
        ax=ax,
        cmap="viridis"
    )
    ax.set_title("Spectrogram", color="white", fontweight="bold", pad=12)
    ax.set_xlabel("Time (seconds)", color="#cbd5e1")
    ax.set_ylabel("Frequency (Hz)", color="#cbd5e1")
    ax.tick_params(colors="#cbd5e1")
    colorbar = fig.colorbar(image, ax=ax, format="%+2.0f dB")
    colorbar.ax.yaxis.set_tick_params(color="#cbd5e1")
    plt.setp(plt.getp(colorbar.ax.axes, "yticklabels"), color="#cbd5e1")
    for spine in ax.spines.values():
        spine.set_color("#334155")
    st.pyplot(fig, use_container_width=True)


# ============================================================
# UI HELPERS
# ============================================================
def html_card(label: str, value: str):
    st.markdown(
        f"""
        <div class="small-card">
            <div class="card-label">{label}</div>
            <div class="card-value">{value}</div>
        </div>
        """,
        unsafe_allow_html=True
    )


def confidence_category(confidence: float):
    percentage = confidence * 100
    if percentage >= 70:
        return "High confidence", "success-box"
    if percentage >= 50:
        return "Medium confidence", "info-box"
    return "Low confidence", "warning-box"


def render_prediction_result(predicted_label, confidence, probabilities, top_indices, audio, mfcc):
    confidence_percent = confidence * 100
    display_label = predicted_label.title()
    icon = EMOTION_ICONS.get(display_label, "🎧")
    category_text, category_class = confidence_category(confidence)

    st.markdown(
        f"""
        <div class="prediction-card">
            <div class="emotion-badge">{icon} Prediction Result</div>
            <div style="display: grid; grid-template-columns: 1.4fr 0.8fr; gap: 1.4rem; align-items: end;">
                <div>
                    <div class="card-label">Predicted Emotion</div>
                    <h2 class="emotion-main">{display_label}</h2>
                </div>
                <div>
                    <div class="card-label">Confidence Score</div>
                    <h2 class="confidence-main">{confidence_percent:.2f}%</h2>
                    <div class="confidence-caption">{category_text}</div>
                </div>
            </div>
        </div>
        """,
        unsafe_allow_html=True
    )

    if confidence_percent < 50:
        st.markdown(
            """
            <div class="warning-box">
                <b>Low confidence warning:</b> The model is unsure about this prediction. Try using a clearer recording,
                reducing background noise, or uploading a clean RAVDESS-style WAV sample as backup.
            </div>
            """,
            unsafe_allow_html=True
        )

    top3_df = build_top3_dataframe(probabilities, top_indices)

    left, right = st.columns([1, 1.15], gap="large")
    with left:
        st.markdown('<div class="section-title">Top 3 Predictions</div>', unsafe_allow_html=True)
        styled_df = top3_df.copy()
        styled_df["Confidence"] = styled_df["Confidence"].map(lambda value: f"{value:.2f}%")
        st.dataframe(styled_df, hide_index=True, use_container_width=True)

    with right:
        st.markdown('<div class="section-title">Probability Ranking</div>', unsafe_allow_html=True)
        chart_df = top3_df.set_index("Emotion")[["Confidence"]]
        st.bar_chart(chart_df, use_container_width=True)

    st.markdown('<div class="section-title">Audio Visualizations</div>', unsafe_allow_html=True)
    visual_tab_1, visual_tab_2, visual_tab_3 = st.tabs(["Waveform", "MFCC", "Spectrogram"])
    with visual_tab_1:
        render_waveform(audio)
    with visual_tab_2:
        render_mfcc(mfcc)
    with visual_tab_3:
        render_spectrogram(audio)


# ============================================================
# SIDEBAR
# ============================================================
with st.sidebar:
    st.markdown("# 🎙️ SER Demo")
    st.markdown("Real-Time Speech Emotion Recognition")
    st.divider()

    st.markdown("### Model Information")
    st.markdown(
        f"""
        - **Model:** CNN Deep Learning
        - **Dataset:** RAVDESS
        - **Sample Rate:** {SAMPLE_RATE} Hz
        - **Duration:** {int(DURATION)} seconds
        - **Feature Shape:** `(40, 94, 3)`
        - **Input Shape:** `(1, 40, 94, 3)`
        """
    )

    st.markdown("### Feature Channels")
    st.markdown(
        """
        1. MFCC  
        2. Delta MFCC  
        3. Delta-Delta MFCC
        """
    )

    st.markdown("### Emotion Classes")
    st.markdown(", ".join(DISPLAY_CLASSES))

    st.markdown("### Final Results")
    st.metric("Test Accuracy", "75.83%")
    st.metric("Macro F1-score", "70.51%")

    st.divider()
    st.markdown("### System Status")
    st.success("Model loaded")
    st.success("Mean/std loaded")
    st.success("Labels loaded")

    with st.expander("Microphone troubleshooting"):
        st.markdown(
            """
            - Check Windows microphone privacy permissions.
            - Close apps that may be using the microphone.
            - Test available devices with:
              `python -c "import sounddevice as sd; print(sd.query_devices())"`
            - Try the upload mode if live recording fails.
            """
        )


# ============================================================
# MAIN HEADER
# ============================================================
st.markdown(
    """
    <div class="hero-card">
        <div class="hero-kicker">🎓 University AI Final Project Demo</div>
        <h1 class="hero-title">Real-Time Speech<br><span>Emotion Recognition</span></h1>
        <p class="hero-subtitle">
            A professional demo interface that records or receives speech audio, extracts
            MFCC + Delta + Delta-Delta features, and uses a trained CNN model to predict
            one of eight emotional states.
        </p>
        <div class="pill-row">
            <div class="pill">RAVDESS Dataset</div>
            <div class="pill">MFCC + Delta + Delta-Delta</div>
            <div class="pill">CNN Inference Only</div>
            <div class="pill">8 Emotion Classes</div>
        </div>
    </div>
    """,
    unsafe_allow_html=True
)

metric_col_1, metric_col_2, metric_col_3, metric_col_4 = st.columns(4)
with metric_col_1:
    html_card("Sample Rate", "16,000 Hz")
with metric_col_2:
    html_card("Audio Duration", "3 Seconds")
with metric_col_3:
    html_card("Feature Shape", "40 × 94 × 3")
with metric_col_4:
    html_card("Output", "8 Emotions")


# ============================================================
# INTRODUCTION / NOTES
# ============================================================
st.markdown(
    """
    <div class="glass-card">
        <div class="section-title">Project Overview</div>
        <div class="section-copy">
            This application connects the trained speech emotion recognition model to a clean user interface.
            The model is already trained offline, so this demo performs inference only. The same preprocessing
            pipeline used during development is applied to new audio before prediction.
        </div>
    </div>
    """,
    unsafe_allow_html=True
)


# ============================================================
# DEMO MODES
# ============================================================
mode_tab_1, mode_tab_2, mode_tab_3 = st.tabs([
    "🎤 Live Microphone Prediction",
    "📁 Upload Audio Backup",
    "🧠 Prediction Pipeline"
])


with mode_tab_1:
    st.markdown('<div class="section-title">Live Microphone Demo</div>', unsafe_allow_html=True)
    st.markdown(
        '<div class="section-copy">Record exactly 3 seconds from the laptop microphone and predict the emotion immediately.</div>',
        unsafe_allow_html=True
    )

    col_a, col_b = st.columns([0.65, 0.35], gap="large")
    with col_a:
        record_clicked = st.button("🎙️ Record and Predict", use_container_width=True)
    with col_b:
        st.markdown(
            """
            <div class="info-box">
                Speak clearly for 3 seconds. For best results, reduce background noise.
            </div>
            """,
            unsafe_allow_html=True
        )

    if record_clicked:
        try:
            RECORDED_AUDIO_DIR.mkdir(parents=True, exist_ok=True)
            with st.spinner("Recording 3 seconds from microphone..."):
                recording = sd.rec(
                    int(TARGET_LENGTH),
                    samplerate=SAMPLE_RATE,
                    channels=1,
                    dtype="float32"
                )
                sd.wait()
                recording = recording.flatten()
                sf.write(RECORDED_AUDIO_PATH, recording, SAMPLE_RATE)
                time.sleep(0.2)

            st.markdown(
                """
                <div class="success-box">
                    Recording completed successfully. The app will now apply the same preprocessing pipeline
                    used during training and prediction testing.
                </div>
                """,
                unsafe_allow_html=True
            )
            st.audio(str(RECORDED_AUDIO_PATH), format="audio/wav")

            features, processed_audio, mfcc = preprocess_audio(recording, SAMPLE_RATE)
            predicted_label, confidence, probabilities, top_indices = predict_emotion(features)
            render_prediction_result(predicted_label, confidence, probabilities, top_indices, processed_audio, mfcc)

        except Exception as error:
            st.error(
                "Microphone recording failed. Check microphone permissions, make sure the microphone is connected, "
                "and close other apps that may be using it. You can still use the upload audio backup mode."
            )
            st.exception(error)


with mode_tab_2:
    st.markdown('<div class="section-title">Upload Audio Backup Demo</div>', unsafe_allow_html=True)
    st.markdown(
        '<div class="section-copy">Upload a WAV file and run the exact same preprocessing and prediction pipeline.</div>',
        unsafe_allow_html=True
    )

    uploaded_file = st.file_uploader("Upload a WAV audio file", type=["wav"])

    if uploaded_file is not None:
        try:
            audio_bytes = uploaded_file.read()
            st.audio(audio_bytes, format="audio/wav")

            with st.spinner("Processing uploaded audio..."):
                uploaded_audio, uploaded_sr = librosa.load(io.BytesIO(audio_bytes), sr=None, mono=True)
                features, processed_audio, mfcc = preprocess_audio(uploaded_audio, uploaded_sr)
                predicted_label, confidence, probabilities, top_indices = predict_emotion(features)

            render_prediction_result(predicted_label, confidence, probabilities, top_indices, processed_audio, mfcc)

        except Exception as error:
            st.error(
                "Uploaded audio could not be processed. Make sure it is a valid WAV file. "
                "If you get a shape error, the app may not be applying the expected 3-second / 16 kHz pipeline."
            )
            st.exception(error)


with mode_tab_3:
    st.markdown('<div class="section-title">How the Demo Works</div>', unsafe_allow_html=True)
    st.markdown(
        """
        <div class="glass-card">
            <div class="section-copy">
                <b>1.</b> Audio is recorded from the microphone or uploaded as a WAV file.<br>
                <b>2.</b> The audio is converted to 16,000 Hz and forced to exactly 3 seconds.<br>
                <b>3.</b> The app extracts 40 MFCC coefficients.<br>
                <b>4.</b> Delta and Delta-Delta MFCC features are calculated.<br>
                <b>5.</b> The three channels are stacked into a feature map of shape (40, 94, 3).<br>
                <b>6.</b> Saved training mean and standard deviation are applied for normalization.<br>
                <b>7.</b> The CNN receives input with shape (1, 40, 94, 3).<br>
                <b>8.</b> The highest probability becomes the final predicted emotion.
            </div>
        </div>
        """,
        unsafe_allow_html=True
    )

    pipeline_col_1, pipeline_col_2, pipeline_col_3 = st.columns(3)
    with pipeline_col_1:
        html_card("Input", "Mic or WAV")
    with pipeline_col_2:
        html_card("Preprocessing", "MFCC Stack")
    with pipeline_col_3:
        html_card("Output", "Emotion + Confidence")


# ============================================================
# PROFESSIONAL LIMITATION NOTES
# ============================================================
st.markdown(
    """
    <div class="glass-card">
        <div class="section-title">Important Demo Notes</div>
        <div class="section-copy">
            <b>Live microphone predictions may be less accurate than test-set predictions</b> because the model was trained on acted,
            studio-quality RAVDESS speech. Background noise, speaker accent, microphone quality, and speaking style can affect
            prediction confidence. The uploaded audio option is included as a reliable backup method for the final presentation demo.
        </div>
    </div>
    """,
    unsafe_allow_html=True
)


# ============================================================
# FOOTER
# ============================================================
st.markdown(
    """
    <div style="text-align:center; color:#94a3b8; padding: 1.6rem 0 0.5rem 0; font-weight:700;">
        Real-Time Speech Emotion Recognition • CNN Inference Demo • Step 9 Streamlit Interface
    </div>
    """,
    unsafe_allow_html=True
)
