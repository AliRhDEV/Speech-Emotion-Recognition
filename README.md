# Real-Time Speech Emotion Recognition

A speech emotion recognition system that classifies emotion from short speech audio clips using MFCC feature extraction and a convolutional neural network, with a live Streamlit demo that predicts from either a microphone recording or an uploaded WAV file.

The system classifies speech into eight emotions: **Neutral, Calm, Happy, Sad, Angry, Fearful, Disgust, and Surprised**.

## Highlights

- CNN trained on MFCC + Delta + Delta-Delta features extracted from the **RAVDESS** speech dataset
- Formal test-set evaluation: **70.83% accuracy**, **70.51% macro F1-score** (see [Results](#results))
- Streamlit demo with live microphone recording and WAV upload
- Waveform, MFCC, and spectrogram visualizations for each prediction
- Top-3 prediction ranking with confidence scores
- Additional experimental architectures explored: a CNN+BiLSTM+Attention model, and CNN variants trained on a combined RAVDESS + CREMA-D dataset

## Project structure

```text
emotion-recognition-project/
├── app.py                      # Streamlit live demo
├── requirements.txt
├── README.md
├── src/
│   ├── preprocess.py           # Step 4: audio -> MFCC feature extraction
│   ├── train_model.py          # Step 5: CNN training
│   ├── evaluate_model.py       # Step 6: formal test-set evaluation
│   ├── predict_audio.py        # Batch prediction on a WAV file
│   ├── predict_live.py         # Command-line microphone prediction
│   ├── record_audio.py         # Microphone recording helper
│   ├── audio_exploration.py    # Dataset/audio exploration utilities
│   ├── create_metadata.py      # Builds dataset/metadata.csv from RAVDESS
│   ├── build_combined_metadata.py    # Builds metadata for RAVDESS + CREMA-D
│   ├── extract_features_combined.py  # Feature extraction for the combined dataset
│   ├── train_cnn_bilstm_attention.py
│   ├── train_combined_cnn_baseline.py
│   └── train_combined_cnn_bilstm_attention.py
├── notebooks/
│   └── exploration.ipynb
├── dataset/
│   ├── metadata.csv            # RAVDESS filename -> label mapping
│   └── label_classes.npy       # Encoded label classes used by the app
├── models/
│   ├── emotion_model.h5        # Final CNN used by app.py
│   ├── mfcc_mean.npy / mfcc_std.npy  # Feature normalization stats
│   ├── evaluation_results.txt / classification_report.csv / confusion_matrix.png
│   └── training_history.csv / training_accuracy.png / training_loss.png
├── models_combined/             # Experimental models trained on RAVDESS + CREMA-D
└── reports/figures/             # Exploration and evaluation figures
```

## Dataset

This project uses **RAVDESS (Ryerson Audio-Visual Database of Emotional Speech and Song)**. The dataset is not included in this repository and must be downloaded separately.

Place the raw dataset so this path exists:

```text
dataset/RAVDESS/
```

The `dataset/` folder also holds derived artifacts. `metadata.csv` and `label_classes.npy` are small and included in this repository; the large precomputed MFCC feature arrays (`X.npy`, `X_mfcc*.npy`, several hundred MB combined) are excluded from Git and are regenerated locally.

## Setup

### 1. Create a virtual environment and install dependencies

```bash
python -m venv .venv
# Windows: .venv\Scripts\activate
# macOS/Linux: source .venv/bin/activate

pip install -r requirements.txt
```

### 2. Run the live demo

The repository already includes the trained model (`models/emotion_model.h5`) and normalization files, so the app runs directly:

```bash
streamlit run app.py
```

Then open the local Streamlit URL shown in the terminal. Use the **Live Microphone Prediction** tab to record 3 seconds of speech, or the **Upload Audio Backup** tab to predict from a WAV file.

### 3. (Optional) Reproduce training from scratch

Download RAVDESS into `dataset/RAVDESS/`, then from the project root:

```bash
python src/create_metadata.py     # builds dataset/metadata.csv
python src/preprocess.py          # extracts MFCC features -> dataset/X_mfcc.npy etc.
python src/train_model.py         # trains the CNN and saves models/emotion_model.h5
python src/evaluate_model.py      # formal evaluation -> models/evaluation_results.txt
```

## Methodology

Audio is resampled to 16,000 Hz, padded or trimmed to exactly 3 seconds, and converted into 40 MFCC coefficients plus their first and second derivatives (delta and delta-delta), stacked into a `(40, 94, 3)` feature map per sample. Features are standardized using the mean/standard deviation computed on the training split (`models/mfcc_mean.npy`, `models/mfcc_std.npy`) before being fed to a convolutional neural network.

## Results

Formal evaluation of `models/emotion_model.h5` on the held-out test split (216 samples):

| Metric | Score |
| --- | ---: |
| Test accuracy | 70.83% |
| Macro F1-score | 70.51% |
| Weighted F1-score | 70.56% |

Per-class performance and the confusion matrix are in `models/classification_report.csv`, `models/confusion_matrix.csv`, and `models/confusion_matrix.png`.

> **Note:** The Streamlit sidebar in `app.py` currently displays "Test Accuracy: 75.83%", which does not match the 70.83% recorded in `models/evaluation_results.txt` for this model. Double check which figure is correct and update `app.py` before publishing if it was a typo.

## Experimental models

`models/` and `models_combined/` also contain earlier and alternate training runs kept for reference (a plain CNN baseline, a CNN+BiLSTM+Attention variant, and versions retrained on a combined RAVDESS + CREMA-D dataset). Only `models/emotion_model.h5` is loaded by `app.py`; the others are not required to run the demo.

## Limitations

- Trained on RAVDESS, which consists of acted, studio-quality speech from a small number of professional actors; real-world microphone input (accent, background noise, recording quality) can reduce accuracy.
- The live microphone mode is inference-only demo functionality, not a production speech pipeline.
- Class-level performance is uneven (see the classification report) — some emotions are recognized more reliably than others.

## Technologies

Python, TensorFlow/Keras, librosa, NumPy, pandas, scikit-learn, matplotlib, sounddevice, soundfile, and Streamlit.

## Author

- Ali Rahal

University AI course project, Antonine University, Faculty of Engineering and Technology.

## License

This project is licensed under the [MIT License](LICENSE) — see the `LICENSE` file for the full text.

The MIT License covers the source code in this repository only. It does **not** extend to the RAVDESS or CREMA-D datasets, which are obtained separately under their own terms.
