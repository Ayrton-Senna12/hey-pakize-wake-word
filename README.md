# Hey Pakize — Wake Word Detection System

A real-time wake word detection system for in-vehicle voice assistants.  
Detects the phrase **"Hey Pakize"** using MFCC feature extraction and a trained SVM classifier.

---

## Project Structure

```
deeplearningproject/
├── canli_tahmin.py        # Real-time inference GUI (main app)
├── ses_sabitle.py         # Audio preprocessing (trim + pad/crop)
├── veri_cogalt.py         # Data augmentation (6 variations per file)
├── ozellik_cikar.py       # MFCC feature extraction → dataset.csv
├── model_egit.py          # Model training & comparison
├── dataset.csv            # MFCC feature dataset (4,944 samples)
├── best_model.joblib      # Trained SVM model
├── scaler.joblib          # Fitted StandardScaler
├── ball.gif               # Orb animation asset
├── Rubik-Regular.ttf      # Font asset
├── requirements.txt       # Python dependencies
├── confusion_matrix.png   # SVM confusion matrix
└── model_karsilastirma.png  # 4-model comparison grid
```

---

## Pipeline

```
Raw WAV files
    ↓  ses_sabitle.py      → standardize to 1.8s (28,800 samples @ 16kHz)
    ↓  veri_cogalt.py      → augmentation (noise, speed, pitch)
    ↓  ozellik_cikar.py    → MFCC extraction → dataset.csv
    ↓  model_egit.py       → train & evaluate → best_model.joblib
    ↓  canli_tahmin.py     → real-time GUI inference
```

---

## Dataset

| Set        | Samples | Positive | Negative |
|------------|---------|----------|----------|
| Train      | 3,460   | 1,050    | 2,410    |
| Validation | 742     | 225      | 517      |
| Test       | 742     | 225      | 517      |
| **Total**  | **4,944** | **1,500** | **3,444** |

**Features:** 13 MFCC coefficients × 57 time frames = **741 features** per sample

---

## Model Results

| Model         | Val Acc | Test Acc | Precision | Recall |
|---------------|---------|----------|-----------|--------|
| **SVM (RBF)** ★ | **99.19%** | **99.19%** | **98.67%** | **98.67%** |
| Random Forest | 97.57%  | 97.44%   | 99.05%    | 92.44% |
| KNN (k=7)     | 95.28%  | 95.69%   | 94.47%    | 91.11% |
| Decision Tree | 95.01%  | 94.61%   | 90.04%    | 92.44% |

SVM Confusion Matrix (Test set): **TP=222, FP=3, FN=3, TN=514**

---

## Installation

```bash
pip install -r requirements.txt
```

### Requirements
- Python 3.10+
- Windows (required for real-time audio and font loading)

---

## Usage

### 1. Preprocess audio
```bash
python ses_sabitle.py <input_folder> <output_folder>
```

### 2. Data augmentation
```bash
python veri_cogalt.py <input_folder> <output_folder>
```

### 3. Extract features
```bash
python ozellik_cikar.py <positive_folder> <negative_folder1,negative_folder2>
```

### 4. Train model
```bash
python model_egit.py
```

### 5. Run live inference
```bash
python canli_tahmin.py
```
Click the orb to start/stop listening. Say **"Hey Pakize"** to trigger the assistant.

---

## Technical Details

### Audio Processing
- Sample rate: 16,000 Hz | Mono | 16-bit PCM
- Target length: 1.8s (28,800 samples)
- Silence trimming: `librosa.effects.trim(top_db=20)`

### Feature Extraction
- MFCC: 13 coefficients, flattened to 1D vector (741 features)

### Model
- SVM with RBF kernel (`C=10, gamma='scale'`)
- `class_weight='balanced'` for class imbalance
- `StandardScaler` normalization (fit on train only)

### Real-Time Inference
- `sounddevice.InputStream` — non-blocking microphone capture
- `collections.deque(maxlen=28800)` — sliding window ring buffer
- Separate prediction thread (every 0.3s)
- False positive prevention: threshold=0.65, consecutive=3, RMS gate

---

## Course
BM 480 Deep Learning — 2025-2026 Spring Term
