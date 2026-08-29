# Production-Ready Image Caption Generator (Task 1.2)

An end-to-end deep learning system that automatically generates natural language captions for images using the **Flickr8k** dataset. Built with PyTorch, featuring a **ResNet-50** CNN transfer learning encoder, an **autoregressive LSTM** sequence decoder, comprehensive multi-metric evaluation (BLEU-1..4, ROUGE-L, METEOR), and an interactive **Streamlit** deployment application.

---

## 📌 Table of Contents
1. [Project Overview](#-project-overview)
2. [Architecture & Methodology](#-architecture--methodology)
3. [Project Structure](#-project-structure)
4. [Dataset & Preprocessing](#-dataset--preprocessing)
5. [Training Pipeline](#-training-pipeline)
6. [Evaluation & Results](#-evaluation--results)
7. [Installation & Setup](#-installation--setup)
8. [Usage & Execution](#-usage--execution)
9. [Interactive Streamlit Application](#-interactive-streamlit-application)
10. [Model Storage & Hugging Face Sharing](#-model-storage--hugging-face-sharing)
11. [Demo Video](#-demo-video)
12. [Submission Checklist](#-submission-checklist)

---

## 🌟 Project Overview

Traditional image captioning tasks are often presented in monolithic notebooks. In this project, we transition **From Notebook to Production** by structuring the entire pipeline into modular, maintainable, and testable components adhering to software engineering best practices.

### Key Highlights
- **Transfer Learning Backbone**: Pretrained ResNet-50 extracting $2048$-dimensional spatial features with feature caching for $10\times$ training speedup.
- **Sequence Generation**: LSTM decoder conditioned on image embeddings with dropout regularization and teacher forcing.
- **Decoding Strategies**: Supports both **Greedy Search** and **Beam Search** with configurable beam widths ($k$).
- **Multi-Metric Quantitative Evaluation**: BLEU-1, BLEU-2, BLEU-3, BLEU-4, ROUGE-L, and METEOR computed on the unseen test set against 5 human ground truth captions.
- **Interactive UI**: Full Streamlit application allowing custom image uploads, sample selection, and real-time caption inference.

---

## 🏛️ Architecture & Methodology

```
┌─────────────────┐
│   Input Image   │
└────────┬────────┘
         │
         ▼
┌─────────────────────────────────┐
│   ResNet-50 Feature Extractor   │ (Pretrained ImageNet, Frozen)
└────────┬────────────────────────┘
         │ 2048-dim Feature Vector
         ▼
┌─────────────────────────────────┐
│     Linear Feature Projector    │ (Linear 2048 -> 256 + BatchNorm + ReLU + Dropout)
└────────┬────────────────────────┘
         │ 256-dim Image Embedding
         ▼
┌─────────────────────────────────────────────────────────────┐
│                       LSTM Decoder                          │
│                                                             │
│   [Image Embed] ──> [Word_0] ──> [Word_1] ──> ... ──> [<end>]│
│         │               │            │                      │
│      h_0, c_0 ───►   h_1, c_1 ───►  h_2, c_2 ───►           │
│                         │            │                      │
│                         ▼            ▼                      │
│                     [Logits_0]   [Logits_1]                 │
└────────────────────────┬────────────────────────────────────┘
                         │
                         ▼
             Generated Natural Language Caption
```

### 1. Vision Encoder
- Pretrained **ResNet-50** with the classification head replaced by an identity mapping.
- Visual vectors are projected through a trainable linear layer $\mathbf{W}_v \in \mathbb{R}^{2048 \times 256}$ with Batch Normalization and Dropout ($p=0.3$).

### 2. Recurrent Language Decoder
- **Word Embedding Layer**: Maps vocabulary token indices into $256$-dimensional dense vectors.
- **LSTM Layer**: Recurrent hidden size $H = 512$. The projected image embedding is fed as the initial sequence token $\mathbf{x}_0$, guiding the hidden state trajectory.
- **Vocabulary Classifier**: Projects hidden states $\mathbf{h}_t \in \mathbb{R}^{512}$ to logits over the entire vocabulary $V$.

---

## 📂 Project Structure

```
Task 1.2/
├── app/
│   └── app.py                  # Streamlit web application
├── checkpoints/
│   ├── best_model.pt           # Best model checkpoint weights      [gitignored — too large]
│   ├── vocab.json              # Tokenizer vocabulary mapping       [tracked — small file]
│   └── resnet50_features.pt    # Cached 2048-d image feature vectors [gitignored — too large]
├── configs/
│   └── config.yaml             # Centralized YAML configuration
├── outputs/
│   ├── metrics_summary.json    # Quantitative evaluation metrics
│   ├── qualitative_samples.json# Sample predictions vs references
│   ├── qualitative_samples.png # Visual image-caption comparison figure
│   ├── training_curves.png     # Train/Val loss & LR curves
│   └── train.log               # Detailed training logs
├── src/
│   ├── data/
│   │   ├── dataset.py          # PyTorch Dataset, DataLoader, collate_fn
│   │   ├── feature_extractor.py# ResNet-50 feature extraction & caching
│   │   └── preprocessor.py     # Text cleaning, vocabulary, split logic
│   ├── evaluation/
│   │   ├── evaluate.py         # Test set evaluator & sample collector
│   │   └── metrics.py          # BLEU, ROUGE-L, METEOR calculation
│   ├── models/
│   │   ├── captioner.py        # End-to-end Image Captioner (Greedy/Beam)
│   │   ├── decoder.py          # Recurrent LSTM/GRU Decoder
│   │   └── encoder.py          # CNN Feature Projection layer
│   ├── training/
│   │   ├── loss.py             # Masked Cross-Entropy Loss (ignoring <pad>)
│   │   └── trainer.py          # Training loop, early stopping, LR scheduler
│   └── utils/
│       ├── helpers.py          # Device setup, seeds, file I/O
│       └── visualization.py    # Matplotlib plotting utilities
├── tests/
│   ├── test_data.py            # Unit tests for preprocessing & datasets
│   └── test_model.py           # Unit tests for forward pass & inference
├── evaluate_model.py           # CLI script to evaluate checkpoints
├── requirements.txt            # Python dependencies
├── train.py                    # Main CLI script to run training
├── .gitignore                  # Excludes large binaries (see below)
└── README.md                   # Comprehensive documentation
```

> **Note:** Large binaries (`best_model.pt`, `resnet50_features.pt`) are excluded from git via `.gitignore` — the trained model is instead hosted on Hugging Face (see [Model Storage & Hugging Face Sharing](#-model-storage--hugging-face-sharing)). The raw dataset (`Images/`, `captions.txt`) is not committed either — it's auto-downloaded via `kagglehub` when you run `train.py`.

---

## 📊 Dataset & Preprocessing

- **Dataset**: [Flickr8k Dataset](https://www.kaggle.com/datasets/adityajn105/flickr8k/data) consisting of 8,091 images with 5 human-written captions per image.
- **Split Strategy**: $80\%$ Train ($6,472$ images), $10\%$ Validation ($809$ images), $10\%$ Test ($810$ images). The split is performed **by image ID** to ensure strict separation and zero data leakage across reference captions.
- **Text Processing**:
  - Lowercasing, punctuation stripping, and tokenization.
  - Special tokens: `<pad>` (index 0), `<start>` (index 1), `<end>` (index 2), `<unk>` (index 3).
  - Minimum word frequency threshold ($f \ge 2$) built exclusively from the training partition ($4,697$ vocabulary size).

---

## ⚙️ Training Pipeline

- **Loss Function**: Masked Cross-Entropy Loss with `ignore_index=0` (`<pad>`).
- **Optimizer**: AdamW ($\beta_1=0.9, \beta_2=0.999$, weight decay $10^{-5}$).
- **Learning Rate Scheduler**: `ReduceLROnPlateau` reducing learning rate by factor $0.5$ on plateau.
- **Gradient Clipping**: Maximum norm of $5.0$ to prevent exploding gradients.
- **Early Stopping**: Validation loss patience of $4$ epochs.

---

## 📈 Evaluation & Results

### Quantitative Metrics (Unseen Test Set: 810 Images)

| Metric | Greedy Search | Beam Search ($k=3$) |
| :--- | :---: | :---: |
| **BLEU-1** | **58.27%** | **60.47%** |
| **BLEU-2** | **40.41%** | **42.39%** |
| **BLEU-3** | **27.16%** | **29.20%** |
| **BLEU-4** | **18.33%** | **19.91%** |
| **ROUGE-L** | **44.40%** | **45.18%** |
| **METEOR** | **38.43%** | **39.39%** |

### Qualitative Examples (Test Images)

| Image | Generated Caption (Beam Search $k=3$) | Reference Human Captions |
| :--- | :--- | :--- |
| `3089842255_359ccf5c40.jpg` | *"a little girl in a pink dress is swinging on a swing"* | • *"a girl jumping over a red punch bag"*<br>• *"a girl jumps against a punching bag in a field"*<br>• *"a little girl pounces a punching bag on a football field"* |
| `3632197966_0c5061025f.jpg` | *"two motorcyclists are riding a dirt bike"* | • *"a dirt biker clears a jump"*<br>• *"two people on dirt bikes jumping dirt ramps with several people in the background"* |
| `2861413434_f0e2a10179.jpg` | *"a young boy wearing a blue shirt is playing tennis"* | • *"a boy wearing a blue jacket swings a bat at a white ball"*<br>• *"a little boy in a blue jacket hits a baseball"* |
| `3261493263_381a4c5cc7.jpg` | *"a group of dogs are running through the snow"* | • *"a dog sled races through the snow"*<br>• *"dogs are pulling a person on a sled in the snow"* |

Plots and visualizations are saved in `outputs/training_curves.png` and `outputs/qualitative_samples.png`.


---

## 🚀 Installation & Setup

1. **Clone or Navigate to the Repository**:
   ```bash
   cd "Task 1.2"
   ```

2. **Install Dependencies**:
   ```bash
   pip install -r requirements.txt
   ```

3. **Run Unit Tests**:
   ```bash
   pytest tests/
   ```

---

## 💻 Usage & Execution

### 1. Train the Model
```bash
python train.py --epochs 15 --batch-size 64 --lr 0.0005
```

### 2. Evaluate a Checkpoint
```bash
python evaluate_model.py --checkpoint checkpoints/best_model.pt --beam-width 3
```

---

## 🌐 Interactive Streamlit Application

Launch the local interactive web interface:
```bash
streamlit run app/app.py
```

### Features:
- **Image Upload**: Upload any PNG/JPG photo from your device.
- **Sample Selection**: Quickly test images from the Flickr8k validation/test set.
- **Decoding Selection**: Toggle between Greedy Search and Beam Search ($k=2..7$).
- **Live Output**: Real-time caption generation powered by GPU/CPU.

---

## 📦 Model Storage & Hugging Face Sharing

> **Status: ⏳ Pending.** The steps below are the upload procedure; the actual upload has not been done yet, so there is no live link yet. This section will be updated with the real public link once the upload is complete.

The trained weights and vocabulary can be uploaded directly to the Hugging Face Hub:

1. Log in to Hugging Face:
   ```bash
   huggingface-cli login
   ```
2. Upload the artifacts:
   ```python
   from huggingface_hub import HfApi
   api = HfApi()
   api.upload_folder(
       folder_path="checkpoints",
       repo_id="<your-username>/flickr8k-image-captioner",
       repo_type="model"
   )
   ```
3. **Public Model Hub Link**: `TODO — add the real link here after uploading`

---

## 🎥 Demo Video

> **Status: ⏳ Pending.** A short screen recording showing an image upload and the generated caption in the Streamlit app will be added here (or linked, e.g. via YouTube/Drive) before final submission.

---

## ✅ Submission Checklist

| Item | Status |
| :--- | :---: |
| Dataset pipeline, no-leakage split | ✅ Done |
| Feature extraction (ResNet-50) + caching | ✅ Done |
| Text preprocessing & vocabulary | ✅ Done |
| Captioning model (CNN → LSTM) | ✅ Done |
| Training loop (early stopping, LR scheduling, checkpointing) | ✅ Done |
| Evaluation (BLEU/ROUGE/METEOR + qualitative samples) | ✅ Done |
| Modular code structure + unit tests | ✅ Done |
| Streamlit deployment app | ✅ Done |
| Dockerization | ⬜ Not started Yet |
| Demo video in README | ⬜ Pending |
| Model uploaded to Hugging Face with real public link | ⬜ Pending |
