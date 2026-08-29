# Walkthrough - Task 1.2: Production-Ready Image Caption Generator

An end-to-end, production-grade Image Caption Generation system combining Computer Vision (transfer learning with ResNet-50) and Natural Language Processing (recurrent LSTM decoder) trained on the Flickr8k dataset.

---

## 1. Accomplishments & System Highlights

- **Modular Software Engineering Architecture**: Transformed the model from a single notebook into a modular package under [`Task 1.2/`](file:///c:/Users/Youssef/OneDrive%20-%20Nile%20University/Documents/MIA/TASK%206/Task%201.2):
  - [`src/data/`](file:///c:/Users/Youssef/OneDrive%20-%20Nile%20University/Documents/MIA/TASK%206/Task%201.2/src/data/): `preprocessor.py`, `feature_extractor.py`, `dataset.py`
  - [`src/models/`](file:///c:/Users/Youssef/OneDrive%20-%20Nile%20University/Documents/MIA/TASK%206/Task%201.2/src/models/): `encoder.py`, `decoder.py`, `captioner.py`
  - [`src/training/`](file:///c:/Users/Youssef/OneDrive%20-%20Nile%20University/Documents/MIA/TASK%206/Task%201.2/src/training/): `trainer.py`, `loss.py`
  - [`src/evaluation/`](file:///c:/Users/Youssef/OneDrive%20-%20Nile%20University/Documents/MIA/TASK%206/Task%201.2/src/evaluation/): `metrics.py`, `evaluate.py`
  - [`src/utils/`](file:///c:/Users/Youssef/OneDrive%20-%20Nile%20University/Documents/MIA/TASK%206/Task%201.2/src/utils/): `helpers.py`, `visualization.py`
  - [`tests/`](file:///c:/Users/Youssef/OneDrive%20-%20Nile%20University/Documents/MIA/TASK%206/Task%201.2/tests/): Unit tests for data preprocessors and model shapes.
  - [`app/app.py`](file:///c:/Users/Youssef/OneDrive%20-%20Nile%20University/Documents/MIA/TASK%206/Task%201.2/app/app.py): Interactive Streamlit application.
  - [`README.md`](file:///c:/Users/Youssef/OneDrive%20-%20Nile%20University/Documents/MIA/TASK%206/Task%201.2/README.md): Documentation.

- **Data Preprocessing & Leakage Prevention**:
  - Image ID-based split: $80\%$ Train ($6,472$), $10\%$ Validation ($809$), $10\%$ Test ($810$).
  - Vocabulary with special tokens (`<pad>`, `<start>`, `<end>`, `<unk>`) built strictly on the training set ($4,697$ vocabulary tokens).
  - Transfer learning feature extraction via **ResNet-50** with offline caching ($8,091$ images $\times 2048$-d) into `checkpoints/resnet50_features.pt`.

- **Model Training**:
  - Trained across 12 epochs with AdamW optimizer, ReduceLROnPlateau, gradient clipping, and checkpointing.
  - Final Training Loss: `2.3310`, Validation Loss: `2.6136`.

---

## 2. Quantitative Evaluation Results (810 Unseen Test Images)

| Metric | Greedy Search | Beam Search ($k=3$) |
| :--- | :---: | :---: |
| **BLEU-1** | **58.27%** | **60.47%** |
| **BLEU-2** | **40.41%** | **42.39%** |
| **BLEU-3** | **27.16%** | **29.20%** |
| **BLEU-4** | **18.33%** | **19.91%** |
| **ROUGE-L** | **44.40%** | **45.18%** |
| **METEOR** | **38.43%** | **39.39%** |

---

## 3. Visual Artifacts & Predictions

### Training Performance Curves
![Training and Validation Performance](C:/Users/Youssef/.gemini/antigravity/brain/d692fe5a-8022-4070-9109-18cdaa5fb55f/training_curves.png)

### Qualitative Sample Predictions vs. Ground Truth References
![Qualitative Predictions](C:/Users/Youssef/.gemini/antigravity/brain/d692fe5a-8022-4070-9109-18cdaa5fb55f/qualitative_samples.png)

---

## 4. Verification & Testing

1. **Unit Test Suite**:
   ```bash
   pytest tests/
   ```
   - 8 unit tests passed in 5.69s covering text cleaning, vocabulary mapping, no-leakage dataset splits, collation, and model forward passes.

2. **Streamlit Application**:
   Launch the app with:
   ```bash
   streamlit run app/app.py
   ```
