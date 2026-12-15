# Vietnamese Extractive Question Answering — PhoBERT

An end-to-end Vietnamese Extractive Question Answering (QA) system fine-tuned on **`vinai/phobert-base-v2`** and benchmarked against **`xlm-roberta-base`**.

## 📌 Overview
This project builds a complete NLP pipeline for extracting exact answer spans from Vietnamese context passages given natural language questions. Because `PhoBERT` requires word-segmented input and does not support fast tokenizers (`use_fast=False`), a custom character-to-word offset realignment pipeline was implemented to preserve exact answer positions.

## 🛠️ Tech Stack
- **Language:** Python
- **Deep Learning & NLP:** PyTorch, Hugging Face `transformers`, `datasets`, `evaluate`, `accelerate`
- **Vietnamese Word Segmentation:** `underthesea`
- **Data Analysis & Visualization:** Pandas, NumPy, Matplotlib, Seaborn

## ⚙️ Pipeline & Methodology
1. **Data Standardization:** Parsed and validated custom Vietnamese QA pairs (`context`, `question`, `answer_text`, `answer_start`).
2. **Word Segmentation & Offset Alignment:** Segmented prefix, answer span, and suffix independently using `underthesea.word_tokenize` and recalculated `answer_start` character indices to match PhoBERT's word-level format.
3. **Exploratory Data Analysis (EDA):** Analyzed token/word length distributions across contexts, questions, and answers to determine optimal sequence truncation (`MAX_LENGTH = 256`).
4. **Tokenization & Span Mapping:** Mapped character-level answer spans to subword token `start_positions` and `end_positions` using PhoBERT's slow tokenizer.
5. **Fine-Tuning:** Trained `AutoModelForQuestionAnswering` (`vinai/phobert-base-v2`) for 10 epochs (`lr = 3e-5`, `batch_size = 16`, `weight_decay = 0.01`).

## 📊 Evaluation Metrics
The model is evaluated on validation/test splits and compared against an `xlm-roberta-base` baseline using:
- **Exact Match (EM)**
- **F1-Score**
- **BLEU Score** (`sacrebleu`)

## 📂 Repository Structure
- `modelnpl2.ipynb`: Full Jupyter/Kaggle notebook containing data preprocessing, offset alignment, EDA visualizations, model training, and evaluation.
