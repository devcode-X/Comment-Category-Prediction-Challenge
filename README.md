# 💬 Comment Category Prediction Challenge

A Kaggle-style NLP competition where the goal is to predict the category assigned to user-generated comments based on textual content and engagement metadata.

> **Competition period:** Jan 17, 2026 – Mar 31, 2026

---

## 🏆 Competition Overview

Each record in the dataset represents a single comment submitted to an online discussion system. The task is to build a model that predicts the final **label** (category) the system assigned to each comment, using a mix of:

- The **raw comment text**
- **Engagement signals** (upvotes, downvotes)
- **Emoticon indicators** (`emoticon_1`, `emoticon_2`, `emoticon_3`)
- **Internal system flags** (`if_1`, `if_2`)
- **Categorical sensitivity signals** (`race`, `religion`, `gender`, `disability`)

Target: 4-class multiclass classification evaluated by **Macro F1 Score**.

---

## 📁 Dataset

| Split | Description |
|-------|-------------|
| `train.csv` | Labeled comments used for training |
| `test.csv` | Unlabeled comments for final prediction |

**Features:**

| Column | Type | Description |
|--------|------|-------------|
| `comment` | text | Raw comment text |
| `emoticon_1/2/3` | numeric | Emoticon-related signals |
| `upvote` / `downvote` | numeric | User engagement counts |
| `if_1` / `if_2` | numeric | Internal system flags |
| `race`, `religion`, `gender`, `disability` | numeric | Categorical sensitivity indicators |
| `label` | int (0–3) | Target — comment category |

---

## 🔍 Notebook Walkthrough

### 1. Exploratory Data Analysis (EDA)

- Dataset shape and column inspection
- Missing value audit (train & test)
- Target distribution — bar chart + pie chart
- Comment length and word count distributions (train vs. test)
- KDE plots of text features per label
- Value distributions for all 11 numeric features
- Mean of each numeric feature per label (bar charts)
- Correlation heatmap including the target
- Boxplots of key features (`upvote`, `downvote`, `race`, `religion`, `gender`, `disability`) by label

### 2. Feature Engineering

- **TF-IDF** on the `comment` column — 60,000 features, unigrams + bigrams, English stop words removed
- Numeric features coerced and null-filled, then converted to sparse matrices
- Final feature matrix: `hstack([TF-IDF matrix, numeric sparse matrix])`

### 3. Modeling

**LightGBM** with 5-fold Stratified Cross-Validation:

```python
params = {
    "objective": "multiclass",
    "num_class": 4,
    "metric": "multi_logloss",
    "learning_rate": 0.03,
    "num_leaves": 256,
    "feature_fraction": 0.8,
    "bagging_fraction": 0.8,
    "bagging_freq": 5,
    "device": "gpu",
    "seed": 42
}
```

- 6,000 boosting rounds with early stopping (patience = 300)
- OOF (Out-of-Fold) predictions for CV scoring
- Test predictions averaged across all 5 folds

### 4. Evaluation & Submission

```
CV Macro F1 Score: logged via OOF predictions
```

Final predictions saved to `submission.csv` with columns `ID` and `label`.

---

## 🛠️ Tech Stack

| Library | Role |
|---------|------|
| `pandas` / `numpy` | Data manipulation |
| `scikit-learn` | TF-IDF, StratifiedKFold, F1 scoring |
| `lightgbm` | Gradient boosting classifier |
| `scipy.sparse` | Sparse matrix stacking |
| `matplotlib` / `seaborn` | EDA visualizations |

---

## 📌 Notes

- GPU training enabled (`device: "gpu"`) — adjust to `"cpu"` if no GPU is available
- XGBoost and a LightGBM + XGBoost stacking approach were explored but commented out in favor of the simpler LightGBM pipeline
- TF-IDF with bigrams on the comment text is the dominant signal; numeric features are appended as sparse columns
