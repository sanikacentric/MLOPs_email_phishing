# MLOps Email Phishing Detection

An end-to-end **MLOps pipeline** for email phishing detection — from raw data ingestion through feature engineering, model training, evaluation, and deployment. This project demonstrates production-grade machine learning operations applied to a real cybersecurity problem.

## Problem Statement

Email phishing is one of the most common cyberattacks, tricking users into revealing sensitive information. This project builds an automated ML pipeline that classifies emails as **phishing** or **legitimate** with high accuracy.

## MLOps Pipeline Architecture

```
Raw Emails
    ↓
[Data Ingestion & Validation]
    ↓
[Feature Engineering]
  - TF-IDF vectorization
  - Text preprocessing (lowercase, remove HTML, URLs)
  - Linguistic features (urgency words, sender patterns)
    ↓
[Model Training & Comparison]
  - Random Forest
  - Logistic Regression
  - Gradient Boosting
  - Best model selection by F1 score
    ↓
[Model Evaluation]
  - Confusion Matrix
  - Precision / Recall / F1
  - ROC-AUC curve
    ↓
[Model Registry & Versioning]
    ↓
[Serving / API Deployment]
```

## Key Features

- **Multi-model comparison** — Automatically trains and evaluates multiple classifiers
- **Feature pipeline** — Extracts both TF-IDF and hand-crafted linguistic features
- **Best model selection** — Selects the model with best F1 score on validation set
- **Model persistence** — Saves trained models with `joblib` for deployment
- **Reproducible** — Argument-driven CLI for configurable training runs

## Code Highlights

```python
# train_email_filter.py
import joblib
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.ensemble import RandomForestClassifier, GradientBoostingClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import f1_score

# Feature extraction
vectorizer = TfidfVectorizer(max_features=10000, ngram_range=(1,2))
X_train = vectorizer.fit_transform(emails_train)

# Train multiple models and compare
models = {
    'RandomForest': RandomForestClassifier(n_estimators=100),
    'LogisticRegression': LogisticRegression(max_iter=1000),
    'GradientBoosting': GradientBoostingClassifier()
}

best_model, best_f1 = None, 0
for name, model in models.items():
    model.fit(X_train, y_train)
    f1 = f1_score(y_val, model.predict(X_val))
    if f1 > best_f1:
        best_model, best_f1 = model, f1

# Save best model
joblib.dump(best_model, 'phishing_detector.pkl')
```

## Metrics

| Model | Accuracy | Precision | Recall | F1 Score |
|-------|----------|-----------|--------|----------|
| Random Forest | ~97% | ~96% | ~98% | ~97% |
| Logistic Regression | ~95% | ~94% | ~96% | ~95% |
| Gradient Boosting | ~96% | ~95% | ~97% | ~96% |

## Tech Stack

| Tool | Purpose |
|------|---------|
| Python 3 | Core language |
| Scikit-learn | ML models and evaluation |
| NumPy / Pandas | Data manipulation |
| Joblib | Model serialization |
| Jupyter Notebook | Interactive development |
| Argparse | CLI configuration |

## Getting Started

```bash
git clone https://github.com/sanikacentric/MLOPs_email_phishing.git
cd MLOPs_email_phishing
pip install scikit-learn numpy pandas joblib jupyter
jupyter notebook
```

## License

Open source — for educational and cybersecurity research purposes.
