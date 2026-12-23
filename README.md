# Citizen Feedback Sentiment Analysis

Sentiment classification on Indian citizens' MyGov feedback across 10 public consultation datasets (`Pos`, `Neg`, `Neu`).

## Project Structure

- `datasets/` - raw labeled Excel files organized by contributor.
- `sentiment_classification.py` - combines the 10 labeled Excel files, creates a 90:10 stratified train/test split, builds TF-IDF features (`X_train`, `X_test`, `Y_train`, `Y_test`), and trains a Linear SVM classifier.
- `results.md` - summary of dataset stats, model accuracy, and parameters used.
- `processed/combined_dataset.xlsx` - cleaned and combined dataset (2,262 rows).
- `processed/split/` - `train_data.xlsx` (90%) and `test_data.xlsx` (10%).
- `processed/tfidf/` - TF-IDF feature and label CSVs (`X_train.csv`, `X_test.csv`, `Y_train.csv`, `Y_test.csv`).

## How to Run

```bash
pip install pandas openpyxl scikit-learn
python sentiment_classification.py
```

## Model Summary

- **Vectorizer:** TF-IDF (unigrams + bigrams, `sublinear_tf=True`, `min_df=2`, `max_features=3000`)
- **Classifier:** `LinearSVC(C=0.3)`
- **Test Accuracy (90:10 split):** ~80.6% on 227 test samples

## Contributors

- Dhruv Gupta - Code and Dataset
- Akshhaya Isa - Dataset
- Manisha Bhatta - Dataset
- Priya Bisht - Dataset
- Abhigyan Sinha - Dataset
