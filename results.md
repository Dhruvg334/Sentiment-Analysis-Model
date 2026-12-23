# Results

## Dataset Details
- **Total Files:** 10 Excel files
- **Total Data Rows:** 2,262
- **Train / Test Split (90:10):** 2,035 train / 227 test
- **Label Counts:**
  - Neu: 1,380
  - Pos: 702
  - Neg: 180

## Accuracy Achieved
- **Test Accuracy:** 80.62% (0.8062)

## Method Used
- Support Vector Machine (`LinearSVC`) with TF-IDF vectorization

## Parameters Used
- **Train/Test Split:** `test_size=0.10`, `random_state=42`, `stratify=Label`
- **TfidfVectorizer:** `sublinear_tf=True`, `min_df=2`, `max_features=3000`, `ngram_range=(1, 2)`
- **LinearSVC:** `C=0.3`, `random_state=42`
