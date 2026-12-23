import glob
import os
import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.svm import LinearSVC
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix


def main():
    os.makedirs("processed/split", exist_ok=True)
    os.makedirs("processed/tfidf", exist_ok=True)

    # loading all 10 excel files from the datasets folder
    excel_files = sorted(glob.glob(os.path.join("datasets", "*", "*.xlsx")))
    print(f"Found {len(excel_files)} Excel files.")

    # reading and combining all files together
    dataframes = []
    for file_path in excel_files:
        df = pd.read_excel(file_path)
        if "Annotated Label" in df.columns:
            df = df.rename(columns={"Annotated Label": "Label"})
        df["Source File"] = file_path
        dataframes.append(df)

    combined_df = pd.concat(dataframes, ignore_index=True)

    # dropping blank rows and fixing any weird label text
    combined_df = combined_df.dropna(subset=["Feedback", "Label"]).copy()
    combined_df["Feedback"] = combined_df["Feedback"].astype(str).str.strip()
    combined_df = combined_df[combined_df["Feedback"] != ""]
    combined_df["Label"] = (
        combined_df["Label"]
        .astype(str)
        .str.strip()
        .replace({"Neu/Neg": "Neg", "Nue": "Neu"})
    )

    print(f"Combined dataset shape: {combined_df.shape}")
    print("Label distribution:")
    print(combined_df["Label"].value_counts())

    combined_path = os.path.join("processed", "combined_dataset.xlsx")
    combined_df.to_excel(combined_path, index=False)
    print(f"\nSaved {combined_path}")

    # splitting data 90:10 for train and test (don't touch this)
    train_df, test_df = train_test_split(
        combined_df,
        test_size=0.10,
        random_state=42,
        stratify=combined_df["Label"],
    )

    train_df.to_excel(os.path.join("processed", "split", "train_data.xlsx"), index=False)
    test_df.to_excel(os.path.join("processed", "split", "test_data.xlsx"), index=False)
    print(f"Train size: {len(train_df)}, Test size: {len(test_df)}")

    # converting text into tfidf features (fitting only on train data)
    vectorizer = TfidfVectorizer(
        sublinear_tf=True,
        min_df=2,
        max_features=3000,
        ngram_range=(1, 2),
    )
    X_train_tfidf = vectorizer.fit_transform(train_df["Feedback"])
    X_test_tfidf = vectorizer.transform(test_df["Feedback"])

    feature_names = vectorizer.get_feature_names_out()

    # saving X and Y files for both train and test
    X_train_df = pd.DataFrame(X_train_tfidf.toarray(), columns=feature_names)
    X_test_df = pd.DataFrame(X_test_tfidf.toarray(), columns=feature_names)
    Y_train_df = pd.DataFrame({"Label": train_df["Label"].values})
    Y_test_df = pd.DataFrame({"Label": test_df["Label"].values})

    X_train_df.to_csv(os.path.join("processed", "tfidf", "X_train.csv"), index=False)
    X_test_df.to_csv(os.path.join("processed", "tfidf", "X_test.csv"), index=False)
    Y_train_df.to_csv(os.path.join("processed", "tfidf", "Y_train.csv"), index=False)
    Y_test_df.to_csv(os.path.join("processed", "tfidf", "Y_test.csv"), index=False)
    print("Saved X_train.csv, X_test.csv, Y_train.csv, Y_test.csv in processed/tfidf/")

    # training the svm model and checking accuracy on test set
    svm_model = LinearSVC(C=0.3, random_state=42)
    svm_model.fit(X_train_tfidf, Y_train_df["Label"])

    y_pred = svm_model.predict(X_test_tfidf)
    acc = accuracy_score(Y_test_df["Label"], y_pred)

    print(f"\nSVM Test Accuracy: {acc:.4f}")
    print("\nClassification Report:")
    print(classification_report(Y_test_df["Label"], y_pred, zero_division=0))
    print("Confusion Matrix (Neg, Neu, Pos):")
    print(confusion_matrix(Y_test_df["Label"], y_pred, labels=["Neg", "Neu", "Pos"]))


if __name__ == "__main__":
    main()
