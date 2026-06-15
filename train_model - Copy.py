"""Train Logistic Regression intent classifier for Bank Saman chatbot."""

import json
from pathlib import Path

import joblib
import matplotlib
import matplotlib.pyplot as plt
import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import ConfusionMatrixDisplay, classification_report
from sklearn.model_selection import train_test_split

from evaluation import evaluate_model, format_metrics_summary
from preprocessing import preprocess_text, preprocess_text_light

matplotlib.use("Agg")

BASE_DIR = Path(__file__).resolve().parent
DATA_DIR = BASE_DIR / "data"
MODELS_DIR = BASE_DIR / "models"

MAIN_DATASET = DATA_DIR / "8000.csv"
LOAN_DATASET = DATA_DIR / "clean_dataset.csv"
MODEL_PATH = MODELS_DIR / "intent_model.pkl"
VECTORIZER_PATH = MODELS_DIR / "vectorizer.pkl"
RESPONSE_MAP_PATH = MODELS_DIR / "response_map.pkl"
SAMPLE_QUESTIONS_PATH = MODELS_DIR / "sample_questions.pkl"
METRICS_PATH = MODELS_DIR / "metrics.json"
CONFUSION_MATRIX_PATH = MODELS_DIR / "confusion_matrix.png"


def load_and_merge_datasets() -> tuple[pd.DataFrame, dict[str, str], dict[str, list[str]]]:
    """Load main and loan datasets and build response map."""
    main_df = pd.read_csv(MAIN_DATASET)
    loan_df = pd.read_csv(LOAN_DATASET)

    main_df["label"] = (
        main_df["Intent"].astype(str).str.strip()
        + " - "
        + main_df["Sub-intent"].astype(str).str.strip()
    )
    main_df["text"] = main_df["TEXTS"].astype(str).str.strip()

    loan_df["label"] = loan_df["intent"].astype(str).str.strip()
    loan_df["text"] = loan_df["text"].astype(str).str.strip()

    combined = pd.concat(
        [main_df[["text", "label"]], loan_df[["text", "label"]]],
        ignore_index=True,
    )
    combined = combined.dropna(subset=["text", "label"])
    combined = combined[combined["text"].str.len() > 0]
    combined = combined.drop_duplicates(subset=["text", "label"])

    response_map: dict[str, str] = {}
    for _, row in main_df.iterrows():
        label = row["label"]
        if label not in response_map:
            response_map[label] = str(row["RESPONSE"]).strip()

    response_map["loan_installment_calculation"] = (
        "برای محاسبه اقساط وام، لطفاً مبلغ وام، نرخ سود سالانه و تعداد ماه‌های بازپرداخت را وارد کنید."
    )

    # Sample user questions per label for low-confidence suggestions
    sample_questions: dict[str, list[str]] = {}
    for label in main_df["label"].unique():
        samples = main_df[main_df["label"] == label]["text"].head(3).tolist()
        sample_questions[label] = [str(s) for s in samples]

    loan_samples = loan_df["text"].head(3).tolist()
    sample_questions["loan_installment_calculation"] = [str(s) for s in loan_samples]

    return combined, response_map, sample_questions


def load_and_merge_datasets_legacy() -> tuple[pd.DataFrame, dict[str, str]]:
    """Backward-compatible loader without sample questions."""
    combined, response_map, _ = load_and_merge_datasets()
    return combined, response_map


def train():
    """Train TF-IDF + Logistic Regression model."""
    print("در حال بارگذاری و آماده‌سازی داده‌ها...")
    df, response_map, sample_questions = load_and_merge_datasets()
    print(f"تعداد نمونه‌های آموزشی: {len(df)}")
    print(f"تعداد برچسب‌های یکتا: {df['label'].nunique()}")

    df["processed_text"] = df["text"].apply(preprocess_text)
    df["processed_light"] = df["text"].apply(preprocess_text_light)
    df = df[df["processed_text"].str.len() > 0]

    X = df["processed_text"].tolist()
    X_light = df["processed_light"].tolist()
    # Combine full + light text for richer features
    X_combined = [f"{a} {b}".strip() for a, b in zip(X, X_light)]
    y = df["label"].tolist()

    X_train, X_test, y_train, y_test = train_test_split(
        X_combined, y, test_size=0.2, random_state=42, stratify=y,
    )

    print("در حال آموزش مدل Logistic Regression...")
    vectorizer = TfidfVectorizer(
        ngram_range=(1, 3),
        max_features=20000,
        min_df=1,
        sublinear_tf=True,
    )
    X_train_vec = vectorizer.fit_transform(X_train)
    X_test_vec = vectorizer.transform(X_test)

    model = LogisticRegression(
        max_iter=2000,
        solver="lbfgs",
        C=2.0,
        class_weight="balanced",
        random_state=42,
    )
    model.fit(X_train_vec, y_train)

    y_pred = model.predict(X_test_vec)
    accuracy = (y_pred == y_test).mean()
    print(f"\nدقت کلی مدل: {accuracy:.2%}")
    print("\nClassification Report:")
    print(classification_report(y_test, y_pred, zero_division=0))

    metrics = evaluate_model(model, vectorizer, X_test, y_test)
    print("\nخلاصه ارزیابی:")
    print(format_metrics_summary(metrics))

    MODELS_DIR.mkdir(parents=True, exist_ok=True)
    joblib.dump(model, MODEL_PATH)
    joblib.dump(vectorizer, VECTORIZER_PATH)
    joblib.dump(response_map, RESPONSE_MAP_PATH)
    joblib.dump(sample_questions, SAMPLE_QUESTIONS_PATH)

    with open(METRICS_PATH, "w", encoding="utf-8") as f:
        json.dump(
            {k: v for k, v in metrics.items() if k != "classification_report"},
            f,
            ensure_ascii=False,
            indent=2,
        )

    try:
        fig, ax = plt.subplots(figsize=(20, 20))
        ConfusionMatrixDisplay.from_predictions(
            y_test, y_pred, ax=ax, xticks_rotation=90,
        )
        plt.tight_layout()
        plt.savefig(CONFUSION_MATRIX_PATH, dpi=100)
        plt.close()
        print(f"\nماتریس confusion matrix ذخیره شد: {CONFUSION_MATRIX_PATH}")
    except Exception as e:
        print(f"خطا در ذخیره confusion matrix: {e}")

    print(f"\nمدل ذخیره شد: {MODEL_PATH}")
    print(f"Vectorizer ذخیره شد: {VECTORIZER_PATH}")
    print(f"Response map ذخیره شد: {RESPONSE_MAP_PATH}")
    return model, vectorizer, metrics


if __name__ == "__main__":
    train()
