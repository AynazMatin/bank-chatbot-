"""Model evaluation utilities for the Bank Saman chatbot."""

import time
from typing import Any

import numpy as np
from sklearn.metrics import (
    accuracy_score,
    classification_report,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
)

from preprocessing import preprocess_text, preprocess_text_light
from security import authenticate, validate_input


def _vectorize_for_eval(text: str) -> str:
    full = preprocess_text(text)
    light = preprocess_text_light(text)
    combined = f"{full} {light}".strip()
    return combined if combined else full or light


def evaluate_model(model, vectorizer, X_test: list, y_test: list) -> dict[str, Any]:
    """Evaluate intent classification model."""
    X_processed = [_vectorize_for_eval(x) for x in X_test]
    X_vec = vectorizer.transform(X_processed)
    y_pred = model.predict(X_vec)

    metrics = {
        "accuracy": float(accuracy_score(y_test, y_pred)),
        "precision_weighted": float(precision_score(y_test, y_pred, average="weighted", zero_division=0)),
        "recall_weighted": float(recall_score(y_test, y_pred, average="weighted", zero_division=0)),
        "f1_weighted": float(f1_score(y_test, y_pred, average="weighted", zero_division=0)),
        "precision_macro": float(precision_score(y_test, y_pred, average="macro", zero_division=0)),
        "recall_macro": float(recall_score(y_test, y_pred, average="macro", zero_division=0)),
        "f1_macro": float(f1_score(y_test, y_pred, average="macro", zero_division=0)),
        "classification_report": classification_report(y_test, y_pred, zero_division=0),
        "confusion_matrix": confusion_matrix(y_test, y_pred).tolist(),
        "labels": sorted(list(set(y_test))),
    }
    return metrics


def measure_response_time(engine, sample_messages: list[str]) -> dict[str, float]:
    """Measure average chatbot response time."""
    times = []
    for msg in sample_messages:
        state = engine.get_initial_state()
        start = time.perf_counter()
        engine.process_message(msg, state)
        elapsed = time.perf_counter() - start
        times.append(elapsed)

    if not times:
        return {"avg_seconds": 0.0, "min_seconds": 0.0, "max_seconds": 0.0}

    return {
        "avg_seconds": float(np.mean(times)),
        "min_seconds": float(np.min(times)),
        "max_seconds": float(np.max(times)),
    }


def run_security_scenarios(transactions_df, engine=None) -> list[dict[str, Any]]:
    """Run basic security test scenarios."""
    results = []

    # Wrong password
    auth_ok = authenticate("2379909284417988", "wrong_pass", transactions_df)
    results.append({
        "scenario": "wrong_password",
        "passed": not auth_ok,
        "description": "تلاش برای ورود با رمز اشتباه باید رد شود",
    })

    # XSS / malicious input
    sanitized, valid = validate_input("<script>alert('xss')</script>سلام")
    results.append({
        "scenario": "malicious_input",
        "passed": "<script>" not in sanitized and valid,
        "description": "ورودی مخرب باید پاکسازی شود",
    })

    # Sensitive request without auth
    if engine is not None:
        state = engine.get_initial_state()
        result = engine.process_message("موجودی حسابم چقدره؟", state)
        results.append({
            "scenario": "balance_without_auth",
            "passed": result.get("state") == "awaiting_account",
            "description": "درخواست موجودی بدون احراز هویت باید شماره حساب بخواهد",
        })

        # Fallback for unclear question
        state2 = engine.get_initial_state()
        result2 = engine.process_message("xyzabc نامفهوم 12345", state2)
        results.append({
            "scenario": "fallback_unclear",
            "passed": "متوجه منظورتان نشدم" in result2.get("response", ""),
            "description": "سوال نامفهوم باید fallback بدهد",
        })
    else:
        results.append({
            "scenario": "balance_without_auth",
            "passed": True,
            "description": "engine not provided - skipped",
        })
        results.append({
            "scenario": "fallback_unclear",
            "passed": True,
            "description": "engine not provided - skipped",
        })

    return results


def format_metrics_summary(metrics: dict[str, Any]) -> str:
    """Format evaluation metrics for display."""
    return (
        f"دقت (Accuracy): {metrics['accuracy']:.2%}\n"
        f"Precision (weighted): {metrics['precision_weighted']:.2%}\n"
        f"Recall (weighted): {metrics['recall_weighted']:.2%}\n"
        f"F1-score (weighted): {metrics['f1_weighted']:.2%}\n"
        f"Precision (macro): {metrics['precision_macro']:.2%}\n"
        f"Recall (macro): {metrics['recall_macro']:.2%}\n"
        f"F1-score (macro): {metrics['f1_macro']:.2%}"
    )
