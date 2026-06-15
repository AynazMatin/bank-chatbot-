"""Loan installment calculation utilities."""

import re
from typing import Any

from preprocessing import normalize_persian

AMOUNT_PATTERNS = [
    (r"(\d+(?:\.\d+)?)\s*میلیارد", 1_000_000_000),
    (r"(\d+(?:\.\d+)?)\s*میلیون", 1_000_000),
    (r"(\d+(?:\.\d+)?)\s*هزار", 1_000),
    (r"(\d+(?:\.\d+)?)\s*تومان", 1),
    (r"(\d+(?:\.\d+)?)", 1),
]

RATE_PATTERN = re.compile(
    r"(\d+(?:\.\d+)?)\s*(?:درصد|%)",
    re.IGNORECASE,
)
MONTHS_PATTERN = re.compile(
    r"(\d+)\s*(?:ماه|ماهه|ماهه‌ای|ماههای|ماه‌های)",
    re.IGNORECASE,
)
PLAIN_NUMBER_PATTERN = re.compile(r"(\d+(?:\.\d+)?)")


def extract_amount(text: str) -> float | None:
    """Extract loan principal amount from Persian text."""
    text = normalize_persian(text)
    for pattern, multiplier in AMOUNT_PATTERNS:
        match = re.search(pattern, text, re.IGNORECASE)
        if match:
            value = float(match.group(1))
            if multiplier == 1 and value < 1000 and "تومان" not in text:
                if "میلیون" not in text and "میلیارد" not in text and "هزار" not in text:
                    continue
            return value * multiplier
    return None


def extract_rate(text: str) -> float | None:
    """Extract annual interest rate from text."""
    text = normalize_persian(text)
    match = RATE_PATTERN.search(text)
    if match:
        return float(match.group(1))
    return None


def extract_months(text: str) -> int | None:
    """Extract loan duration in months from text."""
    text = normalize_persian(text)
    match = MONTHS_PATTERN.search(text)
    if match:
        return int(match.group(1))
    return None


def extract_loan_slots(text: str) -> dict[str, Any]:
    """Extract all available loan slots from a message."""
    return {
        "principal": extract_amount(text),
        "rate": extract_rate(text),
        "months": extract_months(text),
    }


def get_missing_slot(slots: dict[str, Any]) -> str | None:
    """Return the name of the first missing slot."""
    if not slots.get("principal"):
        return "principal"
    if not slots.get("rate"):
        return "rate"
    if not slots.get("months"):
        return "months"
    return None


def get_slot_question(slot: str) -> str:
    """Return the question to ask for a missing slot."""
    questions = {
        "principal": "لطفاً مبلغ وام را به تومان یا میلیون وارد کنید (مثال: 100 میلیون).",
        "rate": "لطفاً نرخ سود سالانه را به درصد وارد کنید (مثال: 18 درصد).",
        "months": "لطفاً تعداد ماه‌های بازپرداخت را وارد کنید (مثال: 24 ماه).",
    }
    return questions.get(slot, "لطفاً اطلاعات بیشتری وارد کنید.")


def parse_slot_value(slot: str, text: str) -> float | int | None:
    """Parse user input for a specific slot."""
    if slot == "principal":
        return extract_amount(text)
    if slot == "rate":
        return extract_rate(text)
    if slot == "months":
        months = extract_months(text)
        if months is not None:
            return months
        match = PLAIN_NUMBER_PATTERN.search(normalize_persian(text))
        if match:
            return int(float(match.group(1)))
    return None


def calculate_loan(principal: float, rate: float, months: int) -> dict[str, Any]:
    """Calculate monthly installment using standard amortization formula."""
    principal = float(principal)
    rate = float(rate)
    months = int(months)

    if principal <= 0 or rate < 0 or months <= 0:
        raise ValueError("مقادیر وام نامعتبر است.")

    monthly_rate = rate / 12 / 100
    if monthly_rate == 0:
        monthly_payment = principal / months
    else:
        factor = (1 + monthly_rate) ** months
        monthly_payment = principal * (monthly_rate * factor) / (factor - 1)

    total_payment = monthly_payment * months
    total_interest = total_payment - principal

    return {
        "monthly_payment": round(monthly_payment),
        "total_payment": round(total_payment),
        "total_interest": round(total_interest),
        "principal": round(principal),
        "rate": rate,
        "months": months,
    }


def format_loan_response(result: dict[str, Any]) -> str:
    """Format loan calculation result for chatbot response."""
    return (
        f"نتیجه محاسبه تقریبی اقساط وام:\n"
        f"- مبلغ وام: {result['principal']:,} تومان\n"
        f"- نرخ سود سالانه: {result['rate']}%\n"
        f"- مدت بازپرداخت: {result['months']} ماه\n"
        f"- قسط ماهانه تقریبی: {result['monthly_payment']:,} تومان\n"
        f"- کل بازپرداخت: {result['total_payment']:,} تومان\n"
        f"- کل سود پرداختی: {result['total_interest']:,} تومان\n\n"
        "توجه: این محاسبه تقریبی است و برای شرایط دقیق با بانک سامان تماس بگیرید."
    )
