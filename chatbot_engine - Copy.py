"""Interactive conversation engine for the Bank Saman chatbot."""

from pathlib import Path
from typing import Any

import joblib
import numpy as np
import pandas as pd

from branch_finder import (
    create_branch_map,
    find_nearest_branch,
    format_branch_response,
    geocoding_available,
    load_branches,
    resolve_location,
)
from loan_calculator import (
    calculate_loan,
    extract_loan_slots,
    format_loan_response,
    get_missing_slot,
    get_slot_question,
    parse_slot_value,
)
from preprocessing import is_greeting, normalize_persian, preprocess_text, preprocess_text_light
from security import authenticate, mask_account

BASE_DIR = Path(__file__).resolve().parent
DATA_DIR = BASE_DIR / "data"
MODELS_DIR = BASE_DIR / "models"

# Pure gibberish fallback; lower = more tolerant
CONFIDENCE_THRESHOLD = 0.08
# Below this we still answer but show suggested questions
LOW_CONFIDENCE_THRESHOLD = 0.22

FALLBACK_MESSAGE = "متوجه منظورتان نشدم. لطفاً سوال خود را واضح‌تر بپرسید."

DEFAULT_SUGGESTIONS = [
    "موجودی حسابم چقدره؟",
    "نزدیک‌ترین شعبه بانک سامان کجاست؟",
    "قسط وام ۱۰۰ میلیون با سود ۱۸ درصد چقدر میشه؟",
]

RULE_INTENT_PATTERNS: list[tuple[list[str], str]] = [
    (["موجودی", "مانده حساب", "balance", "چقد پول", "چقد پول دارم"], "موجودی، گردش حساب و صورتحساب - اعلام موجودی"),
    (["گردش حساب", "تراکنش", "صورتحساب", "تاریخچه حساب", "لیست تراکنش"], "موجودی، گردش حساب و صورتحساب - گردش حساب"),
    (["نزدیکترین شعبه", "نزدیک‌ترین شعبه", "شعبه نزدیک", "شعبه کجاست", "شعبه بانک"], "شعب، خودپرداز و موقعیت‌یابی - نزدیک‌ترین شعبه"),
    (["قسط وام", "محاسبه اقساط", "اقساط وام", "قسط ماهانه", "ماهی چقدر", "قسطش چقدر"], "loan_installment_calculation"),
    (["ساعت کاری", "ساعات کاری", "ساعات کار", "کی بازه", "ساعت کار شعب"], "اطلاعات عمومی بانک و پشتیبانی - ساعت کاری شعب"),
    (["گم شدن کارت", "کارت گم", "مفقودی کارت", "کارتم گم", "کارتمو گم", "گم کردم کارت"], "کارت‌های بانکی - تعویض/صدور مجدد کارت"),
    (["شکایت", "پیگیری شکایت", "ثبت شکایت"], "مغایرت، خطا و پیگیری تراکنش - پیگیری شکایت تراکنش"),
    (["افتتاح حساب", "باز کردن حساب", "حساب جدید", "افتتاح سپرده"], "حساب‌ها و سپرده‌ها - افتتاح حساب"),
    (["کارت بگیرم", "صدور کارت", "کارت جدید", "درخواست کارت", "میخوام کارت", "گرفتن کارت"], "کارت‌های بانکی - صدور کارت"),
    (["کارت به کارت", "کارت‌به‌کارت", "کارت به کارت"], "انتقال وجه و پرداخت - کارت‌به‌کارت"),
    (["شبا", "انتقال شبا", "شماره شبا"], "انتقال وجه و پرداخت - انتقال با شبا"),
    (["پایا", "ساتنا", "انتقال وجه"], "انتقال وجه و پرداخت - پایا/ساتنا"),
    (["وام", "تسهیلات", "شرایط وام", "دریافت وام"], "تسهیلات و اعتبارات - شرایط وام"),
    (["رمز", "فراموشی رمز", "رمز عبور", "رمز کارت"], "امنیت، رمز و احراز هویت - فراموشی رمز"),
    (["موبایلت", "اپ موبایل", "موبایل بانک"], "موبایلت / موبایل‌بانک سامان - نصب و فعال‌سازی"),
    (["نت بانک", "نت‌بانک", "بانکداری اینترنتی"], "نت‌بانک و بانکداری اینترنتی - ثبت‌نام نت‌بانک"),
    (["چک", "چک صیادی", "دسته چک"], "چک و چک صیادی - ثبت چک صیادی"),
    (["atm", "خودپرداز", "عابر بانک"], "شعب، خودپرداز و موقعیت‌یابی - نزدیک‌ترین ATM/CRS"),
    (["تماس", "پشتیبانی", "مرکز تماس", "6422", "سامان ارتباط"], "اطلاعات عمومی بانک و پشتیبانی - اطلاعات تماس و مرکز سامان ارتباط"),
    (["معرفی بانک", "خدمات بانک", "بانک سامان"], "اطلاعات عمومی بانک و پشتیبانی - معرفی بانک و خدمات کلی"),
]

GREETING_RESPONSE = (
    "سلام! به چت‌بات هوشمند بانک سامان خوش آمدید. "
    "می‌توانم در زمینه افتتاح حساب، کارت بانکی، موجودی، شعبه نزدیک، "
    "محاسبه اقساط وام و سایر خدمات بانکی راهنمایی‌تان کنم."
)

LOST_CARD_EXTRA = (
    "\n\nتوجه: در صورت گم شدن کارت، فوراً کارت خود را از طریق موبایلت مسدود کنید "
    "یا با مرکز سامان ارتباط ۰۲۱-۶۴۲۲ تماس بگیرید."
)


def split_label(label: str) -> tuple[str, str]:
    """Split full label into main intent and sub-intent."""
    if " - " in label:
        parts = label.split(" - ", 1)
        return parts[0].strip(), parts[1].strip()
    if label == "loan_installment_calculation":
        return "محاسبه اقساط وام", "loan_installment_calculation"
    return label, "-"


class ChatbotEngine:
    """Multi-turn conversational chatbot engine."""

    def __init__(self):
        self.model = None
        self.vectorizer = None
        self.response_map: dict[str, str] = {}
        self.sample_questions: dict[str, list[str]] = {}
        self.transactions_df: pd.DataFrame | None = None
        self.branches_df: pd.DataFrame | None = None
        self._load_resources()

    def _load_resources(self):
        """Load model, data files and response map."""
        model_path = MODELS_DIR / "intent_model.pkl"
        vectorizer_path = MODELS_DIR / "vectorizer.pkl"
        response_map_path = MODELS_DIR / "response_map.pkl"
        sample_questions_path = MODELS_DIR / "sample_questions.pkl"

        if model_path.exists() and vectorizer_path.exists():
            self.model = joblib.load(model_path)
            self.vectorizer = joblib.load(vectorizer_path)
        if response_map_path.exists():
            self.response_map = joblib.load(response_map_path)
        if sample_questions_path.exists():
            self.sample_questions = joblib.load(sample_questions_path)

        transactions_path = DATA_DIR / "bank_transactions.csv"
        branches_path = DATA_DIR / "bank_saman_tehran_branches_dataset.csv"

        if transactions_path.exists():
            self.transactions_df = pd.read_csv(transactions_path)
        if branches_path.exists():
            self.branches_df = load_branches(str(branches_path))

    def get_initial_state(self) -> dict[str, Any]:
        """Return fresh conversation state."""
        return {
            "state": "idle",
            "pending_intent": None,
            "slots": {"principal": None, "rate": None, "months": None},
            "auth_account": None,
            "auth_intent": None,
        }

    def _vectorize_text(self, text: str) -> str:
        """Build combined feature text matching training pipeline."""
        full = preprocess_text(text)
        light = preprocess_text_light(text)
        combined = f"{full} {light}".strip()
        return combined if combined else full or light

    def predict_intent_details(self, text: str) -> dict[str, Any]:
        """Predict intent with main/sub confidence and top candidates."""
        rule_label = self._match_rule_intent(text)
        if rule_label:
            main_i, sub_i = split_label(rule_label)
            return {
                "label": rule_label,
                "main_intent": main_i,
                "sub_intent": sub_i,
                "confidence": 0.95,
                "sub_intent_confidence": 0.95,
                "main_intent_confidence": 0.95,
                "top_predictions": [{
                    "label": rule_label,
                    "main_intent": main_i,
                    "sub_intent": sub_i,
                    "confidence": 0.95,
                }],
                "suggested_questions": self._get_suggestions_for_labels([rule_label]),
            }

        if self.model is None or self.vectorizer is None:
            return self._empty_prediction()

        processed = self._vectorize_text(text)
        if not processed:
            return self._empty_prediction()

        X = self.vectorizer.transform([processed])
        proba = self.model.predict_proba(X)[0]
        classes = self.model.classes_

        top_indices = np.argsort(proba)[::-1][:5]
        top_predictions = []
        for idx in top_indices:
            label = classes[idx]
            main_i, sub_i = split_label(label)
            top_predictions.append({
                "label": label,
                "main_intent": main_i,
                "sub_intent": sub_i,
                "confidence": float(proba[idx]),
            })

        best = top_predictions[0]
        main_intent = best["main_intent"]
        main_conf = float(sum(
            proba[i] for i, c in enumerate(classes) if split_label(c)[0] == main_intent
        ))

        labels_for_suggestions = [p["label"] for p in top_predictions[:3]]
        return {
            "label": best["label"],
            "main_intent": main_intent,
            "sub_intent": best["sub_intent"],
            "confidence": best["confidence"],
            "sub_intent_confidence": best["confidence"],
            "main_intent_confidence": main_conf,
            "top_predictions": top_predictions[:3],
            "suggested_questions": self._get_suggestions_for_labels(labels_for_suggestions),
        }

    def _empty_prediction(self) -> dict[str, Any]:
        return {
            "label": "fallback",
            "main_intent": "نامشخص",
            "sub_intent": "-",
            "confidence": 0.0,
            "sub_intent_confidence": 0.0,
            "main_intent_confidence": 0.0,
            "top_predictions": [],
            "suggested_questions": DEFAULT_SUGGESTIONS,
        }

    def predict_intent(self, text: str) -> tuple[str, float]:
        """Predict intent label and confidence."""
        details = self.predict_intent_details(text)
        return details["label"], details["confidence"]

    def _get_suggestions_for_labels(self, labels: list[str]) -> list[str]:
        """Get up to 3 suggested questions from top predicted labels."""
        suggestions: list[str] = []
        for label in labels:
            samples = self.sample_questions.get(label, [])
            for q in samples:
                if q not in suggestions:
                    suggestions.append(q)
                if len(suggestions) >= 3:
                    return suggestions
        for q in DEFAULT_SUGGESTIONS:
            if q not in suggestions:
                suggestions.append(q)
            if len(suggestions) >= 3:
                break
        return suggestions[:3]

    def _match_rule_intent(self, text: str) -> str | None:
        """Match critical intents using keyword rules."""
        normalized = normalize_persian(text).lower()
        for keywords, label in RULE_INTENT_PATTERNS:
            for kw in keywords:
                if kw in normalized:
                    return label
        return None

    def get_response_for_label(self, label: str) -> str:
        """Get canned response for a label."""
        if label in self.response_map:
            return self.response_map[label]
        for key, resp in self.response_map.items():
            if label.startswith(key.split(" - ")[0]):
                return resp
        return FALLBACK_MESSAGE

    def process_message(
        self,
        user_message: str,
        state: dict[str, Any],
        password: str | None = None,
    ) -> dict[str, Any]:
        """Process user message and return bot response with metadata."""
        current_state = state.get("state", "idle")

        if current_state == "awaiting_account":
            return self._handle_account_input(user_message, state)
        if current_state == "awaiting_password":
            return self._handle_password_input(user_message, state, password)
        if current_state == "awaiting_location":
            return self._handle_location_input(user_message, state)
        if current_state.startswith("awaiting_loan_"):
            return self._handle_loan_slot_input(user_message, state)

        return self._handle_new_message(user_message, state)

    def _handle_new_message(self, user_message: str, state: dict[str, Any]) -> dict[str, Any]:
        """Handle a new message when idle."""
        if is_greeting(user_message):
            return self._build_result(
                response=GREETING_RESPONSE,
                intent="خوشامدگویی",
                main_intent="خوشامدگویی",
                sub_intent="-",
                confidence=1.0,
                sub_intent_confidence=1.0,
                main_intent_confidence=1.0,
                state=state,
                reset_state=True,
            )

        details = self.predict_intent_details(user_message)
        label = details["label"]
        confidence = details["confidence"]

        if confidence < CONFIDENCE_THRESHOLD or label == "fallback":
            response = (
                f"{FALLBACK_MESSAGE}\n\n"
                "شاید منظورتان یکی از این سوالات باشد:"
            )
            return self._build_result(
                response=response,
                intent="fallback",
                main_intent="نامشخص",
                sub_intent="-",
                confidence=confidence,
                sub_intent_confidence=details["sub_intent_confidence"],
                main_intent_confidence=details["main_intent_confidence"],
                state=state,
                reset_state=True,
                suggested_questions=details["suggested_questions"],
                low_confidence=True,
            )

        result = self._route_intent(label, confidence, user_message, state, details)

        if confidence < LOW_CONFIDENCE_THRESHOLD:
            result["low_confidence"] = True
            result["suggested_questions"] = details["suggested_questions"]
            result["response"] += (
                "\n\n---\n"
                "میزان اطمینان مدل پایین است. اگر پاسخ مناسب نبود، یکی از سوالات زیر را امتحان کنید:"
            )
        return result

    def _route_intent(
        self,
        label: str,
        confidence: float,
        user_message: str,
        state: dict[str, Any],
        details: dict[str, Any] | None = None,
    ) -> dict[str, Any]:
        """Route detected intent to appropriate handler."""
        details = details or self.predict_intent_details(user_message)
        main_i = details["main_intent"]
        sub_i = details["sub_intent"]
        main_conf = details["main_intent_confidence"]
        sub_conf = details["sub_intent_confidence"]

        if label == "loan_installment_calculation":
            return self._start_loan_flow(user_message, state, confidence, details)

        if "اعلام موجودی" in label:
            state["state"] = "awaiting_account"
            state["pending_intent"] = label
            state["auth_intent"] = "balance"
            return self._build_result(
                response="برای مشاهده موجودی، لطفاً شماره حساب خود را وارد کنید.",
                intent=label,
                main_intent=main_i,
                sub_intent=sub_i,
                confidence=confidence,
                sub_intent_confidence=sub_conf,
                main_intent_confidence=main_conf,
                state=state,
            )

        if "گردش حساب" in label or "صورتحساب" in label:
            state["state"] = "awaiting_account"
            state["pending_intent"] = label
            state["auth_intent"] = "transactions"
            return self._build_result(
                response="برای مشاهده صورتحساب و تراکنش‌ها، لطفاً شماره حساب خود را وارد کنید.",
                intent=label,
                main_intent=main_i,
                sub_intent=sub_i,
                confidence=confidence,
                sub_intent_confidence=sub_conf,
                main_intent_confidence=main_conf,
                state=state,
            )

        if "نزدیک‌ترین شعبه" in label:
            state["state"] = "awaiting_location"
            state["pending_intent"] = label
            hint = ""
            if not geocoding_available():
                hint = "\n(توجه: geocoding در دسترس نیست؛ لطفاً مختصات را وارد کنید.)"
            return self._build_result(
                response=(
                    "لطفاً موقعیت خود را به صورت آدرس در تهران یا مختصات "
                    f"(مثال: 35.7219, 51.3347) وارد کنید.{hint}"
                ),
                intent=label,
                main_intent=main_i,
                sub_intent=sub_i,
                confidence=confidence,
                sub_intent_confidence=sub_conf,
                main_intent_confidence=main_conf,
                state=state,
            )

        response = self.get_response_for_label(label)

        if "تعویض/صدور مجدد کارت" in label or "گم" in user_message.lower():
            response += LOST_CARD_EXTRA

        return self._build_result(
            response=response,
            intent=label,
            main_intent=main_i,
            sub_intent=sub_i,
            confidence=confidence,
            sub_intent_confidence=sub_conf,
            main_intent_confidence=main_conf,
            state=state,
            reset_state=True,
        )

    def _handle_account_input(self, user_message: str, state: dict[str, Any]) -> dict[str, Any]:
        """Handle account number input."""
        account = user_message.strip().replace(" ", "")
        if not account.isdigit() or len(account) < 10:
            return self._build_result(
                response="شماره حساب نامعتبر است. لطفاً شماره حساب ۱۶ رقمی را وارد کنید.",
                intent=state.get("pending_intent", "auth"),
                main_intent="احراز هویت",
                sub_intent="شماره حساب",
                confidence=1.0,
                sub_intent_confidence=1.0,
                main_intent_confidence=1.0,
                state=state,
            )

        state["auth_account"] = account
        state["state"] = "awaiting_password"
        return self._build_result(
            response="لطفاً رمز عبور خود را وارد کنید.",
            intent=state.get("pending_intent", "auth"),
            main_intent="احراز هویت",
            sub_intent="رمز عبور",
            confidence=1.0,
            sub_intent_confidence=1.0,
            main_intent_confidence=1.0,
            state=state,
            needs_password_input=True,
        )

    def _handle_password_input(
        self,
        user_message: str,
        state: dict[str, Any],
        password: str | None,
    ) -> dict[str, Any]:
        """Handle password verification."""
        pwd = password if password is not None else user_message
        account = state.get("auth_account", "")
        auth_intent = state.get("auth_intent", "balance")
        pending = state.get("pending_intent", "auth")
        main_i, sub_i = split_label(pending) if pending else ("احراز هویت", "-")

        if not authenticate(account, pwd, self.transactions_df):
            self._reset_state(state)
            return self._build_result(
                response="احراز هویت ناموفق بود. اطلاعات وارد شده صحیح نیست.",
                intent="auth_failed",
                main_intent=main_i,
                sub_intent=sub_i,
                confidence=1.0,
                sub_intent_confidence=1.0,
                main_intent_confidence=1.0,
                state=state,
                reset_state=True,
            )

        if auth_intent == "balance":
            balance = self.get_balance(account)
            masked = mask_account(account)
            response = (
                f"احراز هویت موفق.\n"
                f"موجودی تقریبی حساب {masked}: {balance:,} تومان\n\n"
                "توجه: این اطلاعات از داده‌های ساختگی پروژه دانشگاهی است."
            )
        else:
            transactions = self.get_recent_transactions(account, n=5)
            masked = mask_account(account)
            if transactions.empty:
                response = f"تراکنشی برای حساب {masked} یافت نشد."
            else:
                lines = [f"صورتحساب اخیر حساب {masked}:"]
                for _, row in transactions.iterrows():
                    lines.append(
                        f"- {row['date']}: {row['type']} | {row['amount']:,} تومان"
                    )
                lines.append("\nتوجه: این اطلاعات از داده‌های ساختگی پروژه دانشگاهی است.")
                response = "\n".join(lines)

        return self._build_result(
            response=response,
            intent=pending or "auth_success",
            main_intent=main_i,
            sub_intent=sub_i,
            confidence=1.0,
            sub_intent_confidence=1.0,
            main_intent_confidence=1.0,
            state=state,
            reset_state=True,
        )

    def _handle_location_input(self, user_message: str, state: dict[str, Any]) -> dict[str, Any]:
        """Handle location input for nearest branch."""
        pending = state.get("pending_intent", "branch")
        main_i, sub_i = split_label(pending)

        coords = resolve_location(user_message)

        if coords is None:
            msg = (
                "موقعیت شما شناسایی نشد. "
                "لطفاً مختصات را به صورت `عرض, طول` وارد کنید "
                "(مثال: 35.7219, 51.3347)."
            )
            if not geocoding_available():
                msg += "\n(سرویس تبدیل آدرس به مختصات در دسترس نیست.)"
            return self._build_result(
                response=msg,
                intent=pending,
                main_intent=main_i,
                sub_intent=sub_i,
                confidence=1.0,
                sub_intent_confidence=1.0,
                main_intent_confidence=1.0,
                state=state,
            )

        if self.branches_df is None or self.branches_df.empty:
            self._reset_state(state)
            return self._build_result(
                response="اطلاعات شعب در دسترس نیست.",
                intent="branch_error",
                main_intent=main_i,
                sub_intent=sub_i,
                confidence=1.0,
                sub_intent_confidence=1.0,
                main_intent_confidence=1.0,
                state=state,
                reset_state=True,
            )

        user_lat, user_lng = coords
        branch, distance = find_nearest_branch(user_lat, user_lng, self.branches_df)
        response = format_branch_response(branch, distance)

        branch_coords = (float(branch["lat"]), float(branch["lng"]))
        fmap = create_branch_map(
            (user_lat, user_lng),
            branch_coords,
            str(branch["branch_name"]),
        )

        result = self._build_result(
            response=response,
            intent=pending,
            main_intent=main_i,
            sub_intent=sub_i,
            confidence=1.0,
            sub_intent_confidence=1.0,
            main_intent_confidence=1.0,
            state=state,
            reset_state=True,
        )
        result["map_data"] = {
            "folium_map": fmap,
            "user_coords": (user_lat, user_lng),
            "branch_coords": branch_coords,
            "branch_name": str(branch["branch_name"]),
        }
        return result

    def _start_loan_flow(
        self,
        user_message: str,
        state: dict[str, Any],
        confidence: float,
        details: dict[str, Any] | None = None,
    ) -> dict[str, Any]:
        """Start or continue loan calculation flow."""
        details = details or self.predict_intent_details(user_message)
        slots = extract_loan_slots(user_message)
        state["slots"] = {**state.get("slots", {}), **{k: v for k, v in slots.items() if v}}

        missing = get_missing_slot(state["slots"])
        if missing:
            state["state"] = f"awaiting_loan_{missing}"
            state["pending_intent"] = "loan_installment_calculation"
            return self._build_result(
                response=get_slot_question(missing),
                intent="loan_installment_calculation",
                main_intent=details["main_intent"],
                sub_intent=details["sub_intent"],
                confidence=confidence,
                sub_intent_confidence=details["sub_intent_confidence"],
                main_intent_confidence=details["main_intent_confidence"],
                state=state,
            )

        return self._complete_loan_calculation(state, confidence, details)

    def _handle_loan_slot_input(self, user_message: str, state: dict[str, Any]) -> dict[str, Any]:
        """Handle slot-filling for loan calculation."""
        current = state.get("state", "").replace("awaiting_loan_", "")
        value = parse_slot_value(current, user_message)

        if value is None:
            return self._build_result(
                response=f"مقدار وارد شده نامعتبر است. {get_slot_question(current)}",
                intent="loan_installment_calculation",
                main_intent="محاسبه اقساط وام",
                sub_intent="loan_installment_calculation",
                confidence=1.0,
                sub_intent_confidence=1.0,
                main_intent_confidence=1.0,
                state=state,
            )

        state["slots"][current] = value
        missing = get_missing_slot(state["slots"])

        if missing:
            state["state"] = f"awaiting_loan_{missing}"
            return self._build_result(
                response=get_slot_question(missing),
                intent="loan_installment_calculation",
                main_intent="محاسبه اقساط وام",
                sub_intent="loan_installment_calculation",
                confidence=1.0,
                sub_intent_confidence=1.0,
                main_intent_confidence=1.0,
                state=state,
            )

        return self._complete_loan_calculation(state, 1.0)

    def _complete_loan_calculation(
        self,
        state: dict[str, Any],
        confidence: float,
        details: dict[str, Any] | None = None,
    ) -> dict[str, Any]:
        """Complete loan calculation with all slots filled."""
        slots = state["slots"]
        try:
            result = calculate_loan(slots["principal"], slots["rate"], slots["months"])
            response = format_loan_response(result)
        except ValueError as e:
            self._reset_state(state)
            return self._build_result(
                response=str(e),
                intent="loan_installment_calculation",
                main_intent="محاسبه اقساط وام",
                sub_intent="loan_installment_calculation",
                confidence=confidence,
                sub_intent_confidence=confidence,
                main_intent_confidence=confidence,
                state=state,
                reset_state=True,
            )

        return self._build_result(
            response=response,
            intent="loan_installment_calculation",
            main_intent="محاسبه اقساط وام",
            sub_intent="loan_installment_calculation",
            confidence=confidence,
            sub_intent_confidence=confidence,
            main_intent_confidence=confidence,
            state=state,
            reset_state=True,
        )

    def get_balance(self, account_number: str) -> int:
        """Calculate approximate balance from mock transactions."""
        if self.transactions_df is None:
            return 0

        account_number = str(account_number).strip()
        rows = self.transactions_df[
            self.transactions_df["account_number"].astype(str) == account_number
        ]
        if rows.empty:
            return 0

        balance = 0
        for _, row in rows.iterrows():
            amount = float(row["amount"])
            tx_type = str(row["type"]).lower()
            if tx_type == "deposit":
                balance += abs(amount)
            elif tx_type in ("withdraw", "transfer"):
                balance -= abs(amount)
            else:
                balance += amount
        return int(balance)

    def get_recent_transactions(self, account_number: str, n: int = 5) -> pd.DataFrame:
        """Get recent transactions for an account."""
        if self.transactions_df is None:
            return pd.DataFrame()

        account_number = str(account_number).strip()
        rows = self.transactions_df[
            self.transactions_df["account_number"].astype(str) == account_number
        ].copy()
        if rows.empty:
            return rows

        rows = rows.tail(n)
        return rows

    def _reset_state(self, state: dict[str, Any]):
        """Reset conversation state to idle."""
        state["state"] = "idle"
        state["pending_intent"] = None
        state["slots"] = {"principal": None, "rate": None, "months": None}
        state["auth_account"] = None
        state["auth_intent"] = None

    def _build_result(
        self,
        response: str,
        intent: str,
        main_intent: str,
        sub_intent: str,
        confidence: float,
        sub_intent_confidence: float,
        main_intent_confidence: float,
        state: dict[str, Any],
        reset_state: bool = False,
        needs_password_input: bool = False,
        suggested_questions: list[str] | None = None,
        low_confidence: bool = False,
    ) -> dict[str, Any]:
        """Build standardized result dict."""
        if reset_state:
            self._reset_state(state)

        return {
            "response": response,
            "intent": intent,
            "main_intent": main_intent,
            "sub_intent": sub_intent,
            "confidence": confidence,
            "sub_intent_confidence": sub_intent_confidence,
            "main_intent_confidence": main_intent_confidence,
            "state": state.get("state", "idle"),
            "map_data": None,
            "needs_password_input": needs_password_input,
            "suggested_questions": suggested_questions or [],
            "low_confidence": low_confidence,
            "top_predictions": [],
        }
