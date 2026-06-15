"""Streamlit UI for Bank Saman intelligent banking chatbot."""

import json
from datetime import datetime
from pathlib import Path

import streamlit as st

from chatbot_engine import ChatbotEngine
from evaluation import format_metrics_summary, run_security_scenarios
from security import append_log_entry, is_encryption_enabled, validate_input

try:
    from streamlit_folium import st_folium

    FOLIUM_UI_AVAILABLE = True
except ImportError:
    FOLIUM_UI_AVAILABLE = False

BASE_DIR = Path(__file__).resolve().parent
MODELS_DIR = BASE_DIR / "models"
METRICS_PATH = MODELS_DIR / "metrics.json"
FEEDBACK_PATH = BASE_DIR / "logs" / "user_feedback.json"

QUICK_START_QUESTIONS = [
    "سلام",
    "موجودی حسابم چقدره؟",
    "نزدیک‌ترین شعبه کجاست؟",
    "قسط وام ۵۰ میلیون چقدر میشه؟",
    "چطور کارت بانکی بگیرم؟",
]


def inject_custom_css():
    """Inject blue-themed chatbot styling."""
    st.markdown(
        """
        <style>
        @import url('https://fonts.googleapis.com/css2?family=Vazirmatn:wght@400;500;600;700&display=swap');

        html, body, [class*="css"] {
            font-family: 'Vazirmatn', Tahoma, sans-serif;
        }

        .stApp {
            background: linear-gradient(160deg, #e8f4fc 0%, #f0f7ff 45%, #dceefb 100%);
        }

        .main-header {
            background: linear-gradient(135deg, #0d47a1 0%, #1565c0 50%, #1976d2 100%);
            color: white;
            padding: 1.5rem 2rem;
            border-radius: 16px;
            margin-bottom: 1rem;
            box-shadow: 0 4px 20px rgba(13, 71, 161, 0.25);
        }
        .main-header h1 {
            color: white !important;
            font-size: 1.4rem !important;
            margin: 0 !important;
        }
        .main-header p {
            color: #bbdefb !important;
            margin: 0.4rem 0 0 0 !important;
            font-size: 0.95rem;
        }

        .warning-banner {
            background: #fff8e1;
            border-right: 4px solid #ffa000;
            padding: 0.75rem 1rem;
            border-radius: 8px;
            margin-bottom: 1rem;
            color: #5d4037;
            font-size: 0.9rem;
        }

        .chat-panel {
            background: white;
            border-radius: 16px;
            padding: 1rem;
            box-shadow: 0 2px 16px rgba(21, 101, 192, 0.1);
            border: 1px solid #bbdefb;
            min-height: 420px;
        }

        .bot-avatar {
            width: 36px;
            height: 36px;
            background: linear-gradient(135deg, #1565c0, #0d47a1);
            border-radius: 50%;
            display: flex;
            align-items: center;
            justify-content: center;
            color: white;
            font-weight: bold;
            font-size: 14px;
            flex-shrink: 0;
        }

        .user-avatar {
            width: 36px;
            height: 36px;
            background: linear-gradient(135deg, #42a5f5, #1e88e5);
            border-radius: 50%;
            display: flex;
            align-items: center;
            justify-content: center;
            color: white;
            font-weight: bold;
            font-size: 14px;
            flex-shrink: 0;
        }

        .msg-row {
            display: flex;
            gap: 10px;
            margin-bottom: 14px;
            align-items: flex-start;
        }
        .msg-row.user {
            flex-direction: row-reverse;
        }

        .bubble-bot {
            background: #e3f2fd;
            color: #0d47a1;
            padding: 12px 16px;
            border-radius: 16px 16px 16px 4px;
            max-width: 85%;
            line-height: 1.7;
            border: 1px solid #90caf9;
            white-space: pre-wrap;
            font-size: 0.95rem;
        }
        .bubble-user {
            background: linear-gradient(135deg, #1565c0, #0d47a1);
            color: white;
            padding: 12px 16px;
            border-radius: 16px 16px 4px 16px;
            max-width: 85%;
            line-height: 1.7;
            white-space: pre-wrap;
            font-size: 0.95rem;
        }

        .sidebar-card {
            background: white;
            border-radius: 12px;
            padding: 1rem;
            margin-bottom: 0.75rem;
            border: 1px solid #bbdefb;
            box-shadow: 0 1px 8px rgba(21, 101, 192, 0.08);
        }
        .sidebar-card h4 {
            color: #0d47a1;
            margin: 0 0 0.5rem 0;
            font-size: 0.95rem;
        }

        .confidence-bar-wrap {
            background: #e3f2fd;
            border-radius: 8px;
            height: 8px;
            margin: 4px 0 8px 0;
            overflow: hidden;
        }
        .confidence-bar {
            height: 100%;
            background: linear-gradient(90deg, #42a5f5, #0d47a1);
            border-radius: 8px;
            transition: width 0.3s;
        }

        .intent-label {
            font-size: 0.85rem;
            color: #546e7a;
            margin-bottom: 2px;
        }
        .intent-value {
            font-size: 0.9rem;
            color: #0d47a1;
            font-weight: 600;
            margin-bottom: 8px;
        }

        .suggestion-chip button {
            background: #e3f2fd !important;
            color: #0d47a1 !important;
            border: 1px solid #90caf9 !important;
            border-radius: 20px !important;
            font-size: 0.85rem !important;
            margin: 4px 0 !important;
        }
        .suggestion-chip button:hover {
            background: #bbdefb !important;
            border-color: #1565c0 !important;
        }

        div[data-testid="stSidebar"] {
            background: linear-gradient(180deg, #f5faff 0%, #e8f4fc 100%);
        }
        div[data-testid="stSidebar"] .sidebar-card {
            background: white;
        }

        .stChatInput textarea {
            border: 2px solid #90caf9 !important;
            border-radius: 24px !important;
        }
        .stChatInput textarea:focus {
            border-color: #1565c0 !important;
            box-shadow: 0 0 0 2px rgba(21, 101, 192, 0.15) !important;
        }

        #MainMenu {visibility: hidden;}
        footer {visibility: hidden;}
        </style>
        """,
        unsafe_allow_html=True,
    )


def init_session_state():
    """Initialize Streamlit session state."""
    if "engine" not in st.session_state:
        st.session_state.engine = ChatbotEngine()
    if "conv_state" not in st.session_state:
        st.session_state.conv_state = st.session_state.engine.get_initial_state()
    if "messages" not in st.session_state:
        st.session_state.messages = []
    if "last_intent" not in st.session_state:
        st.session_state.last_intent = "-"
    if "last_main_intent" not in st.session_state:
        st.session_state.last_main_intent = "-"
    if "last_sub_intent" not in st.session_state:
        st.session_state.last_sub_intent = "-"
    if "last_confidence" not in st.session_state:
        st.session_state.last_confidence = 0.0
    if "last_main_confidence" not in st.session_state:
        st.session_state.last_main_confidence = 0.0
    if "last_sub_confidence" not in st.session_state:
        st.session_state.last_sub_confidence = 0.0
    if "branch_map" not in st.session_state:
        st.session_state.branch_map = None
    if "needs_password" not in st.session_state:
        st.session_state.needs_password = False
    if "suggested_questions" not in st.session_state:
        st.session_state.suggested_questions = []
    if "low_confidence" not in st.session_state:
        st.session_state.low_confidence = False


def load_metrics() -> dict | None:
    """Load saved model metrics."""
    if METRICS_PATH.exists():
        with open(METRICS_PATH, encoding="utf-8") as f:
            return json.load(f)
    return None


def save_feedback(rating: int, comment: str):
    """Save user satisfaction feedback."""
    feedback_path = FEEDBACK_PATH
    feedback_path.parent.mkdir(parents=True, exist_ok=True)

    entries = []
    if feedback_path.exists():
        try:
            with open(feedback_path, encoding="utf-8") as f:
                entries = json.load(f)
        except json.JSONDecodeError:
            entries = []

    entries.append({
        "rating": rating,
        "comment": comment,
        "timestamp": datetime.now().isoformat(),
    })
    with open(feedback_path, "w", encoding="utf-8") as f:
        json.dump(entries, f, ensure_ascii=False, indent=2)


def render_confidence_bar(label: str, value: float):
    """Render a labeled confidence progress bar."""
    pct = min(max(value * 100, 0), 100)
    st.markdown(f'<div class="intent-label">{label}</div>', unsafe_allow_html=True)
    st.markdown(
        f'<div class="confidence-bar-wrap"><div class="confidence-bar" style="width:{pct}%"></div></div>'
        f'<div class="intent-value">{pct:.1f}%</div>',
        unsafe_allow_html=True,
    )


def _escape_html(text: str) -> str:
    return (
        text.replace("&", "&amp;")
        .replace("<", "&lt;")
        .replace(">", "&gt;")
        .replace("\n", "<br>")
    )


def render_chat_message(role: str, content: str):
    """Render a styled chat bubble."""
    safe = _escape_html(content)
    if role == "assistant":
        st.markdown(
            f'<div class="msg-row"><div class="bot-avatar">س</div>'
            f'<div class="bubble-bot">{safe}</div></div>',
            unsafe_allow_html=True,
        )
    else:
        st.markdown(
            f'<div class="msg-row user"><div class="user-avatar">ش</div>'
            f'<div class="bubble-user">{safe}</div></div>',
            unsafe_allow_html=True,
        )


def process_user_input(user_text: str, password: str | None = None):
    """Process user message through chatbot engine."""
    if password is None:
        sanitized, valid = validate_input(user_text)
        if not valid:
            st.warning("ورودی نامعتبر است. لطفاً پیام خود را اصلاح کنید.")
            return
        st.session_state.messages.append({"role": "user", "content": sanitized})
        message_for_engine = sanitized
    else:
        message_for_engine = ""
        st.session_state.messages.append({"role": "user", "content": "••••••••"})

    result = st.session_state.engine.process_message(
        message_for_engine,
        st.session_state.conv_state,
        password=password,
    )

    st.session_state.messages.append({"role": "assistant", "content": result["response"]})
    st.session_state.last_intent = result.get("intent", "-")
    st.session_state.last_main_intent = result.get("main_intent", "-")
    st.session_state.last_sub_intent = result.get("sub_intent", "-")
    st.session_state.last_confidence = result.get("confidence", 0.0)
    st.session_state.last_main_confidence = result.get("main_intent_confidence", 0.0)
    st.session_state.last_sub_confidence = result.get("sub_intent_confidence", 0.0)
    st.session_state.needs_password = result.get("needs_password_input", False)
    st.session_state.suggested_questions = result.get("suggested_questions", [])
    st.session_state.low_confidence = result.get("low_confidence", False)

    map_data = result.get("map_data")
    if map_data and map_data.get("folium_map") is not None:
        st.session_state.branch_map = map_data["folium_map"]
    elif result.get("state") == "idle":
        st.session_state.branch_map = None

    append_log_entry({
        "user_message": "[password]" if password else message_for_engine,
        "bot_response": result["response"][:200],
        "intent": result.get("intent"),
        "main_intent": result.get("main_intent"),
        "sub_intent": result.get("sub_intent"),
        "confidence": result.get("confidence"),
        "state": result.get("state"),
    })


def render_suggestion_buttons(questions: list[str], key_prefix: str = "sug"):
    """Render clickable suggested question buttons."""
    if not questions:
        return
    st.markdown("**سوالات پیشنهادی:**")
    for i, q in enumerate(questions[:3]):
        if st.button(q, key=f"{key_prefix}_{i}", use_container_width=True):
            process_user_input(q)
            st.rerun()


def main():
    st.set_page_config(
        page_title="چت‌بات بانک سامان",
        page_icon="🏦",
        layout="wide",
        initial_sidebar_state="expanded",
    )

    inject_custom_css()
    init_session_state()

    st.markdown(
        """
        <div class="main-header">
            <h1>چت‌بات هوشمند بانکی بانک سامان</h1>
            <p>نسخه دانشگاهی — مبتنی بر یادگیری ماشین و امنیت مکالمه</p>
        </div>
        """,
        unsafe_allow_html=True,
    )

    st.markdown(
        '<div class="warning-banner">'
        "⚠️ این پروژه صرفاً دانشگاهی است و هیچ عملیات واقعی بانکی انجام نمی‌دهد. "
        "داده‌های تراکنش ساختگی هستند."
        "</div>",
        unsafe_allow_html=True,
    )

    if not is_encryption_enabled():
        st.info("رمزنگاری لاگ‌ها غیرفعال است (کتابخانه cryptography نصب نیست).")

    col_chat, col_side = st.columns([2.2, 1])

    with col_chat:
        st.markdown('<div class="chat-panel">', unsafe_allow_html=True)

        if not st.session_state.messages:
            st.markdown(
                '<div class="msg-row">'
                '<div class="bot-avatar">س</div>'
                '<div class="bubble-bot">سلام! من دستیار بانک سامان هستم. '
                "می‌توانم درباره حساب، کارت، وام، شعبه نزدیک و سایر خدمات راهنمایی‌تان کنم. "
                "یک سوال بپرسید یا از دکمه‌های زیر استفاده کنید.</div></div>",
                unsafe_allow_html=True,
            )

        for msg in st.session_state.messages:
            render_chat_message(msg["role"], msg["content"])

        st.markdown("</div>", unsafe_allow_html=True)

        if st.session_state.suggested_questions and (
            st.session_state.low_confidence
            or st.session_state.last_intent == "fallback"
        ):
            st.markdown("---")
            render_suggestion_buttons(
                st.session_state.suggested_questions,
                key_prefix="low_conf",
            )

        if st.session_state.branch_map is not None and FOLIUM_UI_AVAILABLE:
            st.markdown("##### 📍 نزدیک‌ترین شعبه (OpenStreetMap)")
            st_folium(st.session_state.branch_map, width=700, height=380)
        elif st.session_state.branch_map is not None:
            st.info("برای نمایش نقشه، پکیج streamlit-folium را نصب کنید.")

        st.markdown("**شروع سریع:**")
        qcols = st.columns(len(QUICK_START_QUESTIONS))
        for i, q in enumerate(QUICK_START_QUESTIONS):
            with qcols[i]:
                if st.button(q, key=f"quick_{i}", use_container_width=True):
                    process_user_input(q)
                    st.rerun()

        if st.session_state.needs_password:
            password = st.text_input("رمز عبور", type="password", key="password_input")
            if st.button("ارسال رمز", key="send_password", type="primary") and password:
                process_user_input("", password=password)
                st.session_state.needs_password = False
                st.rerun()
        else:
            user_input = st.chat_input("پیام خود را بنویسید...")
            if user_input:
                process_user_input(user_input)
                st.rerun()

    with col_side:
        st.markdown(
            '<div class="sidebar-card"><h4>🎯 وضعیت تشخیص نیت</h4></div>',
            unsafe_allow_html=True,
        )

        st.markdown('<div class="sidebar-card">', unsafe_allow_html=True)
        st.markdown('<div class="intent-label">Intent (نیت اصلی)</div>', unsafe_allow_html=True)
        st.markdown(
            f'<div class="intent-value">{st.session_state.last_main_intent}</div>',
            unsafe_allow_html=True,
        )
        render_confidence_bar("اطمینان Intent", st.session_state.last_main_confidence)

        st.markdown('<div class="intent-label">Sub-intent (زیرنیت)</div>', unsafe_allow_html=True)
        st.markdown(
            f'<div class="intent-value">{st.session_state.last_sub_intent}</div>',
            unsafe_allow_html=True,
        )
        render_confidence_bar("اطمینان Sub-intent", st.session_state.last_sub_confidence)

        st.markdown(
            f'<div class="intent-label">برچسب کامل</div>'
            f'<div class="intent-value" style="font-size:0.8rem">{st.session_state.last_intent}</div>',
            unsafe_allow_html=True,
        )
        st.markdown("</div>", unsafe_allow_html=True)

        st.markdown('<div class="sidebar-card">', unsafe_allow_html=True)
        st.markdown('<h4>⚙️ وضعیت مکالمه</h4>', unsafe_allow_html=True)
        state_label = st.session_state.conv_state.get("state", "idle")
        state_fa = {
            "idle": "آماده",
            "awaiting_account": "منتظر شماره حساب",
            "awaiting_password": "منتظر رمز عبور",
            "awaiting_location": "منتظر موقعیت",
        }.get(state_label, state_label)
        st.write(f"**وضعیت:** {state_fa}")
        if st.session_state.low_confidence:
            st.warning("اطمینان مدل پایین — سوالات پیشنهادی را ببینید.")
        st.markdown("</div>", unsafe_allow_html=True)

        st.markdown('<div class="sidebar-card">', unsafe_allow_html=True)
        st.markdown('<h4>⭐ رضایت شما</h4>', unsafe_allow_html=True)
        rating = st.slider("امتیاز (۱ تا ۵)", 1, 5, 3, label_visibility="collapsed")
        comment = st.text_area("نظر", placeholder="نظر کوتاه...", label_visibility="collapsed")
        if st.button("ثبت نظر", use_container_width=True):
            save_feedback(rating, comment)
            st.success("متشکریم!")
        st.markdown("</div>", unsafe_allow_html=True)

        with st.expander("📊 نتایج مدل"):
            metrics = load_metrics()
            if metrics:
                st.text(format_metrics_summary(metrics))
            else:
                st.info("ابتدا `python train_model.py` را اجرا کنید.")

        with st.expander("🔒 تست امنیتی"):
            if st.button("اجرای سناریوها", use_container_width=True):
                engine = st.session_state.engine
                scenarios = run_security_scenarios(engine.transactions_df, engine)
                for s in scenarios:
                    icon = "✅" if s["passed"] else "❌"
                    st.write(f"{icon} {s['description']}")

        if st.button("🗑️ پاک کردن گفتگو", use_container_width=True, type="secondary"):
            st.session_state.messages = []
            st.session_state.conv_state = st.session_state.engine.get_initial_state()
            st.session_state.branch_map = None
            st.session_state.needs_password = False
            st.session_state.suggested_questions = []
            st.session_state.low_confidence = False
            st.rerun()


if __name__ == "__main__":
    main()
