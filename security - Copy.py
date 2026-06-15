"""Security and privacy utilities for the Bank Saman chatbot."""

import json
import os
import re
from datetime import datetime, timedelta
from pathlib import Path

try:
    from cryptography.fernet import Fernet, InvalidToken

    CRYPTO_AVAILABLE = True
except ImportError:
    CRYPTO_AVAILABLE = False
    Fernet = None
    InvalidToken = Exception

BASE_DIR = Path(__file__).resolve().parent
LOGS_DIR = BASE_DIR / "logs"
KEY_FILE = LOGS_DIR / ".encryption_key"
DEFAULT_LOG_FILE = LOGS_DIR / "encrypted_chat_logs.json"

SCRIPT_TAG_PATTERN = re.compile(r"<script.*?>.*?</script>", re.IGNORECASE | re.DOTALL)
CONTROL_CHARS_PATTERN = re.compile(r"[\x00-\x08\x0b\x0c\x0e-\x1f\x7f]")


def validate_input(text: str, max_len: int = 500) -> tuple[str, bool]:
    """
    Validate and sanitize user input.
    Returns (sanitized_text, is_valid).
    """
    if text is None:
        return "", False

    text = str(text).strip()
    if not text:
        return "", False

    if len(text) > max_len:
        text = text[:max_len]

    text = SCRIPT_TAG_PATTERN.sub("", text)
    text = CONTROL_CHARS_PATTERN.sub("", text)
    text = re.sub(r"[<>\"'`;\\]", "", text)
    text = re.sub(r"\s+", " ", text).strip()

    if not text:
        return "", False

    return text, True


def mask_account(account: str) -> str:
    """Mask account number for display."""
    account = str(account).strip()
    if len(account) <= 8:
        return "*" * len(account)
    return account[:4] + "*" * (len(account) - 8) + account[-4:]


def mask_sensitive_in_log(entry: dict) -> dict:
    """Remove or mask sensitive fields before logging."""
    safe = dict(entry)
    safe.pop("password", None)
    safe.pop("PASS", None)

    if "user_message" in safe and safe["user_message"]:
        msg = str(safe["user_message"])
        if msg.isdigit() and len(msg) >= 10:
            safe["user_message"] = mask_account(msg)

    if "account_number" in safe and safe["account_number"]:
        safe["account_number"] = mask_account(safe["account_number"])

    return safe


def authenticate(account_number: str, password: str, transactions_df) -> bool:
    """Simple authentication against mock transaction dataset."""
    if transactions_df is None or transactions_df.empty:
        return False

    account_number = str(account_number).strip()
    password = str(password).strip()

    if not account_number or not password:
        return False

    account_rows = transactions_df[
        transactions_df["account_number"].astype(str) == account_number
    ]
    if account_rows.empty:
        return False

    stored_pass = str(account_rows.iloc[0]["PASS"]).strip()
    return stored_pass == password


def _get_or_create_key() -> bytes | None:
    """Get or create Fernet encryption key."""
    if not CRYPTO_AVAILABLE:
        return None

    LOGS_DIR.mkdir(parents=True, exist_ok=True)
    env_key = os.environ.get("BANK_SAMAN_LOG_KEY")
    if env_key:
        return env_key.encode()

    if KEY_FILE.exists():
        return KEY_FILE.read_bytes()

    key = Fernet.generate_key()
    KEY_FILE.write_bytes(key)
    return key


def encrypt_log(data: list | dict, path: Path | str | None = None) -> bool:
    """Encrypt and save chat logs. Returns True if encryption succeeded."""
    path = Path(path) if path else DEFAULT_LOG_FILE
    LOGS_DIR.mkdir(parents=True, exist_ok=True)

    payload = json.dumps(data, ensure_ascii=False, indent=2).encode("utf-8")

    if not CRYPTO_AVAILABLE:
        path.write_bytes(payload)
        return False

    key = _get_or_create_key()
    if not key:
        path.write_bytes(payload)
        return False

    fernet = Fernet(key)
    encrypted = fernet.encrypt(payload)
    path.write_bytes(encrypted)
    return True


def decrypt_log(path: Path | str | None = None) -> list:
    """Decrypt chat logs for debugging."""
    path = Path(path) if path else DEFAULT_LOG_FILE
    if not path.exists():
        return []

    raw = path.read_bytes()

    if not CRYPTO_AVAILABLE:
        try:
            return json.loads(raw.decode("utf-8"))
        except json.JSONDecodeError:
            return []

    key = _get_or_create_key()
    if not key:
        try:
            return json.loads(raw.decode("utf-8"))
        except json.JSONDecodeError:
            return []

    fernet = Fernet(key)
    try:
        decrypted = fernet.decrypt(raw)
        return json.loads(decrypted.decode("utf-8"))
    except (InvalidToken, json.JSONDecodeError):
        try:
            return json.loads(raw.decode("utf-8"))
        except json.JSONDecodeError:
            return []


def append_log_entry(entry: dict, path: Path | str | None = None) -> bool:
    """Append a single log entry with encryption."""
    path = Path(path) if path else DEFAULT_LOG_FILE
    logs = decrypt_log(path)
    if not isinstance(logs, list):
        logs = []

    safe_entry = mask_sensitive_in_log(entry)
    safe_entry["timestamp"] = datetime.now().isoformat()
    logs.append(safe_entry)

    cleanup_old_logs(path, days=7, logs=logs)
    return encrypt_log(logs, path)


def cleanup_old_logs(
    path: Path | str | None = None,
    days: int = 7,
    logs: list | None = None,
) -> list:
    """Remove log entries older than specified days."""
    path = Path(path) if path else DEFAULT_LOG_FILE
    cutoff = datetime.now() - timedelta(days=days)

    if logs is None:
        logs = decrypt_log(path)

    if not isinstance(logs, list):
        return []

    filtered = []
    for entry in logs:
        ts = entry.get("timestamp")
        if not ts:
            filtered.append(entry)
            continue
        try:
            entry_time = datetime.fromisoformat(ts)
            if entry_time >= cutoff:
                filtered.append(entry)
        except ValueError:
            filtered.append(entry)

    encrypt_log(filtered, path)
    return filtered


def is_encryption_enabled() -> bool:
    """Check if cryptography-based encryption is available."""
    return CRYPTO_AVAILABLE
