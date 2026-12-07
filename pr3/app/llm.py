import os
import time
from pathlib import Path
from dotenv import load_dotenv
from OpenAi import OpenAI, APIConnectionError, APITimeoutError, AuthenticationError, APIError

BASE_DIR = Path(__file__).resolve().parent.parent
CONTEXT_PATH = BASE_DIR / "context.md"
load_dotenv(BASE_DIR / ".env")


class LLMServiceError(Exception):
    """Виняток для контрольованих помилок при зверненні до мовної моделі."""


def load_store_rules() -> str:
    """Зчитує актуальні правила з context.md безпосередньо під час запиту."""
    if not CONTEXT_PATH.exists():
        raise LLMServiceError("Не знайдено файл правил магазину (context.md).")
    content = CONTEXT_PATH.read_text(encoding="utf-8").strip()
    if not content:
        raise LLMServiceError("Файл правил магазину (context.md) порожній.")
    return content


def get_llm_settings() -> dict:
    load_dotenv(BASE_DIR / ".env", override=True)

    base_url = os.getenv("LLM_BASE_URL", "").strip()
    api_key = os.getenv("LLM_API_KEY", "").strip()
    model = os.getenv("LLM_MODEL", "").strip()

    if not (base_url and api_key and model):
        raise LLMServiceError(
            "Неповні налаштування LLM у файлі .env (перевірте LLM_BASE_URL, LLM_API_KEY, LLM_MODEL)."
        )

    return {
        "base_url": base_url,
        "api_key": api_key,
        "model": model,
        "temperature": float(os.getenv("LLM_TEMPERATURE", "0.2")),
        "max_tokens": int(os.getenv("LLM_MAX_TOKENS", "500")),
        "timeout": float(os.getenv("LLM_TIMEOUT", "30")),
    }


def ask_support_assistant(user_question: str) -> dict:
    cfg = get_llm_settings()
    rules_text = load_store_rules()

    system_prompt = (
        "Ти — ввічливий і компетентний помічник служби підтримки інтернет-магазину.\n"
        "Відповідай на звернення клієнтів українською мовою, спираючись ВИКЛЮЧНО на "
        "правила обслуговування, наведені нижче.\n\n"
        "Вимоги до відповіді:\n"
        "1. Дотримуйся точних цифр, термінів і винятків із правил.\n"
        "2. Якщо в правилах немає інформації для відповіді на запитання клієнта, "
        "ввічливо повідом про це та запропонуй звернутися до служби підтримки в робочий час.\n"
        "3. Не вигадуй неіснуючих умов, товарів чи тарифів.\n\n"
        "=== ДОКУМЕНТ ІЗ ПРАВИЛАМИ ===\n"
        f"{rules_text}"
    )

    client = OpenAI(
        base_url=cfg["base_url"],
        api_key=cfg["api_key"],
        timeout=cfg["timeout"],
    )

    started = time.perf_counter()
    try:
        response = client.chat.completions.create(
            model=cfg["model"],
            messages=[
                {"role": "system", "content": system_prompt},
                {"role": "user", "content": user_question},
            ],
            temperature=cfg["temperature"],
            max_tokens=cfg["max_tokens"],
        )
    except AuthenticationError as exc:
        raise LLMServiceError("Помилка автентифікації API: перевірте LLM_API_KEY у .env.") from exc
    except APITimeoutError as exc:
        raise LLMServiceError(f"Перевищено час очікування ({cfg['timeout']} с) від мовної моделі.") from exc
    except APIConnectionError as exc:
        raise LLMServiceError("Не вдалося підключитися до сервера LLM. Перевірте LLM_BASE_URL або мережу.") from exc
    except APIError as exc:
        raise LLMServiceError(f"Помилка сервісу LLM: {exc.message}") from exc
    except Exception as exc:
        raise LLMServiceError(f"Непередбачена помилка під час запиту до моделі: {exc}") from exc

    elapsed = round(time.perf_counter() - started, 3)

    answer_text = ""
    if response.choices and response.choices[0].message.content:
        answer_text = response.choices[0].message.content.strip()

    if not answer_text:
        raise LLMServiceError("Модель повернула порожню відповідь.")

    used_model = getattr(response, "model", None) or cfg["model"]

    return {
        "answer": answer_text,
        "model": used_model,
        "elapsed": elapsed,
    }