"""
Telegram-интерфейс: чистый диалог. Только сообщения - новый диалог или продолжение.
"""
import asyncio
import logging
import subprocess
import sys
import time
import urllib.request
from datetime import datetime, date, timedelta

from telegram import Message, Update
from telegram.error import BadRequest, NetworkError, RetryAfter, TelegramError
from telegram.ext import Application, MessageHandler, filters, ContextTypes
from main import initialize_system
from config import TELEGRAM_BOT_TOKEN, OLLAMA_URL

logging.basicConfig(
    format="%(asctime)s [%(levelname)s] %(name)s — %(message)s",
    level=logging.INFO
)
logger = logging.getLogger(__name__)
logging.getLogger("httpx").setLevel(logging.WARNING)

# Последний запрос, на который Telegram принял весь ответ.
DUPLICATE_INTERVAL = 3
SEND_ATTEMPTS = 3
_last_seen: dict[tuple[int, str], tuple[int, str, float, bool]] = {}

# "awaiting" — после приветствия предложили выбор, "active" — уже в диалоге.
_user_state: dict[str, str] = {}
_GREETINGS = {"привет", "здравствуйте", "добрый день", "/start"}
_CONTINUE = {"да", "конечно", "продолжим", "да продолжим", "давай продолжим",
             "продолжить", "прошлую", "прошлую ситуацию"}
_NEW = {"нет", "новая", "новую", "другую", "новая ситуация", "новую ситуацию", "новый случай"}


# ──────────────────────────────────────────────
# Ollama авто-запуск
# ──────────────────────────────────────────────

def _is_ollama_running() -> bool:
    try:
        with urllib.request.urlopen(OLLAMA_URL, timeout=2):
            return True
    except OSError:
        return False


def _ensure_ollama(max_wait: float = 20.0):
    if _is_ollama_running():
        logger.info("Ollama уже запущен")
        return
    logger.info("Запускаю Ollama автоматически...")
    kwargs = {}
    if sys.platform == "win32":
        kwargs["creationflags"] = subprocess.CREATE_NO_WINDOW
    try:
        subprocess.Popen(["ollama", "serve"],
                         stdout=subprocess.DEVNULL,
                         stderr=subprocess.DEVNULL, **kwargs)
    except FileNotFoundError:
        raise RuntimeError("Ollama не найден. Проверь установку.")
    waited = 0.0
    while waited < max_wait:
        if _is_ollama_running():
            logger.info(f"Ollama поднялся за {waited:.1f} сек")
            return
        time.sleep(0.5)
        waited += 0.5
    raise RuntimeError(f"Ollama не ответил за {max_wait:.0f} сек")


# ──────────────────────────────────────────────
# Ежедневный экспорт в 00:00
# ──────────────────────────────────────────────

async def _daily_export(app: Application):
    while True:
        now = datetime.now()
        next_midnight = datetime.combine(
            date.today() + timedelta(days=1), datetime.min.time()
        )
        await asyncio.sleep((next_midnight - now).total_seconds())
        service = app.bot_data.get("service")
        if service:
            try:
                yesterday = date.today() - timedelta(days=1)
                result = service.logger.export_daily_csv(for_date=yesterday)
                if result:
                    logger.info(f"✅ Логи за {yesterday} экспортированы: {result}")
                else:
                    logger.info(f"⚠️ Нет логов для экспорта за {yesterday}")
            except Exception as e:
                logger.error(f"❌ Ошибка при экспорте логов: {e}", exc_info=True)


# ──────────────────────────────────────────────
# Обработка сообщений
# ──────────────────────────────────────────────

async def _reply(message: Message, text: str) -> bool:
    """Повторяем только ту часть ответа, которую Telegram не подтвердил."""
    for offset in range(0, len(text), 4096):
        part = text[offset:offset + 4096]
        for attempt in range(1, SEND_ATTEMPTS + 1):
            try:
                await message.reply_text(part)
                break
            except (TelegramError, OSError) as exc:
                # В python-telegram-bot BadRequest тоже наследуется от NetworkError.
                transient = isinstance(exc, (NetworkError, RetryAfter, OSError)) and not isinstance(
                    exc, BadRequest
                )
                if not transient or attempt == SEND_ATTEMPTS:
                    logger.error("Telegram не подтвердил отправку ответа на сообщение %s (%s)",
                                 message.message_id, type(exc).__name__)
                    return False
                delay = exc.retry_after if isinstance(exc, RetryAfter) else attempt
                if isinstance(delay, timedelta):
                    delay = delay.total_seconds()
                logger.warning("Повтор отправки ответа на сообщение %s через %s с (%s)",
                               message.message_id, delay, type(exc).__name__)
                await asyncio.sleep(delay)
    return True


async def handle_message(update: Update, context: ContextTypes.DEFAULT_TYPE):
    user = update.effective_user
    message = update.message
    if user is None or message is None or not message.text:
        return
    user_id = str(user.id) if message.chat_id == user.id else f"{message.chat_id}:{user.id}"
    query = message.text.strip()

    if not query:
        return

    service = context.bot_data["service"]
    dialog = (message.chat_id, user_id)
    state = _user_state.get(user_id)
    choice = " ".join(query.casefold().strip("!?. ").replace(",", " ").split())

    if choice in _GREETINGS:
        if service.logger.get_history(user_id, limit=1):
            _user_state[user_id] = "awaiting"
            await _reply(
                message,
                "С возвращением. Продолжим обсуждение прошлой ситуации "
                "или расскажете о новом случае?"
            )
        else:
            _user_state[user_id] = "active"
            await _reply(message, "Опишите, что произошло. Я сопоставлю факты с загруженным УК РФ "
                                  "и при необходимости задам уточняющий вопрос.")
        return

    # Выбором считается только целая реплика. Описание передаём сервису без изменений.
    _user_state[user_id] = "active"
    if state == "awaiting":
        if choice in _CONTINUE:
            await _reply(message, "Хорошо, продолжаем. Что изменилось или что хотите уточнить?")
            return
        if choice in _NEW:
            service.clear_user_memory(user_id)
            _last_seen.pop(dialog, None)
            await _reply(message, "Понял. Опишите новую ситуацию.")
            return

    previous = _last_seen.get(dialog)
    if previous:
        message_id, text, sent_at, awaiting_reply = previous
        # Два разных ответа «Да» могут относиться к двум последовательным вопросам.
        if message_id == message.message_id or (
            not awaiting_reply and text == query and time.monotonic() - sent_at < DUPLICATE_INTERVAL
        ):
            await _reply(message, "Ответ на этот вопрос уже отправлен.")
            return

    # ── Обычный диалог ──
    async def keep_typing():
        while True:
            await context.bot.send_chat_action(
                chat_id=message.chat_id, action="typing"
            )
            await asyncio.sleep(4)

    typing_task = asyncio.create_task(keep_typing())
    try:
        t0 = time.perf_counter()
        answer = await asyncio.to_thread(
            service.answer_query, query=query, user_id=user_id,
            username=user.username or user.first_name or "?", source="telegram"
        )
    except Exception as exc:
        logger.error("Ошибка обработки сообщения %s (%s)", message.message_id, type(exc).__name__)
        answer = None
    finally:
        typing_task.cancel()
        try:
            await typing_task
        except asyncio.CancelledError:
            pass
        except Exception as exc:
            logger.warning("Не удалось показать индикатор набора сообщения (%s)", type(exc).__name__)

    if not answer or not answer.strip():
        await _reply(message, "Не удалось обработать сообщение. Попробуйте отправить его ещё раз.")
    elif await _reply(message, answer):
        _last_seen[dialog] = (message.message_id, query, time.monotonic(), answer.rstrip().endswith("?"))
        logger.info("Telegram принял ответ на сообщение %s за %.2f с",
                    message.message_id, time.perf_counter() - t0)


# ──────────────────────────────────────────────
# Запуск
# ──────────────────────────────────────────────

def run_bot():
    if not TELEGRAM_BOT_TOKEN:
        raise ValueError("TELEGRAM_BOT_TOKEN не задан в .env")

    try:
        _ensure_ollama()
        query_service = initialize_system()
    except Exception as exc:
        logger.error("Запуск остановлен. %s", exc)
        raise SystemExit(1) from exc

    async def post_init(application: Application):
        application.bot_data["daily_export"] = asyncio.create_task(_daily_export(application))

    async def post_shutdown(application: Application):
        if task := application.bot_data.pop("daily_export", None):
            task.cancel()
            await asyncio.gather(task, return_exceptions=True)

    try:
        app = (Application.builder().token(TELEGRAM_BOT_TOKEN)
               .post_init(post_init).post_shutdown(post_shutdown).build())
        app.bot_data["service"] = query_service
        app.add_handler(MessageHandler(filters.TEXT, handle_message))
        logger.info("Бот запущен")
        app.run_polling(allowed_updates=Update.ALL_TYPES)
    finally:
        query_service.rag.index_manager.close()


if __name__ == "__main__":
    run_bot()
