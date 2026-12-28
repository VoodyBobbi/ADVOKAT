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

from telegram import Update
from telegram.ext import Application, MessageHandler, filters, ContextTypes
from main import initialize_system
from config import TELEGRAM_BOT_TOKEN, OLLAMA_URL

logging.basicConfig(
    format="%(asctime)s [%(levelname)s] %(name)s — %(message)s",
    level=logging.INFO
)
logger = logging.getLogger(__name__)
logging.getLogger("httpx").setLevel(logging.WARNING)

# Антифлуд
MIN_INTERVAL = 3
_last_seen: dict[str, float] = {}

# Состояния пользователей в текущей сессии бота
# "new"      → первый раз видим, нет истории
# "awaiting" → вернулся, спросили "продолжим или нова?"
# "active"   → уже в диалоге
_user_state: dict[str, str] = {}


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

def _is_flooding(user_id: str) -> bool:
    now = time.time()
    if user_id in _last_seen and now - _last_seen[user_id] < MIN_INTERVAL:
        return True
    _last_seen[user_id] = now
    return False


async def handle_message(update: Update, context: ContextTypes.DEFAULT_TYPE):
    user = update.effective_user
    message = update.message
    if user is None or message is None or not message.text:
        return
    user_id = str(user.id)
    query = message.text.strip()

    if not query:
        return
    if _is_flooding(user_id):
        await message.reply_text("Подождите секунду.")
        return

    service = context.bot_data["service"]
    state = _user_state.get(user_id)


    # ── Возвращающийся пользователь ждёт выбора ──
    if query.casefold().startswith("новая ситуация"):
        _user_state[user_id] = state = "active"
    if state == "awaiting":
        low = query.lower()
        if any(w in low for w in ["продолж", "да", "прошл", "тот", "его", "её", "конечно"]):
            _user_state[user_id] = "active"
            await message.reply_text(
                "Хорошо, продолжаем. Что изменилось или что хотите уточнить?"
            )
        else:
            # Любой другой ответ = новая ситуация
            service.clear_user_memory(user_id)
            _user_state[user_id] = "active"
            await message.reply_text("Понял. Опишите новую ситуацию.")
        return

    # ── Первое сообщение в этой сессии ──
    if state is None:
        has_history = bool(service.logger.get_history(user_id, limit=1))
        if has_history:
            _user_state[user_id] = "awaiting"
            await message.reply_text(
                "С возвращением. Продолжим обсуждение прошлой ситуации "
                "или расскажете о новом случае?"
            )
            return
        _user_state[user_id] = "active"
        if query.casefold().strip("!. ") in {"привет", "здравствуйте", "добрый день", "/start"}:
            await message.reply_text("Опишите вашу ситуацию.")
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
        answer = await asyncio.get_event_loop().run_in_executor(
            None,
            lambda: service.answer_query(
                query=query, user_id=user_id,
                username=user.username or user.first_name or "?",
                source="telegram"
            )
        )
        elapsed = time.perf_counter() - t0
        logger.info(f"Ответ для {user_id} за {elapsed:.2f}с")
    finally:
        typing_task.cancel()
        try:
            await typing_task
        except asyncio.CancelledError:
            pass

    for i in range(0, len(answer), 4096):
        await message.reply_text(answer[i:i + 4096])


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

    app = Application.builder().token(TELEGRAM_BOT_TOKEN).build()
    app.bot_data["service"] = query_service

    # Только текстовые сообщения — никаких команд
    app.add_handler(MessageHandler(filters.TEXT, handle_message))

    async def post_init(application: Application):
        application.create_task(_daily_export(application))

    app.post_init = post_init

    logger.info("Бот запущен")
    try:
        app.run_polling(allowed_updates=Update.ALL_TYPES)
    finally:
        query_service.rag.index_manager.close()


if __name__ == "__main__":
    run_bot()
