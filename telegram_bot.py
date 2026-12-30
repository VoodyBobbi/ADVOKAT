"""Приём сообщений в Telegram, продолжение диалога и ежедневная выгрузка журнала."""
import asyncio
import logging
import time
from datetime import datetime, date, timedelta

from telegram import Message, Update
from telegram.constants import ChatAction, MessageLimit
from telegram.error import BadRequest, NetworkError, RetryAfter, TelegramError
from telegram.ext import Application, MessageHandler, filters, ContextTypes

from config import TELEGRAM_BOT_TOKEN
from llm.ollama_client import ensure_ollama
from main import initialize_system

logger = logging.getLogger(__name__)

DUPLICATE_INTERVAL = 3
SEND_ATTEMPTS = 3
_GREETINGS = {"привет", "здравствуйте", "добрый день", "/start"}
_CONTINUE = {"да", "конечно", "продолжим", "да продолжим", "давай продолжим",
             "продолжить", "прошлую", "прошлую ситуацию"}
_NEW = {"нет", "новая", "новую", "другую", "новая ситуация", "новую ситуацию", "новый случай"}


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
                    logger.info("Журнал за %s выгружен в %s", yesterday, result)
                else:
                    logger.info("За %s нет записей для выгрузки", yesterday)
            except Exception:
                logger.exception("Не удалось выгрузить журнал")


async def _reply(message: Message, text: str) -> bool:
    """Повторяем только ту часть ответа, которую Telegram не подтвердил."""
    limit = MessageLimit.MAX_TEXT_LENGTH
    for offset in range(0, len(text), limit):
        part = text[offset:offset + limit]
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
    awaiting_choice = context.bot_data.setdefault("awaiting_choice", set())
    last_seen = context.bot_data.setdefault("last_seen", {})
    choice = " ".join(query.casefold().strip("!?. ").replace(",", " ").split())

    if choice in _GREETINGS:
        if service.logger.get_history(user_id, limit=1):
            awaiting_choice.add(user_id)
            await _reply(
                message,
                "С возвращением. Продолжим обсуждение прошлой ситуации "
                "или расскажете о новом случае?"
            )
        else:
            awaiting_choice.discard(user_id)
            await _reply(message, "Опишите, что произошло. Я сопоставлю факты с загруженным УК РФ "
                                  "и при необходимости задам уточняющий вопрос.")
        return

    # Выбором считается только целая реплика. Описание передаём сервису без изменений.
    if user_id in awaiting_choice:
        awaiting_choice.remove(user_id)
        if choice in _CONTINUE:
            await _reply(message, "Хорошо, продолжаем. Что изменилось или что хотите уточнить?")
            return
        if choice in _NEW:
            service.clear_user_memory(user_id)
            last_seen.pop(user_id, None)
            await _reply(message, "Понял. Опишите новую ситуацию.")
            return

    previous = last_seen.get(user_id)
    if previous:
        message_id, text, sent_at, awaiting_reply = previous
        # Два разных ответа «Да» могут относиться к двум последовательным вопросам.
        if message_id == message.message_id or (
            not awaiting_reply and text == query and time.monotonic() - sent_at < DUPLICATE_INTERVAL
        ):
            await _reply(message, "Ответ на этот вопрос уже отправлен.")
            return

    async def keep_typing():
        while True:
            await context.bot.send_chat_action(chat_id=message.chat_id, action=ChatAction.TYPING)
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
        last_seen[user_id] = (message.message_id, query, time.monotonic(), answer.rstrip().endswith("?"))
        logger.info("Telegram принял ответ на сообщение %s за %.2f с",
                    message.message_id, time.perf_counter() - t0)


def run_bot():
    logging.getLogger("httpx").setLevel(logging.WARNING)
    if not TELEGRAM_BOT_TOKEN:
        raise ValueError("TELEGRAM_BOT_TOKEN не задан в .env")

    try:
        ensure_ollama()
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
    logging.basicConfig(format="%(asctime)s [%(levelname)s] %(name)s — %(message)s", level=logging.INFO)
    run_bot()
