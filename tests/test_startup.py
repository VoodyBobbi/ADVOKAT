"""Проверки Telegram без сетевых обращений, токена и пользовательских документов."""
import unittest
from unittest.mock import AsyncMock, Mock, patch

with patch("dotenv.load_dotenv"):
    import telegram_bot
    import main


class StartupTests(unittest.TestCase):
    def test_bad_index_stops_before_telegram(self):
        with patch.object(telegram_bot, "TELEGRAM_BOT_TOKEN", "test"), \
                patch.object(telegram_bot, "_ensure_ollama") as ready, \
                patch.object(main, "ensure_advokat_model") as model, \
                patch.object(main, "discover_context"), \
                patch.object(main, "DocumentIndexManager") as manager, \
                patch.object(telegram_bot, "Application") as app, \
                self.assertLogs("telegram_bot", level="ERROR") as errors:
            manager.return_value.add_documents.side_effect = RuntimeError("Не все фрагменты сохранены")
            with self.assertRaises(SystemExit):
                telegram_bot.run_bot()
            self.assertIn("Не все фрагменты", str(errors.output))
            ready.assert_called_once()
            model.assert_called_once()
            manager.return_value.add_documents.assert_called_once()
            manager.return_value.close.assert_called_once()
            app.builder.assert_not_called()


class TelegramTests(unittest.IsolatedAsyncioTestCase):
    async def test_first_question_is_not_discarded(self):
        service = Mock()
        service.logger.get_history.return_value = []
        service.answer_query.return_value = "Тестовый ответ"
        context = Mock(bot_data={"service": service})
        context.bot.send_chat_action = AsyncMock()
        update = Mock()
        update.effective_user.id = 42
        update.message.text = "Что указано в разделе II?"
        update.message.reply_text = AsyncMock()
        with patch.dict(telegram_bot._user_state, clear=True), patch.dict(telegram_bot._last_seen, clear=True):
            await telegram_bot.handle_message(update, context)
        self.assertEqual(service.answer_query.call_args.kwargs["query"], update.message.text)
        update.message.reply_text.assert_awaited_once_with("Тестовый ответ")
