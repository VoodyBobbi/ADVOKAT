import unittest
from unittest.mock import AsyncMock, Mock, call, patch

from telegram import Message, Update
from telegram.error import BadRequest, NetworkError, RetryAfter, TimedOut
from telegram.ext import filters

with patch("dotenv.load_dotenv"):
    import telegram_bot


class TelegramDialogTests(unittest.IsolatedAsyncioTestCase):
    def setUp(self):
        self.enterContext(patch.dict(telegram_bot._user_state, clear=True))
        self.enterContext(patch.dict(telegram_bot._last_seen, clear=True))
        self.service = Mock()
        self.service.logger.get_history.return_value = [("Прошлый вопрос", None, "")]
        self.service.answer_query.return_value = "Ответ по ситуации"
        self.context = Mock(bot_data={"service": self.service})
        self.context.bot.send_chat_action = AsyncMock()

    def update(self, text):
        update = Mock()
        update.effective_user.id = 42
        update.effective_user.username = "test"
        update.message.chat_id = 42
        update.message.text = text
        update.message.reply_text = AsyncMock()
        return update

    async def send(self, text):
        update = self.update(text)
        await telegram_bot.handle_message(update, self.context)
        update.message.reply_text.assert_awaited_once()
        return update.message.reply_text.await_args.args[0]

    def assert_forwarded(self, text):
        self.service.answer_query.assert_called_once_with(
            query=text, user_id="42", username="test", source="telegram"
        )
        self.service.clear_user_memory.assert_not_called()

    async def test_returning_user_can_send_a_description_immediately(self):
        text = "Вышел из автобуса, а телефон из рюкзака пропал."
        self.assertEqual(await self.send(text), "Ответ по ситуации")
        self.assert_forwarded(text)

    async def test_group_cannot_continue_the_private_case(self):
        await self.send("/start")
        update = self.update("Да")
        update.message.chat_id = -101
        await telegram_bot.handle_message(update, self.context)
        self.assertEqual(self.service.answer_query.call_args.kwargs["user_id"], "-101:42")
        self.assertIn("продолжаем", await self.send("Да"))

    async def test_description_instead_of_choice_is_forwarded(self):
        self.assertIn("Продолжим", await self.send("/start"))
        text = "Когда я вышел из автобуса, карман был открыт. Телефона в нём нет."
        self.assertEqual(await self.send(text), "Ответ по ситуации")
        self.assert_forwarded(text)

    async def test_follow_up_with_details_is_forwarded(self):
        await self.send("Привет!")
        text = "Да, продолжим. Я нашёл чек, что он подтверждает?"
        self.assertEqual(await self.send(text), "Ответ по ситуации")
        self.assert_forwarded(text)

    async def test_new_case_with_details_is_forwarded(self):
        await self.send("Здравствуйте")
        text = "Новая ситуация. У меня пропал телефон."
        self.assertEqual(await self.send(text), "Ответ по ситуации")
        self.assert_forwarded(text)

    async def test_short_choices_preserve_or_clear_history(self):
        await self.send("/start")
        self.assertIn("продолжаем", await self.send("Да, продолжим!"))
        self.service.clear_user_memory.assert_not_called()
        await self.send("/start")
        self.assertIn("новую ситуацию", await self.send("Новую"))
        self.service.clear_user_memory.assert_called_once_with("42")
        self.service.answer_query.assert_not_called()

    async def test_typing_error_does_not_discard_answer(self):
        self.context.bot.send_chat_action.side_effect = TimedOut()
        with self.assertLogs("telegram_bot", level="WARNING"):
            self.assertEqual(await self.send("Что делать?"), "Ответ по ситуации")
        self.assert_forwarded("Что делать?")

    async def test_rapid_distinct_questions_are_processed_in_order(self):
        await self.send("Пропал телефон.")
        await self.send("Пропал телефон.")
        await self.send("Потом нашёлся чек.")
        queries = [item.kwargs["query"] for item in self.service.answer_query.call_args_list]
        self.assertEqual(queries, ["Пропал телефон.", "Потом нашёлся чек."])

    async def test_same_reply_to_two_distinct_questions(self):
        self.service.answer_query.side_effect = ["Остались повреждения?", "Имущество повредили намеренно?", "Ответ"]
        await self.send("Описание случая")
        self.assertIn("намеренно", await self.send("Да"))
        self.assertEqual(await self.send("Да"), "Ответ")
        self.assertEqual(self.service.answer_query.call_count, 3)

    @patch.dict("os.environ", PTB_TIMEDELTA="1")
    async def test_retry_resumes_at_failed_chunk(self):
        first = "А" * 4096
        self.service.answer_query.return_value = first + "Б"
        update = self.update("Вопрос")
        reply = update.message.reply_text
        reply.side_effect = [None, NetworkError("offline"), RetryAfter(2), None]
        with patch("telegram_bot.asyncio.sleep", new_callable=AsyncMock) as sleep, \
                self.assertLogs("telegram_bot", level="WARNING"):
            self.context.bot.send_chat_action.side_effect = TimedOut()
            await telegram_bot.handle_message(update, self.context)
        self.assert_forwarded("Вопрос")
        self.assertEqual(reply.await_args_list, [call(first), call("Б"), call("Б"), call("Б")])
        self.assertEqual(sleep.await_args_list, [call(1), call(2)])

    async def test_failed_delivery_does_not_block_repeated_question(self):
        update = self.update("Вопрос")
        update.message.reply_text.side_effect = BadRequest("private detail")
        with self.assertLogs("telegram_bot", level="ERROR") as errors:
            await telegram_bot.handle_message(update, self.context)
        update.message.reply_text.assert_awaited_once()
        self.assertNotIn("private detail", str(errors.output))
        self.assertEqual(await self.send("Вопрос"), "Ответ по ситуации")
        self.assertEqual(self.service.answer_query.call_count, 2)

    async def test_service_exception_is_reported_and_retry_is_allowed(self):
        self.service.answer_query.side_effect = [RuntimeError("private detail"), "Повторный ответ"]
        with self.assertLogs("telegram_bot", level="ERROR") as errors:
            self.assertIn("Попробуйте", await self.send("Вопрос"))
        self.assertNotIn("private detail", str(errors.output))
        self.assertEqual(await self.send("Вопрос"), "Повторный ответ")

    async def test_blockquote_keeps_full_text(self):
        text = "Сосед повредил дверь. Что делать?"
        update = Update.de_json({"update_id": 1, "message": {
            "message_id": 1, "date": 123, "chat": {"id": 42, "type": "private"},
            "from": {"id": 42, "is_bot": False, "first_name": "Test", "username": "test"},
            "text": text, "entities": [{"type": "blockquote", "offset": 0, "length": len(text)}],
        }}, bot=None)
        self.assertTrue(filters.TEXT.check_update(update))
        with patch.object(Message, "reply_text", new_callable=AsyncMock) as reply:
            await telegram_bot.handle_message(update, self.context)
        self.assert_forwarded(text)
        reply.assert_awaited_once_with("Ответ по ситуации")
