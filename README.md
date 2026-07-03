# Агент-Адвокат

Telegram-бот для предварительной юридической оценки ситуации по УК РФ.

Пишешь обычными словами, что произошло. Бот ищет подходящие фрагменты закона в локальных `.docx` документах, передаёт их в Ollama и отвечает простым русским языком: какая квалификация возможна, что важно уточнить и насколько вывод уверенный.

Это не суд и не официальный юридический вывод. Бот не утверждает виновность, а только помогает разобрать описанную ситуацию по закону.

## Модель

Рабочая модель проекта одна: `advokat`.

`llama3.1` используется только как базовая модель внутри `Modelfile`, чтобы собрать кастомную модель:

```powershell
ollama create advokat -f Modelfile
```

В `.env`, `.env.example` и `config.py` должно быть одно имя:

```env
MODEL_NAME=advokat
```

`nomic-embed-text` - отдельная модель для поиска по документам, это не модель ответа.

## Быстрый запуск

1. Установи Python 3.11 и Ollama.

2. Скачай проект:

```powershell
git clone https://github.com/VoodyBobbi/ADVOKAT.git
cd ADVOKAT
```

3. Создай окружение и поставь зависимости:

```powershell
python -m venv .venv
.venv\Scripts\activate
pip install -r requirements.txt
```

4. Скачай модели Ollama и создай `advokat`:

```powershell
ollama pull llama3.1
ollama pull nomic-embed-text
ollama create advokat -f Modelfile
```

5. Создай `.env` из шаблона:

```powershell
copy .env.example .env
notepad .env
```

Впиши токен Telegram-бота от `@BotFather`:

```env
TELEGRAM_BOT_TOKEN=твой_токен
MODEL_NAME=advokat
```

6. Положи законы в папку `docs/` в формате `.docx`.

7. Запусти бота:

```powershell
python telegram_bot.py
```

При первом запуске бот сам проиндексирует документы из `docs/`. Если добавил новый `.docx`, перезапусти бота.

## Как пользоваться

В Telegram просто напиши ситуацию обычным текстом.

Пример:

```text
Я украл товар в магазине, но меня заметил охранник.
```

Команда:

```text
/clear
```

`/clear` очищает память текущего диалога. Используй её, когда хочешь начать новую ситуацию с нуля.

## Логи

Бот пишет историю в `logs.db`, кеш ответов в `cache.db`, экспорт в CSV складывает в `logs/`.

Команды в терминале:

```powershell
python show_logs.py
python show_logs.py 50
python show_logs.py stats
python show_logs.py export
```

## Основные файлы

```text
telegram_bot.py          запуск Telegram-бота
main.py                  сборка сервиса
service.py               общая логика: RAG, кеш, логи, валидация
rag.py                   основной юридический промпт и генерация ответа
document_index_manager.py поиск по документам из docs/
validator.py             проверка ответа по найденному контексту
ollama_client.py         вызовы Ollama
config.py                настройки из .env
Modelfile                сборка модели advokat на базе llama3.1
show_logs.py             просмотр статистики и экспорт логов
```

## Коротко про логику

`Modelfile` задаёт базовую роль модели `advokat`. `rag.py` каждый раз добавляет подробные правила ответа и найденные статьи из документов. Поэтому линия работы такая: пользователь пишет ситуацию, поиск находит закон, модель отвечает только с опорой на найденный контекст и задаёт уточняющие вопросы, если фактов мало.
