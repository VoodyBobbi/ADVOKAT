# ⚖️ ADVOKAT AI

TEXT → ФАКТЫ → УК РФ → ВЫВОД

---

## 🚀 Запуск

pip install -r requirements.txt
python telegram_bot.py

---

## 💬 Использование

Пишешь:
- я украл телефон
- я ударил человека
- я перевел деньги

---

## 🧠 Как работает

Fact Extractor → JSON фактов  
RAG → статьи УК РФ  
LLM → квалификация  
Validator → проверка

---

## 📁 Датасет

training_data/dataset.jsonl

{"input":"текст","output":{json}}

---

## 🧪 Обучение

python fact_extractor/training.py

---

## ⚠️ Важно

Это AI для анализа, не адвокат.
