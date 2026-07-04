"""
Training module - обучение MT5 на размеченных примерах.

v4: убрана вся идея "ручной проверки" (is_validated / validate_sample).
Она не имела смысла — конечные пользователи бота ничего проверять не будут,
а функция для проверки нигде не была подключена к интерфейсу.

Единственный способ обучения теперь такой:
1. Кладёшь один или несколько .jsonl файлов с примерами в training_data/
   (формат каждой строки: {"input": "текст", "output": {...факты по схеме
   fact_extractor/schema.py...}})
2. Запускаешь: python fact_extractor/training.py
3. Скрипт сам находит все .jsonl файлы в training_data/, объединяет их
   и обучает модель. Никто ничего не "подтверждает" — за качество данных
   отвечает тот, кто их написал.
"""

import json
import logging
from pathlib import Path
from typing import List, Dict, Optional

import torch
from torch.utils.data import Dataset
from transformers import (
    AutoTokenizer,
    AutoModelForSeq2SeqLM,
    Seq2SeqTrainingArguments,
    Seq2SeqTrainer,
)

logger = logging.getLogger(__name__)

MODEL_NAME = "google/mt5-small"
TRAINING_DIR = Path("training_data")
MERGED_FILENAME = "_merged_dataset.jsonl"  # служебный файл, не редактировать руками


def merge_datasets(training_dir: str = "training_data", min_samples: int = 50) -> Optional[str]:
    """
    Находит все .jsonl файлы в training_data/ и объединяет их в один файл
    для обучения. Можно положить туда сколько угодно файлов — от одного
    большого до отдельного файла на каждую статью УК, разбитого по темам
    разными людьми. Всё, что важно — чтобы в каждой строке были ключи
    "input" и "output", а "output" — по схеме fact_extractor/schema.py.

    Битые строки/файлы не роняют весь процесс — пропускаются с предупреждением
    в лог, чтобы было видно, что именно поправить.
    """
    training_path = Path(training_dir)
    files = sorted(f for f in training_path.glob("*.jsonl") if f.name != MERGED_FILENAME)

    if not files:
        logger.error(f"❌ В {training_dir}/ не найдено ни одного .jsonl файла с примерами")
        return None

    examples: List[Dict] = []
    for file in files:
        added = 0
        with open(file, "r", encoding="utf-8") as f:
            for line_num, line in enumerate(f, 1):
                line = line.strip()
                if not line:
                    continue
                try:
                    example = json.loads(line)
                except json.JSONDecodeError as e:
                    logger.warning(f"⚠ {file.name}:{line_num} — битый JSON, строка пропущена ({e})")
                    continue
                if "input" not in example or "output" not in example:
                    logger.warning(f"⚠ {file.name}:{line_num} — нет ключей input/output, строка пропущена")
                    continue
                examples.append(example)
                added += 1
        logger.info(f"📄 {file.name}: {added} примеров")

    logger.info(f"✓ Файлов: {len(files)}, примеров суммарно: {len(examples)}")

    if len(examples) < min_samples:
        logger.error(
            f"❌ Недостаточно примеров: {len(examples)}/{min_samples}. "
            f"Добавь ещё .jsonl файлов (или строк в уже существующие) "
            f"в {training_dir}/ и запусти скрипт снова."
        )
        return None

    merged_file = training_path / MERGED_FILENAME
    with open(merged_file, "w", encoding="utf-8") as f:
        for example in examples:
            f.write(json.dumps(example, ensure_ascii=False) + "\n")

    return str(merged_file)


class FactExtractionDataset(Dataset):
    """Датасет для обучения MT5 на извлечение юридических фактов."""

    def __init__(
        self,
        jsonl_file: str,
        tokenizer,
        max_input_length: int = 512,
        max_output_length: int = 300,
    ):
        self.examples = []
        self.tokenizer = tokenizer
        self.max_input_length = max_input_length
        self.max_output_length = max_output_length

        with open(jsonl_file, "r", encoding="utf-8") as f:
            for line in f:
                if line.strip():
                    example = json.loads(line)
                    self.examples.append(example)

        logger.info(f"Загружено {len(self.examples)} примеров")

    def __len__(self):
        return len(self.examples)

    def __getitem__(self, idx):
        example = self.examples[idx]

        # Входной текст с префиксом задачи (тем же, что в mt5_model.py при инференсе)
        input_text = f"extract facts: {example['input']}"

        # Выходной текст - JSON
        output_text = json.dumps(example["output"], ensure_ascii=False)

        # Токенизация входа
        inputs = self.tokenizer(
            input_text,
            max_length=self.max_input_length,
            truncation=True,
            padding="max_length",
            return_tensors="pt",
        )

        # Токенизация выхода
        with self.tokenizer.as_target_tokenizer():
            labels = self.tokenizer(
                output_text,
                max_length=self.max_output_length,
                truncation=True,
                padding="max_length",
                return_tensors="pt",
            )

        return {
            "input_ids": inputs["input_ids"].squeeze(),
            "attention_mask": inputs["attention_mask"].squeeze(),
            "labels": labels["input_ids"].squeeze(),
            "decoder_attention_mask": labels["attention_mask"].squeeze(),
        }


class MT5Trainer:
    """Управляет обучением MT5 на юридических фактах."""

    def __init__(self):
        self.model_name = MODEL_NAME
        self.tokenizer = None
        self.model = None

    def train(
        self,
        training_file: str,
        output_dir: str = "models/mt5-finetuned",
        epochs: int = 3,
    ) -> str:
        """
        Обучает MT5 на размеченных примерах.

        Args:
            training_file: путь к объединённому JSONL файлу (результат merge_datasets)
            output_dir: где сохранять обученную модель
            epochs: количество эпох обучения

        Returns:
            путь к сохраненной модели
        """

        logger.info(f"🚀 Начинаю обучение MT5...")
        logger.info(f"📂 Данные: {training_file}")
        logger.info(f"💾 Сохранится в: {output_dir}")

        # Загружаем базовую модель и токенайзер
        logger.info(f"📥 Загружаю {self.model_name}...")
        self.tokenizer = AutoTokenizer.from_pretrained(self.model_name)
        self.model = AutoModelForSeq2SeqLM.from_pretrained(self.model_name)

        # Подготавливаем датасет
        dataset = FactExtractionDataset(training_file, self.tokenizer)

        # Разделяем на train/val (90/10)
        train_size = int(0.9 * len(dataset))
        val_size = len(dataset) - train_size
        train_dataset, val_dataset = torch.utils.data.random_split(
            dataset, [train_size, val_size]
        )

        # Аргументы обучения
        training_args = Seq2SeqTrainingArguments(
            output_dir=output_dir,
            num_train_epochs=epochs,
            per_device_train_batch_size=8,
            per_device_eval_batch_size=8,
            learning_rate=3e-4,
            weight_decay=0.01,
            save_total_limit=2,
            save_strategy="epoch",
            eval_strategy="epoch",
            logging_dir="logs/mt5_training",
            logging_steps=10,
            warmup_steps=100,
            gradient_accumulation_steps=2,
        )

        # Тренер
        trainer = Seq2SeqTrainer(
            model=self.model,
            args=training_args,
            train_dataset=train_dataset,
            eval_dataset=val_dataset,
            tokenizer=self.tokenizer,
        )

        # Обучаем
        logger.info("▶️ Обучение началось...")
        trainer.train()

        # Сохраняем
        self.model.save_pretrained(output_dir)
        self.tokenizer.save_pretrained(output_dir)

        logger.info(f"✅ Обучение завершено!")
        logger.info(f"✓ Модель сохранена в {output_dir}")

        return output_dir


def train_fact_extractor(min_samples: int = 50, epochs: int = 3) -> bool:
    """Функция для запуска обучения из терминала."""
    training_file = merge_datasets(min_samples=min_samples)
    if not training_file:
        return False

    trainer = MT5Trainer()
    output_dir = trainer.train(training_file, epochs=epochs)

    logger.info(
        f"""
    ✅ ОБУЧЕНИЕ ЗАВЕРШЕНО

    Теперь используй модель:
    from fact_extractor.mt5_model import MT5FactExtractor

    extractor = MT5FactExtractor(model_path="{output_dir}")
    facts = extractor.extract("я украл колбасу")
    """
    )

    return True


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(levelname)s] %(message)s")

    ok = train_fact_extractor()
    if not ok:
        logger.warning(
            "⚠ Обучение не запущено. Положи .jsonl файл(ы) с примерами "
            "в training_data/ (формат: {\"input\": \"...\", \"output\": {...}}, "
            "ключи output — как в fact_extractor/schema.py) и запусти скрипт снова."
        )
