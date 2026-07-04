"""
MT5 модель для извлечения юридических фактов из описания ситуации.
Text-to-text трансформер: входит описание → выходит JSON с юридическими параметрами.
"""

import json
import logging
import torch
from typing import Optional, Dict
from pathlib import Path

logger = logging.getLogger(__name__)

MODEL_NAME = "google/mt5-small"
CACHE_DIR = Path("models/mt5_cache")


class MT5FactExtractor:
    """
    Fine-tuned MT5 модель для преобразования описания ситуации в структурированный JSON.
    """

    def __init__(self, model_path: str = None, use_gpu: bool = True):
        """
        Args:
            model_path: путь к дообученной модели (если есть)
            use_gpu: использовать GPU если доступен
        """
        self.device = "cuda" if use_gpu and torch.cuda.is_available() else "cpu"
        self.model_path = model_path

        logger.info(f"🔄 Загружаю MT5 модель на {self.device}...")

        try:
            from transformers import AutoTokenizer, AutoModelForSeq2SeqLM

            if model_path and Path(model_path).exists():
                logger.info(f"📂 Использую дообученную модель: {model_path}")
                self.tokenizer = AutoTokenizer.from_pretrained(model_path)
                self.model = AutoModelForSeq2SeqLM.from_pretrained(model_path)
            else:
                logger.info(f"📥 Загружаю базовую модель {MODEL_NAME}...")
                CACHE_DIR.mkdir(parents=True, exist_ok=True)
                self.tokenizer = AutoTokenizer.from_pretrained(
                    MODEL_NAME, cache_dir=str(CACHE_DIR)
                )
                self.model = AutoModelForSeq2SeqLM.from_pretrained(
                    MODEL_NAME, cache_dir=str(CACHE_DIR)
                )

            self.model.to(self.device)
            self.model.eval()
            logger.info(f"✓ MT5 загружена ({self.device})")

        except Exception as e:
            logger.error(f"❌ Ошибка загрузки модели: {e}")
            raise

    def extract(self, text: str, max_length: int = 300) -> Optional[Dict]:
        """
        Преобразует текст описания в JSON с юридическими параметрами.

        Args:
            text: описание ситуации от пользователя
            max_length: максимальная длина генерируемого JSON

        Returns:
            Dict с извлеченными фактами или None если ошибка парсинга
        """
        try:
            # Препроцессинг: добавляем prefix задачи
            input_text = f"extract facts: {text}"

            # Токенизация
            inputs = self.tokenizer(
                input_text,
                max_length=512,
                truncation=True,
                return_tensors="pt"
            ).to(self.device)

            # Генерация JSON
            with torch.no_grad():
                outputs = self.model.generate(
                    **inputs,
                    max_length=max_length,
                    num_beams=4,
                    temperature=0.1,
                    do_sample=False,
                    early_stopping=True
                )

            # Декодирование
            generated_text = self.tokenizer.decode(outputs[0], skip_special_tokens=True)

            # Парсинг JSON
            json_str = generated_text.strip()
            facts = json.loads(json_str)

            logger.info(f"✓ Факты извлечены: {facts.get('action', 'unknown')}")
            return facts

        except json.JSONDecodeError as e:
            logger.warning(f"⚠ Ошибка парсинга JSON: {generated_text[:100]}")
            return None
        except Exception as e:
            logger.error(f"❌ Ошибка извлечения фактов: {e}")
            return None

    def save(self, output_path: str):
        """Сохраняет дообученную модель."""
        self.model.save_pretrained(output_path)
        self.tokenizer.save_pretrained(output_path)
        logger.info(f"✓ Модель сохранена: {output_path}")

