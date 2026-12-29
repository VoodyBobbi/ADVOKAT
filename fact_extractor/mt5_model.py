"""Поисковые подсказки из локальной дообученной mT5."""

import logging
from pathlib import Path

from pydantic import ValidationError

from .schema import ExtractedFacts, INPUT_TOKENS, OUTPUT_TOKENS, TASK_PREFIX

logger = logging.getLogger(__name__)


class MT5FactExtractor:
    def __init__(self, model_path: str | Path, use_gpu: bool = True):
        directory = Path(model_path)
        if not directory.is_dir():
            raise FileNotFoundError(f"Нет каталога дообученной модели {directory}")

        import torch
        from transformers import AutoTokenizer, AutoModelForSeq2SeqLM

        self.device = "cuda" if use_gpu and torch.cuda.is_available() else "cpu"
        self.tokenizer = AutoTokenizer.from_pretrained(directory, local_files_only=True)
        self.model = AutoModelForSeq2SeqLM.from_pretrained(directory, local_files_only=True)
        self.model.to(self.device)
        self.model.eval()
        logger.info("Загружена локальная mT5 (%s)", self.device)

    def extract(self, text: str) -> dict | None:
        """Невалидный ответ модели не должен менять поиск."""
        import torch

        inputs = self.tokenizer(
            TASK_PREFIX + text, max_length=INPUT_TOKENS, truncation=True, return_tensors="pt"
        ).to(self.device)
        with torch.inference_mode():
            outputs = self.model.generate(
                **inputs, max_new_tokens=OUTPUT_TOKENS, num_beams=4, do_sample=False, early_stopping=True
            )
        generated = self.tokenizer.decode(outputs[0], skip_special_tokens=True)
        try:
            return ExtractedFacts.model_validate_json(generated).model_dump(exclude_none=True)
        except ValidationError:
            logger.warning("Ответ mT5 не соответствует формату фактов")
            return None

