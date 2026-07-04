"""
Fact Extractor - модуль для извлечения юридических фактов из описания ситуации.
Использует fine-tuned MT5 модель для преобразования текста в структурированный JSON.
"""

from .mt5_model import MT5FactExtractor
from .query_builder import QueryBuilder
from .training_logger import TrainingLogger

__all__ = ["MT5FactExtractor", "QueryBuilder", "TrainingLogger"]

