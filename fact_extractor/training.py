"""Проверка примеров и локальное дообучение mT5 для поиска по обстоятельствам."""

import argparse
import logging
from pathlib import Path

from pydantic import ValidationError

if __package__:
    from .schema import INPUT_TOKENS, OUTPUT_TOKENS, TASK_PREFIX, TrainingExample
else:  # Поддержка запуска командой python fact_extractor/training.py.
    from schema import INPUT_TOKENS, OUTPUT_TOKENS, TASK_PREFIX, TrainingExample

logger = logging.getLogger(__name__)

PROJECT_DIR = Path(__file__).resolve().parents[1]
TRAINING_DIR = PROJECT_DIR / "training_data"
MODEL_DIR = PROJECT_DIR / "models" / "mt5-finetuned"
MODEL_NAME = "google/mt5-small"
MIN_SAMPLES = 50
MERGED_FILENAME = "_merged_dataset.jsonl"


def load_examples(training_dir: Path) -> list[TrainingExample]:
    """Проверить структуру до загрузки модели. Дубликат не должен попадать в контрольную выборку."""
    examples = {}
    for path in sorted(training_dir.glob("*.jsonl")):
        if path.name.casefold() == MERGED_FILENAME:
            continue
        with path.open("rb") as stream:
            for number, line in enumerate(stream, 1):
                if number == 1:
                    line = line.removeprefix(b"\xef\xbb\xbf")
                if not line.strip():
                    continue
                try:
                    example = TrainingExample.model_validate_json(line)
                except ValidationError as exc:
                    error = exc.errors(include_input=False)[0]
                    field = ".".join(map(str, error["loc"])) or "JSON"
                    raise ValueError(f"{path.name}, строка {number}, поле {field} ({error['type']})") from None
                key = " ".join(example.input.casefold().split())
                if key in examples:
                    if example.output.model_dump(exclude_none=True) != examples[key].output.model_dump(exclude_none=True):
                        raise ValueError(f"{path.name}, строка {number}. У одного рассказа разные наборы фактов.")
                    continue
                examples[key] = example
    if not examples:
        raise ValueError(f"В {training_dir} нет примеров в формате JSONL.")
    return list(examples.values())


def _encode(examples, tokenizer):
    """Отбрасывание конца целевого JSON научило бы модель выдавать повреждённые результаты."""
    encoded = []
    for i, example in enumerate(examples, 1):
        inputs = tokenizer(TASK_PREFIX + example.input)
        labels = tokenizer(text_target=example.output.model_dump_json(exclude_none=True))["input_ids"]
        if len(inputs["input_ids"]) > INPUT_TOKENS or len(labels) > OUTPUT_TOKENS:
            raise ValueError(f"Сократите пример {i} в {MERGED_FILENAME}. "
                             f"Максимум {INPUT_TOKENS} токенов на рассказ, {OUTPUT_TOKENS} на результат.")
        encoded.append({**inputs, "labels": labels})
    return encoded


def train(examples, model_name=MODEL_NAME, output_dir=MODEL_DIR, epochs=3):
    """Дообучить модель и сохранить её вместе с тем же токенизатором для запуска бота."""
    import torch
    from torch.utils.data import DataLoader, random_split
    from transformers import Adafactor, AutoModelForSeq2SeqLM, AutoTokenizer, DataCollatorForSeq2Seq

    torch.manual_seed(42)
    tokenizer = AutoTokenizer.from_pretrained(model_name)
    dataset = _encode(examples, tokenizer)
    val_size = max(1, len(dataset) // 10)
    training, validation = random_split(dataset, [len(dataset) - val_size, val_size])
    # Длина тензоров зависит от текущей пары примеров. Токены заполнения не участвуют в ошибке.
    collate = DataCollatorForSeq2Seq(tokenizer=tokenizer, label_pad_token_id=-100)
    train_batches = DataLoader(training, batch_size=2, shuffle=True, collate_fn=collate)
    val_batches = DataLoader(validation, batch_size=2, collate_fn=collate)

    device = "cuda" if torch.cuda.is_available() else "cpu"
    model = AutoModelForSeq2SeqLM.from_pretrained(model_name).to(device)
    optimizer = Adafactor(model.parameters(), lr=3e-4, relative_step=False, scale_parameter=False)
    logger.info("Устройство %s. Обучение на %d примерах, проверка на %d", device, len(training), len(validation))
    best_loss = float("inf")
    for epoch in range(epochs):
        model.train()
        for batch in train_batches:
            optimizer.zero_grad(set_to_none=True)
            loss = model(**batch.to(device), use_cache=False).loss
            if not torch.isfinite(loss):
                raise ValueError("Ошибка обучения вышла за пределы числового диапазона.")
            loss.backward()
            optimizer.step()

        model.eval()
        total, tokens = 0.0, 0
        with torch.inference_mode():
            for batch in val_batches:
                count = (batch["labels"] != -100).sum().item()
                total += model(**batch.to(device), use_cache=False).loss.item() * count
                tokens += count
        score = total / tokens
        logger.info("Эпоха %d из %d. Ошибка на контрольной выборке %.4f", epoch + 1, epochs, score)
        if score < best_loss:
            model.save_pretrained(output_dir)
            tokenizer.save_pretrained(output_dir)
            best_loss = score
    if best_loss == float("inf"):
        raise ValueError("Не удалось получить конечное значение ошибки для сохранения модели.")


def main(argv=None, training_dir=TRAINING_DIR) -> int:
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--check", action="store_true", help="Проверить JSONL без загрузки модели и записи файлов.")
    args = cli.parse_args(argv)
    try:
        examples = load_examples(training_dir)
        logger.info("Уникальных примеров %d. Для обучения требуется %d.", len(examples), MIN_SAMPLES)
        if args.check:
            return 0
        if len(examples) < MIN_SAMPLES:
            raise ValueError(f"Добавьте ещё {MIN_SAMPLES - len(examples)} примеров в {training_dir}.")
        merged = training_dir / MERGED_FILENAME
        with merged.open("w", encoding="utf-8") as stream:
            for example in examples:
                stream.write(example.model_dump_json(exclude_none=True) + "\n")
        train(examples)
    except ImportError as exc:
        logger.error("Установите зависимости из requirements-training.txt. %s", exc)
        return 1
    except (OSError, ValueError, RuntimeError) as exc:
        logger.error("Обучение или проверка прерваны. %s", exc)
        return 1
    logger.info("Обучение завершено. Модель в %s. Перезапустите бота.", MODEL_DIR)
    return 0


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO, format="%(levelname)s %(message)s")
    raise SystemExit(main())
