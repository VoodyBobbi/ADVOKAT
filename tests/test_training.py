"""Проверки обучения и поисковых подсказок без сети, PyTorch и скачивания модели."""

from contextlib import closing, nullcontext
import json
from pathlib import Path
import sqlite3
import sys
import tempfile
import unittest
from unittest.mock import Mock, patch

from fact_extractor import MT5FactExtractor, QueryBuilder, TrainingLogger, training
from fact_extractor.schema import INPUT_TOKENS, OUTPUT_TOKENS, TASK_PREFIX


class TrainingTests(unittest.TestCase):
    def setUp(self):
        self.root = Path(self.enterContext(tempfile.TemporaryDirectory()))
        self.source = self.root / "sample.jsonl"
        self.example = {"input": "Забрали сумку", "output": {"action": "забрали", "objects": ["сумка"]}}

    def write(self, *rows):
        self.source.write_text("\n".join(json.dumps(row, ensure_ascii=False) for row in rows), encoding="utf-8-sig")

    def test_check_without_training_dependencies_and_minimum_for_training(self):
        self.write(self.example)
        optional = dict.fromkeys(("torch", "transformers", "datasets", "accelerate", "sentencepiece"))
        with patch.dict(sys.modules, optional), patch.object(training, "train") as train:
            self.assertEqual(training.main(["--check"], self.root), 0)
            with self.assertLogs("fact_extractor.training", level="ERROR") as errors:
                self.assertEqual(training.main([], self.root), 1)
            self.assertIn("49", str(errors.output))
            train.assert_not_called()
        self.assertFalse((self.root / training.MERGED_FILENAME).exists())

    def test_invalid_examples_name_the_source_without_logging_input(self):
        for row in [None, {"input": "   ", "output": {}}, {**self.example, "output": []},
                    {**self.example, "output": {"action": "  "}},
                    {**self.example, "output": {"action": "взял", "events": ["сумка"]}},
                    {**self.example, "output": {"action": "взял", "article": "лишнее"}}]:
            with self.subTest(row=row):
                self.write(self.example, row)
                with self.assertRaisesRegex(ValueError, "sample.jsonl, строка 2") as exc:
                    training.load_examples(self.root)
                self.assertNotIn(self.example["input"], str(exc.exception))

    def test_deduplicate_and_reject_conflicts(self):
        self.write(self.example, {**self.example, "input": "   забрали   СУМКУ "})
        (self.root / training.MERGED_FILENAME).write_text("stale", encoding="utf-8")
        (self.root / "training.db").write_bytes(b"other")
        self.assertEqual(len(training.load_examples(self.root)), 1)
        self.write(self.example, {**self.example, "output": {"action": "вернули"}})
        with self.assertRaisesRegex(ValueError, "разные наборы"):
            training.load_examples(self.root)

    def test_merged_dataset_and_labels_contain_only_supplied_fields(self):
        self.write(*({"input": f"Описание {i}", "output": {"action": "взял", "raw_text": "повтор"}}
                     for i in range(training.MIN_SAMPLES)))
        with patch.object(training, "train") as train:
            self.assertEqual(training.main([], self.root), 0)
            train.assert_called_once()
            examples = train.call_args.args[0]
        self.assertEqual(len(examples), training.MIN_SAMPLES)
        merged = (self.root / training.MERGED_FILENAME).read_text(encoding="utf-8")
        self.assertEqual(len(merged.splitlines()), training.MIN_SAMPLES)
        self.assertEqual(json.loads(merged.splitlines()[0])["output"], {"action": "взял"})

        tok = Mock(side_effect=[{"input_ids": [1, 2, 3]}, {"input_ids": [4, 5]}])
        self.assertEqual(training._encode(examples[:1], tok), [{"input_ids": [1, 2, 3], "labels": [4, 5]}])
        self.assertEqual(tok.call_args_list[0].args, (TASK_PREFIX + "Описание 0",))
        self.assertEqual(json.loads(tok.call_args.kwargs["text_target"]), {"action": "взял"})
        for source_len, label_len in ((INPUT_TOKENS + 1, 1), (1, OUTPUT_TOKENS + 1)):
            tok.side_effect = [{"input_ids": [1] * source_len}, {"input_ids": [2] * label_len}]
            with self.assertRaisesRegex(ValueError, "пример 1"):
                training._encode(examples[:1], tok)

    def test_inference_uses_local_model_and_validates_generated_json(self):
        with patch.dict(sys.modules, torch=Mock(inference_mode=nullcontext), transformers=Mock()):
            with self.assertRaises(FileNotFoundError):
                MT5FactExtractor(self.root / "missing")
            model = MT5FactExtractor(self.root, use_gpu=False)
            for loader in (sys.modules["transformers"].AutoTokenizer, sys.modules["transformers"].AutoModelForSeq2SeqLM):
                loader.from_pretrained.assert_called_once_with(self.root, local_files_only=True)
            model.tokenizer.return_value.to.return_value = {"input_ids": [1]}
            model.model.generate.return_value = [[2]]
            model.tokenizer.decode.return_value = '{"action":"взяли","object_value":{"amount":123}}'
            hints = model.extract(self.example["input"])
            self.assertIn("123", QueryBuilder.build_search_query(hints))
            self.assertNotIn("state_of_mind", hints)
            self.assertEqual(model.tokenizer.call_args.args[0], TASK_PREFIX + self.example["input"])
            self.assertEqual(model.model.generate.call_args.kwargs["max_new_tokens"], OUTPUT_TOKENS)
            with self.assertLogs("fact_extractor.mt5_model", level="WARNING"):
                for bad in ("{}", "[]", '{"action":"взял","article":"10"}', '{"action":"'):
                    model.tokenizer.decode.return_value = bad
                    self.assertIsNone(model.extract("описание"))

    def test_diagnostic_log_cannot_be_used_as_training_data(self):
        path = self.root / "training.db"
        logger = TrainingLogger(path)
        logger.log_extraction("user", "текст", {"events": [{"action": "удар"}]})
        with closing(sqlite3.connect(path)) as conn:
            data, = conn.execute("SELECT extracted_facts FROM training_samples").fetchone()
        self.assertEqual(json.loads(data)["events"][0]["action"], "удар")
        with self.assertRaisesRegex(ValueError, "нет примеров"):
            training.load_examples(self.root)
