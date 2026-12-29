"""Единые параметры генерации и однократная подготовка локальной модели."""
import hashlib
import json
import logging
import os
from pathlib import Path
import subprocess
import urllib.request

from config import MODEL_NAME, OLLAMA_URL, PROJECT_DIR
from context_budget import ModelContext

logger = logging.getLogger(__name__)


def _api(path, data=None, timeout=30):
    request = urllib.request.Request(
        OLLAMA_URL + "/api/" + path,
        data=json.dumps(data, ensure_ascii=False).encode() if data is not None else None,
        headers={"Content-Type": "application/json"},
    )
    with urllib.request.urlopen(request, timeout=timeout) as response:
        return json.load(response)


def _installed():
    return {entry.get("name") or entry.get("model") for entry in _api("tags")["models"]}


def ensure_advokat_model(directory=PROJECT_DIR):
    directory = Path(directory)
    source = directory / "Modelfile"
    stamp = directory / ".modelfile.sha256"
    try:
        models = _installed()
        digest = hashlib.sha256(source.read_bytes()).hexdigest()
        previous = stamp.read_bytes().strip() if stamp.is_file() else b""
        if {"advokat", "advokat:latest"} & models and previous == digest.encode("ascii"):
            logger.info("Модель advokat уже соответствует Modelfile")
            return digest
        logger.info("Создаю модель advokat из Modelfile…")
        result = subprocess.run(
            ["ollama", "create", "advokat", "-f", "Modelfile"], cwd=directory,
            env={**os.environ, "OLLAMA_HOST": OLLAMA_URL}, capture_output=True,
            encoding="utf-8", errors="replace", timeout=1800,
        )
        if result.returncode:
            raise RuntimeError((result.stderr or result.stdout or "команда ollama create завершилась с ошибкой")[-800:])
        if not {"advokat", "advokat:latest"} & _installed():
            raise RuntimeError("модель advokat отсутствует после ollama create")
        if hashlib.sha256(source.read_bytes()).hexdigest() != digest:
            raise RuntimeError("Modelfile изменился во время создания модели")
        tmp = stamp.with_suffix(stamp.suffix + ".tmp")
        tmp.write_text(digest, encoding="ascii")
        tmp.replace(stamp)
        return digest
    except (OSError, ValueError, KeyError, subprocess.SubprocessError, RuntimeError) as exc:
        raise RuntimeError(f"Не удалось подготовить advokat. Проверьте Ollama, Modelfile и базовую модель. {exc}") from exc


def discover_context(model=MODEL_NAME):
    details = _api("show", {"model": model, "verbose": True})
    running = _api("ps").get("models", [])
    active = next((entry.get("context_length") for entry in running
                   if (entry.get("name") or entry.get("model")) in (model, model + ":latest")), None)
    return ModelContext.from_ollama(details, active)


def call_chat(model, messages, *, temperature=0.0, top_p=0.2, max_tokens=1024, num_ctx=4096,
              timeout=120, response_format=None):
    """Транспорт выбирается до отправки, чтобы не повторить уже выполненную генерацию."""
    payload = {
        "model": model, "messages": messages, "stream": False,
        "options": {"temperature": temperature, "top_p": top_p,
                    "num_predict": max_tokens, "num_ctx": num_ctx},
    }
    if response_format is not None:
        payload["format"] = response_format
    try:
        import ollama
    except ImportError:
        response = _api("chat", payload, timeout)
    else:
        with ollama.Client(host=OLLAMA_URL, timeout=timeout, trust_env=False) as client:
            response = client.chat(**payload)
    if response_format and response.get("done_reason") == "length":
        raise ValueError("Исчерпан резерв токенов ответа.")
    return response["message"]["content"].strip()
