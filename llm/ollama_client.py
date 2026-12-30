"""Единые параметры генерации и однократная подготовка локальной модели."""
import hashlib
import json
import logging
import os
from pathlib import Path
import subprocess
import time
from urllib.parse import urlsplit
import urllib.request

from config import BUNDLED_MODEL, MODEL_NAME, OLLAMA_URL, PROJECT_DIR
from llm.context_budget import ANSWER_TOKENS, DEFAULT_CONTEXT_SIZE, ModelContext

logger = logging.getLogger(__name__)


def _is_ollama_running() -> bool:
    try:
        with urllib.request.urlopen(OLLAMA_URL, timeout=2):
            return True
    except OSError:
        return False


def ensure_ollama(max_wait: float = 20.0):
    """Запускаем сервер только для локального адреса Ollama."""
    if _is_ollama_running():
        return
    if urlsplit(OLLAMA_URL).hostname not in {"localhost", "127.0.0.1", "::1"}:
        raise RuntimeError("Настроенный сервер Ollama недоступен. Проверьте OLLAMA_URL.")
    logger.info("Запускаю Ollama…")
    try:
        subprocess.Popen(
            ["ollama", "serve"], env={**os.environ, "OLLAMA_HOST": OLLAMA_URL},
            stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL,
            creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0),
        )
    except FileNotFoundError as exc:
        raise RuntimeError("Ollama не найден. Проверьте установку.") from exc
    deadline = time.monotonic() + max_wait
    while time.monotonic() < deadline:
        if _is_ollama_running():
            return
        time.sleep(0.5)
    raise RuntimeError(f"Ollama не ответил за {max_wait:.0f} сек")


def _api(path, data=None, timeout=30):
    request = urllib.request.Request(
        OLLAMA_URL + "/api/" + path,
        data=json.dumps(data, ensure_ascii=False).encode() if data is not None else None,
        headers={"Content-Type": "application/json"},
    )
    with urllib.request.urlopen(request, timeout=timeout) as response:
        return json.load(response)


def _installed():
    return {(entry.get("name") or entry["model"]).removesuffix(":latest"): entry.get("digest")
            for entry in _api("tags")["models"]}


def ensure_model(directory=PROJECT_DIR, model=MODEL_NAME):
    """Собираем только комплектную модель. У внешней используем её собственный digest."""
    name = model.removesuffix(":latest")
    models = _installed()
    if name != BUNDLED_MODEL:
        if not models.get(name):
            raise RuntimeError(f"Модель {model} недоступна в Ollama. Проверьте MODEL_NAME и ollama list.")
        return models[name]

    directory = Path(directory)
    source = directory / "Modelfile"
    stamp = directory / ".modelfile.sha256"
    try:
        digest = hashlib.sha256(source.read_bytes()).hexdigest()
        previous = stamp.read_bytes().strip() if stamp.is_file() else b""
        if name in models and previous == digest.encode("ascii"):
            logger.info("Модель %s уже соответствует Modelfile", name)
            return digest
        logger.info("Создаю модель %s из Modelfile…", name)
        result = subprocess.run(
            ["ollama", "create", name, "-f", "Modelfile"], cwd=directory,
            env={**os.environ, "OLLAMA_HOST": OLLAMA_URL}, capture_output=True,
            encoding="utf-8", errors="replace", timeout=1800,
        )
        if result.returncode:
            raise RuntimeError((result.stderr or result.stdout or "команда ollama create завершилась с ошибкой")[-800:])
        if name not in _installed():
            raise RuntimeError(f"модель {name} отсутствует после ollama create")
        if hashlib.sha256(source.read_bytes()).hexdigest() != digest:
            raise RuntimeError("Modelfile изменился во время создания модели")
        tmp = stamp.with_suffix(stamp.suffix + ".tmp")
        tmp.write_text(digest, encoding="ascii")
        tmp.replace(stamp)
        return digest
    except (OSError, ValueError, KeyError, subprocess.SubprocessError, RuntimeError) as exc:
        raise RuntimeError(f"Не удалось подготовить {name}. Проверьте Ollama, Modelfile и базовую модель. {exc}") from exc


def discover_context(model=MODEL_NAME):
    details = _api("show", {"model": model, "verbose": True})
    running = _api("ps").get("models", [])
    active = next((entry.get("context_length") for entry in running
                   if (entry.get("name") or entry.get("model")) in (model, model + ":latest")), None)
    return ModelContext.from_ollama(details, active)


def call_chat(model, messages, *, temperature=0.0, top_p=0.2, max_tokens=ANSWER_TOKENS, num_ctx=DEFAULT_CONTEXT_SIZE,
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
