"""Схемы JSON и проверка структуры ответа Ollama."""
import json

from llm.context_budget import data_block
from llm.ollama_client import call_chat


def record(**fields):
    return {"type": "object", "properties": fields, "required": list(fields), "additionalProperties": False}


def array(item, limit):
    return {"type": "array", "items": item, "maxItems": limit}


def string(limit=150):
    return {"type": "string", "maxLength": limit}


def number(maximum, minimum=0):
    return {"type": "integer", "minimum": minimum, "maximum": maximum}


def invoke(model, context, prompt, payload, schema, reserve):
    messages, _ = context.prepare(prompt, data_block(payload), reserve)
    raw = call_chat(model, messages, temperature=0.0, top_p=0.2, num_ctx=context.size,
                    max_tokens=reserve, response_format=schema)
    result = json.loads(raw)
    if not isinstance(result, dict) or set(result) != set(schema["required"]):
        raise ValueError("Нарушена структура ответа модели")
    return result
