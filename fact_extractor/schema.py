"""Поля наблюдаемых обстоятельств и формат поисковых подсказок mT5."""

from enum import Enum

from pydantic import BaseModel, ConfigDict, Field


class Visibility(str, Enum):
    SEEN = "видели"
    NOT_SEEN = "не видели"


class GroupType(str, Enum):
    GROUP = "группа лиц"
    GROUP_BY_AGREEMENT = "группа лиц по предварительному сговору"
    ORGANIZED = "организованная группа"


class ViolenceDanger(str, Enum):
    NOT_DANGEROUS = "не опасное для жизни"
    DANGEROUS = "опасное для жизни"


class HarmSeverity(str, Enum):
    NONE = "нет"
    LIGHT = "легкий вред"
    MEDIUM = "вред средней тяжести"
    SEVERE = "тяжкий вред"


# Обучение и извлечение должны использовать одну задачу и одинаковые пределы.
TASK_PREFIX = "extract facts: "
INPUT_TOKENS = 512
OUTPUT_TOKENS = 300


class _Record(BaseModel):
    model_config = ConfigDict(extra="forbid", strict=True, str_strip_whitespace=True, allow_inf_nan=False)


class ObjectValue(_Record):
    amount: str | int | float
    currency: str | None = None
    unit: str | None = None
    relation: str | None = None
    per_item: bool | None = None


class Event(_Record):
    action: str = Field(min_length=1)
    target: str | None = None
    actor: str | None = None


class ExtractedFacts(_Record):
    """Формат output для mT5. Пропущенные признаки остаются неизвестными."""

    action: str = Field(min_length=1)
    primary_actor: str | None = None
    actor_count: int | None = Field(default=None, ge=1)
    events: list[Event] | None = None
    objects: list[str] | None = None
    object_value: ObjectValue | None = None
    victims: list[str] | None = None
    witnesses: list[str] | None = None
    location: str | None = None
    illegal_entry: bool | None = None
    entry_location_type: str | None = None
    pickpocket_from_person: bool | None = None
    group: bool | None = None
    group_type: str | None = None
    violence_danger: str | None = None
    victim_harm_severity: str | None = None
    vulnerable_victim: bool | None = None
    vulnerable_victim_type: str | None = None
    abuse_of_official_position: bool | None = None
    motive: str | None = None
    visibility: str | None = None
    force_used: bool | None = None
    weapon: str | None = None
    threats: bool | None = None
    recidivism: str | None = None
    intent: str | None = None
    state_of_mind: str | None = None

    # Поддержка старой разметки без обучения повторению текста сообщения.
    raw_text: str | None = Field(default=None, exclude=True)


class TrainingExample(_Record):
    input: str = Field(min_length=1)
    output: ExtractedFacts
