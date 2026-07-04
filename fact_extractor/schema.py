"""
JSON Schema для структурированного представления юридических фактов.

v3: поля сверены с текстом docs/УК РФ.docx (статьи 105, 111, 112, 115,
158, 159, 161, 162). Каждое новое поле ниже — это конкретный пункт
конкретной части статьи, а не предположение "что могло бы быть важно".
"""

from dataclasses import dataclass, field
from typing import List, Optional, Dict
from enum import Enum
import json


class ActionType(str, Enum):
    THEFT = "кража"
    ROBBERY = "грабеж"
    MURDER = "убийство"
    VIOLENCE = "насилие"
    BRIGANDAGE = "разбой"
    FRAUD = "мошенничество"
    EXTORTION = "вымогательство"
    STORAGE = "хранение"
    TRANSPORTATION = "перевозка"
    PRODUCTION = "производство"
    SALE = "сбыт"
    ACQUISITION = "приобретение"
    ILLEGAL_TRAFFICKING = "незаконный оборот"
    OTHER = "другое"


class Visibility(str, Enum):
    SEEN = "видели"
    NOT_SEEN = "не видели"
    UNKNOWN = "неизвестно"


class Recidivism(str, Enum):
    FIRST_TIME = "первый раз"
    REPEAT = "повторно"
    UNKNOWN = "неизвестно"


class StateOfMind(str, Enum):
    INTENTIONAL = "умышленно"
    NEGLIGENT = "неосторожно"
    UNKNOWN = "неизвестно"


class Weapon(str, Enum):
    KNIFE = "нож"
    GUN = "пистолет"
    BATON = "дубинка"
    EXPLOSIVES = "взрывчатка"
    NO_WEAPON = "нет"
    UNKNOWN = "неизвестно"


class EntryLocationType(str, Enum):
    """Куда проникновение — ст.158 ч.2(б)/ч.3(а), ст.161 ч.2(в), ст.162 ч.3."""
    DWELLING = "жилище"
    PREMISES = "помещение"
    STORAGE = "иное хранилище"
    NONE = "нет"
    UNKNOWN = "неизвестно"


class GroupType(str, Enum):
    """Групповой характер — сквозной отягчающий признак почти во всех статьях."""
    NONE = "нет"
    GROUP = "группа лиц"
    GROUP_BY_AGREEMENT = "группа лиц по предварительному сговору"
    ORGANIZED = "организованная группа"
    UNKNOWN = "неизвестно"


class ViolenceDanger(str, Enum):
    """
    Опасность насилия для жизни/здоровья.
    Главный водораздел между грабежом (ст.161 ч.2г — насилие НЕ опасное)
    и разбоем (ст.162 ч.1 — насилие ОПАСНОЕ для жизни/здоровья либо
    угроза таким насилием).
    """
    NONE = "нет"
    NOT_DANGEROUS = "не опасное для жизни"
    DANGEROUS = "опасное для жизни"
    UNKNOWN = "неизвестно"


class HarmSeverity(str, Enum):
    """
    Тяжесть вреда здоровью потерпевшего.
    Ст.111 (тяжкий), ст.112 (средней тяжести), ст.115 (легкий) —
    это три разные статьи, различающиеся только этим признаком.
    Также ст.162 ч.4(в) — разбой с тяжким вредом здоровью.
    """
    NONE = "нет"
    LIGHT = "легкий вред"
    MEDIUM = "вред средней тяжести"
    SEVERE = "тяжкий вред"
    DEATH = "смерть"
    UNKNOWN = "неизвестно"


@dataclass
class ObjectValue:
    amount: Optional[str] = None
    currency: Optional[str] = None
    unit: Optional[str] = None


@dataclass
class Event:
    """Одно действие в последовательности (например: 'вход' -> 'квартира')."""
    action: str
    target: Optional[str] = None


@dataclass
class ExtractedFacts:
    primary_actor: str
    action: str  # главное/итоговое действие одним словом, для быстрого поиска

    # последовательность действий, если их несколько (не сжимается в action)
    events: List[Event] = field(default_factory=list)

    # предметы преступления (может быть несколько — не сжимается в одно значение)
    objects: List[str] = field(default_factory=list)
    object_value: Optional[ObjectValue] = None

    # НОВОЕ v3: потерпевшие — отдельно от свидетелей (witnesses).
    # Жертва и человек, который просто увидел происходящее — разные роли.
    victims: List[str] = field(default_factory=list)

    # проникновение — меняет часть статьи по кражам/грабежу/разбою
    illegal_entry: bool = False
    entry_location_type: str = "неизвестно"

    # НОВОЕ v3: кража из одежды/сумки/ручной клади при потерпевшем —
    # ст.158 ч.2(г), отдельный пункт отдельной части статьи ("карманная кража")
    pickpocket_from_person: bool = False

    # групповой характер — отягчающий признак почти по всем статьям
    group: bool = False
    group_type: str = "неизвестно"

    # НОВОЕ v3: опасность насилия для жизни/здоровья —
    # главный различитель между грабежом (ст.161) и разбоем (ст.162)
    violence_danger: str = "неизвестно"

    # НОВОЕ v3: тяжесть вреда здоровью потерпевшего —
    # разделяет ст.111/112/115 и усиливает разбой (ст.162 ч.4в)
    victim_harm_severity: str = "неизвестно"

    # НОВОЕ v3: беспомощность/малолетство потерпевшего —
    # ст.105 п."в", ст.111 ч.2"б", ст.112 ч.2"в" — отдельный отягчающий пункт
    vulnerable_victim: bool = False
    vulnerable_victim_type: str = ""  # малолетний / беспомощное состояние / иное

    # НОВОЕ v3: использование служебного положения —
    # ст.159 ч.3 (мошенничество) и аналогичные пункты в других статьях
    abuse_of_official_position: bool = False

    # НОВОЕ v3: мотив — ст.105 п."и","л", ст.111 ч.2"д","е" и др.
    # (свободный текст: "корыстные побуждения" / "хулиганские побуждения" /
    #  "ненависть или вражда" / "месть" ...)
    motive: str = ""

    visibility: str = "неизвестно"
    witnesses: List[str] = field(default_factory=list)
    force_used: bool = False
    weapon: str = "неизвестно"
    threats: bool = False
    location: str = ""
    recidivism: str = "неизвестно"
    intent: str = ""
    state_of_mind: str = "умышленно"
    raw_text: str = ""

    def to_json(self) -> Dict:
        return {
            "primary_actor": self.primary_actor,
            "action": self.action,
            "events": [
                {"action": e.action, "target": e.target} for e in self.events
            ],
            "objects": self.objects,
            "object_value": {
                "amount": self.object_value.amount,
                "currency": self.object_value.currency,
                "unit": self.object_value.unit,
            } if self.object_value else None,
            "victims": self.victims,
            "illegal_entry": self.illegal_entry,
            "entry_location_type": self.entry_location_type,
            "pickpocket_from_person": self.pickpocket_from_person,
            "group": self.group,
            "group_type": self.group_type,
            "violence_danger": self.violence_danger,
            "victim_harm_severity": self.victim_harm_severity,
            "vulnerable_victim": self.vulnerable_victim,
            "vulnerable_victim_type": self.vulnerable_victim_type,
            "abuse_of_official_position": self.abuse_of_official_position,
            "motive": self.motive,
            "visibility": self.visibility,
            "witnesses": self.witnesses,
            "force_used": self.force_used,
            "weapon": self.weapon,
            "threats": self.threats,
            "location": self.location,
            "recidivism": self.recidivism,
            "intent": self.intent,
            "state_of_mind": self.state_of_mind,
            "raw_text": self.raw_text,
        }

    def to_json_str(self) -> str:
        return json.dumps(self.to_json(), ensure_ascii=False, indent=2)
