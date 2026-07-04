"""
Query Builder - преобразует извлеченные факты в поисковый запрос.

v3: добавлено чтение полей, добавленных после сверки со статьями
105/111/112/115/158/159/161/162 УК РФ — опасность насилия, тяжесть
вреда здоровью, карманная кража, служебное положение, мотив,
беспомощность потерпевшего, потерпевшие отдельно от свидетелей.
Правило прежнее: если поле есть в фактах, но его не читает
build_search_query() — оно бесполезно. Здесь оно читается.
"""

import logging
from typing import Dict

logger = logging.getLogger(__name__)


class QueryBuilder:
    """Преобразует извлеченные факты в поисковый запрос для поиска по документам."""

    @staticmethod
    def build_search_query(facts: Dict) -> str:
        """
        Создает оптимальный поисковый запрос из фактов.

        Args:
            facts: словарь с извлеченными фактами от MT5 (формат schema.py/ExtractedFacts)

        Returns:
            строка поискового запроса
        """
        if isinstance(facts, str):
            return facts

        query_parts = []

        # Действие
        if facts.get("action"):
            query_parts.append(facts["action"])

        # Предметы: поддерживаем и новый формат (список "objects"),
        # и старый одиночный "object" — на случай если где-то в системе
        # остались факты в устаревшем формате.
        objects = facts.get("objects")
        if not objects and facts.get("object"):
            objects = [facts["object"]]
        if objects:
            query_parts.append(", ".join(objects))

        # Потерпевшие — отдельно от свидетелей
        victims = facts.get("victims") or []
        if victims:
            query_parts.append(", ".join(victims))

        # Проникновение — критично для части статьи по краже/грабежу/разбою
        if facts.get("illegal_entry"):
            entry_type = facts.get("entry_location_type", "неизвестно")
            if entry_type and entry_type not in ("нет", "неизвестно"):
                query_parts.append(f"с незаконным проникновением в {entry_type}")
            else:
                query_parts.append("с незаконным проникновением")

        # Карманная кража — ст.158 ч.2(г), отдельный пункт
        if facts.get("pickpocket_from_person"):
            query_parts.append("из одежды сумки или ручной клади при потерпевшем")

        # Групповой характер — общий отягчающий признак
        if facts.get("group"):
            group_type = facts.get("group_type", "неизвестно")
            if group_type and group_type not in ("нет", "неизвестно"):
                query_parts.append(group_type)
            else:
                query_parts.append("группой лиц")

        # Опасность насилия — главный различитель грабежа и разбоя
        danger = facts.get("violence_danger", "неизвестно")
        if danger == "опасное для жизни":
            query_parts.append("насилие опасное для жизни или здоровья")
        elif danger == "не опасное для жизни":
            query_parts.append("насилие не опасное для жизни или здоровья")

        # Тяжесть вреда здоровью потерпевшего
        harm = facts.get("victim_harm_severity", "неизвестно")
        if harm not in ("нет", "неизвестно"):
            query_parts.append(harm)

        # Видели/не видели
        visibility = facts.get("visibility", "неизвестно")
        if visibility != "неизвестно":
            query_parts.append(f"{visibility} свидетелями")

        if facts.get("force_used"):
            query_parts.append("с применением насилия")

        weapon = facts.get("weapon", "неизвестно")
        if weapon != "неизвестно" and weapon != "нет":
            query_parts.append(f"с {weapon}")

        if facts.get("threats"):
            query_parts.append("с угрозами")

        # Беспомощность/малолетство потерпевшего
        if facts.get("vulnerable_victim"):
            vtype = facts.get("vulnerable_victim_type", "")
            query_parts.append(f"в отношении {vtype}" if vtype else "в отношении лица в беспомощном состоянии")

        # Использование служебного положения
        if facts.get("abuse_of_official_position"):
            query_parts.append("с использованием служебного положения")

        # Мотив
        if facts.get("motive"):
            query_parts.append(facts["motive"])

        if facts.get("location"):
            query_parts.append(f"в {facts['location']}")

        # Стоимость
        obj_value = facts.get("object_value") or {}
        if obj_value and obj_value.get("amount"):
            currency = obj_value.get("currency", "единиц")
            query_parts.append(f"{obj_value['amount']} {currency}")

        query = " ".join(query_parts) if query_parts else ""
        logger.info(f"🔍 Поисковый запрос: {query}")
        return query

    @staticmethod
    def build_context_query(facts: Dict) -> str:
        """
        Создает запрос для контекста диалога.

        Args:
            facts: словарь с извлеченными фактами

        Returns:
            краткая строка для контекста
        """
        visibility = facts.get("visibility", "неизвестно")
        action = facts.get("action", "неизвестное действие")
        entry = ""
        if facts.get("illegal_entry"):
            entry = f", проникновение в {facts.get('entry_location_type', 'неизвестно')}"
        group = ""
        if facts.get("group"):
            group = f", {facts.get('group_type', 'группа лиц')}"
        danger = ""
        if facts.get("violence_danger") not in (None, "нет", "неизвестно"):
            danger = f", насилие: {facts.get('violence_danger')}"
        return f"{action}, видели свидетели: {visibility}{entry}{group}{danger}"
