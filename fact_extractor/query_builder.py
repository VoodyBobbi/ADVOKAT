"""Нейтральное дополнение поискового запроса. Поддерживает текущую схему mT5."""
from .schema import GroupType, Visibility


class QueryBuilder:
    @staticmethod
    def build_search_query(facts: dict) -> str:
        terms = []

        def collect(value):
            if isinstance(value, dict):
                for part in value.values():
                    collect(part)
            elif isinstance(value, list):
                for part in value:
                    collect(part)
            elif type(value) in (int, float):
                terms.append(str(value))
            elif isinstance(value, str) and value.strip().lower() not in ("", "нет", "неизвестно", "другое"):
                terms.append(value.strip())

        for key in ("action", "events", "objects", "object_value", "location", "victims", "witnesses",
                    "group_type", "entry_location_type", "violence_danger", "victim_harm_severity",
                    "vulnerable_victim_type", "weapon", "motive", "intent", "recidivism", "state_of_mind"):
            collect(facts.get(key))
        if facts.get("group") is True and facts.get("group_type") in (None, "", "неизвестно"):
            terms.append(GroupType.GROUP.value)
        for key, term in (
            ("force_used", "применение насилия"),
            ("threats", "угроза убийством или причинением тяжкого вреда здоровью"
             if facts.get("threat_to_life") else "угроза"),
            ("theft_reported", "хищение чужого имущества"),
            ("missing_property", "пропажа имущества"),
            ("prepayment_dispute", "получение предоплаты обман или злоупотребление доверием"),
            ("safe_account_transfer", "получение денег путем обмана злоупотребление доверием"),
            ("pickpocket_from_person", "из одежды сумки или другой ручной клади при потерпевшем"),
            ("illegal_entry", "незаконное проникновение"),
            ("vulnerable_victim", "уязвимый потерпевший"),
            ("abuse_of_official_position", "использование служебного положения"),
        ):
            if facts.get(key) is True:
                terms.append(term)
        if facts.get("visibility") == Visibility.SEEN:
            terms.append("в присутствии очевидцев")
        elif facts.get("visibility") == Visibility.NOT_SEEN:
            terms.append("незаметно")
        return " ".join(dict.fromkeys(terms))[:500]
