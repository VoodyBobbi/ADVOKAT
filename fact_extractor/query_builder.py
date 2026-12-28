"""Нейтральное дополнение поискового запроса. Поддерживает текущую схему mT5."""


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
            elif isinstance(value, str) and value.strip().lower() not in ("", "нет", "неизвестно", "другое"):
                terms.append(value.strip())

        for key in ("action", "events", "objects", "object", "object_value", "location",
                    "parties", "dates", "terms", "keywords", "victims", "witnesses"):
            collect(facts.get(key))
        return " ".join(dict.fromkeys(terms))[:500]
