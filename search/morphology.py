"""Общий морфологический разбор русского текста для поиска и извлечения связей."""
from collections import namedtuple
from functools import lru_cache
import inspect
import logging
import re

logger = logging.getLogger(__name__)


@lru_cache(maxsize=1)
def morph():
    try:
        # Совместимость pymorphy2 с Python 3.11+.
        if not hasattr(inspect, "getargspec"):
            argspec = namedtuple("ArgSpec", "args varargs keywords defaults")
            inspect.getargspec = lambda func: argspec(*inspect.getfullargspec(func)[:4])
        import pymorphy2
        import pymorphy2_dicts_ru
        return pymorphy2.MorphAnalyzer(path=pymorphy2_dicts_ru.get_path(), lang="ru")
    except Exception as exc:
        logger.warning("Морфологический разбор недоступен. %s", exc)
        return None


@lru_cache(maxsize=60000)
def lemma(token):
    if re.search("[а-я]", token) and (analyzer := morph()) is not None:
        return analyzer.parse(token)[0].normal_form.replace("ё", "е")
    return token
