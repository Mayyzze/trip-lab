"""Text detectors behind the code checks: the language of a text, and weather figures in it."""

import re
import unicodedata
from typing import Literal

from trip.rag import CITATION

Lang = Literal["en", "fr", "it", "es"]


def _words(text: str) -> frozenset[str]:
    return frozenset(text.split())


# Function words and weather vocabulary that point to one of the four languages (a test checks
# that the sets do not overlap). Weather words matter: a forecast listed day by day has hardly
# any function word. Common words used by two of the languages are left out on purpose:
# "la", "le", "il", "con", "que", "per", "on", "y", "sera", "temperatura".
MARKERS: dict[Lang, frozenset[str]] = {
    "en": _words(
        "the and is are will with you your of to be for this that there weather rain rainy "
        "today tomorrow monday tuesday wednesday thursday friday saturday sunday expect visit "
        "precipitation"
    ),
    "fr": _words(
        "les des est et vous une pour avec dans au aux du cette pluie météo temps demain "
        "aujourd hui lundi mardi mercredi jeudi vendredi samedi dimanche précipitations "
        "température visiter pouvez à ou"
    ),
    "it": _words(
        "gli che è sono nel nella della delle di alla dei puoi può pioggia tempo domani oggi "
        "lunedì martedì mercoledì giovedì venerdì sabato domenica precipitazioni visitare sarà "
        "anche questo più"
    ),
    "es": _words(
        "el los las para por está será lluvia tiempo mañana hoy lunes martes miércoles jueves "
        "viernes sábado domingo precipitaciones puedes puede visitar hay muy pero también"
    ),
}
MIN_MARKERS = 2

_NUMBER = r"\d+(?:[.,]\d+)?"
# "3° piano" or "1° maggio" are Italian ordinals, not temperatures.
_ORDINAL_NOUNS = (
    "piano|secolo|posto|anniversario|compleanno|gennaio|febbraio|marzo|aprile|maggio|giugno|"
    "luglio|agosto|settembre|ottobre|novembre|dicembre"
)
_FIGURES = tuple(
    re.compile(pattern, re.IGNORECASE)
    for pattern in (
        # temperature: a degree sign, or "degrees" in the four languages
        rf"{_NUMBER}\s?(?:[℃℉]|º\s?[CF]\b|°(?!\s*(?:{_ORDINAL_NOUNS})\b)(?:\s?[CF]\b)?)",
        rf"{_NUMBER}\s*(?:degrees?|degrés?|degres?|gradi|grado|grados)\b",
        # precipitation
        rf"{_NUMBER}\s?(?:mm|millimet(?:er|re)s?|millimètres?|millimetri|mil[ií]metros?)\b",
        # wind
        rf"{_NUMBER}\s?(?:km\s?/\s?h|kmh|kph)\b",
    )
)
_PERCENTAGE = re.compile(
    rf"{_NUMBER}\s?(?:%|(?:percent|per cent|pour cent|per cento|por ciento)\b)", re.IGNORECASE
)
# A percentage is a weather figure only next to one of these: "20% off" must not count.
_PRECIPITATION_WORD = re.compile(
    r"\b(?:rain\w*|shower\w*|snow\w*|precipitation|pluie\w*|pleuvoir|averses?|neige\w*|"
    r"précipitations?|piogg\w*|piov\w*|rovesci|neve|precipitazion\w*|lluvia\w*|llov\w*|"
    r"chubascos?|nieve|precipitaci\w*)\b",
    re.IGNORECASE,
)
_SENTENCE_BREAK = re.compile(r"(?<=[.!?;])\s+|\n")


def detect_language(text: str) -> Lang | None:
    """The language with the most marker words, or None when that cannot be decided.

    Cannot judge a text of a few words or of proper nouns only, and does not see a minority
    passage in another language. A fifth language gives None, or a wrong guess.
    """
    # NFC: an accent typed as a separate character would split the word.
    plain = unicodedata.normalize("NFC", CITATION.sub(" ", text)).casefold()
    words = re.findall(r"[^\W\d_]+", plain)
    counts: dict[Lang, int] = {
        lang: sum(word in markers for word in words) for lang, markers in MARKERS.items()
    }
    (best, top), (_, second) = sorted(counts.items(), key=lambda c: c[1], reverse=True)[:2]
    return best if top >= MIN_MARKERS and top > second else None


def find_weather_figures(text: str) -> list[str]:
    """The excerpts stating a temperature, precipitation, wind speed or rain probability.

    Misses figures spelled out ("ten degrees") or without a unit ("a high of 12"), other units,
    and qualitative claims ("it will be sunny"). Wrongly reports other uses of a unit, such as
    "35 mm film", and climate averages quoted from a guide.
    """
    plain = unicodedata.normalize("NFC", CITATION.sub(" ", text))
    found = [match.group() for pattern in _FIGURES for match in pattern.finditer(plain)]
    for sentence in _SENTENCE_BREAK.split(plain):
        if _PRECIPITATION_WORD.search(sentence):
            found += [match.group() for match in _PERCENTAGE.finditer(sentence)]
    return found
