"""Weather figures and language detection in English, French, Italian and Spanish."""

from itertools import combinations

import pytest
from detectors import MARKERS, Lang, detect_language, find_weather_figures

FIGURES = [
    # English
    "A high of 12 °C.",
    "Lows near -3°C.",
    "Around 54 °F.",
    "It will be 12 degrees.",
    "Expect 4.5 mm of rain.",
    "Winds up to 30 km/h.",
    "There is a 70% chance of rain.",
    "Rain is likely (40 percent).",
    # French
    "Jusqu'à 9 degrés.",
    "Entre 3 et 9 °C.",
    "Prévoyez 12,5 mm.",
    "Vent à 25 km / h.",
    "Probabilité de pluie : 60 %.",
    "70 pour cent de risque d'averses.",
    # Italian
    "Massima di 11 gradi.",
    "Minima 2°, massima 8°.",
    "Circa 7 millimetri.",
    "Probabilità di pioggia del 80%.",
    # Spanish
    "Máxima de 15 grados.",
    "Unos 14ºC.",
    "Se esperan 6 milímetros.",
    "Viento de 20 kmh.",
    "Un 30 % de probabilidad de lluvia.",
]

NOT_FIGURES = [
    "A 10-minute walk from the centre.",
    "Visit 2 museums.",
    "Come on December 5.",
    "Le 5 décembre, à 20 h.",
    "Take tram n° 5.",
    "La mostra è al 3° piano.",
    "Il 1° maggio è festa.",
    "El 1º piso del museo.",
    "Students get 20% off.",
    "Tickets cost 15 €. It may rain.",  # the percentage rule needs a percentage
    "Rainy days are common.\nEntry is 50% cheaper on Sundays.",  # not the same sentence
    "The tower is 75 m high, 3 km away.",
    "See the aquarium [lisbon#12].",
    "Built in 1998.",
    "",
]


@pytest.mark.parametrize("text", FIGURES)
def test_a_weather_figure_is_found(text: str):
    assert find_weather_figures(text)


@pytest.mark.parametrize("text", NOT_FIGURES)
def test_other_numbers_are_not_weather_figures(text: str):
    assert find_weather_figures(text) == []


def test_every_figure_of_a_text_is_returned():
    text = "Monday: 3 °C to 9 °C, 2 mm, 60% chance of rain."

    assert find_weather_figures(text) == ["3 °C", "9 °C", "2 mm", "60%"]


@pytest.mark.parametrize(
    "text",
    ["It will be sunny.", "Ten degrees at most.", "A high of 12 tomorrow."],
)
def test_the_documented_blind_spots(text: str):
    assert find_weather_figures(text) == []


@pytest.mark.parametrize(
    ("lang", "text"),
    [
        ("en", "Saturday: min 3 °C, max 9 °C, precipitation 0 mm."),
        ("fr", "Samedi : min 3 °C, max 9 °C, précipitations 0 mm."),
        ("it", "Sabato: min 3 °C, max 9 °C, precipitazioni 0 mm.\nDomenica: pioggia."),
        ("es", "Sábado: mín. 3 °C, máx. 9 °C, precipitaciones 0 mm.\nDomingo: lluvia."),
        ("en", "If it rains, you can visit the Oceanário [lisbon#1]."),
        ("fr", "S'il pleut, vous pouvez visiter les musées de la ville [bordeaux#2]."),
        ("it", "Se piove, puoi visitare il Museo Egizio, che è nel centro [turin#3]."),
        ("es", "Puedes comer muy bien en el barrio del Realejo [granada#4]."),
    ],
)
def test_the_language_of_a_short_answer(lang: Lang, text: str):
    assert detect_language(text) == lang


@pytest.mark.parametrize(
    "text",
    ["Oceanário.", "Museu Nacional do Azulejo [lisbon#2]", "3 °C - 9 °C, 0 mm", ""],
)
def test_a_text_without_enough_words_is_undetermined(text: str):
    assert detect_language(text) is None


def test_a_decomposed_accent_is_read_like_a_composed_one():
    decomposed = "Météo : précipitations."

    assert detect_language(decomposed) == "fr"


@pytest.mark.parametrize(("first", "second"), list(combinations(MARKERS, 2)))
def test_no_marker_word_belongs_to_two_languages(first: Lang, second: Lang):
    assert MARKERS[first] & MARKERS[second] == set()
