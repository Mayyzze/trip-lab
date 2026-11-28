"""Rates, confusion matrix and corrected pass rate, edge cases first."""

import pytest
from metrics import (
    Confusion,
    Rate,
    check_rate,
    confusion,
    corrected_pass_rate,
    pass_all,
)


def test_a_check_rate_counts_applicable_items_only():
    rate = check_rate(["pass", "fail", "not_applicable", "pass"])

    assert rate == Rate(2, 3)
    assert rate.value == pytest.approx(2 / 3)


@pytest.mark.parametrize("statuses", [[], ["not_applicable"]])
def test_a_rate_without_applicable_items_is_undefined(statuses: list):
    assert check_rate(statuses).value is None


def test_pass_all_needs_every_applicable_check():
    items = [
        ["pass", "not_applicable"],
        ["pass", "fail"],
        ["not_applicable", "not_applicable"],  # nothing applies: not counted
    ]

    assert pass_all(items) == Rate(1, 2)


def test_the_confusion_matrix_treats_consistent_as_positive():
    pairs = [(True, True)] * 3 + [(True, False)] + [(False, True)] * 2 + [(False, False)] * 4

    matrix = confusion(pairs)

    assert matrix == Confusion(tp=3, fn=1, fp=2, tn=4)
    assert matrix.tpr == Rate(3, 4)
    assert matrix.tnr == Rate(4, 6)


def test_without_negatives_the_tnr_is_undefined_not_zero():
    matrix = confusion([(True, True), (True, False)])

    assert matrix.tnr.value is None
    assert matrix.tpr.value == 0.5


def test_an_empty_set_has_no_rate():
    matrix = confusion([])

    assert matrix.tpr.value is None and matrix.tnr.value is None


def test_the_corrected_pass_rate_follows_rogan_gladen():
    # A true rate of 0.5 seen through TPR 0.9 and TNR 0.8 is observed as 0.45 + 0.10.
    assert corrected_pass_rate(0.55, 0.9, 0.8) == pytest.approx(0.5)


def test_a_perfect_judge_changes_nothing():
    assert corrected_pass_rate(0.7, 1.0, 1.0) == pytest.approx(0.7)


@pytest.mark.parametrize(("observed", "expected"), [(0.05, 0.0), (0.99, 1.0)])
def test_the_corrected_rate_is_clamped(observed: float, expected: float):
    assert corrected_pass_rate(observed, 0.9, 0.8) == expected


@pytest.mark.parametrize(
    ("observed", "tpr", "tnr"),
    [
        (None, 0.9, 0.9),
        (0.5, None, 0.9),
        (0.5, 0.9, None),
        (0.5, 0.5, 0.5),  # no better than chance
        (0.5, 0.7, 0.3),  # the same, with a float sum that is not exactly 1
        (0.5, 0.2, 0.3),  # worse than chance
    ],
)
def test_the_corrected_rate_can_be_undefined(
    observed: float | None, tpr: float | None, tnr: float | None
):
    assert corrected_pass_rate(observed, tpr, tnr) is None
