"""Rates, confusion matrix and corrected pass rate. Pure: None stands for an undefined rate."""

from collections.abc import Iterable
from dataclasses import dataclass

from records import Status


@dataclass(frozen=True)
class Rate:
    passed: int
    total: int

    @property
    def value(self) -> float | None:
        return self.passed / self.total if self.total else None


@dataclass(frozen=True)
class Confusion:
    """Judge against human. Positive = "consistent"."""

    tp: int = 0  # human pass, judge pass
    fn: int = 0  # human pass, judge fail
    fp: int = 0  # human fail, judge pass
    tn: int = 0  # human fail, judge fail

    @property
    def tpr(self) -> Rate:
        return Rate(self.tp, self.tp + self.fn)

    @property
    def tnr(self) -> Rate:
        return Rate(self.tn, self.tn + self.fp)


def check_rate(statuses: Iterable[Status]) -> Rate:
    """Passes over applicable items only."""
    applicable = [s for s in statuses if s != "not_applicable"]
    return Rate(applicable.count("pass"), len(applicable))


def pass_all(per_item: Iterable[Iterable[Status]]) -> Rate:
    """Items whose applicable checks all pass, among the items with at least one."""
    outcomes = [
        all(s == "pass" for s in applicable)
        for statuses in per_item
        if (applicable := [s for s in statuses if s != "not_applicable"])
    ]
    return Rate(sum(outcomes), len(outcomes))


def confusion(pairs: Iterable[tuple[bool, bool]]) -> Confusion:
    """From (human says consistent, judge says consistent) pairs."""
    seen = list(pairs)
    return Confusion(
        tp=seen.count((True, True)),
        fn=seen.count((True, False)),
        fp=seen.count((False, True)),
        tn=seen.count((False, False)),
    )


def corrected_pass_rate(
    observed: float | None, tpr: float | None, tnr: float | None
) -> float | None:
    """Rogan-Gladen estimate of the true pass rate from the judge's, clamped to [0, 1].

    None if a rate is undefined or if the judge is no better than chance (TPR + TNR <= 1).
    Assumes that TPR and TNR measured on the labels also hold on the run, and says nothing
    about their uncertainty.
    """
    if observed is None or tpr is None or tnr is None:
        return None
    denominator = tpr + tnr - 1
    # Not "<= 0": 0.7 + 0.3 - 1 is a tiny non-zero float.
    if denominator <= 1e-9:
        return None
    return min(1.0, max(0.0, (observed + tnr - 1) / denominator))
