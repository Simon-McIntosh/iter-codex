"""The measurement harness: refusals, owners, and the bake-off replay.

The harness is the one place a reader is scored. These tests pin the three
refusals that make a measurement meaningful, prove the interval mathematics
is the repository's existing owners rather than a second derivation here, and
replay the saved decision-model bake-off from its own probabilities to the
figures that record published.
"""

from __future__ import annotations

import json
from pathlib import Path

import pytest

import iter_codex.discovery.base.evaluation as evaluation
import iter_codex.standard_names.benchmark as benchmark
from iter_codex.standard_names.reader_measurement import (
    ArmScores,
    LabelProvenanceNamesArm,
    LabelSet,
    NegativeControlNotRefused,
    Population,
    QuestionForm,
    QuestionQuotesScoredName,
    measure,
)

REPO_ROOT = Path(__file__).resolve().parents[2]
BAKEOFF = (
    REPO_ROOT
    / "docs/evidence/fragments/names-follow-the-rules/decision-model-bakeoff.json"
)


def _small_measurement(**overrides: object) -> dict:
    population = Population(
        names=(
            "alpha_name",
            "beta_name",
            "gamma_name",
            "delta_name",
            "epsilon_name",
            "zeta_name",
        ),
        seeds=(11, 11, 22, 22, 33, 33),
    )
    labels = LabelSet((1, 0, 1, 0, 1, 0), "blind hand read of six items")
    arms = (
        ArmScores("arm_one", (0.9, 0.2, 0.8, 0.3, 0.7, 0.1)),
        ArmScores("arm_two", (0.6, 0.4, 0.5, 0.5, 0.4, 0.6)),
    )
    control = LabelSet((1, 0, 1, 0, 1, 0), "labels produced by arm_one")
    arguments: dict[str, object] = {
        "population": population,
        "question": QuestionForm("noul", "Does this name break a rule?"),
        "labels": labels,
        "arms": arms,
        "negative_control": control,
        "replicates": 50,
        "pair_replicates": 20,
        "bootstrap_seed": 424242,
    }
    arguments.update(overrides)
    return measure(**arguments)


def _replay_record() -> dict:
    record = json.loads(BAKEOFF.read_text())
    samples = record["samples"]
    population = Population(
        names=tuple(sample["name"] for sample in samples),
        seeds=tuple(sample["seed"] for sample in samples),
    )
    labels = LabelSet(
        tuple(sample["broken"] for sample in samples),
        "; ".join(
            f"{entry['path']} rules {entry['rules_version']}"
            for entry in record["label_inputs"]
        ),
    )
    question = QuestionForm(
        "noul", record["question"]["breaks"]["instructions"], asked=False
    )
    arms = [
        ArmScores(
            model,
            tuple(result["probabilities"]),
            spend_usd=result["usd"],
            served_models=tuple(result["served_models"]),
        )
        for model, result in record["models"].items()
    ]
    best = record["best_model"]
    reader = [sample["reader_flag"] for sample in samples]
    arms.append(
        ArmScores(
            "combined",
            tuple(
                1.0 if flagged else probability
                for flagged, probability in zip(
                    reader, record["models"][best]["probabilities"], strict=True
                )
            ),
        )
    )
    arms.append(ArmScores("current_reader", tuple(float(flag) for flag in reader)))
    control = LabelSet(
        tuple(sample["broken"] for sample in samples),
        f"labels produced by {best}",
    )
    return measure(
        population=population,
        question=question,
        labels=labels,
        arms=tuple(arms),
        negative_control=control,
        replicates=2000,
        pair_replicates=50,
    )


@pytest.mark.timeout(600)
def test_replay_reproduces_the_bakeoff_figures() -> None:
    """Replaying the saved probabilities reproduces what the record published.

    Areas, thresholds and counts must be exact; the record stores no bootstrap
    seed, so its bootstrap bounds are allowed to differ by up to 0.01.
    """
    published = json.loads(BAKEOFF.read_text())
    replay = _replay_record()
    published_arms = list(published["models"].items()) + [
        ("combined", published["combined"]),
        ("current_reader", published["current_reader"]),
    ]

    max_area_gap = 0.0
    max_wilson_gap = 0.0
    max_bootstrap_gap = 0.0
    for name, figure in published_arms:
        arm = replay["arms"][name]

        max_area_gap = max(
            max_area_gap, abs(arm["area"]["value"] - figure["auc"]["value"])
        )
        for replay_bound, published_bound in zip(
            arm["area"]["bootstrap_95"], figure["auc"]["bootstrap_95"], strict=True
        ):
            max_bootstrap_gap = max(
                max_bootstrap_gap, abs(replay_bound - published_bound)
            )

        assert len(arm["rotations"]) == len(figure["rotations"]) == 3
        for rotation, old in zip(arm["rotations"], figure["rotations"], strict=True):
            assert rotation["threshold"] == old["threshold"]
            for part in ("calibration", "held_out"):
                assert (
                    rotation[part]["recall"]["count"] == old[part]["detection"]["count"]
                )
                assert (
                    rotation[part]["recall"]["total"] == old[part]["detection"]["total"]
                )
                assert (
                    rotation[part]["false_alarm"]["count"]
                    == old[part]["false_alarm"]["count"]
                )
                assert (
                    rotation[part]["false_alarm"]["total"]
                    == old[part]["false_alarm"]["total"]
                )
                max_wilson_gap = max(
                    max_wilson_gap,
                    *(
                        abs(left - right)
                        for left, right in zip(
                            rotation[part]["recall"]["wilson_95"],
                            old[part]["detection"]["wilson_95"],
                            strict=True,
                        )
                    ),
                    *(
                        abs(left - right)
                        for left, right in zip(
                            rotation[part]["false_alarm"]["wilson_95"],
                            old[part]["false_alarm"]["wilson_95"],
                            strict=True,
                        )
                    ),
                )
        assert arm["pooled"]["threshold"] == figure["pooled_at_most_10pct"]["threshold"]

    assert max_area_gap <= 1e-12, f"areas differ by {max_area_gap}"
    assert max_wilson_gap <= 1e-12, f"Wilson bounds differ by {max_wilson_gap}"
    assert max_bootstrap_gap <= 0.01, f"bootstrap bounds differ by {max_bootstrap_gap}"
    assert replay["bootstrap_seed"] == 20261207
    assert replay["level"] == 0.95

    # The historical question quotes three scored names. A replay never asks
    # it, so the harness records them as an observation; a fresh measurement
    # would refuse the same text.
    assert replay["question"]["asked"] is False
    assert replay["question"]["quoted_scored_names"] == [
        "deuterium_tritium_density_at_limiter",
        "beryllium_density",
        "radius",
    ]
    assert replay["negative_control"]["refused"] is True
    assert replay["negative_control"]["named_arm"] == published["best_model"]

    # Every pair is reported with an interval, and the record carries no tie
    # reported as a win.
    assert len(replay["paired_differences"]) == 45
    for difference in replay["paired_differences"]:
        assert difference["interval"][0] <= difference["interval"][1]


def test_measure_stores_its_own_bootstrap_seed_and_replays_exactly() -> None:
    record = _small_measurement()
    assert record["bootstrap_seed"] == 424242
    assert record["arms"]["arm_one"]["area"]["seed"] == 424242
    for difference in record["paired_differences"]:
        assert difference["seed"] == 424242

    again = _small_measurement()
    assert again["arms"]["arm_one"]["area"] == record["arms"]["arm_one"]["area"]
    assert again["paired_differences"] == record["paired_differences"]


def test_measure_reports_recall_and_specificity_per_seed_rotation() -> None:
    record = _small_measurement()
    rotations = record["arms"]["arm_one"]["rotations"]
    assert [rotation["calibration_seed"] for rotation in rotations] == [11, 22, 33]
    for rotation in rotations:
        assert rotation["test_seeds"] == [
            seed for seed in (11, 22, 33) if seed != rotation["calibration_seed"]
        ]
        for part in ("calibration", "held_out"):
            assert set(rotation[part]) == {"recall", "specificity", "false_alarm"}
            assert (
                rotation[part]["recall"]["wilson_95"][0]
                <= (rotation[part]["recall"]["rate"])
                <= rotation[part]["recall"]["wilson_95"][1]
            )
            assert (
                rotation[part]["specificity"]["wilson_95"][0]
                <= (rotation[part]["specificity"]["rate"])
                <= rotation[part]["specificity"]["wilson_95"][1]
            )


def test_label_set_whose_provenance_names_an_arm_under_test_is_refused() -> None:
    with pytest.raises(LabelProvenanceNamesArm, match="arm_one"):
        _small_measurement(
            labels=LabelSet((1, 0, 1, 0, 1, 0), "verdicts produced by arm_one")
        )


def test_question_quoting_a_scored_name_is_refused() -> None:
    with pytest.raises(QuestionQuotesScoredName, match="gamma_name"):
        _small_measurement(
            question=QuestionForm("noul", "Is gamma_name a conforming name?")
        )


def test_planted_label_set_produced_by_an_arm_is_the_negative_control() -> None:
    """The control is refused, and the record names the refusal."""
    record = _small_measurement()
    assert record["negative_control"]["refused"] is True
    assert record["negative_control"]["named_arm"] == "arm_one"
    assert "label provenance names arm" in record["negative_control"]["reason"]


def test_a_control_that_is_not_refused_stops_the_measurement() -> None:
    with pytest.raises(NegativeControlNotRefused):
        _small_measurement(
            negative_control=LabelSet(
                (1, 0, 1, 0, 1, 0), "blind hand read of six items"
            )
        )


def test_intervals_come_from_the_repository_owners(monkeypatch) -> None:
    """No second Wilson or bootstrap implementation: the owners are called."""
    wilson_calls: list[tuple[int, int]] = []
    bootstrap_calls: list[int] = []
    original_wilson = benchmark.wilson_interval
    original_bootstrap = evaluation.bootstrap_interval

    def counting_wilson(count: int, total: int):
        wilson_calls.append((count, total))
        return original_wilson(count, total)

    def counting_bootstrap(*args, **kwargs):
        bootstrap_calls.append(kwargs.get("n_resamples", 0))
        return original_bootstrap(*args, **kwargs)

    monkeypatch.setattr(benchmark, "wilson_interval", counting_wilson)
    monkeypatch.setattr(evaluation, "bootstrap_interval", counting_bootstrap)

    record = _small_measurement()
    assert wilson_calls, "the Wilson owner was not used"
    assert bootstrap_calls, "the bootstrap owner was not used"
    # Recall and specificity intervals travel with the rates they describe.
    rotation = record["arms"]["arm_one"]["rotations"][0]
    assert rotation["calibration"]["recall"]["count"] == wilson_calls[0][0]
