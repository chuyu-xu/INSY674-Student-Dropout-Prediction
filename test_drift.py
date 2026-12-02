
"""Owner: C. Drift injection, detection and the retraining trigger."""

from datetime import datetime, timedelta, timezone

import pytest

from dropout.drift import inject_drift, should_retrain

GRADE = "Curricular units 1st sem (grade)"
AGE = "Age at enrollment"


def test_inject_drift_shifts_expected_columns(data_split):
    _, X_test, _, _ = data_split
    drifted = inject_drift(X_test)
    assert drifted[GRADE].mean() < X_test[GRADE].mean()
    assert drifted[AGE].mean() > X_test[AGE].mean()
    assert drifted.shape == X_test.shape


def test_inject_drift_does_not_modify_input(data_split):
    _, X_test, _, _ = data_split
    before = X_test.copy()
    inject_drift(X_test)
    assert X_test.equals(before)


def test_injected_drift_is_detected(data_split):
    pytest.importorskip("evidently")
    from dropout.drift import detect_drift

    X_train, X_test, _, _ = data_split
    clean = detect_drift(X_train, X_test.sample(300, random_state=0))
    drifted = detect_drift(X_train, inject_drift(X_test.sample(300, random_state=0)))
    assert not clean["drift_detected"]
    assert drifted["drift_detected"]
    assert drifted["share_drifted_features"] > clean["share_drifted_features"]


NOW = datetime(2026, 12, 1, 12, 0, tzinfo=timezone.utc)


def test_retrain_when_drift_and_no_previous_retrain():
    assert should_retrain(True, None, NOW, cooldown_minutes=30, enabled=True)


def test_no_retrain_without_drift():
    assert not should_retrain(False, None, NOW, cooldown_minutes=30, enabled=True)


def test_no_retrain_inside_cooldown():
    recent = NOW - timedelta(minutes=10)
    assert not should_retrain(True, recent, NOW, cooldown_minutes=30, enabled=True)


def test_retrain_again_after_cooldown():
    old = NOW - timedelta(minutes=45)
    assert should_retrain(True, old, NOW, cooldown_minutes=30, enabled=True)
