"""Owner: E. Feedback rows from production are cleaned before retraining."""

import numpy as np
import pytest

pytest.importorskip("prefect")

from dropout.data import TARGET, load_data  # noqa: E402
from dropout.features import FEATURES  # noqa: E402
from dropout.pipeline import combine_with_feedback  # noqa: E402


def test_no_feedback_returns_none():
    assert combine_with_feedback(None) is None


def test_incomplete_feedback_rows_are_dropped():
    feedback = load_data().head(5)[FEATURES + [TARGET]].copy()
    feedback.loc[feedback.index[0], TARGET] = None
    feedback.loc[feedback.index[1], "Admission grade"] = np.nan
    cleaned = combine_with_feedback(feedback)
    assert len(cleaned) == 3
    assert list(cleaned.columns) == FEATURES + [TARGET]


@pytest.fixture
def flow_dependencies(monkeypatch):
    """Exercise flow decisions without launching a Prefect server or training."""
    from unittest.mock import Mock

    from dropout import pipeline

    df = load_data().head(5)
    result = {
        "best": {"name": "comparison", "cv_macro_f1_mean": 0.72},
        "registered": {"name": "soft_voting_ensemble", "cv_macro_f1_mean": 0.70},
        "version": "7",
    }
    logger = Mock()
    trainer = Mock(return_value=result)
    feedback_loader = Mock(return_value=None)
    monkeypatch.setattr(pipeline, "get_run_logger", lambda: logger)
    monkeypatch.setattr(pipeline, "load_dataset", lambda: df)
    monkeypatch.setattr(pipeline, "validate", pipeline.validate.fn)
    monkeypatch.setattr(pipeline, "train_and_register", trainer)
    monkeypatch.setattr(pipeline, "load_feedback", feedback_loader)
    return pipeline, df, trainer, feedback_loader, logger


def test_flow_reports_registered_model_separately_and_skips_feedback(flow_dependencies):
    pipeline, df, trainer, feedback_loader, logger = flow_dependencies

    result = pipeline.training_flow.fn(reason="drift")

    assert result == {
        "best_cv_model": "comparison",
        "registered_model": "soft_voting_ensemble",
        "version": "7",
        "n_extra": 0,
    }
    feedback_loader.assert_not_called()
    trainer.assert_called_once_with(df, None, "drift")
    logger.info.assert_any_call(
        "Registered deployment model %s (cv macro F1 %.4f) as version %s",
        "soft_voting_ensemble",
        0.70,
        "7",
    )


def test_flow_forwards_explicit_feedback(flow_dependencies):
    pipeline, df, trainer, feedback_loader, _ = flow_dependencies
    feedback = df[FEATURES + [TARGET]].head(2)
    feedback_loader.return_value = feedback

    result = pipeline.training_flow.fn(include_feedback=True, reason="manual")

    feedback_loader.assert_called_once_with()
    trainer.assert_called_once_with(df, feedback, "manual")
    assert result["n_extra"] == 2


def test_feedback_without_database_returns_none(monkeypatch):
    from dropout import config, pipeline

    monkeypatch.setattr(config, "DATABASE_URL", None)
    assert pipeline.load_feedback.fn() is None


def test_feedback_uses_database_interface_and_filters_incomplete_rows(monkeypatch):
    import json

    from sqlalchemy import create_engine, text

    from dropout import config, db, pipeline

    engine = create_engine("sqlite://")
    records = load_data().head(3)[FEATURES].to_dict(orient="records")
    records[1]["Admission grade"] = None
    with engine.begin() as conn:
        conn.execute(
            text(
                "CREATE TABLE predictions "
                "(features TEXT, prediction TEXT, ground_truth TEXT)"
            )
        )
        for features, label in zip(records, ["Dropout", "Graduate", None], strict=True):
            conn.execute(
                text("INSERT INTO predictions VALUES (:features, :prediction, :label)"),
                {
                    "features": json.dumps(features),
                    "prediction": "Graduate",
                    "label": label,
                },
            )
    monkeypatch.setattr(config, "DATABASE_URL", "sqlite://")
    monkeypatch.setattr(db, "get_engine", lambda url: engine)
    try:
        feedback = pipeline.load_feedback.fn()
        assert list(feedback.columns) == FEATURES + [TARGET]
        assert len(feedback) == 1
        assert feedback.iloc[0][TARGET] == "Dropout"
    finally:
        engine.dispose()


def test_training_task_passes_feedback_and_reason(monkeypatch):
    from unittest.mock import Mock

    from dropout import pipeline

    df = load_data().head(5)
    feedback = df[FEATURES + [TARGET]].head(1)
    experiments = Mock(return_value={"version": "7"})
    monkeypatch.setattr(pipeline, "run_experiments", experiments)

    assert pipeline.train_and_register.fn(df, feedback, "manual") == {"version": "7"}
    experiments.assert_called_once_with(df=df, extra_train=feedback, run_tag="manual")
