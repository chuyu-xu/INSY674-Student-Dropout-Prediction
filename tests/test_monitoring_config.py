"""Owner: A. Monitoring is configured as code and matches the app settings."""

import json
from pathlib import Path

import yaml

from dropout import config

ROOT = Path(__file__).resolve().parents[1]
GRAFANA = ROOT / "monitoring" / "grafana"


def test_dashboard_covers_traffic_latency_errors_and_drift():
    dashboard = json.loads(
        (GRAFANA / "dashboards" / "dropout-monitoring.json").read_text()
    )
    titles = " ".join(p["title"].lower() for p in dashboard["panels"])
    for keyword in ["request rate", "latency", "errors", "drift"]:
        assert keyword in titles


def test_drift_alert_uses_same_threshold_as_monitor():
    alerts = yaml.safe_load(
        (GRAFANA / "provisioning" / "alerting" / "alerts.yml").read_text()
    )
    rule = next(
        r for g in alerts["groups"] for r in g["rules"] if r["uid"] == "data-drift"
    )
    threshold_step = next(d for d in rule["data"] if d["refId"] == rule["condition"])
    params = threshold_step["model"]["conditions"][0]["evaluator"]["params"]
    assert params[0] == config.DRIFT_THRESHOLD


def test_prometheus_scrapes_the_api():
    prom = yaml.safe_load(
        (ROOT / "monitoring" / "prometheus" / "prometheus.yml").read_text()
    )
    targets = [
        t
        for job in prom["scrape_configs"]
        for s in job["static_configs"]
        for t in s["targets"]
    ]
    assert "api:8000" in targets
