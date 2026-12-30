"""Tests for benchmark contamination limits and score configuration."""

from coordinated_influence_detector.benchmarks.cresci import isolation_forest_evaluation as evaluation
from coordinated_influence_detector import config


def test_resolve_contamination_caps_at_sklearn_limit():
    assert evaluation.resolve_contamination(0.6846064064323694) == 0.5
    assert evaluation.resolve_contamination(0.3) == 0.3
    assert evaluation.resolve_contamination(0.01) == 0.01

def test_config_weights_are_defined_and_normalized():
    assert config.COMPOSITE_WEIGHTS["anomaly"] == 0.30
    assert config.WEIGHTS == config.COMPOSITE_WEIGHTS
    assert abs(sum(config.WEIGHTS.values()) - 1.0) <= 1e-9
    config.validate_config()
