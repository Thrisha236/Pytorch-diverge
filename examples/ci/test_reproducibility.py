"""Reproducibility tests for CI. Each marked test runs twice and fails on any difference.

    pytest examples/ci -m reproducible --td-report-dir td-reports
"""

import pytest
from tiny_train import train


@pytest.mark.reproducible(steps=6)
def test_training_is_bitwise_reproducible():
    train(6)


@pytest.mark.reproducible(steps=3, ckpt_every=3)
def test_short_run_is_bitwise_reproducible():
    train(3)
