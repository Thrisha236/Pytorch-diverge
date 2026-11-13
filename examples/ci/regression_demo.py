"""A CONTROLLED FAILURE: a reproducibility regression injected on purpose (step 2).

Not collected by a normal `pytest examples/ci` run (the file name does not match test_*.py). The
workflow runs it by name to prove the gate catches a real regression:

    pytest examples/ci/regression_demo.py --td-report-dir td-reports-regression   # exits 1
"""

import pytest
from tiny_train import train


@pytest.mark.reproducible(steps=4)
def test_injected_regression():
    train(4, noise_step=2)
