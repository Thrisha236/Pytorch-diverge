"""A CONTROLLED INFRASTRUCTURE ERROR: the check cannot be carried out, which says nothing about
determinism. The gate must report it differently from a divergence (exit 70, not 1).

    pytest examples/ci/infrastructure_demo.py --td-report-dir td-reports-infra   # exits 70
"""

import pytest


@pytest.mark.reproducible(steps=3)
def test_the_data_is_unavailable():
    raise RuntimeError("could not download the dataset (simulated)")
