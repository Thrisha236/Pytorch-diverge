"""The `reproducible` marker, exercised through pytester (a pytest run inside this one)."""

import pytest

pytest_plugins = ["pytester"]

HEADER = """
import numpy as np
import pytest
import torch
import torch_diverge as td

ran = []


def _train(steps, seed=True, dropout=0.0, noise_step=None):
    if seed:
        np.random.seed(0)
        torch.manual_seed(0)
    model = torch.nn.Sequential(
        torch.nn.Linear(4, 8), torch.nn.Dropout(dropout), torch.nn.Linear(8, 1)
    )
    opt = torch.optim.SGD(model.parameters(), lr=0.1)
    td.auto(model=model, optimizer=opt)
    private = np.random.default_rng()  # OS entropy: stands in for a non-deterministic kernel
    for step in range(steps):
        batch = torch.randn(5, 4, generator=torch.Generator().manual_seed(step))
        with td.step(step, batch=batch):
            ran.append(step)
            loss = model(batch).pow(2).mean()
            loss.backward()
            if noise_step == step:
                model[0].weight.grad += 1e-3 * torch.from_numpy(
                    private.standard_normal((8, 4)).astype(np.float32))
            opt.step()
            opt.zero_grad()
"""


def _run(pytester: pytest.Pytester, body: str) -> pytest.RunResult:
    pytester.makepyfile(HEADER + body)
    return pytester.runpytest_subprocess("-p", "no:cacheprovider")  # torch cannot be re-imported


def test_reproducible_training_passes_and_runs_twice(pytester: pytest.Pytester) -> None:
    result = _run(pytester, """
@pytest.mark.reproducible(steps=3)
def test_training_is_deterministic():
    _train(3)


def test_ran_exactly_twice():
    assert ran == [0, 1, 2, 0, 1, 2]
""")
    result.assert_outcomes(passed=2)


def test_steps_limits_each_run(pytester: pytest.Pytester) -> None:
    result = _run(pytester, """
@pytest.mark.reproducible(steps=2)
def test_training_is_deterministic():
    _train(5)


def test_only_two_steps_ran_each_time():
    assert ran == [0, 1, 0, 1]
""")
    result.assert_outcomes(passed=2)


def test_unseeded_dropout_fails_naming_seeding(pytester: pytest.Pytester) -> None:
    result = _run(pytester, """
@pytest.mark.reproducible(steps=2)
def test_training_is_deterministic():
    _train(2, seed=False, dropout=0.5)
""")
    result.assert_outcomes(failed=1)
    out = result.stdout.str()
    assert "not reproducible" in out and "step 0" in out and "SEEDING" in out


def test_in_step_nondeterminism_points_to_the_cli(pytester: pytest.Pytester) -> None:
    result = _run(pytester, """
@pytest.mark.reproducible(steps=4)
def test_training_is_deterministic():
    _train(4, noise_step=2)
""")
    result.assert_outcomes(failed=1)
    out = result.stdout.str()
    assert "step 2" in out and "inside the step" in out and "torch-diverge run" in out


def test_test_that_records_nothing_fails_with_help(pytester: pytest.Pytester) -> None:
    result = _run(pytester, """
@pytest.mark.reproducible(steps=2)
def test_training_is_deterministic():
    pass
""")
    result.assert_outcomes(failed=1)
    assert "td.auto" in result.stdout.str()


def test_unmarked_tests_are_untouched(pytester: pytest.Pytester) -> None:
    result = _run(pytester, """
calls = []


def test_plain():
    calls.append(1)


def test_called_once():
    assert calls == [1]
""")
    result.assert_outcomes(passed=2)


def test_recorder_state_is_restored(pytester: pytest.Pytester) -> None:
    result = _run(pytester, """
import os


@pytest.mark.reproducible(steps=2)
def test_training_is_deterministic():
    _train(2)


def test_nothing_leaks():
    assert td._recorder is None
    assert "TORCH_DIVERGE_OUT" not in os.environ
""")
    result.assert_outcomes(passed=2)
