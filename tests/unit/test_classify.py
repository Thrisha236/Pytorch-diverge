import pytest

from torch_diverge.classify import (
    Cause,
    ProbeResult,
    classify,
    parse_nondeterministic_error,
)
from torch_diverge.compare import CompareResult
from torch_diverge.env import EnvInfo, capture_env
from torch_diverge.replay import Divergence, ReplayResult
from torch_diverge.store import LoaderInfo


def _env(**kw: object) -> EnvInfo:
    base = {
        "cudnn_benchmark": False,
        "deterministic_algorithms": False,
        "cublas_workspace_config": None,
    }
    return capture_env().model_copy(update={**base, **kw})


def _cmp(cause: Cause | None, step: int = 0, replay: bool = False) -> CompareResult:
    return CompareResult(
        diverged=True, step=step, cause=cause, needs_replay=replay, differing_fields=[]
    )


def _replay(op: str | None, module: str = "blk", seq: int = 7) -> ReplayResult:
    d = (
        Divergence(seq=seq, kind="op", phase="forward", module=module, name=op)
        if op
        else None
    )
    m = Divergence(seq=seq + 1, kind="module", phase="forward", module=module, name="Block")
    return ReplayResult(step=0, restore_step=0, diverged=True, first_divergent_op=d,
                        first_divergent_module=m)


def test_env() -> None:
    c = classify(_cmp(Cause.ENV), _env(), [])
    assert c.cause == Cause.ENV and c.fix is None


@pytest.mark.parametrize(
    ("loaders", "step", "expected"),
    [
        ([LoaderInfo(num_workers=2)], 0, Cause.DATA_WORKERS),
        ([LoaderInfo(num_workers=2, shuffle=True)], 0, Cause.DATA_WORKERS),
        ([LoaderInfo(num_workers=2, has_worker_init_fn=True)], 0, Cause.DATA),
        ([LoaderInfo(num_workers=2, has_generator=True)], 0, Cause.DATA),
        ([LoaderInfo(shuffle=True)], 0, Cause.DATA_SHUFFLE),
        ([LoaderInfo(shuffle=True)], 3, Cause.DATA),
        ([LoaderInfo(shuffle=True, has_generator=True)], 0, Cause.DATA),
        ([], 0, Cause.DATA),
    ],
)
def test_data_causes(loaders: list[LoaderInfo], step: int, expected: Cause) -> None:
    c = classify(_cmp(Cause.DATA, step), _env(), loaders)
    assert c.cause == expected
    assert (c.fix is not None) == (expected != Cause.DATA)


def test_seeding() -> None:
    c = classify(_cmp(Cause.SEEDING), _env(), [])
    assert c.cause == Cause.SEEDING and c.fix is not None and c.fix.seed_everything


def _boom() -> ProbeResult:
    raise AssertionError("probe must not run")


def test_cudnn_rule_needs_no_probe() -> None:
    c = classify(_cmp(None, replay=True), _env(cudnn_benchmark=True),
                 [], _replay("aten::convolution"), probe=_boom)
    assert c.cause == Cause.CUDNN_ALGO and c.fix is not None and c.fix.cudnn_deterministic
    assert (c.module, c.op) == ("blk", "aten::convolution")


def test_conv_without_benchmark_falls_through_to_probe() -> None:
    c = classify(_cmp(None, replay=True), _env(), [], _replay("aten::convolution"),
                 probe=lambda: ProbeResult(outcome="diverges"))
    assert c.cause == Cause.UNKNOWN_OP


def test_cublas_rule_needs_no_probe() -> None:
    env = _env(deterministic_algorithms=True)
    c = classify(_cmp(None, replay=True), env, [], _replay("aten::addmm"), probe=_boom)
    assert c.cause == Cause.CUBLAS
    assert c.fix is not None and c.fix.cublas_workspace_config == ":4096:8"


def test_matmul_with_workspace_set_goes_to_probe() -> None:
    env = _env(deterministic_algorithms=True, cublas_workspace_config=":4096:8")
    c = classify(_cmp(None, replay=True), env, [], _replay("aten::addmm"),
                 probe=lambda: ProbeResult(outcome="diverges"))
    assert c.cause == Cause.UNKNOWN_OP


def test_atomic_when_probe_matches() -> None:
    c = classify(_cmp(None, replay=True), _env(), [], _replay("aten::index_add_"),
                 probe=lambda: ProbeResult(outcome="matches"))
    assert c.cause == Cause.ATOMIC_ACCUM and c.fix is not None
    assert c.fix.deterministic_algorithms and c.probe is not None


def test_atomic_when_probe_error_names_accumulation_op() -> None:
    probe = ProbeResult(outcome="error", error_op="index_add_cuda_")
    c = classify(_cmp(None, replay=True), _env(), [], _replay("aten::index_add_"),
                 probe=lambda: probe)
    assert c.cause == Cause.ATOMIC_ACCUM


def test_probe_error_naming_other_op_is_unknown_but_reports_it() -> None:
    probe = ProbeResult(outcome="error", error_op="cumsum_cuda_")
    c = classify(_cmp(None, replay=True), _env(), [], _replay("aten::cumsum"),
                 probe=lambda: probe)
    assert c.cause == Cause.UNKNOWN_OP and "cumsum_cuda_" in c.evidence


def test_unknown_op_and_stack() -> None:
    stacks: list[int] = []

    def stack_probe(seq: int) -> list[str]:
        stacks.append(seq)
        return ["train.py:10 in main"]

    c = classify(_cmp(None, replay=True), _env(), [], _replay("aten::mul", seq=42),
                 probe=lambda: ProbeResult(outcome="diverges"), stack_probe=stack_probe)
    assert c.cause == Cause.UNKNOWN_OP and c.stack == ["train.py:10 in main"]
    assert stacks == [42] and (c.module, c.op) == ("blk", "aten::mul")


def test_unknown_op_fixed_by_deterministic_mode_keeps_fix() -> None:
    c = classify(_cmp(None, replay=True), _env(), [], _replay("aten::mul"),
                 probe=lambda: ProbeResult(outcome="matches"))
    assert c.cause == Cause.UNKNOWN_OP and c.fix is not None and c.fix.deterministic_algorithms


def test_hint_only_when_no_probe() -> None:
    c = classify(_cmp(None, replay=True), _env(), [], _replay("aten::scatter_add_"))
    assert c.cause == Cause.ATOMIC_ACCUM


def test_module_level_fallback_is_unknown() -> None:
    c = classify(_cmp(None, replay=True), _env(), [], _replay(None))
    assert c.cause == Cause.UNKNOWN_OP and c.module == "blk" and c.op is None


@pytest.mark.parametrize(
    ("message", "op"),
    [
        (
            "index_add_cuda_ does not have a deterministic implementation, but you set 'x'.",
            "index_add_cuda_",
        ),
        ("RuntimeError: scatter_add_cuda_kernel does not have a deterministic implementation",
         "scatter_add_cuda_kernel"),
        ("some unrelated failure", None),
    ],
)
def test_parse_nondeterministic_error(message: str, op: str | None) -> None:
    assert parse_nondeterministic_error(message) == op
