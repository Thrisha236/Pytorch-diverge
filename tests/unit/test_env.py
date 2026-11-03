import torch

from torch_diverge.env import capture_env, diff_env


def test_capture_fields() -> None:
    env = capture_env()
    assert env.torch == torch.__version__
    assert env.python and env.numpy and env.os
    assert env.deterministic_algorithms is torch.are_deterministic_algorithms_enabled()
    assert env.cudnn_benchmark is torch.backends.cudnn.benchmark


def test_cublas_env_var(monkeypatch) -> None:  # type: ignore[no-untyped-def]
    monkeypatch.setenv("CUBLAS_WORKSPACE_CONFIG", ":4096:8")
    assert capture_env().cublas_workspace_config == ":4096:8"
    monkeypatch.delenv("CUBLAS_WORKSPACE_CONFIG")
    assert capture_env().cublas_workspace_config is None


def test_diff_env() -> None:
    a = capture_env()
    assert diff_env(a, a) == {}
    b = a.model_copy(update={"torch": "0.0.0", "gpu_name": "T4"})
    d = diff_env(a, b)
    assert set(d) == {"torch", "gpu_name"}
    assert d["torch"] == (a.torch, "0.0.0")


def test_json_roundtrip() -> None:
    env = capture_env()
    assert type(env).model_validate_json(env.model_dump_json()) == env
