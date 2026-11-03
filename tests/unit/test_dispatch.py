import torch

from torch_diverge.recorder import dispatch


def test_available() -> None:
    assert dispatch.available()


def test_op_logging_records_names_and_outputs() -> None:
    seen: list[tuple[str, object]] = []
    with dispatch.op_logging(lambda name, out: seen.append((name, out))):
        torch.ones(2) + torch.ones(2)
    names = [n for n, _ in seen]
    assert "aten::add" in names
    out = next(o for n, o in seen if n == "aten::add")
    assert isinstance(out, torch.Tensor) and torch.equal(out, torch.full((2,), 2.0))


def test_in_backward_flag() -> None:
    x = torch.ones(3, requires_grad=True)
    flags: list[bool] = []
    with dispatch.op_logging(lambda name, out: flags.append(dispatch.in_backward())):
        y = (x * 2).sum()
        n_forward = len(flags)
        y.backward()
    assert n_forward > 0 and not any(flags[:n_forward])
    assert any(flags[n_forward:])
    assert not dispatch.in_backward()


def test_mode_is_removed_after_exit() -> None:
    seen: list[str] = []
    with dispatch.op_logging(lambda name, out: seen.append(name)):
        pass
    torch.ones(1) + 1
    assert seen == []
