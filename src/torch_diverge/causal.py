"""Causal divergence analysis: which operation introduced a difference, which only carried it.

Two replays of the same step each leave a log of aten operations with the fingerprints of the
tensors that went in and came out. This module aligns the two logs and labels every operation:

  MATCHING                          inputs and outputs are bitwise equal
  DIVERGENCE_INTRODUCER_CANDIDATE   inputs equal, outputs differ: the operation (or what it ran on,
                                    outside the traced operations) made the difference
  PROPAGATED_DIVERGENCE             an input already differed, so the output difference may only
                                    be carried over
  UNRESOLVED_ALIGNMENT              the operation could not be paired with one in the other run, or
                                    the evidence to classify it is missing

An operation-level difference is evidence, not proof of a root cause: a candidate may be the
real source (a non-deterministic kernel), or may be fed by something the trace cannot see. The
analysis says how sure it is and what it could not see. It never stores tensor data, only the
BLAKE2b fingerprints and magnitude statistics already in the logs.

Alignment is by identity, not by position: an operation is identified by its phase, module,
operation name, which call of the module it ran in, and how many times the same operation ran
before it in that call. Operations that cannot be paired, that changed shape, overload or arity,
or that could be paired in more than one way are reported as unresolved instead of being
matched by guesswork.
"""

from __future__ import annotations

import difflib
from bisect import bisect_left
from typing import Any, Final, Literal

from pydantic import BaseModel

from torch_diverge.fingerprint import TensorFingerprint, is_unhashable
from torch_diverge.recorder.arguments import GENERATOR, is_unsupported
from torch_diverge.recorder.fine import PARTIAL, FineEntry

MATCHING: Final = "MATCHING"
INTRODUCER: Final = "DIVERGENCE_INTRODUCER_CANDIDATE"
PROPAGATED: Final = "PROPAGATED_DIVERGENCE"
UNRESOLVED: Final = "UNRESOLVED_ALIGNMENT"

Label = Literal[
    "MATCHING", "DIVERGENCE_INTRODUCER_CANDIDATE", "PROPAGATED_DIVERGENCE", "UNRESOLVED_ALIGNMENT"
]
Status = Literal["identical", "candidate_found", "unresolved", "no_op_trace"]
Confidence = Literal["high", "medium", "low", "none"]

_LIST_CAP = 25
_DIFF_CAP = 4_000_000  # largest group (product of the two sizes) that is diffed
_ALT_SCAN = 8  # how many same-evidence calls the swap check looks at
_ARG_CAP = 16  # arguments kept per operation in the evidence
_Group = tuple[str, str | None, str, int | None]


class TensorComparison(BaseModel):
    index: int
    shape: tuple[int, ...]
    dtype: str
    hash_a: str | None
    hash_b: str | None
    equal: bool | None  # None: at least one side could not be fingerprinted


class ArgumentComparison(BaseModel):
    """One non-tensor argument (a dimension, a flag, a scalar, a dtype) in both runs."""

    name: str
    value_a: str | None
    value_b: str | None
    equal: bool | None  # None: it has no canonical form, so it cannot be compared


class OpEvidence(BaseModel):
    classification: Label
    reason: str | None = None
    seq_a: int | None = None
    seq_b: int | None = None
    name: str
    schema_name: str | None = None
    phase: str
    module: str | None = None
    module_call: int | None = None
    invocation: int | None = None
    site: str | None = None  # Python source line that issued the operation, when known
    inputs: list[TensorComparison] = []
    outputs: list[TensorComparison] = []
    arguments: list[ArgumentComparison] = []  # differing or uncomparable ones first
    l2_delta: float | None = None
    max_abs_a: float | None = None
    max_abs_b: float | None = None
    # Place on run A's timeline; operations that ran only in run B sit just after the last
    # aligned operation that preceded them.
    position: float = 0.0


class CausalAnalysis(BaseModel):
    status: Status
    confidence: Confidence
    ops_a: int = 0
    ops_b: int = 0
    aligned: int = 0
    counts: dict[str, int] = {}
    last_matching: OpEvidence | None = None
    first_candidate: OpEvidence | None = None
    other_candidates: list[OpEvidence] = []
    propagated: list[OpEvidence] = []
    propagated_total: int = 0
    unresolved: list[OpEvidence] = []
    unresolved_total: int = 0
    missing_evidence: list[str] = []
    notes: list[str] = []


# ------------------------------------------------------------------ alignment


def _group_key(e: FineEntry) -> _Group:
    return (e.phase, e.module, e.name, e.module_call)


def _groups(ops: list[FineEntry]) -> dict[_Group, list[int]]:
    out: dict[_Group, list[int]] = {}
    for i, e in enumerate(ops):
        out.setdefault(_group_key(e), []).append(i)
    return out


def _align(
    ops_a: list[FineEntry], ops_b: list[FineEntry]
) -> tuple[list[tuple[int, int]], int]:
    """Pair operations by identity: same phase, module, operation and module call, then the n-th
    occurrence with the n-th. When the two runs executed the operation a different number of times
    in a group, occurrence order would shift every later call; instead the calls are diffed on
    their exact evidence (input and output hashes) and only calls inside a stretch that differs in
    length stay unpaired. Returns the pairs and how many were paired by evidence."""
    ga, gb = _groups(ops_a), _groups(ops_b)
    pairs: list[tuple[int, int]] = []
    by_evidence = 0
    for key in ga.keys() | gb.keys():
        la, lb = ga.get(key, []), gb.get(key, [])
        if len(la) == len(lb) or not la or not lb or len(la) * len(lb) > _DIFF_CAP:
            pairs.extend(zip(la, lb, strict=False))
            continue
        sig_a = [_signature(ops_a[i]) or ("a", i) for i in la]  # unique when unknown: never equal
        sig_b = [_signature(ops_b[j]) or ("b", j) for j in lb]
        matcher = difflib.SequenceMatcher(None, sig_a, sig_b, autojunk=False)
        for tag, i1, i2, j1, j2 in matcher.get_opcodes():
            if tag == "equal" or (tag == "replace" and i2 - i1 == j2 - j1):
                pairs.extend((la[i1 + k], lb[j1 + k]) for k in range(i2 - i1))
                by_evidence += (i2 - i1) if tag == "equal" else 0
    pairs.sort()
    return pairs, by_evidence


def _occurrences(ops: list[FineEntry]) -> list[int]:
    """For each operation, how many times its group had run before it."""
    seen: dict[_Group, int] = {}
    out = []
    for e in ops:
        k = _group_key(e)
        out.append(seen.get(k, 0))
        seen[k] = seen.get(k, 0) + 1
    return out


def _same_kind(x: TensorFingerprint, y: TensorFingerprint) -> bool:
    if is_unhashable(x.hash) or is_unhashable(y.hash):
        return True  # the shape of a tensor that could not be fingerprinted is not reliable
    return (x.shape, x.dtype, x.layout) == (y.shape, y.dtype, y.layout)


def _incompatible(a: FineEntry, b: FineEntry) -> str | None:
    """Why two operations at the same position cannot be the same operation, or None."""
    if a.overload and b.overload and a.overload != b.overload:
        return f"different overload ({a.overload} vs {b.overload})"
    if len(a.outputs) != len(b.outputs):
        return "different number of outputs"
    if any(not _same_kind(x, y) for x, y in zip(a.outputs, b.outputs, strict=True)):
        return "output shape or dtype differs: the runs took different paths here"
    if a.inputs_captured and b.inputs_captured:
        if len(a.inputs) != len(b.inputs):
            return "different number of tensor inputs"
        if any(not _same_kind(x, y) for x, y in zip(a.inputs, b.inputs, strict=True)):
            return "input shape or dtype differs: the runs took different paths here"
    return None


# ------------------------------------------------------------------ comparison


def _compare(
    xs: list[TensorFingerprint], ys: list[TensorFingerprint]
) -> tuple[list[TensorComparison], Literal["equal", "differ", "unknown"]]:
    out, differ, unknown = [], False, False
    for i, (x, y) in enumerate(zip(xs, ys, strict=True)):
        if is_unhashable(x.hash) or is_unhashable(y.hash):
            eq: bool | None = None
            unknown = True
        else:
            eq = x.hash == y.hash
            differ = differ or not eq
        out.append(
            TensorComparison(
                index=i, shape=x.shape, dtype=x.dtype,
                hash_a=None if is_unhashable(x.hash) else x.hash,
                hash_b=None if is_unhashable(y.hash) else y.hash,
                equal=eq,
            )
        )
    return out, "differ" if differ else ("unknown" if unknown else "equal")


def _compare_arguments(
    a: FineEntry, b: FineEntry
) -> tuple[list[ArgumentComparison], Literal["equal", "differ", "unknown"]]:
    """Compare the canonical non-tensor arguments. A missing argument is a difference; one with no
    canonical form on either side is "unknown", never "equal"."""
    if not (a.arguments_captured and b.arguments_captured):
        return [], "equal"  # not recorded: reported under missing evidence, not guessed
    out, differ, unknown = [], False, False
    for key in sorted(a.arguments.keys() | b.arguments.keys()):
        va, vb = a.arguments.get(key), b.arguments.get(key)
        eq: bool | None
        if va is None or vb is None:
            eq = False
        elif is_unsupported(va) or is_unsupported(vb):
            eq = None
        else:
            eq = va == vb
        differ, unknown = differ or eq is False, unknown or eq is None
        out.append(ArgumentComparison(name=key, value_a=va, value_b=vb, equal=eq))
    out.sort(key=lambda c: c.equal is True)  # the ones that matter first
    return out, "differ" if differ else ("unknown" if unknown else "equal")


def _evidence(
    label: Label, reason: str | None, a: FineEntry | None, b: FineEntry | None,
    invocation: int | None = None,
    inputs: list[TensorComparison] | None = None,
    outputs: list[TensorComparison] | None = None,
    arguments: list[ArgumentComparison] | None = None,
) -> OpEvidence:
    ref = a or b
    assert ref is not None
    ev = OpEvidence(
        classification=label, reason=reason,
        seq_a=a.seq if a else None, seq_b=b.seq if b else None,
        name=ref.name, schema_name=(a.overload if a else None) or (b.overload if b else None),
        phase=ref.phase, module=ref.module, module_call=ref.module_call, invocation=invocation,
        site=(a.site if a else None) or (b.site if b else None),
        inputs=inputs or [], outputs=outputs or [], arguments=(arguments or [])[:_ARG_CAP],
    )
    if a and b and len(a.outputs) == len(b.outputs):
        for x, y in zip(a.outputs, b.outputs, strict=True):
            if not (is_unhashable(x.hash) or is_unhashable(y.hash)) and x.hash != y.hash:
                ev.l2_delta, ev.max_abs_a, ev.max_abs_b = abs(x.l2 - y.l2), x.max_abs, y.max_abs
                break
    return ev


def _classify_pair(a: FineEntry, b: FineEntry, invocation: int) -> tuple[OpEvidence, bool]:
    """Evidence for one aligned pair, and whether its inputs differed but its outputs did not."""
    reason = _incompatible(a, b)
    if reason:
        args, _ = _compare_arguments(a, b)
        changed = ", ".join(c.name for c in args if c.equal is False)
        if changed:
            reason += f"; non-tensor arguments also differ ({changed})"
        return _evidence(UNRESOLVED, reason, a, b, invocation, arguments=args), False
    if not a.outputs and not b.outputs:
        return _evidence(UNRESOLVED, "no output tensors were recorded to compare", a, b, invocation), False
    outs, out_state = _compare(a.outputs, b.outputs)
    if not (a.inputs_captured and b.inputs_captured):
        if out_state == "equal":
            return _evidence(MATCHING, None, a, b, invocation, outputs=outs), False
        reason = (
            "inputs were not recorded, so an introducer cannot be told from propagation"
            if out_state == "differ"
            else "an output could not be fingerprinted"
        )
        return _evidence(UNRESOLVED, reason, a, b, invocation, outputs=outs), False
    ins, in_state = _compare(a.inputs, b.inputs)
    args, arg_state = _compare_arguments(a, b)
    kw: dict[str, Any] = {"inputs": ins, "outputs": outs, "arguments": args}
    differs, unknown = "differ" in (in_state, arg_state), "unknown" in (in_state, arg_state)
    if out_state == "equal":
        return _evidence(MATCHING, None, a, b, invocation, **kw), differs
    if out_state == "unknown":
        return _evidence(
            UNRESOLVED, "an output could not be fingerprinted", a, b, invocation, **kw
        ), False
    if differs:
        reason = None
        if in_state != "differ":  # the tensors matched: the call itself was made differently
            changed = ", ".join(c.name for c in args if c.equal is False)
            reason = f"non-tensor arguments differ ({changed}): the operation was called differently"
        return _evidence(PROPAGATED, reason, a, b, invocation, **kw), False
    if unknown:
        what = "an input could not be fingerprinted" if in_state == "unknown" else (
            "a non-tensor argument has no canonical form and cannot be compared"
        )
        return _evidence(UNRESOLVED, what, a, b, invocation, **kw), False
    return _evidence(INTRODUCER, None, a, b, invocation, **kw), False


_Signature = tuple[tuple[str, ...], tuple[str, ...], tuple[tuple[str, str], ...]]


def _signature(e: FineEntry) -> _Signature | None:
    """Exact evidence of one call: input hashes, output hashes and canonical arguments."""
    hashes = [t.hash for t in (*e.inputs, *e.outputs)]
    if not e.inputs_captured or any(is_unhashable(h) for h in hashes):
        return None
    if any(is_unsupported(v) for v in e.arguments.values()):
        return None
    args = tuple(sorted(e.arguments.items())) if e.arguments_captured else ()
    return tuple(t.hash for t in e.inputs), tuple(t.hash for t in e.outputs), args


def _longest_increasing(seq: list[int]) -> int:
    tails: list[int] = []
    for v in seq:
        i = bisect_left(tails, v)
        if i == len(tails):
            tails.append(v)
        else:
            tails[i] = v
    return len(tails)


# ------------------------------------------------------------------ the analysis


def analyze(log_a: list[FineEntry], log_b: list[FineEntry]) -> CausalAnalysis:
    """Align the operations of two replays and label them (see the module docstring)."""
    ops_a = [e for e in log_a if e.kind == "op"]
    ops_b = [e for e in log_b if e.kind == "op"]
    if not ops_a and not ops_b:
        return CausalAnalysis(
            status="no_op_trace", confidence="none",
            missing_evidence=[
                ("no operations were traced: the dispatch-mode log was unavailable or the step "
                 "ran no tensor operations, so only module-level results exist")
            ],
        )
    pairs, by_evidence = _align(ops_a, ops_b)
    occ_a, occ_b = _occurrences(ops_a), _occurrences(ops_b)
    a_to_b = dict(pairs)
    b_to_a = {j: i for i, j in pairs}
    # For the "same calls, swapped" check: B operations by their exact evidence.
    by_signature: dict[tuple[str, str | None, str, _Signature], list[int]] = {}
    for j, eb in enumerate(ops_b):
        sig = _signature(eb)
        if sig:
            by_signature.setdefault((eb.phase, eb.module, eb.name, sig), []).append(j)

    timeline: list[tuple[float, OpEvidence]] = []
    absorbed = 0
    for i, ea in enumerate(ops_a):
        partner = a_to_b.get(i)
        if partner is None:
            timeline.append((float(ea.seq), _evidence(
                UNRESOLVED,
                "missing in run B: no matching call of this operation ran there",
                ea, None, occ_a[i])))
            continue
        j = partner
        eb = ops_b[j]
        ev, was_absorbed = _classify_pair(ea, eb, occ_a[i])
        absorbed += was_absorbed
        if ev.classification in (INTRODUCER, PROPAGATED):
            sig = _signature(ea)
            if sig:
                bucket = by_signature.get((ea.phase, ea.module, ea.name, sig), [])[:_ALT_SCAN]
                # Another call in run B that this call matches exactly, and whose own partner
                # does not: the two runs ran the calls in a different order, so this pairing is
                # a guess. (A call whose partner matches it exactly is simply paired correctly.)
                alt = next(
                    (
                        k for k in bucket
                        if k != j and (k not in b_to_a or _signature(ops_a[b_to_a[k]]) != sig)
                    ),
                    None,
                )
                if alt is not None:
                    ev = _evidence(
                        UNRESOLVED,
                        "execution order differs: this call's inputs and outputs match another "
                        f"call of the same operation in run B (call {ops_b[alt].module_call})",
                        ea, eb, occ_a[i], ev.inputs, ev.outputs, ev.arguments,
                    )
        timeline.append((float(ea.seq), ev))

    last_a_seq = -1.0
    b_only_positions: list[float] = []
    for j, eb in enumerate(ops_b):
        if j in b_to_a:
            last_a_seq = float(ops_a[b_to_a[j]].seq)
            continue
        b_only_positions.append(last_a_seq + 0.5)
        timeline.append((last_a_seq + 0.5, _evidence(
            UNRESOLVED, "missing in run A: no matching call of this operation ran there",
            None, eb, occ_b[j])))
    timeline.sort(key=lambda t: t[0])
    evidence = []
    for pos, ev in timeline:
        ev.position = pos
        evidence.append(ev)

    counts = {k: 0 for k in (MATCHING, INTRODUCER, PROPAGATED, UNRESOLVED)}
    for ev in evidence:
        counts[ev.classification] += 1

    notes: list[str] = []
    reordered = False
    if pairs:
        seq_b = [j for _, j in pairs]
        moved = len(seq_b) - _longest_increasing(seq_b)
        if moved:
            reordered = True
            notes.append(
                f"{moved} of {len(pairs)} aligned operations ran in a different order in the "
                "two runs; they were paired by identity, not by position"
            )
    if by_evidence:
        notes.append(
            f"{by_evidence} call(s) were paired by matching evidence because the same operation "
            "ran a different number of times in the two runs"
        )
    if absorbed:
        notes.append(
            f"{absorbed} operation(s) received different inputs but produced identical outputs "
            "(the difference was absorbed)"
        )

    candidates = [e for e in evidence if e.classification == INTRODUCER]
    propagated = [e for e in evidence if e.classification == PROPAGATED]
    unresolved = [e for e in evidence if e.classification == UNRESOLVED]
    first = candidates[0] if candidates else None

    every = ops_a + ops_b
    missing: list[str] = []
    no_args = sum(1 for e in every if not e.arguments_captured)
    if no_args:
        missing.append(f"non-tensor arguments were not recorded for {no_args} operation(s)")
    if any(GENERATOR in e.arguments.values() for e in every):
        missing.append(
            "random-number generator arguments are not compared (the generator's state is "
            "covered only by the per-step RNG fingerprint)"
        )
    opaque = sum(1 for e in every for v in e.arguments.values() if is_unsupported(v))
    if opaque:
        missing.append(
            f"{opaque} non-tensor argument(s) have no canonical form and cannot be compared"
        )
    partial = sum(
        1 for e in every for t in (*e.inputs, *e.outputs) if t.layout == PARTIAL
    )
    if partial:
        missing.append(
            f"{partial} tensor(s) were only partly initialised (torch.empty buffers written in "
            "part), so their contents are undefined and operations that use them are not compared"
        )
    if any(e.phase == "backward" and e.site is None for e in ops_a + ops_b):
        missing.append("backward operations have no Python source location")
    unhashable = sum(
        1 for e in ops_a + ops_b for t in (*e.inputs, *e.outputs) if is_unhashable(t.hash)
    )
    if unhashable:
        missing.append(
            f"{unhashable} tensor(s) could not be fingerprinted, so operations that use them "
            "cannot be compared"
        )
    legacy = sum(1 for e in ops_a + ops_b if not e.inputs_captured)
    if legacy:
        missing.append(f"inputs were not recorded for {legacy} operation(s)")
    if unresolved:
        missing.append(f"{len(unresolved)} operation(s) could not be aligned or compared")

    if first is not None:
        status: Status = "candidate_found"
        before = [e for e in unresolved if _pos(e) < _pos(first)]
        same_group = [e for e in unresolved if _group_of(e) == _group_of(first)]
        earlier_propagation = [e for e in propagated if _pos(e) < _pos(first)]
        confidence: Confidence = "high"
        if unresolved or reordered:
            confidence = "medium"
        if before or same_group or earlier_propagation or (reordered and b_only_positions):
            confidence = "low"
        if before:
            notes.append(
                f"{len(before)} operation(s) before this one could not be aligned; the real "
                "introducer may be among them"
            )
        if same_group:
            notes.append(
                f"{len(same_group)} other call(s) of this operation could not be aligned, so "
                "this pairing may be shifted"
            )
        if earlier_propagation:
            notes.append(
                "a difference was already present before this operation; it may be a second "
                "source rather than the first"
            )
        boundary = _pos(first)
    elif propagated or unresolved:
        status, confidence = "unresolved", "none"
        boundary = _pos(next(e for e in evidence if e.classification != MATCHING))
        if propagated and not unresolved:
            notes.append(
                "every operation whose output differs already had a differing input, so the "
                "difference entered from outside the traced operations (for example a "
                "parameter, buffer or input that differs, or an operation that was not traced)"
            )
    else:
        status, confidence, boundary = "identical", "none", float("inf")

    matching = [e for e in evidence if e.classification == MATCHING and _pos(e) < boundary]
    return CausalAnalysis(
        status=status, confidence=confidence, ops_a=len(ops_a), ops_b=len(ops_b),
        aligned=len(pairs), counts=counts,
        last_matching=matching[-1] if matching else None,
        first_candidate=first,
        other_candidates=candidates[1:_LIST_CAP + 1],
        propagated=propagated[:_LIST_CAP], propagated_total=len(propagated),
        unresolved=unresolved[:_LIST_CAP], unresolved_total=len(unresolved),
        missing_evidence=missing, notes=notes,
    )


def _pos(e: OpEvidence) -> float:
    return e.position


def _group_of(e: OpEvidence) -> _Group:
    return (e.phase, e.module, e.name, e.module_call)


# ------------------------------------------------------------------ plain-text rendering

_SHORT = {
    MATCHING: "matching",
    INTRODUCER: "introducer candidate",
    PROPAGATED: "propagated",
    UNRESOLVED: "unresolved",
}


def describe_op(e: OpEvidence) -> str:
    where = f"{e.module or '<no module>'}, {e.phase} pass"
    if e.module_call is not None:
        where += f", {'backward visit' if e.phase == 'backward' else 'call'} {e.module_call}"
    text = f"{e.name} ({where})"
    if e.site:
        text += f" at {e.site}"
    return text


def format_chain(c: CausalAnalysis) -> list[str]:
    """The evidence chain as plain lines (terminal and CLI output)."""
    if c.status == "no_op_trace":
        return ["Causal analysis: no operation trace is available.", *c.missing_evidence]
    lines = [
        (f"Causal analysis ({c.aligned} operations aligned; traced {c.ops_a} in run A and "
         f"{c.ops_b} in run B): {c.status.replace('_', ' ')}, confidence {c.confidence}.")
    ]
    if c.last_matching:
        lines.append(f"  Last matching operation: {describe_op(c.last_matching)}")
    if c.first_candidate:
        f = c.first_candidate
        lines.append(f"  First candidate introducer: {describe_op(f)}")
        lines.append(
            "    inputs equal, outputs differ"
            + (f" (|l2 delta| {f.l2_delta:.3g})" if f.l2_delta is not None else "")
        )
    if c.other_candidates:
        lines.append(f"  Other candidates: {', '.join(describe_op(o) for o in c.other_candidates[:3])}")
    for e in ([c.first_candidate] if c.first_candidate else []) + c.propagated[:3]:
        changed = [a for a in e.arguments if a.equal is not True]
        if changed:
            text = ", ".join(f"{a.name} {a.value_a} vs {a.value_b}" for a in changed[:4])
            lines.append(f"  Arguments of {e.name} differ: {text}")
    if c.propagated_total:
        shown = ", ".join(p.name for p in c.propagated[:5])
        more = "" if c.propagated_total <= 5 else f" and {c.propagated_total - 5} more"
        lines.append(f"  Propagated differences ({c.propagated_total}): {shown}{more}")
    for u in c.unresolved[:3]:
        lines.append(f"  Unresolved: {describe_op(u)}: {u.reason}")
    if c.unresolved_total > 3:
        lines.append(f"  ... and {c.unresolved_total - 3} more unresolved operation(s)")
    for n in c.notes:
        lines.append(f"  Note: {n}")
    for m in c.missing_evidence:
        lines.append(f"  Not available: {m}")
    return lines
