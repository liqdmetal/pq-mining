"""THE WALK-SCAN FIGURES IN TWO DOCS HAD NO DOC ARM AND ONE DOC NAMED NO PROFILE.

MEASURED 2026-12-17 at 0e699e1 on C:/REPOS/pq-mining.

`pqmine/restricted_work.py::composite_attack` at the reproduction command this
doc ships

    SDPParameters(n=512, k=256, weight=32)
    LatencyParameters(arena_bits=8, steps=400, write_density=1, cell_bytes=8)
    header b"recommended-attack-audit", matched_bits=164, w_max=32,
    nonces=256, target_weight=32

returns

    generic_mitm.work_bits_upper_bound 82.446   split 215 / 297   weights 17 / 15
    walk_scan  samples 256  admissible 148  probability 0.578125
    walk_scan.step_work_bits 173.434   best_modeled_route generic-bounded-mitm

Two docs state those figures:

    docs/RESTRICTED_WORK_ATTACK.md   the "Measured run" block after the
                                     reproduction command
    docs/POW_SPEC.md:124-126         the walk-restricted nonce scan bullet

Nothing in tests/ compared either against the code. tests/test_restricted_work.py
only asserts 0 <= admissible <= samples on a toy profile (n=64), and the two
existing doc pins for the MITM figure never read the walk block.

AND POW_SPEC.md named no profile at all for its 173.434 / 148-of-256 figures:
no header, no arena_bits, no steps, no matched_bits. A second implementation
reading it could not tell which sample the numbers came from: at
arena_bits=12 the same code gives a different admissible count, so "the
figures" were not reproducible from that doc alone.

FIX. POW_SPEC.md now states the profile behind the bullet
(LatencyParameters(arena_bits=8, steps=400, write_density=1, cell_bytes=8),
header `recommended-attack-audit`, matched_bits=164) and points at
docs/RESTRICTED_WORK_ATTACK.md for the command and its full output.

ARMS
  1. the doc's own `python -c` reproduction command runs and its printed
     summary equals the doc block by value (rounded as the doc prints);
  2. a direct composite_attack call at the parsed profile equals the same block;
  3. POW_SPEC.md's walk bullet states the same walk figures and names the
     profile that produced them;
  4. anti-vacuity: a different profile (steps=200) must move the admissible
     count and the estimate, so the arms compare against a live calculation;
  5. by-value control on pre-fix POW_SPEC blob 86a87462: it carries 173.434 and
     148/256 and names no profile, so the profile arm returns a mismatch on it;
  6. by-value control on pre-fix RESTRICTED_WORK_ATTACK blob 4a85644a: its
     block carries the pre-sweep 16 / 16 weights and no split line, so the same
     block reader flags it;
  7. mutation: perturbing one figure in memory is reported.
"""

from __future__ import annotations

import ast
import re
import subprocess
import sys
from pathlib import Path

from pqmine.codebased import SDPParameters
from pqmine.latency_bound import LatencyParameters
from pqmine.restricted_work import composite_attack

REPO_ROOT = Path(__file__).resolve().parents[1]

#: Pre-fix doc blobs, read by object id so the controls keep reading the same
#: bytes as HEAD moves.
PRE_FIX_POW_SPEC_BLOB = "86a87462054ad2b13d19306a304c5941019f2f07"
PRE_FIX_WORK_ATTACK_BLOB = "4a85644a2b7f0b53b515f405ed73073388ba6d93"

HEADER = b"recommended-attack-audit"
SDP = SDPParameters(n=512, k=256, weight=32)
LATENCY = LatencyParameters(
    arena_bits=8, steps=400, write_density=1, cell_bytes=8,
)
MATCHED_BITS = 164
W_MAX = 32
NONCES = 256
TARGET_WEIGHT = 32

PROFILE_NEEDLES = (
    "LatencyParameters(arena_bits=8, steps=400, write_density=1, cell_bytes=8)",
    "recommended-attack-audit",
    "matched_bits=164",
)


def _doc(name: str) -> str:
    path = REPO_ROOT / "docs" / name
    assert path.is_file(), "docs/%s is missing; the pin read nothing" % name
    return path.read_text(encoding="utf-8")


def _blob(sha: str) -> str:
    out = subprocess.run(
        ["git", "-C", str(REPO_ROOT), "cat-file", "blob", sha],
        capture_output=True,
    )
    assert out.returncode == 0, out.stderr.decode(errors="replace")
    return out.stdout.decode("utf-8", errors="replace")


def _block(text: str) -> dict[str, str]:
    """The ```text block after 'Measured run:', as {label: value}."""
    m = re.search(r"Measured run:\s*\n\s*```text\n(.*?)```", text, re.S)
    assert m, "no 'Measured run' text block in RESTRICTED_WORK_ATTACK.md"
    out: dict[str, str] = {}
    for line in m.group(1).splitlines():
        line = line.strip()
        if not line:
            continue
        parts = re.split(r"\s{2,}", line, maxsplit=1)
        if len(parts) == 1:
            # short labels are padded with a colon instead of spaces:
            #   generic bounded MITM upper bound: 82.446 bits
            if ": " not in line:
                raise AssertionError("unparsed block line: %r" % line)
            parts = [p.strip() for p in line.rsplit(": ", 1)]
        out[parts[0].strip().rstrip(":").strip()] = parts[1].strip()
    return out


def _command(text: str) -> str:
    """The `python -c "..."` command the doc says produced the block."""
    m = re.search(r'python -c "(.*?)"\s*\n', text, re.S)
    assert m, "RESTRICTED_WORK_ATTACK.md no longer ships a python -c repro"
    return m.group(1).replace("\r\n", "").replace("\n", "")


def _computed(
    header: bytes = HEADER,
    sdp: SDPParameters = SDP,
    latency: LatencyParameters = LATENCY,
) -> dict[str, str]:
    r = composite_attack(
        header, sdp, latency, matched_bits=MATCHED_BITS, w_max=W_MAX,
        nonces=NONCES, target_weight=TARGET_WEIGHT,
    )
    g, w = r.generic, r.walk
    return {
        "generic bounded MITM upper bound": "%.3f bits" % g.work_bits,
        "best split index": "%d / %d" % (g.split_index, sdp.n - g.split_index),
        "left/right list weights": "%d / %d" % (g.left_weight, g.right_weight),
        "walk samples": str(w.samples),
        "walk admissible samples": str(w.admissible_samples),
        "walk admissibility probability": str(w.admissibility_probability),
        "conditional walk scan estimate": "%.3f bits" % w.step_work_bits,
        "best modeled route": r.best_route,
    }


def _mismatches(block: dict[str, str], computed: dict[str, str]) -> list[str]:
    out: list[str] = []
    for k, v in computed.items():
        if k not in block:
            out.append("%s missing from doc" % k)
        elif block[k] != v:
            out.append("%s: doc %r != computed %r" % (k, block[k], v))
    return out


def _walk_bullet(text: str) -> tuple[str, str, str]:
    """(bits, admissible/nonces, nonce-count) from the POW_SPEC walk bullet."""
    m = re.search(
        r"walk-restricted nonce scan: \*\*([\d.]+) conditional bits\*\* "
        r"in a (\d+)-nonce\s+sample, with (\d+)/(\d+) supports under `w_max`",
        text,
    )
    assert m, "POW_SPEC.md has no walk-restricted nonce scan bullet in the " \
              "expected shape"
    return m.group(1), m.group(2), "%s/%s" % (m.group(3), m.group(4))


def test_the_doc_reproduction_command_prints_the_doc_block() -> None:
    """GUARD. The command the doc ships reproduces the block the doc prints."""
    doc = _doc("RESTRICTED_WORK_ATTACK.md")
    cmd = _command(doc)
    out = subprocess.run(
        [sys.executable, "-c", cmd], cwd=str(REPO_ROOT),
        capture_output=True, text=True, timeout=300,
    )
    assert out.returncode == 0, out.stderr[-400:]
    summary = ast.literal_eval(out.stdout.strip())
    g, w = summary["generic_mitm"], summary["walk_scan"]
    printed = {
        "generic bounded MITM upper bound": "%.3f bits" % g["work_bits_upper_bound"],
        "best split index": "%d / %d" % (g["split_index"], SDP.n - g["split_index"]),
        "left/right list weights": "%d / %d" % (g["left_weight"], g["right_weight"]),
        "walk samples": str(w["samples"]),
        "walk admissible samples": str(w["admissible_samples"]),
        "walk admissibility probability": str(w["admissibility_probability"]),
        "conditional walk scan estimate": "%.3f bits" % w["step_work_bits"],
        "best modeled route": summary["best_modeled_route"],
    }
    bad = _mismatches(_block(doc), printed)
    assert not bad, "repro command disagrees with the printed block:\n" + "\n".join(bad)


def test_the_direct_call_matches_the_doc_block() -> None:
    """GUARD. composite_attack at the parsed profile equals the doc block."""
    doc = _doc("RESTRICTED_WORK_ATTACK.md")
    bad = _mismatches(_block(doc), _computed())
    assert not bad, "RESTRICTED_WORK_ATTACK.md block drifts from the code:\n" + "\n".join(bad)


def test_pow_spec_states_the_walk_figures_and_the_profile_behind_them() -> None:
    """GUARD. POW_SPEC.md's walk bullet is the same sample and names it."""
    text = _doc("POW_SPEC.md")
    comp = _computed()
    bits, nonces, frac = _walk_bullet(text)
    assert bits == comp["conditional walk scan estimate"].split()[0], (bits, comp)
    assert nonces == comp["walk samples"], (nonces, comp["walk samples"])
    assert frac == "%s/%s" % (
        comp["walk admissible samples"], comp["walk samples"],
    ), (frac, comp)
    for needle in PROFILE_NEEDLES:
        assert needle in text, "POW_SPEC.md does not name %r for the walk figures" % needle


def test_a_different_profile_moves_the_walk_figures() -> None:
    """ANTI-VACUITY. The arms compare against a live calculation, not a literal."""
    other = LatencyParameters(arena_bits=8, steps=200, write_density=1, cell_bytes=8)
    moved = _computed(latency=other)
    base = _computed()
    assert moved["walk admissible samples"] != base["walk admissible samples"], moved
    assert moved["conditional walk scan estimate"] != base["conditional walk scan estimate"]


def test_pre_fix_pow_spec_blob_named_no_profile() -> None:
    """BY-VALUE CONTROL. The pre-fix blob carries the figures, none of the profile."""
    old = _blob(PRE_FIX_POW_SPEC_BLOB)
    assert "173.434" in old and "148/256" in old, "control blob lost the figures it was chosen for"
    missing = [n for n in PROFILE_NEEDLES if n not in old]
    assert missing, "pre-fix blob %s already names the profile; the arm measures nothing" % PRE_FIX_POW_SPEC_BLOB[:12]
    assert "LatencyParameters" in missing[0], missing


def test_pre_fix_work_attack_blob_fails_the_block_reader() -> None:
    """BY-VALUE CONTROL. The pre-sweep block is flagged by the same reader."""
    old = _block(_blob(PRE_FIX_WORK_ATTACK_BLOB))
    bad = _mismatches(old, _computed())
    assert bad, "pre-fix blob %s already matches; the pin measures nothing" % PRE_FIX_WORK_ATTACK_BLOB[:12]
    assert old.get("left/right list weights") == "16 / 16", old.get("left/right list weights")


def test_a_mutated_doc_figure_is_reported() -> None:
    """MUTATION. One changed figure in memory must be flagged."""
    doc = _block(_doc("RESTRICTED_WORK_ATTACK.md"))
    comp = _computed()
    doc["walk admissible samples"] = str(int(doc["walk admissible samples"]) + 1)
    assert _mismatches(doc, comp), "a +1 mutation to admissible samples was not flagged"
    del doc["conditional walk scan estimate"]
    assert any("missing" in m for m in _mismatches(doc, comp)), "a missing line was not flagged"
