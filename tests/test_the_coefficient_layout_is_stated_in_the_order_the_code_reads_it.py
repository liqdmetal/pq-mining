"""The coefficient layout was stated in a different order than the code reads it.

THE DISCREPANCY THESE ARMS PREVENT
----------------------------------
docs/MQ_POW_SPEC_DRAFT.md named the coefficient bit order as

    Bit order: little-endian within the stream; monomial order (i<j) lexicographic,
    then linear x_0..x_{n-1}, then constant.

i.e. the QUADRATIC monomials sit at the lowest bits, then the linear terms, then
the constant. Both implementations do the opposite. `pqmine/mq/instance.py`
stores the constant at bit 0, the linear terms at bits 1..n, and the quadratic
terms at bits n+1..n(n+1)/2 -- its own module docstring says so, and `_eval_poly`
reads it that way. cuda/mq_fes.c reads the same stream the same way:

    sys->constant[k] = coeffs[k][0] & 1;              /* bit 0 */
    int bit = i + 1;                                  /* linear */
    int bit = n + 1 + qidx;                           /* quadratic */

So this is NOT "the code has two disagreeing implementations". Two independent
implementations (Python bitset evaluator, C word-array FES) agree exactly. It is
the SPECIFICATION that was written wrong, which under this lane's standard is
the more dangerous direction: a third implementer reads the prose, derives a
system from the same SHAKE-256 stream, and their verifier is not merely
different, it is disjoint.

MEASURED CONSEQUENCE (this file's `test_the_two_readings_share_no_solution`):
deriving the same header+nonce under the spec's order and under the code's
order and enumerating solutions,

    n= 8 nonce= 0   1 solution vs 1 solution   shared 0
    n= 8 nonce= 7   1 vs 2                     shared 0
    n= 8 nonce=42   0 vs 3                     shared 0
    n=16 nonce= 0   1 vs 2                     shared 0
    n=16 nonce= 7   0 vs 1                     shared 0
    n=16 nonce=42   0 vs 1                     shared 0

Two chains on the same protocol would reject 100% of each other's shares, and
neither would emit a diagnostic: each is internally consistent and the golden
vectors only pin the code, so the vectors could not catch it. That is exactly
the failure the spec's own "Pin it in golden vectors" sentence hoped to
prevent, and it did not, because the vectors pin the CODE and the sentence
described something else.

WHAT IS PINNED HERE
-------------------
`_documented_group_order` parses the order out of the prose. `_code_group_order`
derives the order from the code BY VALUE: it splits the raw SHAKE-256 stream
under each of the six candidate orders, reassembles polynomials, and asks which
single order reproduces `derive_system(...).polynomials` exactly. Then the two
must agree.

The negative control runs by value on the PRE-FIX documentation blob, read out
of git (`1b391e69`), so it cannot rot when the file changes again: the old
prose parses to quadratic-first, and quadratic-first is shown NOT to reproduce
the code. If someone restored the old sentence, the control arm would go green
on a wrong doc and the main arm would redden -- which is the direction a
control has to point.

Not a cryptographic claim. The layout is a serialization fact; the security
argument is untouched by which end of the integer the constant sits at. It
matters because it decides whether two implementations interoperate at all.
"""

from __future__ import annotations

import hashlib
import itertools
import os
import subprocess
import sys

import pytest

REPO = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if REPO not in sys.path:
    sys.path.insert(0, REPO)

from pqmine.mq.instance import MQSystem, _instance_prefix, derive_system  # noqa: E402

DOC_REL = "docs/MQ_POW_SPEC_DRAFT.md"

# The pre-fix documentation blob. Named by object id so the control reads the
# OLD bytes out of git rather than a copy kept in the tree.
PREFIX_DOC_BLOB = "1b391e69dacc1b54b1cd69b65103d51e41b41f36"

GROUPS = ("constant", "linear", "quadratic")

# Words each group is allowed to be named by in the prose. Pre-fix prose called
# the quadratic group "monomial order (i<j) lexicographic" and never used the
# word "quadratic" at all, which is why the match cannot be on "quadratic".
ALIASES = {
    "constant": ("constant",),
    "linear": ("linear",),
    "quadratic": ("quadratic", "monomial order"),
}


# --------------------------------------------------------------------------
# prose -> order
# --------------------------------------------------------------------------

def _bit_order_paragraph(text: str) -> str:
    """The statement of the bit order, isolated from the rest of the file.

    Starts at the `Bit order:` marker. Extends through any blank line whose
    following line is indented, so a bulleted or columnar list under the
    marker is part of the statement rather than cut off at the first blank.
    """
    marker = "Bit order:"
    start = text.find(marker)
    assert start >= 0, "the file no longer states a bit order at all"
    lines = text[start:].split("\n")
    kept = [lines[0]]
    for i, line in enumerate(lines[1:], start=1):
        if line.strip() == "":
            nxt = lines[i + 1] if i + 1 < len(lines) else ""
            if nxt.startswith((" ", "\t")):
                kept.append(line)
                continue
            break
        kept.append(line)
    return "\n".join(kept)


def _documented_group_order(text: str) -> tuple:
    """Order in which the three coefficient groups are named, after the marker.

    This is deliberately a FIRST-APPEARANCE parse and not a semantic reading:
    the claim under test is "the prose lists the groups in ascending bit
    order", so the only thing being measured is the sequence of the names.
    """
    para = _bit_order_paragraph(text).lower()
    hits = []
    for group in GROUPS:
        best = None
        for alias in ALIASES[group]:
            pos = para.find(alias)
            if pos >= 0 and (best is None or pos < best):
                best = pos
        assert best is not None, (
            "the bit-order paragraph does not name the %r group at all: %r"
            % (group, para)
        )
        hits.append((best, group))
    hits.sort()
    return tuple(group for _, group in hits)


# --------------------------------------------------------------------------
# code -> order, BY VALUE
# --------------------------------------------------------------------------

def _raw_bits(header: bytes, nonce: int, n: int) -> list:
    """The raw coefficient bit vector per polynomial, exactly as derived.

    Repeats the derivation from docs/MQ_POW_SPEC_DRAFT.md step by step and does
    not call derive_system, so a change to the code's parsing cannot silently
    change what this helper believes the stream is.
    """
    bits_per_poly = n * (n - 1) // 2 + n + 1
    nbytes = (bits_per_poly + 7) // 8
    prefix = _instance_prefix(header, nonce)
    out = []
    for k in range(n):
        seed = (
            b"CHITIN-MQ-P-V1"
            + prefix
            + n.to_bytes(2, "big")
            + k.to_bytes(2, "big")
        )
        raw = int.from_bytes(hashlib.shake_256(seed).digest(nbytes), "little")
        out.append(raw & ((1 << bits_per_poly) - 1))
    return out


_STORAGE_SLOT = {"constant": 0, "linear": 1, "quadratic": 2}


def _polys_under_order(header: bytes, nonce: int, n: int, order: tuple) -> tuple:
    """Reassemble polynomial bitmasks reading the stream groups in `order`.

    `order` is the sequence of groups occupying ascending bit positions in the
    SHAKE-256 stream. The returned polynomials are always stored in the
    implementation's own layout (constant at bit 0, linear 1..n, quadratic
    above) so that they can be handed to the same evaluator and compared.
    """
    sizes = {"constant": 1, "linear": n, "quadratic": n * (n - 1) // 2}
    assert sorted(order) == sorted(GROUPS)

    raw = _raw_bits(header, nonce, n)
    polys = []
    for k in range(n):
        off = 0
        parts = {}
        for group in order:
            width = sizes[group]
            parts[group] = (raw[k] >> off) & ((1 << width) - 1)
            off += width
        assert off == n * (n - 1) // 2 + n + 1, "group widths must exhaust the vector"

        poly = parts["constant"] & 1
        poly |= parts["linear"] << 1
        poly |= parts["quadratic"] << (n + 1)
        polys.append(poly)
    return tuple(polys)


def _code_group_order(header: bytes, nonce: int, n: int) -> tuple:
    """The ONE order that reproduces derive_system's polynomials. By value."""
    actual = derive_system(header, nonce, n).polynomials
    matches = [
        order
        for order in itertools.permutations(GROUPS)
        if _polys_under_order(header, nonce, n, order) == actual
    ]
    assert len(matches) == 1, (
        "expected exactly one coefficient order to reproduce the code, got %r"
        % (matches,)
    )
    return matches[0]


# --------------------------------------------------------------------------
# arms
# --------------------------------------------------------------------------

def test_the_code_has_one_layout_and_it_is_constant_first():
    """A value-level account of what the code actually does, no prose involved."""
    for n in (8, 12, 16):
        for nonce in (0, 7):
            assert _code_group_order(b"layout", nonce, n) == (
                "constant",
                "linear",
                "quadratic",
            ), "n=%d nonce=%d" % (n, nonce)


def test_the_spec_states_the_layout_the_code_reads():
    """The arm the defect violated: prose order must equal measured order."""
    with open(os.path.join(REPO, DOC_REL), "r", encoding="utf-8") as fh:
        text = fh.read()
    documented = _documented_group_order(text)
    measured = _code_group_order(b"layout", 0, 12)
    assert documented == measured, (
        "the spec names the coefficient groups %r but the code reads them %r; a "
        "third implementer following the prose would derive a different system"
        % (documented, measured)
    )


def test_the_instance_docstring_states_the_layout_the_code_reads():
    """The module that implements it must not describe a different one."""
    path = os.path.join(REPO, "pqmine", "mq", "instance.py")
    with open(path, "r", encoding="utf-8") as fh:
        text = fh.read()
    documented = _documented_group_order(text)
    assert documented == _code_group_order(b"layout", 0, 12), (
        "pqmine/mq/instance.py describes the coefficient order as %r; the code "
        "reads it constant-first" % (documented,)
    )


def test_the_two_readings_share_no_solution():
    """WHY it matters, measured: following the old prose gives a disjoint set.

    This is the harm statement, not a style point. It is asserted on a null
    result on purpose: if the two readings ever overlapped, the defect would
    be cosmetic and the arms above would be over-strict.
    """
    order_prose = ("quadratic", "linear", "constant")  # the pre-fix sentence
    for n, nonce in ((8, 0), (8, 7), (8, 42), (16, 0), (16, 7), (16, 42)):
        real = derive_system(b"consequence", nonce, n).polynomials
        prose = _polys_under_order(b"consequence", nonce, n, order_prose)
        assert real != prose, "n=%d nonce=%d: the readings coincide" % (n, nonce)

        sols_real = [x for x in range(1 << n) if MQSystem(n=n, polynomials=real).evaluate(x) == 0]
        sols_prose = [x for x in range(1 << n) if MQSystem(n=n, polynomials=prose).evaluate(x) == 0]
        assert not (set(sols_real) & set(sols_prose)), (
            "n=%d nonce=%d: a share valid under one reading is also valid under "
            "the other, so this defect is not interop-breaking"
            % (n, nonce)
        )


# --------------------------------------------------------------------------
# negative control, BY VALUE on the pre-fix blob
# --------------------------------------------------------------------------

def _blob(rev: str) -> str:
    """Read a historical object out of git. Bare object id, no path suffix.

    A blob id is not a commit, so `git cat-file -p <blob>:<path>` fails; and
    naming a commit (`HEAD`) instead would rot the moment the fix lands.
    """
    out = subprocess.run(
        ["git", "-C", REPO, "cat-file", "-p", rev],
        capture_output=True,
    )
    assert out.returncode == 0, out.stderr.decode("utf-8", "replace")
    return out.stdout.decode("utf-8")


def test_control_the_pre_fix_spec_named_the_opposite_order():
    """CONTROL, by value on the pre-fix blob: the old prose WAS wrong.

    If this arm ever fails, the defect was not what this file says it was and
    the fix above is unjustified. It reads the historical bytes out of git, so
    editing the file again cannot cause it to pass by accident.
    """
    old_text = _blob(PREFIX_DOC_BLOB)
    old_order = _documented_group_order(old_text)
    assert old_order == ("quadratic", "linear", "constant"), (
        "the pre-fix spec is recorded as quadratic-first; it actually parsed as %r"
        % (old_order,)
    )


def test_control_the_pre_fix_order_does_not_reproduce_the_code():
    """CONTROL: the order the old prose stated must fail to reproduce the code.

    Together with the arm above this is the load-bearing pair -- the old prose
    named an order, and that order is measurably not the code's.
    """
    old_order = _documented_group_order(_blob(PREFIX_DOC_BLOB))
    n, nonce = 12, 0
    actual = derive_system(b"layout", nonce, n).polynomials
    assert _polys_under_order(b"layout", nonce, n, old_order) != actual, (
        "the pre-fix prose's order reproduces the code, so there was no defect"
    )
