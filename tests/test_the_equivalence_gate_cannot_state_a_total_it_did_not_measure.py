"""The equivalence gate stated a total it never measured.

`tools/run_fes_equivalence.sh` closed its log with

    Total systems checked: 1150

as a literal `echo`, after five arms whose exit statuses it never read, and it
exited 0. Measured against the pre-fix blob 65c91021 with the FES binary absent,
all five arms printed

    ./build/mq/mq_fes_linux: No such file or directory

and the log still closed on "Total systems checked: 1150" with rc 0. So the gate
that is cited as evidence for the FES equivalence claim -- docs/MQ_POW_COMPARISON
line 40, "derivative-table FES matches naive evaluation on 1150 systems across
n=12..20 (0 mismatches)" -- reports the same thing whether it measured 1150
systems or none at all.

That is the standing defect class in this repository's own words: a tool
reporting a total is not the same as a tool measuring a total. The repair derives
the total from what the arms themselves state, and refuses the run when any arm
failed to measure.

A control that skips is not a control, so these arms drive the harness with fake
binaries rather than depending on a built `mq_fes_linux`: every arm here runs on
any host with bash, including the one where the real binary is absent, which is
exactly the state that exposed the defect.
"""

import os
import re
import shutil
import subprocess
import sys

import pytest

REPO_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
SCRIPT = os.path.join(REPO_ROOT, "tools", "run_fes_equivalence.sh")
PRE_FIX_BLOB = "65c91021efcb26a90de885272ceb917b883d1d82"
TOTAL_LINE = re.compile(r"^Total systems checked: (\d+)", re.M)

# `subprocess.run(text=True)` with no encoding decodes with the platform codec,
# which is cp1252 on this host. Stating the encoding is not cosmetic here: the
# reader thread dying on an undecodable byte is how a control comes to report no
# verdict at all.
ENCODING = "utf-8"
ERRORS = "replace"

BASH = shutil.which("bash") or shutil.which("sh")

pytestmark = pytest.mark.skipif(BASH is None, reason="bash is not on PATH")


# --------------------------------------------------------------------------
# fixture tree
# --------------------------------------------------------------------------


def _write_fake_binary(tree, body):
    """A stand-in for build/mq/mq_fes_linux that answers in the real shape."""
    path = os.path.join(tree, "build", "mq", "mq_fes_linux")
    os.makedirs(os.path.dirname(path), exist_ok=True)
    with open(path, "w", encoding="utf-8", newline="\n") as handle:
        handle.write("#!/bin/bash\n" + body)
    os.chmod(path, 0o755)
    return path


def _tree(tmp_path, script_text=None, fake_body=None, binary=True):
    tree = str(tmp_path)
    os.makedirs(os.path.join(tree, "tools"), exist_ok=True)
    os.makedirs(os.path.join(tree, "logs", "mq"), exist_ok=True)

    text = script_text
    if text is None:
        with open(SCRIPT, encoding=ENCODING) as handle:
            text = handle.read()
    with open(os.path.join(tree, "tools", "run_fes_equivalence.sh"), "w",
              encoding="utf-8", newline="\n") as handle:
        handle.write(text)

    if binary and fake_body is not None:
        _write_fake_binary(tree, fake_body)
    return tree


def _run(tree):
    script = os.path.join(tree, "tools", "run_fes_equivalence.sh")
    proc = subprocess.run(
        [BASH, script],
        capture_output=True,
        text=True,
        encoding=ENCODING,
        errors=ERRORS,
        timeout=120,
    )
    log_path = os.path.join(tree, "logs", "mq", "c_fes_equivalence_r2.log")
    log = None
    if os.path.exists(log_path):
        with open(log_path, encoding=ENCODING, errors=ERRORS) as handle:
            log = handle.read()
    return proc, log


def _stated_total(log):
    if log is None:
        return None
    match = TOTAL_LINE.search(log)
    return int(match.group(1)) if match else None


def _pre_fix_text(tree):
    """The pre-fix harness, by value, out of git's own objects.

    Read as a BLOB, not as `REV:path`: 65c91021 is the blob id of the harness as
    HEAD carried it before this repair, so it identifies the pre-fix text by
    content and stays reachable after the repair is committed.
    """
    proc = subprocess.run(
        ["git", "cat-file", "blob", PRE_FIX_BLOB],
        cwd=REPO_ROOT, capture_output=True, text=True,
        encoding=ENCODING, errors=ERRORS, timeout=60,
    )
    assert proc.returncode == 0, (
        "could not read the pre-fix harness out of git: %s" % proc.stderr
    )
    text = proc.stdout
    # The pre-fix harness hard-codes the WSL path of the checkout. Retarget it at
    # the fixture tree so it runs where it can be observed; that line is the ONLY
    # edit, and no arm below depends on the tree it names.
    #
    # The replacement is shell-idiomatic rather than a formatted path: a Windows
    # path in a re.sub replacement is read for backslash escapes (`re.error: bad
    # escape \U` -- measured, it broke this control), and a raw `C:\Users` in a
    # bash `cd` loses its separators to backslash escaping.
    text = re.sub(
        r"^cd \S+$", lambda _match: 'cd "$(dirname "$0")/.."', text,
        count=1, flags=re.M,
    )
    return text


GOOD_FAKE = """
if [ "$1" = "--equivalence" ]; then
  echo "C FES equivalence at n=$2: $3 systems, 0 mismatches (derivative)"
  exit 0
fi
exit 9
"""


# --------------------------------------------------------------------------
# the defect, and its repair
# --------------------------------------------------------------------------


def test_the_pre_fix_gate_states_a_total_it_did_not_measure(tmp_path):
    """Control by value: with no binary, the old harness still says 1150 and 0.

    This is the defect itself, asserted on the pre-fix text rather than on a
    story about it. It must fail if someone later makes the old harness honest,
    because then the repair has no defect left to bound.
    """
    tree = _tree(tmp_path)
    script = _pre_fix_text(tree)
    with open(os.path.join(tree, "tools", "run_fes_equivalence.sh"), "w",
              encoding="utf-8", newline="\n") as handle:
        handle.write(script)

    proc, log = _run(tree)

    assert proc.returncode == 0, "the pre-fix gate was expected to exit 0"
    assert _stated_total(log) == 1150, (
        "the pre-fix gate was expected to state 1150 with no system measured"
    )
    # ... and it measured nothing: every arm reports a missing binary.
    assert log.count("No such file or directory") >= 5, (
        "the control only binds if every arm actually failed: %r" % log
    )


def test_the_fixed_gate_refuses_to_run_without_a_binary(tmp_path):
    """The same state, against the shipped harness: no total, no green."""
    tree = _tree(tmp_path)  # no binary

    proc, log = _run(tree)

    assert proc.returncode != 0, "a gate that ran no arm must not exit 0"
    assert "missing or not executable" in proc.stderr
    assert _stated_total(log) is None, (
        "the gate wrote a total although no arm ran: %r" % log
    )


def test_a_measured_run_states_the_sum_of_what_its_arms_stated(tmp_path):
    """Same-direction control: a clean run still closes on a real total."""
    tree = _tree(tmp_path, fake_body=GOOD_FAKE)

    proc, log = _run(tree)

    assert proc.returncode == 0, proc.stderr
    assert _stated_total(log) == 500 + 300 + 200 + 100 + 50
    assert "INCOMPLETE" not in log


def test_the_total_is_derived_from_the_arms_and_not_written_down(tmp_path):
    """Change the arm sizes; the total must move with them.

    The pre-fix total was a literal, so it could not move. This arm is the one
    that tells a reader the number in the log is a measurement rather than a
    sentence: nothing else in the file can say which of the two it is.
    """
    with open(SCRIPT, encoding=ENCODING) as handle:
        text = handle.read()
    patched = text.replace(
        "ARM_SYSTEMS=(500 300 200 100 50)", "ARM_SYSTEMS=(10 10 10 10 10)"
    )
    assert patched != text, "the arm sizes are no longer where this arm looks"

    tree = _tree(tmp_path, script_text=patched, fake_body=GOOD_FAKE)
    proc, log = _run(tree)

    assert proc.returncode == 0, proc.stderr
    assert _stated_total(log) == 50, (
        "the total did not follow the arms, so it is not derived: %r" % log
    )


# --------------------------------------------------------------------------
# every way an arm can fail to measure
# --------------------------------------------------------------------------


def _assert_arm_failed(tmp_path, fake_body, needle):
    tree = _tree(tmp_path, fake_body=fake_body)
    proc, log = _run(tree)
    assert proc.returncode != 0, (
        "an arm that did not measure must fail the run, got rc 0"
    )
    assert needle in proc.stderr, proc.stderr
    assert "INCOMPLETE" in (log or ""), (
        "the log must say the run was incomplete: %r" % log
    )
    stated = _stated_total(log)
    # A failing run may state the partial total it did measure, but only under
    # the word INCOMPLETE, and never the clean total of 1150.
    assert stated != 1150, "a failed run stated the clean total"
    return stated


MISMATCH_FAKE = """
if [ "$1" = "--equivalence" ]; then
  echo "C FES equivalence at n=$2: $3 systems, 2 mismatches (derivative)"
  exit 0
fi
exit 9
"""

SHORT_FAKE = """
if [ "$1" = "--equivalence" ]; then
  n=$3
  if [ "$n" -gt 1 ]; then n=$((n - 1)); fi
  echo "C FES equivalence at n=$2: $n systems, 0 mismatches (derivative)"
  exit 0
fi
exit 9
"""

CRASH_FAKE = """
if [ "$1" = "--equivalence" ]; then
  echo "C FES equivalence at n=$2: $3 systems, 0 mismatches (derivative)"
  exit 3
fi
exit 9
"""

MUTE_FAKE = """
if [ "$1" = "--equivalence" ]; then
  echo "noise with no equivalence line"
  exit 0
fi
exit 9
"""


def test_an_arm_that_reports_a_mismatch_fails_the_run(tmp_path):
    _assert_arm_failed(tmp_path, MISMATCH_FAKE, "ARM MISMATCH")


def test_an_arm_that_measures_fewer_systems_than_asked_fails_the_run(tmp_path):
    _assert_arm_failed(tmp_path, SHORT_FAKE, "ARM SHORT")


def test_an_arm_that_exits_nonzero_fails_the_run(tmp_path):
    _assert_arm_failed(tmp_path, CRASH_FAKE, "ARM FAILED")


def test_an_arm_whose_output_cannot_be_read_fails_the_run(tmp_path):
    """The unmeasured state: a zero exit status with nothing to parse.

    Without this arm, `grep` finding nothing would leave the counters at zero
    and the total looking like a clean small number rather than a failure.
    """
    _assert_arm_failed(tmp_path, MUTE_FAKE, "ARM UNMEASURED")
