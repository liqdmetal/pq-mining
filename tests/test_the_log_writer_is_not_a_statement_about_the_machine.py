"""A tracked artifact must not be a statement about the machine that wrote it.

THE DEFECT, MEASURED 2026-12-10 on DESKTOP-V52NF2O
--------------------------------------------------
`logs/mq/partial_match_collapse.log` was tracked, and it was DIRTY on a clean
history: the committed blob is 1,065 B and the code on this box regenerates
1,096 B. Neither file was wrong. They are the SAME TEXT in two encodings:

    committed blob  decodes as cp1252 : yes        decodes as utf-8 : NO
                    non-ascii bytes   : 150 151 167 178
    this box's run  decodes as utf-8  : yes
                    non-ascii bytes   : 128 147 148 167 178 194 226

Decoded each by its own encoding, the 23 lines diff to ZERO lines. The only
difference is which byte spells U+2014, U+2013, U+00A7 and U+00B2.

The cause is one missing keyword. Both log writers used

    with open(log_path, "w") as f:

with no `encoding=`, so the bytes are chosen by the platform's preferred
encoding -- PEP 597, exactly. Driven by value:

    PYTHONUTF8=0  -> locale.getpreferredencoding(False) == 'cp1252'
                  -> writing 'a\\u2014b\\u2013c\\u00a7d\\u00b2' yields
                     97 151 98 150 99 167 100 178
    PYTHONUTF8=1  -> 'utf-8' -> 97 226 128 148 98 ...

The committed blob's non-ascii bytes are {150, 151, 167, 178} -- the cp1252
column of that table, i.e. the artifact in git was produced on a box with UTF-8
mode off. So a tracked log file whose content is fixed by the code recorded the
locale of whoever ran the suite. Two implementers running the same suite on two
machines produce two different tracked files, and `git status` shows a dirty
tree that nobody edited.

WHY IT IS WORSE THAN COSMETIC. These logs are cited as evidence: the FES gate
work already had to establish that a committed log's contents could not have
been produced by the code that read it. A log whose bytes depend on the
writer's locale is an artifact that cannot settle that question, because "the
same run" is not reproducible across machines by construction. And on a console
whose code page cannot represent the characters at all the write does not
degrade, it RAISES -- cp437 and cp850 cannot spell the em dash, cp1250 and
cp936 cannot spell U+00B2 -- so on those machines the suite fails in the log
writer rather than in the thing under test.

THE FIX. Name the encoding on both writers. The artifact becomes a function of
the code alone.

WHAT THIS PIN DOES NOT CLAIM. It does not claim the historical blob was
corrupt: it decoded cleanly as cp1252, and its text is identical. It claims the
artifact was machine-dependent, which is a property of the writer, not of that
one file.
"""
import ast
import pathlib
import subprocess
import sys

import pytest

REPO = pathlib.Path(__file__).resolve().parent.parent

# Pre-fix blobs, pinned as full shas read with `git cat-file blob`.
PRE_FIX_SOLVER = "5de64043762057f4849a9db47493e1d0cdf011f6"
PRE_FIX_PARTIAL = "335afc3dc35e711a0d469fc192eb0e677cfe112c"
PRE_FIX_LOG = "af5f6fdb624bcb5966a87e41ec7eb1530815194f"

WRITER_FILES = ("tests/test_mq_solver.py", "tests/test_mq_partial_match.py")

# The four characters the writers actually emit, so the control exercises the
# real payload rather than some convenient ASCII.
EMITTED_SPECIALS = "\u2014\u2013\u00a7\u00b2"


def _blob(sha):
    out = subprocess.run(
        ["git", "cat-file", "blob", sha],
        cwd=REPO, capture_output=True, check=True,
    )
    return out.stdout


def _write_opens(tree, path):
    """Every open() in `tree` whose mode includes 'w', with its encoding kwarg."""
    found = []
    for node in ast.walk(tree):
        if not isinstance(node, ast.Call):
            continue
        if getattr(node.func, "id", None) != "open":
            continue
        mode = None
        if len(node.args) > 1 and isinstance(node.args[1], ast.Constant):
            mode = node.args[1].value
        for kw in node.keywords:
            if kw.arg == "mode" and isinstance(kw.value, ast.Constant):
                mode = kw.value.value
        if mode is None or "w" not in str(mode):
            continue
        enc = None
        for kw in node.keywords:
            if kw.arg == "encoding" and isinstance(kw.value, ast.Constant):
                enc = kw.value.value
        found.append((node.lineno, enc))
    return found


def _census(root):
    rows = []
    for p in root.rglob("*.py"):
        if any(part in p.parts for part in (".git", ".venv", "venv", "node_modules")):
            continue
        try:
            tree = ast.parse(p.read_text(encoding="utf-8", errors="replace"))
        except SyntaxError:
            continue
        for lineno, enc in _write_opens(tree, p):
            rows.append((str(p.relative_to(root)), lineno, enc))
    return rows


# --- the property -----------------------------------------------------------

def test_every_write_open_in_the_repo_names_its_encoding():
    """No writer may derive its bytes from the platform's preferred encoding."""
    rows = _census(REPO)
    # ANTI-VACUITY: a census that scans nothing reports zero offenders just as
    # happily as a clean tree does. Two write-opens exist in this repo; if the
    # walker stops finding them, that is a broken walker, not a fixed defect.
    assert len(rows) >= 2, f"census found only {len(rows)} write-open(s): {rows}"
    nameless = [(f, n) for f, n, enc in rows if enc is None]
    assert not nameless, f"write-mode open() with no encoding=: {nameless}"


def test_both_log_writers_name_utf_8():
    for rel in WRITER_FILES:
        src = (REPO / rel).read_text(encoding="utf-8")
        assert 'open(log_path, "w", encoding="utf-8")' in src, rel


def test_the_tracked_log_is_utf_8():
    """The committed artifact must decode as UTF-8, not merely decode somehow."""
    work = (REPO / "logs/mq/partial_match_collapse.log").read_bytes()
    work.decode("utf-8")  # raises if the writer regressed to a locale encoding
    assert sorted({b for b in work if b > 127}) == [128, 147, 148, 167, 178, 194, 226]


def test_the_writer_is_locale_independent():
    """Drive it: the same source under two locales must emit the same bytes.

    This is the load-bearing control. It runs the writers' own form -- the
    exact `open(path, "w", encoding="utf-8")` the two files now use -- under
    PYTHONUTF8=0 and PYTHONUTF8=1 and requires byte-identical output, then
    shows that dropping the keyword reproduces the defect.
    """
    snippet = (
        "import pathlib, sys\n"
        "p = pathlib.Path(sys.argv[1])\n"
        "form = sys.argv[2]\n"
        "payload = sys.argv[3]\n"
        "if form == 'named':\n"
        "    with open(p, 'w', encoding='utf-8') as f:\n"
        "        f.write(payload)\n"
        "else:\n"
        "    with open(p, 'w') as f:\n"
        "        f.write(payload)\n"
    )
    tmp = REPO.parent / "_pq_encoding_control"
    tmp.mkdir(exist_ok=True)
    out = {}
    control = {}
    try:
        for mode in ("0", "1"):
            for form in ("named", "bare"):
                dest = tmp / f"{form}-{mode}.txt"
                env = {"PYTHONUTF8": mode, "PATH": ""}
                subprocess.run(
                    [sys.executable, "-c", snippet, str(dest), form,
                     EMITTED_SPECIALS],
                    check=True, env={**env, "SYSTEMROOT": "C:\\Windows"},
                )
                table = out if form == "named" else control
                table[mode] = dest.read_bytes()
    finally:
        for f in tmp.glob("*.txt"):
            f.unlink()
        tmp.rmdir()

    # THE FIX: naming the encoding makes the bytes a function of the code.
    assert out["0"] == out["1"], (
        "named-encoding write still varied by locale: "
        f"PYTHONUTF8=0 -> {list(out['0'])}, PYTHONUTF8=1 -> {list(out['1'])}")
    assert out["1"].decode("utf-8") == EMITTED_SPECIALS

    # THE DEFECT: without the keyword the same call produced two different
    # files on this one machine. If these are equal the locale setup did not
    # take effect and the arm above proved nothing.
    assert control["0"] != control["1"], (
        "the locale control did not fire, so test_the_writer_is_locale_independent "
        "proved nothing; check that PYTHONUTF8 is honoured by the child")


# --- by-value controls on the pre-fix tree ----------------------------------

def test_control_the_pre_fix_writers_named_no_encoding():
    for rel, sha in (("tests/test_mq_solver.py", PRE_FIX_SOLVER),
                     ("tests/test_mq_partial_match.py", PRE_FIX_PARTIAL)):
        src = _blob(sha).decode("utf-8")
        assert 'open(log_path, "w")' in src, rel
        assert 'open(log_path, "w", encoding="utf-8")' not in src, rel


def test_control_the_pre_fix_artifact_was_not_utf_8():
    """The defect existed in the tracked blob, not merely in the source."""
    pre = _blob(PRE_FIX_LOG)
    with pytest.raises(UnicodeDecodeError):
        pre.decode("utf-8")
    pre.decode("cp1252")  # clean under the encoding that wrote it
    assert sorted({b for b in pre if b > 127}) == [150, 151, 167, 178]


def test_control_the_two_blobs_are_the_same_text():
    """So the dirty tree was an encoding difference, never a content drift."""
    pre = _blob(PRE_FIX_LOG).decode("cp1252").splitlines()
    now = (REPO / "logs/mq/partial_match_collapse.log").read_text(
        encoding="utf-8").splitlines()
    assert pre == now
