# Third-party notices

This repository is BSD-3-Clause (see [LICENSE](LICENSE)). The entries below are
the external dependencies it uses and any third-party material it references
rather than ships.

## Runtime dependencies

| Dependency | Where it is used | Licence | Notes |
|---|---|---|---|
| `numpy` | 12 modules under `pqmine/` and `tests/` (e.g. `pqmine/composed.py`, `pqmine/cpu_baseline.py`, `pqmine/distinct_composed.py`, `tests/test_composed.py`) | BSD-3-Clause | Imported directly; not vendored. Installed from PyPI. |

Nothing else outside the Python standard library is imported. The repository has
**no packaging metadata** — no `pyproject.toml`, `setup.py`, `setup.cfg`,
`Cargo.toml` or `requirements.txt` — so no dependency is pinned anywhere and
`numpy` is an undeclared requirement today. Adding a `requirements.txt` would
make it explicit; that is left to a packaging decision rather than invented here.

## Development dependencies

| Dependency | Where it is used | Licence | Notes |
|---|---|---|---|
| `pytest` | test runner for `tests/` | MIT | Test-only. The suite is written with `unittest` (19 test files import `unittest`, none import `pytest`), so `python -m unittest` also runs it with no extra install. `.mission.json` names `python -m pytest tests/ -q` as the gate. |

## Native sources in this repository

`cuda/cpu_bench.c` and `cuda/cuda_bench.cu` are this project's own code. Checked
for copied snippets: neither file carries a third-party copyright header, an
attribution line, or a source URL, and both document their own experiment design
(one CUDA kernel and one `-O3` C baseline implementing the same two phases, so
the comparison measures the algorithm rather than the language).

**One exception to note for the record:** `cuda/mq_fes.c` exists on the
`research/chitin-mq` branch (added in `748ad8f`) and not on `master`. Its header
cites Bouillaguet et al., *Fast Exhaustive Search for Polynomial Systems in F2*,
CHES 2010, for the derivative-table Gray-code algorithm, and describes itself as
containing two implementations written for this project. A published algorithm is
not copied code, but the citation should travel with the file if that branch is
merged.

## Verification

- Imports enumerated with `grep -rhoE "^(import|from) ..."` over `pqmine/`,
  `tests/` and `tools/`, then filtered to non-stdlib names.
- Licences read from installed package metadata
  (`importlib.metadata.metadata(...).get("License-Expression")`), not recalled.
- Native sources read for provenance headers rather than assumed clean.
