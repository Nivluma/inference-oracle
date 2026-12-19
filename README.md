# inference-oracle

Numerical inference oracle and offline verification toolkit from Nivluma
Research's DeepSeek-V4.1-1214 program. Two parts:

- **`oracle/`** — a NumPy stand-in that reproduces PyTorch BF16 semantics
  (`minitorch.py`) plus a synthetic-checkpoint oracle used to compare the
  official DeepSeek-1214 model against the C++ engine implementation,
  bitwise and arm-by-arm. Also includes Track B (`trackb/`) quality-allocation
  and palette-evaluation scripts.
- **`offline/`** — the evidence-verification toolchain: run-envelope
  validation, score reconciliation, RDMA traffic accounting, speculation
  verification, and report packing, with replay-verification tests.

## Layout

| Path | Component |
| --- | --- |
| `oracle/` | `oracle.py`, `minitorch.py`, `fastkernels.py`, `official.py`, `synth.py`, `formats.py`, `risk.py`, `edits.py`, `mutate.py`, `width.py`, `minitile.py`, `deep.{cpp,py}`, `replay.cpp`, `make_patches.py`, `warpgrid_src.py` |
| `trackb/` | Track B quality allocation: `allocate.py`, `archive.py`, `design.py`, `evaluate.py`, `proxy.py`, `quantizers.py`, `stats.py` |
| `offline/` | `envelope.py`, `score.py`, `traffic_check.py`, `verify_spec.py`, `work_checks.py`, `bundle.py`, `embed_shader.py`, `makepatch.py`, `pack_report.py`, `rollup.py`, `span_cost.py`, `supplement.py`, `tables.py`, `user_span.py` |
| `tracecore/` | Vendored shared trace parsers (admission replay, experiment model, prompt/route metrics, storage/cost checks, repro audit) |
| `provenance/` | `node_guard.py` — pinned, redacted release guard; the original receipt digest is checked separately |
| `patches/`, `results/` | Research trial patch and measured result JSON; the three engine-context patches are not distributed |
| `data/` | Sanitized trace fixtures, engram/tokenizer metadata, GGUF-precision header, chat prompt cases |
| `docs/ORACLE_REPORT.md` | Phase report for the oracle runs |
| `py` | Read-only interpreter wrapper (`PHASE2_PYTHON` override) |

## Requirements

- Python ≥ 3.10; `numpy` + `tokenizers` for `oracle/` and `trackb/`
  (see `requirements.txt`; `tokenizers` must be `< 1.0`).
- C++20 toolchain (`g++`/`clang++`) for the hash/parity harnesses.
- **External checkouts** (not vendored — see env vars):
  - `OFFICIAL1214` — a checkout of the official DeepSeek-1214 reference
    implementation (`inference/kernel.py`, `model.py`, `engram.py` are loaded
    and SHA-256-verified before use). Publicly available on HuggingFace.
  - `WARPGRID_REPO` — *optional.* A warpgrid engine checkout containing commit
    `98277090652b931bf9580f9f5c0b49dad8db7889`; the oracle compiles small
    C++ probes against its headers. **This commit is currently unpublished**
    (private Nivluma research branch); without it `test_vectors.py`,
    `test_engram.py` and `test_oracle.py` report SKIPPED, and `deep.py`/
    `make_patches.py`/`width.py` refuse with a clear error. `test_fast.py`,
    `trackb/` and `offline/` run without it.
- `INFERENCE_ORACLE_DATA` — fixture root (default `./data`).
- `ENGRAM_META`, `ORACLE_BUILD` — optional overrides.

## Running the tests

```bash
# stdlib-only offline verification (no external deps)
cd offline && for t in test_envelope test_scores test_spec test_traffic; do
  python3 -m unittest $t; done

# numerical oracle (needs numpy + tokenizers + OFFICIAL1214;
#                  test_vectors/test_engram/test_oracle also need WARPGRID_REPO)
export OFFICIAL1214=/path/to/official1214
export WARPGRID_REPO=/path/to/warpgrid   # optional, see Requirements
cd ../oracle
python3 test_vectors.py   # 63 vector-parity checks (skips without WARPGRID_REPO)
python3 test_engram.py    # official engram.py vs sidecar + C++ hash (same)
python3 test_fast.py      # fast-kernel parity (no warpgrid needed)
python3 test_oracle.py    # full native vs mutated-oracle variants (slow; skips without WARPGRID_REPO)

# Track B scripts (needs numpy)
cd ../trackb && python3 test_trackb.py
```

From the release root, `bash oracle/run_tests.sh` runs the numerical and Track B suites via `./py`. Private suites and private patch validation report skips when the engine is absent; the public suites still run. The teacher fixtures for `trackb/evaluate.py archive` contain every original `route` row, with no host metadata. Their file digests identify the public extracts.

## Limitations

- The oracle compares arithmetic on **synthetic checkpoints**; it does not
  validate end-to-end generation quality.
- `test_oracle.py` takes several minutes: it compiles a C++ harness per
  variant against the pinned warpgrid sources.
- The pinned warpgrid commit is unpublished research work, so the C++-backed
  oracle checks are not externally reproducible today; they degrade to
  reported skips rather than failures.
- Trace fixtures are sanitized (infra addresses/paths redacted); digest-pinned
  fixtures were regenerated from sanitized bytes.
- `provenance/node_guard.py` is shipped for envelope verification; set `NIVLUMA_GUARD_DIR` to the absolute approved run directory. Missing, relative or mismatched paths are rejected. Archived receipts retain the historical digest; validation pins the redacted source separately. Set `NIVLUMA_NODE_GUARD` to additionally supply and verify the original source rather than the release copy.

## License

Apache-2.0. Copyright 2026 Nivluma Research. See `LICENSE`.
