# DeepSeek-V4.1-Flash-1214: offline numerical oracle and Track B quality design

2026-12-15. Everything here ran offline on Linux CPU. No Mac, checkpoint weight or live run was used. Only this folder was written.

- Folder: `phase2/opus` of the research monorepo (packaged here as `oracle/` + `trackb/`)
- C++ under test: `warpgrid` at `98277090652b931bf9580f9f5c0b49dad8db7889`
- Official source: the `inference/` tree of an official1214 reference checkout (`OFFICIAL1214`) (`kernel.py`, `model.py`, `engram.py`, checked by SHA-256 before loading)

## Results in short

1. **The port's logic matches the official source.** With three small corrections and matched `exp`/`cos`/`sin` rounding, the production `Model::prefill` and `Model::step` reproduce the executed official Transformer bit for bit on a synthetic checkpoint: 1,000 prefill + 48 decode positions, 40 layers, all routes, all retrieval choices, 49 of 49 logit vectors.
2. **The pinned commit has three rounding deviations from the official formulas.** The attention scale causes nearly all of the difference. Patches are in `patches/`, not applied.
3. **Free-running KL and token agreement cannot validate this model numerically.** Changing only the summation order of the official source moves the 16-token logits more (KL 0.17 and 0.28) than the port's deviations do (0.12). Layer-by-layer replay can validate it.
4. **Earlier short comparisons could not see retrieval errors.** Four planted retrieval bugs give zero difference at 16 tokens. All are caught at 1,048 tokens.
5. **Phase 1 palettes cost confidence that mean KL hides.** Log-odds of the expected token fall by 1.6 (mixed), 3.3 (3-bit) and 4.5 (2-bit), while the teacher control stays at 0.0. This is 18 decisions from 4 prompts, with a metric chosen after seeing the data.
6. **Best quantiser candidate: 3-bit tables learned per matrix.** In a synthetic test they cut output error from 0.215 to 0.179 with flat inputs and to 0.121 with strongly uneven ones, at the same 3.5 bits per weight and with no Metal kernel change. Not tested on real weights.

## What "official" means here

| Part | Executed | Substituted |
|---|---|---|
| `model.py`, `engram.py`, bodies of the TileLang kernels | yes, unmodified text | |
| PyTorch | | `oracle/minitorch.py` (numpy) |
| TileLang and CUDA | | `oracle/minitile.py` runs each kernel body cell by cell |
| Summation order, tie order of `topk`, `exp`/`cos`/`sin` | | chosen here; CUDA does not document them |

**The real CUDA kernels have never run in this project, here or in Phase 1.** "Bit-identical" below always means: to the official source on these substitutes.

The C++ side is the CPU reference path. The 40-layer replay uses a copy with two changes: hidden width 5120 becomes 64, and the checkpoint fingerprint check is replaced. Weights are random. Layer roles, head sizes, 384 experts, top-6, caches and indexes are the real ones.

## Track A: numerical findings

### Layer-by-layer replay

Each layer restarts from the official hidden state. A layer-position is exact when all its hidden values match.

| Run | Phase | Pinned commit: exact | Three corrections | Plus matched libm |
|---|---|---|---|---|
| 12 + 4 tokens | prefill | 468 / 480 | 480 / 480 | 480 / 480 |
| | decode | 155 / 160 | 160 / 160 | 160 / 160 |
| 1,000 + 48 tokens | prefill | 34,879 / 40,000 | 39,980 / 40,000 | 40,000 / 40,000 |
| | decode | 1,609 / 1,920 | 1,920 / 1,920 | 1,920 / 1,920 |
| 140 tokens from an empty cache | decode | 5,177 / 5,600 | 5,600 / 5,600 | 5,600 / 5,600 |

- Retrieval selections never differ in any of these builds. In the pinned commit, 44 prefill and 2 decode route sets differ in the long run, and 5 in the 140-token run. With the corrections none do.
- The 140-token run crosses the 128-slot window wrap. The long run crosses 512 visible entries in both compression ratios.

### End-to-end runs (synthetic model)

| Comparison | Outputs | Same top token | Mean KL |
|---|---|---|---|
| Pinned commit vs official, 12 + 4 | 5 | 2 | 0.117 |
| Attention scale corrected, 12 + 4 | 5 | 5 | 0.0006 |
| Official with pairwise sums vs official, 12 + 4 | 5 | 2 | 0.171 |
| Official with float64 sums vs official, 12 + 4 | 5 | 1 | 0.277 |
| Pinned commit vs official, 1,000 + 48 | 49 | 3 | 0.410 |
| Three corrections, 1,000 + 48 (libm still differs) | 49 | 6 | 0.243 |
| Corrections plus matched libm, 1,000 + 48 | 49 | 49 | 0 |
| Pinned commit, 140 decode steps | 140 | 27 | 0.245 |
| Three corrections, 140 decode steps | 140 | 140 | 0 |

These KL values come from random weights. They show the mechanism, not the size of the effect in the real model.

**Why it spreads:** moving one input value by a single BF16 step changes 6% of FP8 activation blocks, and those changes are 16 times larger than the input change (`results/quantizer_gain.json`). Scale jumps are not the main cause: they touch no FP8 block in this test and about 0.8% of FP4 blocks.

### Corrections proposed

| Patch | Official | Pinned commit | Effect |
|---|---|---|---|
| `0001-attention-scale-by-reciprocal` | multiply by float32 of 512^-0.5 | divide by sqrt(512) | nearly the whole difference |
| `0002-attention-tile-denominator` | sum each 64-entry tile from zero, then add | one running sum | small on its own |
| `0003-sinkhorn-eps-after-sum` | add eps after the sum | start the sum at eps | coefficients off by up to 1.4e-6 |

Recommendation: adopt all three together behind one build option, then record new baselines. They are cheap, and no Metal version of these steps exists in the pinned source. Two cautions:

- `attention.hpp` says the division was kept on purpose from 742bb28, and every Phase 1 logit hash will change.
- They follow the official formulas. They do not guarantee the same tokens as a CUDA deployment.

Optional: compute `exp`, `cos` and `sin` in double and round once. This makes Linux and macOS agree. Whether it is closer to CUDA is unknown.

### Checked and found harmless

- **Width 5120** (`results/width_5120.json`): the 64-wide model cannot see Engram's `sqrt(dim)` scaling, because sqrt(64) is exact. At full width, RMSNorm and the Engram gate give 0 changed values out of 327,680 and 1,310,720 per input type. No Engram change is needed.
- **Beyond 16,384 positions** (`results/deep_*.json`, decode only, layers 20, 21, 24, 25): the block filter and the 512 selections match at positions 16,380-16,393, 20,000-20,003 and 32,700-32,701. With the corrections all outputs match. Cache contents were random.
- **Engram hashing**: 3,000 positions x 2 layers x 24 hashes match, batched and incremental.
- **Phase 1 fixtures**: 63 of 63 reproduced by executing the official files. The `y_ideal` column is not checked, because the official code never computes it.

### Open numerical risks

- **Tie order in top-512.** Reversing the order of equal scores changes the selection at nearly every step beyond 16,380 positions, by up to 13 entries. CUDA's tie order is not specified, so exact token parity with CUDA cannot be promised once more than 512 entries are visible.
- **CUDA summation order** is unknown and matters more than the corrections above (see the end-to-end table).
- **Prompts up to 1,024 tokens cannot exercise selection during prefill in layers 2-19**: they hold at most 512 compressed entries there. A position bug in those layers showed only in decode, past position 1,024.

### Can the oracle see bugs?

13 porting mistakes were planted on a build whose baseline difference is exactly zero. All are caught: 9 by the 16-token run and 4 only by the long run (`index_pos`, `score_bf16`, `sim_bf16`, `topk_511`). One, `carry`, needs the end-to-end replay. Data: `results/mutations_tiny.json`, `results/mutations_long.json`.

## Track B: quality on archived logs

18 scored decisions from 4 prompts: 4 after prefill, 14 in teacher-forced decode. The teacher arm is the official `model.py` on CPU PyTorch with substitute kernels, so it acts as a null control.

| Arm | Mean KL | Log-odds change, all | 95% interval over prompts | Less confident | Prefill only | Decode only |
|---|---|---|---|---|---|---|
| teacher (control) | 0.0293 | +0.02 | -0.13 to +0.24 | 8 / 18 | 2 / 4 | 6 / 14 |
| mixed, 3.85 bpw | 0.0048 | -1.63 | -2.51 to -0.84 | 16 / 18 | 3 / 4 | 13 / 14 |
| 3-bit, 3.5 bpw | 0.0128 | -3.29 | -4.54 to -1.93 | 16 / 18 | 3 / 4 | 13 / 14 |
| 2-bit, 2.5 bpw | 0.0316 | -4.52 | -6.14 to -2.81 | 17 / 18 | 3 / 4 | 14 / 14 |

By mean KL the mixed arm looks better than the control. By log-odds it loses confidence in 16 of 18 decisions (sign test p = 0.0013). The share of decode route sets identical to native also falls with bit rate: teacher 0.62, mixed 0.45, 3-bit 0.27, 2-bit 0.21.

Limits: four prompts, prefill alone is not significant, and the metric was picked after seeing the data. Treat it as a hypothesis for a new prompt set, not as a quality verdict.

### Quantisers

Relative output error on random weights shaped like MXFP4. The generator matches the archived weight probe within 3.1%. Flat, mild and strong describe how uneven the synthetic inputs are.

| Method | bpw | Flat | Mild | Strong |
|---|---|---|---|---|
| 2-bit Phase 1 tables | 2.5 | 0.347 | 0.347 | 0.339 |
| 2-bit learned tables | 2.5 | 0.345 | 0.324 | 0.251 |
| 2-bit learned + error feedback (full Hessian) | 2.5 | 0.350 | 0.251 | 0.193 |
| 2-bit + 1 exact outlier per block | 2.75 | 0.302 | 0.263 | 0.191 |
| 2-bit + 2 outliers | 3.0 | 0.275 | 0.229 | 0.165 |
| 2-bit + 4 outliers | 3.5 | 0.231 | 0.183 | 0.130 |
| 3-bit Phase 1 tables | 3.5 | 0.215 | 0.216 | 0.218 |
| **3-bit learned tables** | 3.5 | **0.179** | **0.166** | **0.121** |
| 3-bit learned + error feedback | 3.5 | 0.181 | 0.129 | 0.094 |

- 3-bit learned tables beat four outliers at the same size, so outliers only make sense below 3.5 bpw.
- Splitting 3-bit into a 2-bit base and a 1-bit refinement loses nothing when both parts are read. The base alone is slightly worse than plain 2-bit (0.358-0.363).
- Lossless entropy coding saves only about 5%.

### Layer and expert allocation

Fitted on three archived routing logs and scored on four prompts with other content. Damage is a proxy: squared routing weight times squared format error, with every layer counted as equally sensitive. **It is not a quality measurement.**

| Plan | Stored GB | Damage, new prompts | Damage, decode only | GB read per token |
|---|---|---|---|---|
| uniform 3-bit | 237.8 | 0.506 | 0.431 | 3.72 |
| same storage, allocated | 237.8 | 0.154 | 0.234 | 4.25 |
| same 3.5 bpw measured on reads, allocated | 233.0 | 0.379 | 0.432 | 3.68 |

- Allocation helps **storage**: 3.3 times less proxy damage at the same size, but 14% more bytes read.
- For **read bandwidth**, which limits speed here, it gives no benefit in decode (0.432 vs 0.431). This is a negative result.
- 10% of traffic on new prompts, and 15% in decode, goes to experts the fit logs never used. Rare experts must not be treated as free.
- `results/allocation_provisional.json` holds a 3.85 bpw plan. Do not use it before calibration.

## What to run next (needs separate authorisation)

1. **Capture once, natively, at least 100 prompts.** Per layer: the W1/W3 input second moment (5120 x 5120). Per expert: only the diagonal for the W2 input, since full matrices would need about 326 GB. Also save layer inputs for replay.
2. **Local error per layer.** Feed each saved layer input to the quantised layer, as `oracle/replay.cpp forced` does. One pass per format gives `format_error` without full runs, and avoids the chaotic end-to-end differences.
3. **Layer sensitivity.** `patches/trial_mask.patch` adds `TRIAL_MASK` to a copy of `repack.hpp`. `trackb/design.py plan` gives 40 masks over 8 layer groups x {W1+W3, W2}. `design.py fit --sensitivity` turns the results into input for `allocate.py`.
4. **Judge.** `trackb/evaluate.py judge` applies a rule fixed in advance: mean loss rise below 0.01 nats, top-token changes below 1% above control, log-odds loss on confident tokens below 0.5. Prefill and decode must each pass, and too little data gives INCONCLUSIVE.

**Cost warning.** At the measured 0.249 decode tokens/s, step 3 as planned (40 masks x 12 prompts x 32 tokens) takes about 17 hours plus prompts. The judge's 20,000 decode tokens take about 22 hours per arm. Neither fits the window ending 23:50 UTC. Steps 1-2 come first. A looser margin of 0.02 nats needs 1,200 to 5,200 tokens, depending on how correlated tokens are.

In simulation, the 40-mask design had 0.7 times the error of testing one group at a time. Its nominal 95% intervals covered the truth 90% of the time, so read them as slightly too narrow.

## Not verified

- Real CUDA/TileLang kernels, and CUDA's summation, tie and cast behaviour.
- Metal, two-node operation, and Apple's libm. Only the CPU reference path ran.
- Real weights and real activations in the 40-layer oracle. Real width was tested only for RMSNorm, the HC mixes and the Engram gate.
- Prefill above 1,024 tokens, vision input, and speculative decoding.
- Any quality effect of the corrections, quantisers or allocations on the real model.

## Reproduce

Use the public reference checkout and dependencies in the repository README. Native, compare, mutation, deep, width, and patch-generation commands additionally require the private engine or its generated outputs. Private-engine patches are not distributed.

```bash
cd inference-oracle
bash oracle/run_tests.sh  # reports skips when the private checkout is absent

cd oracle                 # generated files go to oracle/build (git-ignored, 1-2 GB)
../py oracle.py record tiny --prefill 12 --total 16
../py oracle.py record long --prefill 1000 --total 1048            # 20 minutes
../py oracle.py record ring --prefill 0 --total 140 --seed 11      # 12 minutes
../py oracle.py native long --edit fix_all                         # 10 minutes; also "" and probe_libm
../py oracle.py compare long --edit fix_all
../py mutate.py tiny
../py mutate.py long bug_index_pos bug_score_bf16 bug_sim_bf16 bug_topk_511
../py oracle.py record tiny-tree --prefill 12 --total 16 --mode tree   # also f64, torch-tree, torch-f64
../py oracle.py noise tiny tiny-tree
../py deep.py --edit fix_all
../py width.py
../py risk.py --blocks 20000
../py make_patches.py

cd ../trackb
../py evaluate.py archive
../py evaluate.py power
../py proxy.py
../py allocate.py --budget store      # or read
../py design.py simulate
```

Historical results with the private engine present (not public pass counts): `test_vectors` 63 of 63 fixture cases, `test_engram` 3 of 3, `test_fast` 3 of 3, `test_oracle` 4 of 4, `test_trackb` 13 of 13.

`fix_all` is the three corrections. `probe_libm` adds the double-rounded `exp`, `cos` and `sin`.

## Failed or corrected along the way

- The first synthetic weights never reached the SwiGLU clamp, so a planted clamp bug went unseen. Some experts are now scaled by 8, and all recordings were redone.
- I first blamed FP8 scale jumps for the amplification. Measurement showed ordinary rounding flips instead.
- The long run still had 20 inexact prefill layer-positions after the three corrections. The cause was libm rounding: 18 from `cos`/`sin` in the rotary embedding, 2 from `exp` in Sinkhorn.
- A code log was removed from the allocation fit because it shares its prompt with a held-out log.
- Expert allocation for read bandwidth, outliers at 3.5 bpw and entropy coding did not pay off.
