"""Read-only parsers for the archived logs. Nothing here runs a model."""
import json
import os
import re

import numpy as np

ROOT = os.environ.get("INFERENCE_ORACLE_DATA", os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "data"))
LAYERS, EXPERTS = 40, 384
CASES = ("math", "code", "json", "copy")
ARMS = ("mixed", "3", "2")


def path(*p):
    return os.path.join(ROOT, *p)


def routes(name):
    """(ids [pos, layer, 6], weights) sorted by expert id, plus the prompt length if the log has it."""
    rows, prompt = {}, None
    with open(path("logs", name)) as f:
        for line in f:
            if line.startswith("route "):
                p = line.split()
                e = sorted((int(q.split("@")[0]), float(q.split("@")[1])) for q in p[3:])
                rows[int(p[1]), int(p[2])] = e
            elif prompt is None:
                m = re.search(r"\bprompt=([\d,]+)", line)
                if m and line.startswith("load_s="):
                    prompt = len([x for x in m[1].split(",") if x])
    n = len(rows) // LAYERS
    if len(rows) != n * LAYERS or any((p, l) not in rows for p in range(n) for l in range(LAYERS)):
        raise ValueError(f"{name}: incomplete routes")
    ids = np.array([[[i for i, _ in rows[p, l]] for l in range(LAYERS)] for p in range(n)])
    w = np.array([[[v for _, v in rows[p, l]] for l in range(LAYERS)] for p in range(n)])
    if ids.shape[2] != 6 or np.abs(w.sum(2) - 1.5).max() > 1e-3:
        raise ValueError(f"{name}: bad route rows")
    return ids, w, prompt


def prompt_len(case):
    with open(path("experiments", f"chat-{case}.json")) as f:
        return len(json.load(f)["prompt"])


def decisions(case, arm):
    """Rows (gold, nll_ref, nll_trial, KL(ref||trial), top1_ref, top1_trial). Row 0 comes from the prompt pass
    (prefill); every later row is a teacher-forced autoregressive step.

    arm 'mixed'|'3'|'2': palette weights vs native weights, both on Metal.
    arm 'teacher': Metal vs the CPU PyTorch run of official model.py with substituted kernels. Same weights,
    different arithmetic, so it plays the role of a null for weight changes."""
    out = []
    name = f"roll-compare-{case}.log" if arm == "teacher" else f"palette-{case}-{arm}.log"
    with open(path("logs", name)) as f:
        for line in f:
            p = line.split()
            if arm == "teacher" and line.startswith("decision "):
                out.append((int(p[3]), float(p[8]), float(p[9]), float(p[11]), int(p[5]), int(p[6])))
            elif arm != "teacher" and line.startswith("answer "):
                out.append((int(p[2]), float(p[5]), float(p[6]), float(p[7]), int(p[3]), int(p[4])))
    if not out:
        raise ValueError(name)
    return out


def sources(*names):
    import hashlib
    out = {}
    for n in names:
        with open(path("logs", n), "rb") as f:
            out[n] = hashlib.sha256(f.read()).hexdigest()
    return out
