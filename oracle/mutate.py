"""Plant each bug from edits.py and record whether the oracle notices. Usage: mutate.py RECORDING [bug ...]

The baseline (probe_libm: three corrections plus matched exp/cos/sin rounding) must show no difference at all.
Writes ../results/mutations_RECORDING.json."""
import argparse
import json
import sys

import edits
import oracle


def main():
    name, want = sys.argv[1], sys.argv[2:]
    bugs = want or [e for e in edits.EDITS if e.startswith("bug_")]
    out = {}
    short = oracle.meta(name)["total"] <= 64  # the end-to-end replay of a long prompt is slow
    for e in ["probe_libm", *bugs]:
        a = argparse.Namespace(name=name, edit=e)
        try:
            oracle.native(a, free=short)
            r = oracle.compare(a, None if short else range(40))
            t = r["total"]
            out[e] = {k: {q: v[q] for q in ("attn_changed", "hidden_changed", "selection_differs", "routes_differ", "carry_max_abs")}
                      for k, v in t.items()}
            out[e]["free_kl_max"] = r["free_run"]["kl_max"] if short else None
            hit = bool(short and r["free_run"]["max_abs"]) or any(v["hidden_changed"] or v["selection_differs"] for v in t.values())
        except RuntimeError as err:
            out[e], hit = {"error": str(err)[-200:]}, True
        out[e]["detected"] = hit
        print(f"{e:18s} detected={hit} {json.dumps({k: v for k, v in out[e].items() if k != 'detected'})}", flush=True)
    with open(f"../results/mutations_{name}.json", "w") as f:
        json.dump(out, f, indent=1)


if __name__ == "__main__":
    main()
