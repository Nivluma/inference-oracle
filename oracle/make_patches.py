"""Write the candidate corrections as patches against the pinned commit. Nothing is applied anywhere.

Usage: make_patches.py   (writes build/patches/*.patch, then checks that each applies and gives the tested text)
"""
import difflib
import os
import subprocess
import tempfile

import edits
import warpgrid_src as ws

OUT = os.path.join(ws.BUILD, "patches")
PLAN = {"0001-attention-scale-by-reciprocal.patch": "fix_scale",
        "0002-attention-tile-denominator.patch": "fix_denominator",
        "0003-sinkhorn-eps-after-sum.patch": "fix_sinkhorn"}


def main():
    ws._require()
    os.makedirs(OUT, exist_ok=True)
    text = {}
    with tempfile.TemporaryDirectory() as tmp:
        def put(name):
            path = os.path.join(tmp, "src/models/deepseek1214", name)
            os.makedirs(os.path.dirname(path), exist_ok=True)
            with open(path, "w") as f:
                f.write(text[name])
        for out, key in PLAN.items():
            patch, touched = "", sorted({e[0] for e in edits.EDITS[key]})
            for name in touched:
                if name not in text:
                    text[name] = ws.show("src/models/deepseek1214/" + name).decode()
                    put(name)
                old = new = text[name]
                for f, a, b in edits.EDITS[key]:
                    if f == name:
                        assert new.count(a) == 1
                        new = new.replace(a, b)
                p = "src/models/deepseek1214/" + name
                patch += "".join(difflib.unified_diff(old.splitlines(True), new.splitlines(True), "a/" + p, "b/" + p))
                text[name] = new
            path = os.path.abspath(os.path.join(OUT, out))
            with open(path, "w") as f:
                f.write(patch)
            subprocess.run(["git", "apply", "--check", path], cwd=tmp, check=True)
            subprocess.run(["git", "apply", path], cwd=tmp, check=True)
            for name in touched:
                with open(os.path.join(tmp, "src/models/deepseek1214", name)) as f:
                    assert f.read() == text[name]
            print("ok", path)


if __name__ == "__main__":
    main()
