"""Read-only access to the warpgrid sources at the pinned commit."""
import hashlib
import os
import subprocess

COMMIT = "98277090652b931bf9580f9f5c0b49dad8db7889"
HERE = os.path.dirname(os.path.abspath(__file__))
REPO = os.environ.get("WARPGRID_REPO")  # optional: path to a warpgrid checkout containing commit 9827709
BUILD = os.environ.get("ORACLE_BUILD", os.path.join(HERE, "build"))

UNAVAILABLE = (
    "warpgrid checkout at commit 98277090652b... unavailable; set "
    "WARPGRID_REPO to a checkout containing it (see README Limitations)"
)


def available():
    """True when WARPGRID_REPO points at a checkout that contains the pinned commit."""
    if not REPO:
        return False
    r = subprocess.run(["git", "-C", REPO, "cat-file", "-e", COMMIT],
                       capture_output=True)
    return r.returncode == 0


def _require():
    if not REPO:
        raise RuntimeError(UNAVAILABLE)


def show(path):
    _require()
    return subprocess.run(["git", "-C", REPO, "show", f"{COMMIT}:{path}"], check=True, capture_output=True).stdout


def export():
    """Unpack src/ at the pinned commit into build/<commit>. The repository itself is not touched."""
    _require()
    out = os.path.join(BUILD, COMMIT[:12])
    if not os.path.isdir(os.path.join(out, "src")):
        os.makedirs(out, exist_ok=True)
        tar = subprocess.run(["git", "-C", REPO, "archive", COMMIT, "src/models/deepseek1214"] +
                             [p for p in _top_headers()],
                             check=True, capture_output=True).stdout
        subprocess.run(["tar", "-x", "-C", out], input=tar, check=True)
    return os.path.join(out, "src")


def compile_cpp(source, name, flags=(), src=None):
    """Build one test program against the exported headers; cached on content and flags."""
    src = src or export()
    with open(source, "rb") as f:
        text = f.read()
    h = hashlib.sha256(text + repr((tuple(flags), src)).encode())
    for d, _, files in sorted(os.walk(src)):
        for n in sorted(files):
            with open(os.path.join(d, n), "rb") as f:
                h.update(n.encode() + f.read())
    exe = os.path.join(BUILD, f"{name}-{h.hexdigest()[:16]}")
    if not os.path.exists(exe):
        os.makedirs(BUILD, exist_ok=True)
        cmd = ["g++", "-O2", "-std=c++20", "-DWARPGRID_METAL", *flags, "-I" + src,
               "-I" + os.path.join(src, "models/deepseek1214"), source, "-o", exe, "-lcrypto", "-pthread"]
        r = subprocess.run(cmd, capture_output=True, text=True)
        if r.returncode:
            raise RuntimeError("compile failed:\n" + r.stderr[-6000:])
    return exe


def _top_headers():
    names = subprocess.run(["git", "-C", REPO, "ls-tree", "--name-only", COMMIT, "src/"], check=True,
                           capture_output=True, text=True).stdout.split()
    return [n for n in names if n.endswith((".hpp", ".h"))]


def narrow(width=64, edits=(), tag=""):
    """A copy of the exported headers for the synthetic checkpoint. Two edits only:
    the hidden width constant, and the pinned-checkpoint fingerprint checks in Checkpoint().
    `edits` adds seeded bugs or candidate corrections: (file, old text, new text)."""
    import shutil
    src = export()
    out = os.path.join(BUILD, f"{COMMIT[:12]}-d{width}{tag}", "src")
    if os.path.isdir(out):
        shutil.rmtree(out)
    shutil.copytree(src, out)
    base = os.path.join(out, "models/deepseek1214")

    def sub(name, old, new):
        path = os.path.join(base, name)
        with open(path) as f:
            text = f.read()
        if text.count(old) != 1:
            raise RuntimeError(f"{name}: expected one match, found {text.count(old)}: {old[:60]!r}")
        with open(path, "w") as f:
            f.write(text.replace(old, new))

    with open(os.path.join(base, "checkpoint.hpp")) as f:
        t = f.read()
    a, b = t.index("        auto cfg = checked_file("), t.index('"Incomplete checkpoint");') + len('"Incomplete checkpoint");')
    sub("checkpoint.hpp", t[a:b], """        std::ifstream cf(dir/"config.json");
        config = ink::DeepSeekConfig::from_hf_json(json::parse(string(std::istreambuf_iterator<char>(cf),{})));
        require(config.load_engram_meta_from_dir(meta.string()),"synthetic Engram metadata");
        file.open_dir(dir.string());""")
    sub("numerics.hpp", "constexpr int D=5120,", f"constexpr int D={width},")
    for e in edits:
        sub(*e)
    return out
