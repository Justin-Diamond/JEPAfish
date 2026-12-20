"""Build and verify the released JEPAfish engine. Its search changes are in search.hpp."""

import argparse
import hashlib
import json
import os
from pathlib import Path
import subprocess

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
EXE = HERE / ("JEPAfish.exe" if os.name == "nt" else "JEPAfish")
NET = HERE / "live.nnue"
PRED = HERE / "live.nnue.pred"


def weights():
    release = json.loads((ROOT / "training/release.json").read_text(encoding="utf8"))
    for path, key in [(NET, "sha256"), (PRED, "predictor_sha256")]:
        if hashlib.sha256(path.read_bytes()).hexdigest() != release[key]:
            raise ValueError(f"{path.name} does not match the v0.1.0 weights")


def build():
    flags = ["-std=c++17", "-O3", "-DNDEBUG", "-march=haswell", "-ffp-contract=fast",
             "-fno-math-errno", "-fno-trapping-math", "-DJEPA_WIDTH384", "-s"]
    if os.name != "nt":
        flags.append("-pthread")
    subprocess.run([os.environ.get("ZIG", "zig"), "c++", *flags, "main.cpp", "-o", EXE.name],
                   cwd=HERE, check=True)


def verify():
    # perft 1 waits for the search thread to finish before quit can stop it.
    commands = ("uci\nisready\nucinewgame\nposition startpos\nperft 3\n"
                "position startpos moves e2e4 e7e5\ngo nodes 8000\nperft 1\nquit\n")
    result = subprocess.run([EXE], input=commands, text=True, capture_output=True,
                            timeout=30, check=True)
    lines = result.stdout.splitlines()
    if not {"uciok", "readyok", "perft 8902", "perft 29", "bestmove g1f3"}.issubset(lines):
        raise RuntimeError(result.stdout)
    last = next(s for s in reversed(lines) if s.startswith("info depth "))
    tag = "info string jepa "
    report = json.loads(next(s[len(tag):] for s in lines if s.startswith(tag)))
    if (" nodes 8000 " not in last or report["predictions"] != 1 or report["horizon"] != 4
            or report["windowCp"] != 40 or report["attempts"] < 1
            or report["retries"] != report["failLow"] + report["failHigh"]):
        raise RuntimeError(result.stdout)
    print(last)
    print(tag + json.dumps(report))
    print("bestmove g1f3")
    print("Verified the UCI handshake, move generation, search and four-ply prediction.")


def calibrate():
    """Reproduce the training-set quartiles for the aspiration window thresholds."""
    import numpy as np

    def unpack(path, shapes):
        values = np.fromfile(path, dtype="<f4")
        offset = 0
        for shape in shapes:
            size = int(np.prod(shape))
            yield values[offset:offset + size].reshape(shape)
            offset += size
        if offset != len(values):
            raise ValueError(f"Unexpected length for {path.name}")

    f, b, _, _ = unpack(NET, [(768, 192), (192,), (9, 384), (9,)])
    f = np.pad(f, ((0, 1), (0, 0)))
    w, bias, v, c = unpack(PRED, [(64, 384), (64,), (384, 64), (384,)])
    rng = np.random.default_rng(42)
    drift = []

    def mirror(p):
        return np.where(p == 768, p, ((p + 384) % 768) ^ 56)

    for shard in range(4, 12):
        with np.load(ROOT / f"data/shard{shard:03d}.npz") as data:
            valid = data["valid"]
            games = np.split(valid, np.flatnonzero(np.diff(valid) > 1) + 1)
            if len(games) != 500:
                raise ValueError("Expected 500 complete games per shard")
            ids = np.array([rng.choice(g) for g in games])
            x = data["x"][ids].astype(np.int32)
            black = data["y"][ids, 9].astype(bool)
        x[black] = mirror(x[black])
        z = np.clip(np.concatenate([f[p].sum(1) + b for p in (x, mirror(x))], axis=1), 0, 1)
        y = np.clip(z + np.maximum(z @ w.T + bias, 0) @ v.T + c, 0, 1)
        drift.extend(np.mean((y - z)**2, axis=1))
    quartiles = np.quantile(drift, [.25, .5, .75])
    print("Training games", len(drift), "drift quartiles", quartiles)
    if np.round(quartiles[[0, 2]], 4).tolist() != [.0008, .0028]:
        raise RuntimeError("Calibration differs from the published thresholds")


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    modes = cli.add_mutually_exclusive_group()
    modes.add_argument("--verify-only", action="store_true", help="check an existing engine binary")
    modes.add_argument("--calibrate", action="store_true", help="requires NumPy and shards 004–011")
    args = cli.parse_args()
    weights()
    if args.calibrate:
        calibrate()
    else:
        if not args.verify_only:
            build()
        verify()
