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



def weights():
    release = json.loads((ROOT / "training/release.json").read_text(encoding="utf8"))
    for path, key in [(NET, "sha256")]:
        if hashlib.sha256(path.read_bytes()).hexdigest() != release[key]:
            raise ValueError(f"{path.name} does not match the released evaluator")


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
    if not {"uciok", "readyok", "perft 8902", "perft 29"}.issubset(lines):
        raise RuntimeError(result.stdout)
    last = next(s for s in reversed(lines) if s.startswith("info depth "))
    tag = "info string jepa "
    report = json.loads(next(s[len(tag):] for s in lines if s.startswith(tag)))
    if (" nodes 8000 " not in last or report["predictions"] != 0
            or report.get("windowCp",0) != 0
            or report.get("retries",0) != 0):
        raise RuntimeError(result.stdout)
    print(last)
    print(tag + json.dumps(report))
    print(next(l for l in lines if l.startswith("bestmove ")))
    print("Verified the UCI handshake, move generation, full-window search and zero live predictions.")


if __name__=="__main__":
    parser=argparse.ArgumentParser()
    parser.add_argument("--verify-only",action="store_true")
    weights()
    if not parser.parse_args().verify_only:
        build()
    verify()
