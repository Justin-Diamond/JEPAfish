<a href="https://jepafish.com/"><img src="https://jepafish.com/logos/jepafish-share.png?v=6" alt="Play JEPAfish, the gold leopardfish holding a black pawn. 2,414 Arena Elo with 197,633 parameters." width="800"></a>

# JEPAfish

**A 197,633-parameter chess engine by Justin Diamond · v0.1.0**

**[Download JEPAfish v0.1.0 for Windows x64 · 1.02 MB ZIP](https://github.com/Justin-Diamond/JEPAfish/releases/download/v0.1.0/JEPAfish-Windows-x64.zip)** · [SHA-256](https://github.com/Justin-Diamond/JEPAfish/releases/download/v0.1.0/JEPAfish-Windows-x64.sha256) · [Engine source and weights](https://github.com/Justin-Diamond/JEPAfish/releases/download/v0.1.0/JEPAfish-Engine-Source.zip)

[Play in the browser](https://jepafish.com/?play=1) · [Whitepaper](https://jepafish.com/JEPAfish-Study.pdf) · [Arena website and game archive](https://github.com/Justin-Diamond/JEPAfish-arena) · [Logos and social cards](https://github.com/Justin-Diamond/JEPAfish-arena/blob/main/public/logos/README.md)

JEPAfish uses a Joint-Embedding Predictive Architecture (JEPA) twice. During training, it learns to predict how an efficiently updatable neural network (NNUE) will represent the board four plies later. During play, a single prediction helps alpha-beta search choose how wide a score range to try first.

The Windows executable is **1.46 MB**, including both networks. It runs on one CPU thread, needs no GPU and works offline.

## Play locally

1. Download the [Windows x64 ZIP](https://github.com/Justin-Diamond/JEPAfish/releases/download/v0.1.0/JEPAfish-Windows-x64.zip) and extract it.
2. In a chess GUI that supports the Universal Chess Interface (UCI), add `JEPAfish.exe` as a new engine. The unsigned release requires an x86-64 CPU with AVX2, BMI2 and FMA.
3. Start a game or use the GUI’s analysis board. The default hash table is 16 MiB.

For a quick terminal test, run `.\JEPAfish.exe` in PowerShell. Enter these commands one line at a time.

```text
uci
isready
ucinewgame
position startpos moves e2e4 e7e5
go nodes 8000
```

Wait for `bestmove` before entering `quit`. The Windows release plays `g1f3` in this test. The `info string jepa` line reports the forecast horizon, score window, retries and current evaluation.

## Build from source

This repository includes the native engine, weights, training code and tests. With [Zig 0.14.1](https://ziglang.org/download/) on your path and Python 3.12, run this command from the repository root on Windows or Linux x86-64.

```sh
python engine/super384.py
```

The script checks both weights, builds the engine and verifies an 8,000-node search. Run `engine/JEPAfish.exe` on Windows or `./engine/JEPAfish` on Linux.

The smaller [release source ZIP](https://github.com/Justin-Diamond/JEPAfish/releases/download/v0.1.0/JEPAfish-Engine-Source.zip) contains the original Windows sources and weights. To compile that ZIP, open its `source` directory. In this repository, open `engine` instead. Run the following command with Zig 0.14.1.

```sh
zig c++ -std=c++17 -O3 -DNDEBUG -march=haswell -ffp-contract=fast -fno-math-errno -fno-trapping-math -DJEPA_WIDTH384 -s main.cpp -o JEPAfish.exe
```

[Build details and UCI telemetry](engine/README.md) · [Retraining and validation](training/README.md)

## How the engine chooses a move

| Component | Learned parameters | Role |
|---|---:|---|
| JEPA-trained NNUE | 148,033 | Scores the current board from 384 activations, including 12 named heuristics per side. |
| JEPA predictor | 49,600 | Forecasts all 384 activations four plies ahead from the current board alone. |
| Classical evaluation | 0 | Scores material and piece placement. |
| Alpha-beta search | 0 | Explores legal moves and replies and selects the move. |

The neural and classical scores contribute equally to the static evaluation. From depth four, predicted feature change selects a window of ±20, ±40 or ±60 centipawns around the last completed score. A failed bound triggers a full-width retry. The predicted score never adds points to a candidate move.

## Playing strength

JEPAfish finished **9th of 27 at 2,414 local Elo** in the [Arena](https://jepafish.com/?leaderboard=1). It scored 38 wins, 37 draws and 25 losses against NNUE Benchmark. OpenBench used a flexible 20 ms target per move. The rating applies to this pool and time control.

In a separate 500-game test against the same evaluator with a fixed window, live prediction reduced full-window retries by 19.4% and scored 50.5%. The test showed no clear gain in speed or playing strength.

[Review the games](https://jepafish.com/?games=632) · [Explore the results](https://jepafish.com/?openbench=1) · [Visit JEPAfish](https://jepafish.com/)

## License and credits

**JEPAfish by Justin Diamond** and JEPAfish contributors. This project is source-available under the [JEPAfish Personal and Research License](LICENSE). Noncommercial use, modification and sharing are free with credit. Retain the copyright notice and license. Commercial use requires a separate written license in advance. See [LICENSE](LICENSE) for the terms and contact information.

The engine uses Disservin’s [chess-library](engine/vendor/chess.hpp) for board state, move generation and notation under its [MIT license](engine/vendor/LICENSE). The [Windows toolchain notices](licenses/) accompany the release. Training uses annotated games from the [Lichess open database](https://database.lichess.org/).
