<a href="https://jepafish.com/"><img src="https://jepafish.com/logos/jepafish-share.png?v=10" alt="Play JEPAfish, the gold leopardfish holding a black pawn. Estimated 2,708 Arena Elo with 197,633 parameters." width="800"></a>

# JEPAfish

**A 197,633-parameter chess engine by Justin Diamond · v0.1.0**

**[Download JEPAfish v0.1.0 for Windows x64 · 1.02 MB ZIP](https://github.com/Justin-Diamond/JEPAfish/releases/download/v0.1.0/JEPAfish-Windows-x64.zip)** · [SHA-256](https://github.com/Justin-Diamond/JEPAfish/releases/download/v0.1.0/JEPAfish-Windows-x64.sha256) · [Engine source and weights](https://github.com/Justin-Diamond/JEPAfish/releases/download/v0.1.0/JEPAfish-Engine-Source.zip)

[Play in the browser](https://jepafish.com/?play=1) · [Challenge JEPAfish on Lichess](https://lichess.org/?user=JEPAfish&variant=standard&minutesPerSide=3&increment=2&gameMode=casual#friend) · [Whitepaper (PDF)](https://github.com/Justin-Diamond/JEPAfish/blob/main/docs/JEPAfish.pdf) · [Training guide](training/README.md) · [Games and telemetry](#games-and-telemetry) · [Arena website](https://github.com/Justin-Diamond/JEPAfish-arena) · [Logos and social cards](https://github.com/Justin-Diamond/JEPAfish-arena/blob/main/public/logos/README.md)

The [Lichess bot](https://lichess.org/@/JEPAfish) accepts one game at a time when online. The link opens a casual 3+2 challenge. You can change the clock or choose rated play before sending it.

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

JEPAfish placed **11th of 19 at an estimated 2,708 Arena Elo** in the [Main Arena](https://jepafish.com/?leaderboard=1). Each side started with 60 seconds and earned 600 ms per move. The rated pool includes 17 external entries, JEPAfish and NNUE Benchmark. All 17,100 rated games finished without a time forfeit under the 250 ms grace rule. JEPAfish won 28 games, drew 47 and lost 25 against the new NNUE Benchmark, which finished at 2,695 Elo. The field gap was +12.5 Elo (95% interval −20.5 to +43.2). The games do not establish a strength advantage.

Both models learned from the same million games, with identical initial evaluator weights, score targets and 12 heuristic labels per side. Both use a 148,033-parameter evaluator. JEPAfish adds a 49,600-parameter predictor during training and uses it to choose a search window during play. The supervised benchmark uses a fixed ±40 cp window. Mean absolute error before search was 120.51 cp for JEPAfish and 120.23 cp for NNUE. The paired 95% interval for the difference spans zero (−0.36 to +0.91 cp).

The new matches used Windows builds of both primary engines under Wine. Stockfish 19 ran on Linux. The speed fit reuses 1,700 verified fixed-window games and adds 100 against Stockfish 19 at its 2,400 setting. The previous [four-label match](https://jepafish.com/?games=877) remains in the archive.

The Arena aligns the average rating of five matching releases with the [Computer Chess Index](https://computer-chess-index.github.io/cci/CCIRatings2.html) at the same clock. The 95% interval for JEPAfish (2,645–2,766) covers opening variation only. CCI has not rated JEPAfish directly. The earlier [Speed Chess event](https://jepafish.com/?openbench=1&event=speed) retains all 35,100 games at a flexible 20 ms target per move. The [Speed Chess leaderboard](https://jepafish.com/?leaderboard=1&event=speed) refits the same 19 entries. All Speed Chess ratings are provisional because 20 ms per move is not a standard CCI time control. Each speed pool assigns Stockfish 19 at its 2,400 setting a fixed 2,400 Elo. JEPAfish ranks ninth at 2,556 and NNUE Benchmark ranks 14th at 2,474.

In a separate 1,000-game test at 60 + 0.6 against the same evaluator with a fixed window, live prediction reduced full-window retries by 13.3% (95% interval 12.2–14.4%) and scored 48.85%. The test showed no clear gain in speed or playing strength.

[Review the NNUE Benchmark match](https://jepafish.com/?games=94000) · [Explore the OpenBench results](https://jepafish.com/?openbench=1)

## Games and telemetry

[Replay JEPAfish against Arasan 26.1](https://jepafish.com/?test=634&game=37&ply=28&feature=182) just before **15.Qg6!!**. Choose **PGN** for the moves or **Full JSON** for the game, recorded search reports and model readings reconstructed from the published weights. The [search analysis](https://jepafish.com/study-data/arasan-replay.json) includes separate reruns of moves 13 and 15.

The Arena hosts these downloads separately from the engine.

| Download | Contents |
|---|---|
| [Main Arena games](https://jepafish.com/JEPAfish-60s-PGN.zip) | All 35,100 games in PGN format with clock and search information. |
| [Speed Chess games](https://jepafish.com/JEPAfish-OpenBench-PGN.zip) | All 35,100 earlier games at the flexible 20 ms target. |
| [JEPAfish vs. each opponent (CSV)](https://jepafish.com/study-data/long-opponents.csv) | Records and match links for all 12 Main Arena opponents. |
| [Standings (CSV)](https://jepafish.com/study-data/rated-field.csv) · [Match summaries (JSON)](https://jepafish.com/arena384/rated-field.json) | Ratings, intervals and search statistics for 19 engines across 171 pairings. |

For new games, see [how to capture the engine’s search telemetry](engine/README.md#inspect-a-search).

## Whitepaper

Justin Diamond, *JEPAfish — Predictive learning for chess evaluation and search*, v0.1.0 (2026). [Read online](https://jepafish.com/JEPAfish-Study.html) · [Download PDF](https://jepafish.com/JEPAfish-Study.pdf) · [Cite the software](CITATION.cff)

The repository includes the paper in `docs/JEPAfish.pdf`. The engine ZIP contains the program with both trained networks, instructions and licenses. The paper and game data are separate downloads.

## License and credits

**JEPAfish by Justin Diamond** and JEPAfish contributors. This project is source-available under the [JEPAfish Personal and Research License](LICENSE). Noncommercial use, modification and sharing are free with credit. Retain the copyright notice and license. Commercial use requires a separate written license in advance. See [LICENSE](LICENSE) for the terms and contact information.

The engine uses Disservin’s [chess-library](engine/vendor/chess.hpp) for board state, move generation and notation under its [MIT license](engine/vendor/LICENSE). The [Windows toolchain notices](licenses/) accompany the release. Training uses annotated games from the [Lichess open database](https://database.lichess.org/).
