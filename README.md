<a href="https://jepafish.com/"><img src="https://jepafish.com/logos/jepafish-share.png?v=11" alt="Play JEPAfish, the gold leopardfish holding a black pawn. Estimated 2,687 Arena Elo with 148,033 parameters." width="800"></a>

# JEPAfish

**A 148,033-parameter chess engine by Justin Diamond · v0.1.0**

| Download | Platform | Executable | Parameters | Training games |
|---|---|---:|---:|---:|
| [JEPAfish](https://jepafish.com/JEPAfish-Windows-x64.zip) | Windows x64 | 1.26 MB | 148,033 | 1,000,000 |
| [JEPAminnow](https://jepafish.com/minnow/JEPAminnow-Linux.zip) | Linux x86-64 | 179 kB | 9,253 | 20,000 |
| [JEPAguppy](https://jepafish.com/guppy/JEPAguppy-Linux.zip) | Linux x86-64 | 179 kB | 9,253 | 10,000 |

[All three ZIPs on GitHub](downloads/) · [SHA-256 checksums](downloads/SHA256SUMS) · [JEPAfish source and weights](https://jepafish.com/JEPAfish-Engine-Source.zip) · [Minnow and Guppy source](https://github.com/Justin-Diamond/JEPAfish-arena/tree/main/engine/minnow)

[Play in the browser](https://jepafish.com/?play=1) · [Challenge JEPAfish on Lichess](https://lichess.org/?user=JEPAfish&variant=standard&minutesPerSide=3&increment=2&gameMode=casual#friend) · [Whitepaper (PDF)](https://github.com/Justin-Diamond/JEPAfish/blob/main/docs/JEPAfish.pdf) · [Training guide](training/README.md) · [Games and telemetry](#games-and-telemetry) · [Arena website](https://github.com/Justin-Diamond/JEPAfish-arena) · [Logos and social cards](https://github.com/Justin-Diamond/JEPAfish-arena/blob/main/public/logos/README.md)

The [Lichess bot](https://lichess.org/@/JEPAfish) accepts one game at a time when online. The link opens a casual 3+2 challenge. You can change the clock or choose rated play before sending it.

JEPAfish uses a Joint-Embedding Predictive Architecture (JEPA) to train an efficiently updatable neural network (NNUE). Alpha-beta search uses the learned evaluator and a classical score. The Windows executable is **1.26 MB** including weights. It runs offline on one CPU thread.

## Play locally

1. Download the ZIP for your engine and extract it. All three engines include their evaluator.
2. In a chess GUI that supports the Universal Chess Interface (UCI), add `JEPAfish.exe` on Windows or `JEPAminnow` or `JEPAguppy` on Linux. All three require AVX2, BMI2 and FMA. The Windows build is unsigned. On Linux, install libstdc++ and ensure the engine has execute permission.
3. Start a game or use the GUI’s analysis board. The default hash table is 16 MiB.

For a quick terminal test, run `.\JEPAfish.exe` in PowerShell. Enter these commands one line at a time.

```text
uci
isready
ucinewgame
position startpos moves e2e4 e7e5
go nodes 8000
```

Wait for `bestmove` before entering `quit`. The Windows release plays `g1f3` in this test. The `info string jepa` line reports the current evaluation and zero live predictions.

## Build from source

This repository includes the native engine, weights, training code and tests. With [Zig 0.14.1](https://ziglang.org/download/) on your path and Python 3.12, run this command from the repository root on Windows or Linux x86-64.

```sh
python engine/super384.py
```

The script checks the evaluator weights, builds the engine and verifies an 8,000-node search. Run `engine/JEPAfish.exe` on Windows or `./engine/JEPAfish` on Linux.

The smaller [release source ZIP](https://jepafish.com/JEPAfish-Engine-Source.zip) contains the native sources and weights. To compile that ZIP, open its `source` directory. In this repository, open `engine` instead. Run the following command with Zig 0.14.1.

```sh
zig c++ -std=c++17 -O3 -DNDEBUG -march=haswell -ffp-contract=fast -fno-math-errno -fno-trapping-math -DJEPA_WIDTH384 -s main.cpp -o JEPAfish.exe
```

[Build details and UCI telemetry](engine/README.md) · [Retraining and validation](training/README.md)

## How the engine chooses a move

The evaluator accumulates piece-square features into 192 units for each perspective. Twelve units per side have explicit targets, including material, space, activity and king safety. A linear readout scores the position. The engine averages that value with material and piece placement and searches with full bounds. The two views share weights. The count is 768 × 192 input weights, 192 biases, 384 output weights and one output bias.

## The JEPAfish family

The [Main Arena](https://jepafish.com/?leaderboard=1) tests three pairs at 60 seconds plus 600 ms per move. Each engine played 1,800 games against 17 external engines and its matched opponent. For each pair we fit a separate round robin with the same external games, aligned to five [CCI](https://computer-chess-index.github.io/cci/CCIRatings2.html) reference engines. The small models leave the primary field unchanged. These are Arena estimates.

| Engine | Parameters | Training games | Labels per side | Arena Elo | Matched NNUE | Direct W–D–L |
|---|---:|---:|---:|---:|---:|---:|
| JEPAfish | 148,033 | 1,000,000 | 12 | 2,687 | 2,709 | 22–50–28 |
| JEPAminnow | 9,253 | 20,000 | 0 | 2,403 | 2,383 | 28–42–30 |
| JEPAguppy | 9,253 | 10,000 | 12 | 1,987 | 2,007 | 36–24–40 |

Only the JEPA side learns to predict features four plies ahead. It also uses a feature variance penalty. Within each pair, both engines share the deployed architecture, training games, score and concept targets, and search. All three paired 95% intervals for long-clock Elo differences include zero. The predictor never runs during play.

**Where does predictive training help?** Compared with their respective controls, JEPAminnow and JEPAguppy reduced mean absolute error by 3.33 and 3.54 centipawns across ten training seeds. The 95% intervals were 1.24 to 5.42 and 2.55 to 4.53 cp. At one million games JEPAfish averaged 120.51 cp against 120.23 cp for its control, an inconclusive difference. The [paper](https://jepafish.com/JEPAfish-Study.pdf) separates pre-search accuracy, direct match scores and field estimates.

JEPAfish is the strongest release in this family. JEPAminnow is the most parameter-efficient. Its interpretable cousin JEPAguppy assigns chess concepts to all 12 units per side and trains on half as many games. At the same size and 10,000 games, the latent model still had lower absolute error than the labeled model.

[Replay the matched games](https://jepafish.com/?games=1135) · [Standings](https://jepafish.com/study-data/family-field.csv) · [Opponent results](https://jepafish.com/study-data/family-opponents.csv)

## Whitepaper

Justin Diamond, *JEPAfish — Predictive learning for chess evaluation at three scales*, v0.1.0 (2026). [Read online](https://jepafish.com/JEPAfish-Study.html) · [Download PDF](https://jepafish.com/JEPAfish-Study.pdf) · [Cite the software](CITATION.cff)

The repository includes the paper in `docs/JEPAfish.pdf`. The engine ZIP contains the program with both evaluator weights, instructions and licenses. The paper and game data are separate downloads.

## License and credits

**JEPAfish by Justin Diamond** and JEPAfish contributors. This project is source-available under the [JEPAfish Personal and Research License](LICENSE). Noncommercial use, modification and sharing are free with credit. Retain the copyright notice and license. Commercial use requires a separate written license in advance. See [LICENSE](LICENSE) for the terms and contact information.

The engine uses Disservin’s [chess-library](engine/vendor/chess.hpp) for board state, move generation and notation under its [MIT license](engine/vendor/LICENSE). The [Windows toolchain notices](licenses/) accompany the release. Training uses annotated games from the [Lichess open database](https://database.lichess.org/).
