# JEPAfish native engine

The UCI program embeds the evaluator and predictor in the executable. Its only vendored source dependency is [chess-library](vendor/chess.hpp), revision `e6ef6b7a54a38534864f4cdafe8354162cd3e23e`. The [MIT notice](vendor/LICENSE) covers that header.

## Build and verify

Run [super384.py](super384.py) from the repository root with Python 3.12 and Zig 0.14.1 on the path. The optional `ZIG` environment variable can point to a specific executable.

```sh
python engine/super384.py
python engine/super384.py --verify-only
```

The first command builds and tests the engine. The second repeats the checks on an existing binary. Neither needs Python packages. The checks cover the [released weight hashes](../training/release.json), UCI handshake, 8,902 legal move sequences at depth three from the initial board, and an 8,000-node search after 1.e4 e5.

To compile without Python, run the Windows command in the [main README](../README.md#build-from-source) or the following Linux command **inside this directory**. Both target Haswell-class x86-64 processors. The assembler reads the two local weight files during compilation.

```sh
zig c++ -std=c++17 -O3 -DNDEBUG -march=haswell -ffp-contract=fast -fno-math-errno -fno-trapping-math -DJEPA_WIDTH384 -s -pthread main.cpp -o JEPAfish
./JEPAfish
```

The Linux port changes only terminal detection and the assembler section that holds the weights in [main.cpp](main.cpp). The search and evaluation headers match the v0.1.0 source archive. The original experiments called this search mode `super`. [search.hpp](search.hpp) already includes the window logic, so the build needs no research patches.

## Inspect a search

Send `uci`, then `isready`. Use `position startpos moves e2e4 e7e5` to preserve game history. The command `eval` prints the current static score in centipawns for the side to move. Use `go nodes 8000`, `go depth 6` or `go movetime 100` to search. Wait for `bestmove` after each search. Send `stop` to interrupt or `quit` to exit.

The `Hash` option accepts 1–512 MiB and defaults to 16 MiB. The engine uses one search thread. Standard UCI search scores favor the mover when positive. The JSON telemetry uses these conventions.

| Field | Meaning |
|---|---|
| `current` | Four White/Black pairs. Material uses pawns. Space, activity and king safety use 0–100 points. |
| `blendCp` | Neural, classical and combined static scores in centipawns from White’s perspective. |
| `predictions`, `horizon` | One root prediction at four plies. The search reports its own depth separately. |
| `driftMse` | Mean squared difference between current and predicted activations. |
| `windowCp` | Half-width in centipawns. Drift ≤0.0008 selects 20, drift ≥0.0028 selects 60, and intermediate values select 40. |
| `attempts`, `retries` | Narrow-window attempts and subsequent full-width retries. |
| `failLow`, `failHigh` | Number of failures at the lower and upper bounds. |
| `tt` | Percentage of transposition table probes that found a matching entry. |

For example, the Windows release at 8,000 nodes after 1.e4 e5 reports a static +13 cp for White, a search score of +19 cp, depth 5 and a ±40 cp window. The root forecast runs once. Search considers the legal replies.

## Weight layout

[The NNUE implementation](nnue.hpp) reads little-endian 32-bit floats in row-major order.

| File | Tensor shapes in order | Bytes |
|---|---|---:|
| `live.nnue` | [768,192], [192], [9,384], [9] | 604,452 |
| `live.nnue.pred` | [64,384], [64], [384,64], [384] | 198,400 |

The 768 rows encode 12 piece types and colors across 64 squares. Each side gets a 192-unit view. The network clips both views to [0, 1] and puts the mover first. In each view, indices 180–191 estimate knight centrality, queen mobility, doubled pawns, isolated pawns, passed pawns, exposed pieces, bishop pair, rook file access, material, space, activity and king safety.

Only the first output row supplies the learned scalar score. Eight fixed selectors expose the last four heuristics for both sides. Those selectors add 3,080 stored values to the 148,033 learned evaluator parameters. The predictor adds a residual to the full vector and clips the result to [0, 1]. [Training details](../training/README.md) describe the targets and checkpoint selection.
