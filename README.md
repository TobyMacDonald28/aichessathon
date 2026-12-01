# AI Chessathon NNUE Engine

A chess engine written in Python for the [AI Chessathon](https://aichessathon.com) competition, pairing a classical alpha-beta search with an **NNUE evaluation network I trained myself** on Stockfish-annotated positions from the Lichess database.

The competition is a tight box to build in: every agent runs as a single Python file on **one CPU core with 2 GB of RAM and no network**, playing **120 s + 0.5 s** games, with the whole submission under **50 MB** and no existing engines allowed inside it. Most of the work here is about making a learned evaluation fast enough to search with under those limits — incremental accumulator updates, integer quantisation and numba-compiled kernels — and about never losing on time.

---

## 🏆 Results

Against the starter kit's baselines, measured locally with the competition harness (`harness/arena.py`), alternating colours, at the arena's fast 10 s + 0.1 s time control:

| Opponent | Games | Result | Score |
|---|---|---|---|
| `baselines/minimax` — 2-ply material + mobility search | 10 | +10 =0 −0 | **100%** |
| `baselines/numba` — the same search, numba-compiled | 10 | +9 =1 −0 | **95%** |

Every win was by checkmate.

---

## 🧠 Evaluation: HalfKP NNUE

**Features.** Each position is encoded twice, once from each side's point of view, using the HalfKP scheme: a feature is "a *piece type, mine or theirs* on *square*, given my king is on *king square*" — 40,960 piece features per side. Four extra features encode each side's castling rights, which aren't tied to where the king stands.

**Network.**

```text
HalfKP features (white view) ──► feature transformer ──► 256 ┐
                                    (shared weights)         ├─► 512 ──► phase-bucketed head ──► eval (cp)
HalfKP features (black view) ──► feature transformer ──► 256 ┘          512 → 32 → 32 → 1, ReLU
```

The two 256-wide accumulators are concatenated with the side to move first, then fed to one of **four small heads** chosen by how much non-pawn material is left, so openings, middlegames and endgames each get their own evaluation function on top of a shared feature transformer.

**Making it fast enough to search with.**

- **Incremental accumulator** — A move only changes a few features, so `push`/`pop` add and subtract just those weight rows instead of recomputing the whole sum. Only a king move forces a full refresh, and only for the side whose king moved. The accumulator also owns an incrementally updated Zobrist hash, so evaluation and transposition lookups can never drift out of sync with the board.
- **Quantisation** — The 41k × 256 feature transformer is stored as **int16** (halving it to ~21 MB so the submission fits under the 50 MB cap), accumulated in int32. The first head layer, which does ~94% of the head's arithmetic, runs as an **int8** matrix-vector product with a dynamic activation scale.
- **Compiled head** — The whole head forward pass is a single `numba.njit` kernel with an explicit signature, so it compiles eagerly inside the 60 s import budget rather than on the game clock.
- **Tested for exactness** — `mlp/test_accumulator.py` plays random games from positions chosen to exercise castling, en passant and promotion, checking the incremental accumulator against a from-scratch recompute at every ply (forwards and while unwinding). Because everything is integer, the two must match exactly.

---

## 🔎 Search

Iterative-deepening negamax with alpha-beta pruning, plus:

| Technique | What it does here |
|---|---|
| Principal variation search | Null-window searches for every move after the first, re-searched only when one beats alpha |
| Aspiration windows | Each depth starts in a ±50 cp window around the previous score, widening on a fail |
| Transposition table | Fixed 1M-slot table with full-signature verification, so it never needs clearing or garbage collection mid-game |
| Move ordering | TT move → promotions → captures by MVV-LVA → killer moves |
| Null-move pruning | Disabled in check and with ≤10 pieces on the board, where zugzwang is likely |
| Late move reductions | Quiet moves late in the list are searched shallower first and re-searched at full depth if they look good |
| Futility pruning | Skips quiet moves at frontier nodes when the static eval is more than 200 cp below alpha |
| Check extensions | Checking moves don't reduce depth, so forcing sequences are resolved |
| Quiescence search | Captures only (all evasions when in check), ordered and pruned by static exchange evaluation |
| Draw handling | Repetition detection across the game history and the search path, the fifty-move rule, and a 30 cp contempt so the engine avoids draws when ahead on material |
| Opening book | A Polyglot book (`book.bin`) is consulted before searching; once a position is out of book, the search takes over |

### Time management

Losing on time loses the game outright, so the time manager errs on the safe side:

- The per-move budget is the remaining clock (minus a 300 ms safety margin) divided by the expected moves left, with a boost to ~7 s at move 1 that tapers off smoothly over the first 20 moves, and a hard cap of 25% of the remaining clock.
- Before starting a new depth, the engine predicts its cost from the previous one and skips it if even an optimistic estimate won't finish in time.
- **Panic mode** — if the score drops by more than 100 cp between depths, the budget doubles (up to 8× the original or half the remaining clock) so a possible blunder gets resolved instead of cut off.
- The clock is checked at every node, and the best move from the last completed depth is always ready to return.

---

## 🏋️ Training Pipeline (`mlp/`)

```bash
# 1. Build a dataset (streams, filters and featurises positions to mlp/data_v2/)
uv run python mlp/train.py fetch --positions 1000000
uv run python mlp/train.py fetch --positions 1000000 --source huggingface

# 2. Train (PyTorch; --device auto picks CUDA, Apple MPS or CPU)
uv run python mlp/train.py fit --epochs 20 --output weights.pt

# 3. Quantise the checkpoint into the weights.npz that ships with the agent
uv run python mlp/quantize.py --in mlp/weights.pt --out weights.npz
```

- **Data** — Either the [Lichess evaluation database](https://database.lichess.org/#evals) (CC0, ~395M Stockfish-annotated positions in a ~20 GB compressed file, streamed through `curl | zstd` so it never touches disk), or the `theoden8/nnue-chess-dataset` on Hugging Face, which adds curated puzzle and tablebase-endgame positions to target tactical and endgame weaknesses.
- **Filtering** — Lichess positions must be analysed to depth 16 or more, are dropped when the engine's best move is a capture or promotion (a static evaluator can't see a trade in progress), and are dropped when shallow and deep analysis disagree by more than 50 cp; mate scores map to a fixed target. Scores from both sources are clipped to ±1500 cp.
- **Loss** — Win-probability cross-entropy on `sigmoid(cp / 400)`, the standard NNUE training target, so a big miss on a balanced position costs far more than one on an already-won position. Adam with cosine learning-rate decay; an optional `--reweight` pass fine-tunes calibration in under-represented score ranges.

---

## 🛠️ Usage

Requires [uv](https://docs.astral.sh/uv/) and Python 3.12+.

```bash
git clone https://github.com/TobyMacDonald28/aichessathon.git
cd aichessathon
make setup     # install the platform's exact dependency stack
make play      # one game vs the greedy baseline at the real 120 s + 0.5 s time control
make arena     # 20 fast games vs an earlier version of this engine, with a score
make gate      # ruff, mypy and two games that must finish cleanly (also run in CI)
make zip       # build submission.zip with agent.py, weights.npz and book.bin
```

Play from a specific position or against a specific opponent:

```bash
make play FEN="<fen>"
uv run python -m harness.arena --opponent baselines/minimax --games 50
```

---

## 📁 Project Structure

```text
agent.py              The submission: NNUE evaluation, search and time management in one file
weights.npz           Quantised network weights loaded by agent.py
book.bin              Polyglot opening book
mlp/
├── train.py          Dataset fetching/filtering and PyTorch training
├── quantize.py       weights.pt → weights.npz (int16 / int8)
├── test_accumulator.py  Incremental-vs-full accumulator exactness test
└── agent.py          Development copy of the NNUE agent
baselines/
├── random, greedy, minimax, numba        Reference opponents from the starter kit
└── v1, v2, pre-pvs, pre-history-lmr,     Snapshots of this engine's earlier versions,
    pre-aspiration-see                    kept as regression opponents
harness/              Local copy of the platform's runner, referee and clock (unmodified)
docs/IDEAS.md         Competition notes from the starter kit
```

---

## Acknowledgements

Forked from [advitrocks9/aichessathon-starter](https://github.com/advitrocks9/aichessathon-starter), which provides the local harness and the random, greedy, minimax and numba baselines (MIT licensed). Training data comes from the [Lichess open database](https://database.lichess.org/). Competition rules: [aichessathon.com/docs](https://aichessathon.com/docs).
