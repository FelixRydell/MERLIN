# MERLIN

A reinforcement learning benchmark for adversarial decision-making under imperfect information,
based on an anti-submarine warfare (ASW) wargame used by the British military.

![MERLIN units and capabilities](docs/images/merlin_units.png)

*BLUE's two frigates, the mission-essential unit (MEU), the Wildcat and the two Merlins, and RED's
Kilo and Akula submarines, with their sensors and weapons.*

MERLIN is an asymmetric, turn-based, two-player zero-sum game on a 24×24 board. BLUE coordinates
surface ships and helicopters and wins if its MEU reaches the far side of the board within 24 rounds.
RED controls two submarines that try to stop it. Both sides have sensors and weapons, but using them
can reveal information to the opponent.

This repository contains:

- the game, implemented in JAX so that many games run in parallel on a GPU;
- two baseline agents: PPO with a CNN encoder, and a transformer variant inspired by Ataraxos;
- population-based training, self-play training and the evaluation scripts used in the paper;
- a browser interface for playing and debugging the game, and MP4 replays of trained agents.

The rules and the baselines are described in the paper *MERLIN: A Benchmark for Adversarial
Decision-Making under Imperfect Information* (Rydell and Cohen, 2026).

## Installation

Requirements: Python 3.13 and, for training, an NVIDIA GPU with CUDA 12. The paper's results were
produced on a single RTX 4090 (24 GB).

```bash
git clone https://github.com/FelixRydell/MERLIN.git
cd MERLIN
python -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
```

`requirements.txt` installs JAX with CUDA 12 support. For a CPU-only install, replace
`jax[cuda12]` with `jax` in that file. The optional dependencies are listed at the end of the file:
`matplotlib` and an `ffmpeg` executable for MP4 replays, and `fastapi` and `uvicorn` for the
browser interface.

## Quick start

Run every command from the repository root.

### Training

The run settings are at the top of [scripts/train_agents.py](scripts/train_agents.py). By default the
script runs a population-based search. For a single self-play run, set
`"population based training": {"apply": False, ...}`.

```bash
python -m scripts.train_agents                                # PPO baseline
python -m scripts.train_agents --blue ataraxos --red ataraxos # Ataraxos variant
```

Single runs are saved under `runs/<method>/yYY_wWW/NN_Weekday/NNN/`, and population searches under
`runs/pbt/`. The `runs/` folder is not tracked by git.

### Evaluation

| Command | What it does |
|---|---|
| `python -m scripts.learning_curve --run <run>` | Plays fixed checkpoints against opponents from every 100th epoch |
| `python -m scripts.best_response --run <run>` | Trains approximate best responses against frozen checkpoints |
| `python -m scripts.method_cross_play --ppo <run> --ata <run>` | Plays the PPO and Ataraxos agents against each other |
| `python -m scripts.game_statistics --run <run>` | Records how often each sensor and weapon is used and succeeds |

`<run>` is a run folder relative to `runs/<method>/`, for example `y26_w48/03_Thursday/005`, or
`latest`. Add `--method ataraxos` for an Ataraxos run. Each script also writes a LaTeX file of
`\val{...}` macros that the paper reads its numbers from. See
[docs/evaluation.md](docs/evaluation.md) for the details.

### Replay videos

```bash
python -m scripts.visualize_game
```

This renders MP4 replays of a trained checkpoint (the latest by default) into a `replay/` folder next
to it. Set the checkpoint and the number of games at the top of
[scripts/visualize_game.py](scripts/visualize_game.py). An example is in
[runs_examples/](runs_examples/).

### Playing in the browser

```bash
python -m uvicorn source.project.visualization.gui.server:app --host 127.0.0.1 --port 8000 --workers 1
```

Then open <http://127.0.0.1:8000>. One person controls both sides. See [docs/gui.md](docs/gui.md).

## Repository structure

```text
scripts/                      entry points: training, evaluation and replays
source/project/
    environment/              the game (merlin.py) and its rules (configs/: units, board, scenario)
    methods/
        ppo_baseline/         PPO baseline: networks, observation encoding, PPO update, trainer
        ataraxos/             Ataraxos variant: transformer networks and settings
    training/                 self-play, population search, evaluation, values for the paper
    visualization/
        gui/                  browser interface
        replay/               MP4 replays
docs/                         detailed documentation
runs_examples/                example replay
```

## Documentation

- [docs/training.md](docs/training.md): training settings, the population search and the Ataraxos
  variant
- [docs/evaluation.md](docs/evaluation.md): the evaluation scripts and the LaTeX values files
- [docs/gui.md](docs/gui.md): the browser interface

## Citation

If you use MERLIN, please cite the paper:

```bibtex
@techreport{rydell2026merlin,
  title       = {{MERLIN}: A Benchmark for Adversarial Decision-Making under Imperfect Information},
  author      = {Rydell, Felix and Cohen, Mika},
  institution = {Swedish Defence Research Agency (FOI)},
  year        = {2026}
}
```

## License

MIT. See [LICENSE](LICENSE).

## Acknowledgements

We thank Ed Oates for explaining the many details of MERLIN to us.
