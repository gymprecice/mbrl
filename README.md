# Model-based reinforcement learning for active flow control

This is the official repository for the code of the paper *Model-based reinforcement learning for active flow control*, published in *Physics of Fluids*.

## Overview

This repository contains two benchmark environments for closed-loop active flow control (AFC):

- `**jet_cylinder/`** — 2D flow past a cylinder controlled via two synthetic jets. The CFD solver is [OpenFOAM](https://www.openfoam.com/) (v2112), coupled via [preCICE](https://precice.org/).
- `**subsurface/*`* — 2D subsurface Darcy flow controlled via injection/production wells. The solver is a Julia-based finite-difference Darcy solver, coupled via preCICE.

Each environment provides three controller scripts:


| Script                     | Algorithm                                               |
| -------------------------- | ------------------------------------------------------- |
| `pets_controller.py`       | PETS (Probabilistic Ensembles with Trajectory Sampling) |
| `mbpo_long_supervision.py` | MBPO (Model-Based Policy Optimisation)                  |
| `ppo_controller.py`        | PPO (model-free baseline)                               |


Evaluation scripts (`eval_pets_controller.py`, `eval_mbpo_controller.py`, `eval_ppo_controller.py`) are provided to roll out saved policies without further training.

## Requirements

### System dependencies

- [OpenFOAM v2112](https://www.openfoam.com/news/main-news/openfoam-v2112) — required for `jet_cylinder` only
- [preCICE v2.5.1](https://precice.org/) (`libprecice2`)
- [Julia v1.10](https://julialang.org/) — required for `subsurface` only; with the [PreCICE.jl](https://github.com/precice/PreCICE.jl) binding installed

### Python environment

Python 3.8 is required. Install the following packages (e.g. into a conda environment):

```
gymprecice==0.1.0
pyprecice==2.5.1.0
gymnasium==0.28.0
torch==2.2.2
numpy==1.24.3
scipy==1.10.1
tyro==0.8.12
wandb==0.18.5
mpi4py==4.0.1
```

For full installation instructions for `gymprecice`, see [github.com/gymprecice/gymprecice](https://github.com/gymprecice/gymprecice).

## How to Run

### Training

All controller scripts use [tyro](https://github.com/brentyi/tyro) for CLI argument parsing. Run `python <script>.py --help` for the full list of options. Key arguments: `--seed`, `--device`, `--track` (enables Weights & Biases logging), `--wandb_project_name`.

**PETS (jet cylinder example):**

```bash
cd jet_cylinder && python pets_controller.py --seed 0 --device cuda:0 --track True 
```

**MBPO:**

```bash
cd jet_cylinder && python mbpo_long_supervision.py --seed 0 --device cuda:0 --track True
```

**PPO (model-free baseline):**

```bash
cd jet_cylinder && python ppo_controller.py --seed 0
```

Replace `jet_cylinder` with `subsurface` to run the Darcy flow experiments. The scripts share the same CLI interface.

Training results and model checkpoints are saved under `gymprecice-run/<run_name>/Results/`. If `--track True` is set, metrics are also logged to [Weights & Biases](https://wandb.ai/).

### Evaluation

To evaluate a saved policy without further training, use the corresponding `eval_*.py` script. Pass the checkpoint directory via `--path`:

**PETS (jet cylinder):**

```bash
cd jet_cylinder && python eval_pets_controller.py \
    --seed 0 --device cuda:0 \
    --path gymprecice-run/jet_cylinder_<timestamp>/Results/pets_seed_0
```

**MBPO (jet cylinder):**

```bash
cd jet_cylinder && python eval_mbpo_controller.py \
    --seed 0 --device cuda:0 \
    --path gymprecice-run/jet_cylinder_<timestamp>/Results/sac_checkpoint.pth
```

Replace `jet_cylinder` with `subsurface` for the Darcy flow experiments — the CLI interface is identical:

```bash
cd subsurface && python eval_pets_controller.py \
    --seed 0 --device cuda:0 \
    --path gymprecice-run/subsurface_<timestamp>/Results/pets_seed_0

cd subsurface && python eval_mbpo_controller.py \
    --seed 0 --device cuda:0 \
    --path gymprecice-run/subsurface_<timestamp>/Results/sac_checkpoint.pth
```

The eval scripts follow the same CLI interface as the training scripts (`--help` for all options). Results (reward logs, action trajectories, output plots) are saved in the run directory.

## Citation

If you use this code in your research, please cite:

```bibtex
@article{ye2025model,
  title={Model-based reinforcement learning for active flow control},
  author={Ye, Minghui and Elsheikh, Ahmed H},
  journal={Physics of Fluids},
  volume={37},
  number={9},
  year={2025},
  publisher={AIP Publishing}
}
```

