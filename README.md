# Robot Motion Studio

A guided, web-based pipeline that turns a recorded dance (or any human motion) into a trained,
verified, deployable policy for a **Unitree G1 humanoid** — built so students without a
reinforcement-learning background can go from a video on their phone to a real robot, without
touching a terminal.

```
Film  ->  Upload  ->  Preview  ->  Report  ->  Train  ->  Robustness test  ->  Deploy
```

- **Upload** — one or more takes of the same dance (1 camera, 2 cameras, or several takes to rate
  against each other).
- **Preview** — retarget the recorded motion onto a chosen robot/avatar and preview it before
  committing to training.
- **Report** — automatic checks on the extracted motion (ground contact, joint limits, reachability)
  before spending GPU time on it.
- **Edit** — a 3D pose editor (drag joints, smooth, reduce, offset, re-time) for touching up the
  extracted reference by hand.
- **Train** — kicks off RL training in Isaac Lab (domain randomization over floor grip, terrain,
  motor strength, etc.), with a live progress chart.
- **Robustness test** — stress-tests the trained checkpoint with many randomized MuJoCo rollouts
  across one or more floor types before deciding to deploy, train more, or try again.
- **Deploy** — a MuJoCo sim2sim check (the project's real safety check before real hardware),
  then packages `policy.onnx` + `deploy.yaml` + the motion as a 50 Hz CSV, with an auto-assigned,
  collision-checked controller button combo for the real robot's FSM.

A single-worker background job queue serializes GPU-bound steps (only one training/rating job runs
at a time); everything else polls its own status from the page, so a page refresh or a server
restart never loses track of a running job.

## This repo is the orchestration layer only

`app/` is a thin FastAPI wrapper: it builds shell commands, launches them as subprocesses in the
right conda environment, parses their logs/output for progress, and renders the result as a page.
**It does not itself do retargeting, RL training, or simulation** — those live in sibling
projects/scripts that are **not included here** and must already be set up on the machine this runs
on:

| What | Where this code expects it | Used for |
|---|---|---|
| [Isaac Lab](https://github.com/isaac-sim/IsaacLab) + a `unitree_rl_lab`-style extension (with a registered `Unitree-G1-29dof-Mimic-*-Generic` mimic task) | `~/projects/unitree_rl_lab` | RL training (`scripts/rsl_rl/train.py`/`play.py`) and the real-robot `deploy/` C++ stack |
| GVHMR (video -> human 3D motion) + GMR (retarget to G1) + rating/cleanup scripts (`rate_takes.py`, `tools/add_intro.py`, `tools/add_ending.py`, `tools/auto_cut.py`) | `~/projects/g1_pilot/{rate_takes,tools}` | Upload/Preview/Report |
| [MuJoCo](https://mujoco.org/) + `sim2sim_dance.py` | `~/projects/g1_pilot/sim2sim` | the Robustness test and Deploy's sim2sim check |
| ONNX export script | `~/projects/g1_pilot/deploy/export_onnx.py` | Deploy's `policy.onnx` export |
| G1 robot description (USD/URDF) | wherever `unitree_rl_lab`'s `assets/robots/unitree.py` is configured to look (a checkout of `unitree_model` or `unitree_ros`) | training, MuJoCo, and the editor's 3D robot preview |
| Two conda environments: `env_isaaclab` (Isaac Lab + rsl_rl) and `gmr` (GVHMR + GMR + MuJoCo + PyTorch + imageio-ffmpeg) | — | everything above |

In short: cloning just this repo gets you the web UI, but to actually run a project through it you
need the Isaac Lab + `unitree_rl_lab` training side, the GVHMR/GMR retargeting side, and the MuJoCo
sim2sim side already working on the same machine, wired up through the paths in `app/config.py`.
If you're starting from scratch, [`unitree_rl_lab`](https://github.com/unitreerobotics/unitree_rl_lab)
is the best reference for how that side is meant to look.

## Running the web UI itself

The web app's own dependencies are lightweight (see `requirements.txt`) and can live in the
`env_isaaclab` conda env alongside Isaac Lab:

```bash
pip install -r requirements.txt
uvicorn app.main:app --host 0.0.0.0 --port 8800
```

Project data (uploaded videos, references, checkpoints found via the paths above, generated
previews/zips) is stored under `data/<project_id>/`, which is gitignored — nothing in there is part
of this repo.
