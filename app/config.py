import os
from pathlib import Path

HOME = Path.home()
G1_PILOT = HOME / "projects/g1_pilot"
UNITREE_RL_LAB = HOME / "projects/unitree_rl_lab"
WEBAPP = G1_PILOT / "webapp"
DATA = WEBAPP / "data"
DATA.mkdir(parents=True, exist_ok=True)

MINICONDA = HOME / "miniconda3" / "etc" / "profile.d" / "conda.sh"
ENV_GMR = "gmr"
ENV_ISAAC = "env_isaaclab"

MOTION_ENV_VAR = "G1_PILOT_MOTION_NPZ"
GENERIC_TASK = "Unitree-G1-29dof-Mimic-Schuhplattler-MimicAction-DRFloor-Generic"

SIM2SIM = G1_PILOT / "sim2sim"
ENV_MUJOCO = "gmr"  # the gmr env happens to have mujoco+torch+imageio; env_isaaclab doesn't have mujoco

# rate_takes.py scores every metric with this weight; CoM is excluded when we rank (see pipeline.rescored).
COM_METRIC_WEIGHT = 2
