"""Choices offered on the Preview page: avatars (how the human motion is shown) and robots (the body the
motion is retargeted onto). Robot DoF counts were read from GMR's own MuJoCo models (hinge/slide joints,
free base excluded); `retarget` means GMR ships a SMPL-X -> robot IK config for it."""

AVATARS = [
    {"id": "neutral", "name": "Neutral", "desc": "Gender-neutral average body (SMPL-X NEUTRAL). The safe default."},
    {"id": "male", "name": "Male", "desc": "Average male body shape (SMPL-X MALE)."},
    {"id": "female", "name": "Female", "desc": "Average female body shape (SMPL-X FEMALE)."},
]

# Robots offered as ready-made cards. Others can be added by the user as a custom URDF.
ROBOTS = [
    {"id": "unitree_g1", "name": "Unitree G1", "dof": 29, "maker": "Unitree", "ready": True, "full": True, "urdf": True, "gmr": True,
     "note": "Everything in this tool works: rating, editing, training, MuJoCo check, deploy."},
    {"id": "unitree_h1", "name": "Unitree H1", "dof": 19, "maker": "Unitree", "ready": True, "urdf": True, "gmr": True,
     "note": "Supported by GMR: the body-part matching is already included, no URDF needed."},
    {"id": "agibot_a3", "name": "AgiBot A3", "dof": 31, "maker": "AgiBot", "ready": True, "urdf": True, "gmr": False,
     "note": "Not supported by GMR yet. Uses the simplified URDF you downloaded; it needs body-part matching first."},
]
DEFAULT_AVATAR = "neutral"
DEFAULT_ROBOT = "unitree_g1"

# Robots GMR (the retargeting tool) already ships a human->robot (SMPL-X) setup for; joint counts read from its
# MuJoCo models. Informational: tells students which robots work without extra mapping work.
GMR_SUPPORTED = [
    ("Unitree G1", "Unitree", 29), ("Unitree G1 (with hands)", "Unitree", 43), ("Unitree H1", "Unitree", 19),
    ("Unitree H1-2", "Unitree", 27), ("Booster T1", "Booster", 23), ("Booster T1 (29 DoF)", "Booster", 27),
    ("Booster K1", "Booster", 22), ("Fourier N1", "Fourier", 23), ("Fourier GR-3", "Fourier", 31),
    ("EngineAI PM01", "EngineAI", 24), ("Kuavo S45", "Kuavo", 28), ("HighTorque Hi", "HighTorque", 25),
    ("Galaxea R1 Pro", "Galaxea", 27), ("Berkeley Humanoid Lite", "Berkeley", 22), ("PND Adam Lite", "PND", 25),
    ("Tienkung", "X-Humanoid", 20), ("Stanford Toddy", "Stanford", 22),
]
