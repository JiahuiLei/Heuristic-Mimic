"""The Unitree R1 as a MuJoCo model: joints, motors, floor and self-collision."""
import json
import os
from pathlib import Path

os.environ.setdefault("MUJOCO_GL", "egl")  # draws without a screen; MuJoCo reads this when it is imported

import mujoco  # noqa: E402
import numpy as np  # noqa: E402

FOLDER = Path(__file__).with_name("robot")
STEP = 0.002  # seconds of physics per step, 500 Hz
STANDING_HEIGHT = 0.76
SKY = [.84, .88, .91]
_SIDE = ("hip_pitch", "hip_roll", "hip_yaw", "knee", "ankle_pitch", "ankle_roll")
_ARM = ("shoulder_pitch", "shoulder_roll", "shoulder_yaw", "elbow", "wrist_roll")
JOINTS = tuple(f"{name}_joint" for name in (
    *(f"left_{j}" for j in _SIDE), *(f"right_{j}" for j in _SIDE), "waist_roll", "waist_yaw",
    *(f"left_{j}" for j in _ARM), *(f"right_{j}" for j in _ARM)))
_LEG_TORQUE, _LEG_SPEED = [60.0, 60.0, 60.0, 60.0, 50.0, 50.0], [18.8, 18.8, 18.8, 18.8, 30.0, 30.0]
TORQUE_LIMIT = np.array([*_LEG_TORQUE, *_LEG_TORQUE, 60.0, 60.0, *[60.0, 60.0, 33.0, 33.0, 33.0] * 2])  # Nm, from R1.urdf
SPEED_LIMIT = np.array([*_LEG_SPEED, *_LEG_SPEED, 18.8, 18.7, *[18.7, 18.7, 33.4, 33.4, 33.4] * 2])  # rad/s, from R1.urdf
_LEG_POSE = [-0.1, 0.0, 0.0, 0.3, -0.2, 0.0]
DEFAULT_POSE = np.array([*_LEG_POSE, *_LEG_POSE, 0.0, 0.0, 0.35, 0.18, 0.0, 0.87, 0.0, 0.35, -0.18, 0.0, 0.87, 0.0])
_LEG_STIFF = [100.0, 100.0, 100.0, 100.0, 40.0, 40.0]
STANDING_KP = np.array([*_LEG_STIFF, *_LEG_STIFF, 100.0, 100.0, *[40.0, 40.0, 20.0, 20.0, 20.0] * 2])  # until the controller answers
STANDING_KD = np.array([*[2.0] * 14, *[2.0, 2.0, 1.0, 1.0, 1.0] * 2])
# The two motors of an ankle share its range: less roll is left when the foot points far up or down (estimated, not measured).
_ANKLE_CORNERS = ((-2.026, 1.768), (1.389, 0.800))


def _add_self_collision(spec):
    """Convex pieces of the outer covers. They touch each other only, never the floor."""
    folder = FOLDER / "selfcol_hulls"
    listed = json.loads((folder / "manifest.json").read_text())
    for body, pieces in listed["geoms"].items():
        for i, piece in enumerate(pieces):
            name = f"{body}_bodycol{i}"
            spec.add_mesh(name=name, file=str((folder / piece["file"]).resolve(strict=True)))
            g = spec.body(body).add_geom()
            g.name, g.type, g.meshname = name, mujoco.mjtGeom.mjGEOM_MESH, name
            g.group, g.condim, g.priority, g.density = 3, 1, 0, 0.0
            g.contype = g.conaffinity = 2
    names = [b.name for b in spec.bodies if b.name != "world"]
    parent = {b.name: b.parent.name for b in spec.bodies if b.name != "world"}
    skip = {frozenset(p[:2]) for p in listed["pairs"]} | {frozenset((e.bodyname1, e.bodyname2)) for e in spec.excludes}
    for i, a in enumerate(names):
        for b in names[i + 1:]:
            if frozenset((a, b)) not in skip and parent[a] != b and parent[b] != a:
                exclude = spec.add_exclude()
                exclude.bodyname1, exclude.bodyname2 = a, b


def _add_ankle_stops(spec):
    for side in ("left", "right"):
        for (slope, bound), part in zip(_ANKLE_CORNERS, ("lower", "upper")):
            for sign, label in ((1.0, "pos"), (-1.0, "neg")):
                t = spec.add_tendon(name=f"{side}_ankle_stop_{part}_{label}", limited=True, range=[-100.0, bound])
                t.wrap_joint(f"{side}_ankle_roll_joint", sign)
                t.wrap_joint(f"{side}_ankle_pitch_joint", slope)


def build(file="r1_physics.xml", self_collision=True):
    """r1_physics.xml is for the physics, r1.xml with its visual meshes for drawing.."""
    spec = mujoco.MjSpec.from_file(str(FOLDER / file))
    spec.option.timestep = STEP
    spec.option.iterations = 10
    spec.option.ls_iterations = 20
    spec.visual.global_.offwidth, spec.visual.global_.offheight = 1920, 1080
    for e in list(spec.excludes):  # r1.xml names two bodies that do not exist
        if spec.body(e.bodyname1) is None or spec.body(e.bodyname2) is None:
            spec.delete(e)
    spec.add_texture(name="sky", type=mujoco.mjtTexture.mjTEXTURE_SKYBOX, builtin=mujoco.mjtBuiltin.mjBUILTIN_FLAT,
                     rgb1=SKY, width=32, height=32)
    if self_collision:
        _add_self_collision(spec)
    _add_ankle_stops(spec)
    for g in spec.geoms:
        if g.name.endswith("_collision"):
            foot = "_foot" in g.name
            g.condim, g.priority = (3, 1) if foot else (1, 0)
            if foot:
                g.friction = [0.6, 0.005, 0.0001]
    spec.add_texture(name="grid", type=mujoco.mjtTexture.mjTEXTURE_2D, builtin=mujoco.mjtBuiltin.mjBUILTIN_CHECKER,
                     mark=mujoco.mjtMark.mjMARK_EDGE, rgb1=[0.2, 0.3, 0.4], rgb2=[0.1, 0.2, 0.3], markrgb=[0.8, 0.8, 0.8],
                     width=300, height=300)
    grid = spec.add_material(name="grid", texrepeat=[5, 5], texuniform=True, reflectance=0.1)
    grid.textures[mujoco.mjtTextureRole.mjTEXROLE_RGB] = "grid"
    spec.worldbody.add_light(pos=[1, 0, 3.5], dir=[0, 0, -1], diffuse=[0.5, 0.5, 0.5], castshadow=False)
    spec.worldbody.add_geom(name="floor", type=mujoco.mjtGeom.mjGEOM_PLANE, size=[0, 0, 0.05], material="grid",
                            friction=[1.0, 0.005, 0.0001])
    for name, limit in zip(JOINTS, TORQUE_LIMIT):
        spec.add_actuator(name=name, trntype=mujoco.mjtTrn.mjTRN_JOINT, target=name, ctrllimited=True, ctrlrange=[-limit, limit])
    spec.add_sensor(name="imu_quat", type=mujoco.mjtSensor.mjSENS_FRAMEQUAT, objtype=mujoco.mjtObj.mjOBJ_SITE, objname="imu")
    return spec.compile()
