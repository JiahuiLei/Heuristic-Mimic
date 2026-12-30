"""A reference motion: pelvis position, pelvis orientation and 24 joint angles per frame."""
from pathlib import Path

import numpy as np

from robot import DEFAULT_POSE, STANDING_HEIGHT
from rotations import from_yaw, normalize, slerp, yaw

MOTIONS = Path(__file__).with_name("motions")


class Motion:
    def __init__(self, fps, root_pos, root_quat, joints):
        self.fps, self.root_pos, self.root_quat, self.joints = float(fps), root_pos, root_quat, joints
        self.duration = (len(joints) - 1) / self.fps

    @classmethod
    def load(cls, name):
        with np.load(MOTIONS / f"{name}.npz") as z:
            return cls(z["fps"], z["root_pos"], z["root_quat"], z["joints"])

    def from_standing(self, seconds=2.0):
        """Puts a smooth blend from the standing pose in front, as every run on the robot starts."""
        n = round(seconds * self.fps)
        u = np.arange(n) / n
        w = (3 * u ** 2 - 2 * u ** 3)[:, None]
        joints = np.tile(DEFAULT_POSE, (n, 1)) * (1 - w) + self.joints[0] * w
        start = np.array([self.root_pos[0, 0], self.root_pos[0, 1], STANDING_HEIGHT])
        root_pos = start * (1 - w) + self.root_pos[0] * w
        upright = np.tile(from_yaw(float(yaw(self.root_quat[0]))), (n, 1))
        root_quat = slerp(upright, np.tile(self.root_quat[0], (n, 1)), w[:, 0])
        return Motion(self.fps, np.concatenate([root_pos, self.root_pos]),
                      normalize(np.concatenate([root_quat, self.root_quat])), np.concatenate([joints, self.joints]))

    def poses(self, times):
        """31 numbers per time: position, quaternion, joints. The last frame is held after the end."""
        t = np.clip(np.atleast_1d(np.asarray(times, float)), 0.0, self.duration) * self.fps
        i = np.minimum(np.floor(t).astype(int), len(self.joints) - 2)
        u = t - i
        blend = lambda a: a[i] * (1 - u[:, None]) + a[i + 1] * u[:, None]  # noqa: E731
        return np.column_stack((blend(self.root_pos), slerp(self.root_quat[i], self.root_quat[i + 1], u), blend(self.joints)))
