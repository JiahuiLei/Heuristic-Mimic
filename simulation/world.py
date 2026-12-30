"""The simulated robot: 500 Hz physics and the PD law inside each motor."""
from typing import NamedTuple

import mujoco
import numpy as np

import robot
from robot import DEFAULT_POSE, JOINTS, SPEED_LIMIT, STANDING_HEIGHT, STANDING_KD, STANDING_KP, STEP, TORQUE_LIMIT
from rotations import from_yaw, matrix, yaw


class Sensors(NamedTuple):
    """What the robot reports. The quaternion is the orientation of the pelvis."""
    q: np.ndarray
    dq: np.ndarray
    tau: np.ndarray
    gyro: np.ndarray
    accel: np.ndarray
    quat: np.ndarray


class Command(NamedTuple):
    """The motor applies tau + kp (q - measured q) + kd (dq - measured dq)."""
    q: np.ndarray
    dq: np.ndarray
    tau: np.ndarray
    kp: np.ndarray
    kd: np.ndarray


class World:
    def __init__(self):
        self.model = m = robot.build()
        self.data = mujoco.MjData(m)
        joints = [m.joint(name) for name in JOINTS]
        self.position_index = np.array([j.qposadr[0] for j in joints])
        self.speed_index = np.array([j.dofadr[0] for j in joints])
        self.motor_index = np.array([m.actuator(name).id for name in JOINTS])
        self.lower, self.upper = np.array([j.range for j in joints]).T
        self._feet = [g for g in range(m.ngeom) if "_foot" in (m.geom(g).name or "")]
        self._sensor = lambda name: slice(m.sensor(name).adr[0], m.sensor(name).adr[0] + m.sensor(name).dim[0])
        self._gyro, self._accel, self._quat = map(self._sensor, ("imu_ang_vel", "imu_lin_acc", "imu_quat"))

    def _place(self, position, quat):
        mujoco.mj_resetData(self.model, self.data)
        self.data.qpos[:3], self.data.qpos[3:7], self.data.qpos[self.position_index] = position, quat, DEFAULT_POSE
        mujoco.mj_forward(self.model, self.data)

    def _lowest_sole(self):
        d, size = self.data, self.model.geom_size[self._feet]
        axis = np.abs(d.geom_xmat[self._feet].reshape(-1, 3, 3)[:, 2, 2])
        return float((d.geom_xpos[self._feet, 2] - axis * size[:, 1] - size[:, 0]).min())

    def stand(self, start):
        """Stands the robot at the start of a motion, facing the same way."""
        position, quat = np.append(start[:2], STANDING_HEIGHT), from_yaw(float(yaw(start[3:7])))
        self._place(position, quat)
        self._place(position + np.array([0, 0, min(-self._lowest_sole(), 0.0)]), quat)
        n = len(JOINTS)
        self.command = Command(DEFAULT_POSE, np.zeros(n), np.zeros(n), STANDING_KP, STANDING_KD)
        self.torque = np.zeros(n)
        self.steps = 0
        return self.sense()

    @property
    def time(self):
        return self.steps * STEP

    def sense(self):
        d = self.data
        return Sensors(d.qpos[self.position_index].copy(), d.qvel[self.speed_index].copy(), self.torque.copy(),
                       d.sensordata[self._gyro].copy(), d.sensordata[self._accel].copy(), d.sensordata[self._quat].copy())

    def step(self):
        d, c = self.data, self.command
        q, dq = d.qpos[self.position_index], d.qvel[self.speed_index]
        self.torque = np.clip(c.tau + (c.kp * (c.q - q) + c.kd * (c.dq - dq)), -TORQUE_LIMIT, TORQUE_LIMIT)
        d.ctrl[self.motor_index] = self.torque
        mujoco.mj_step(self.model, d)
        self.steps += 1

    def fault(self, s):
        """The protective stop of the robot: joint speed, torque, range, or upside down."""
        for value, limit, what in ((s.dq, SPEED_LIMIT, "speed"), (s.tau, TORQUE_LIMIT, "torque")):
            past = np.abs(value) > np.maximum(limit, limit.astype(np.float32))
            if past.any():
                i = int(np.where(past, np.abs(value) / limit, 0).argmax())
                return f"{JOINTS[i]}: {what} at {abs(value[i]) / limit[i]:.2f} of the limit"
        if np.arccos(np.clip(matrix(s.quat)[2, 2], -1, 1)) > 2.2:
            return "robot upside down"
        past = np.maximum(self.lower - s.q, s.q - self.upper)
        if past.max() > 0.05:
            return f"{JOINTS[int(past.argmax())]}: outside its range"
        return None

    def limited(self, s, c):
        """Scales a command so that the motor cannot be asked for more than its rated torque."""
        q, dq, tau, kp, kd = (x.astype(np.float32).astype(float) for x in c)
        top = SPEED_LIMIT.astype(np.float32)
        top = np.where(top > SPEED_LIMIT, np.nextafter(top, np.float32(0)), top)
        dq = np.clip(dq, -top, top)
        budget = np.abs(tau) + np.abs(kp * (q - s.q)) + np.abs(kd * (dq - s.dq))
        rated = (TORQUE_LIMIT - 1.5) * (1 - 8 * np.finfo(np.float32).eps)
        scale = rated / np.maximum(rated, budget)
        return Command(q, dq, *((x * scale).astype(np.float32) for x in (tau, kp, kd)))
