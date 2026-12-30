"""Lets the controller move a simulated R1.

The controller is the same program as on the robot. It runs as its own process, reads a sensor packet every 2 ms, answers
with a motor command every 4 ms and sees the reference motion only .9 s ahead. The clock of the simulation waits for it, so
the result does not depend on the speed of your computer. Planning times are drawn from times measured on the robot.
"""
import argparse
import json
import socket
import struct
import subprocess
import sys
from pathlib import Path
from tempfile import TemporaryFile

import numpy as np

from motion import MOTIONS, Motion
from robot import STEP
from world import Command, World

HERE = Path(__file__).resolve().parent
HEADER, SENSORS, COMMAND = struct.Struct("<qd"), struct.Struct("<qd82d"), struct.Struct("<qd120f")
FRAME_RATE = 50  # reference frames and recorded frames per second
WINDOW = 45      # reference frames the controller sees ahead
OPTIONS = ("--planner", "mpc", "--plan-hz", "25", "--workers", "2", "--iterations", "2")  # as on the robot


def planning_times(file, duration):
    """Writes one time for the first plan and one for each later plan, in microseconds."""
    table = np.loadtxt(HERE / "planning_times.csv", delimiter=",", dtype="<u4", skiprows=5, usecols=(0, 3, 4))
    rng = np.random.default_rng(0)
    first, later = (table[table[:, 0] == flag, 1:] for flag in (1, 0))
    file.write(first[rng.integers(len(first))].tobytes())
    file.write(later[rng.integers(len(later), size=int(np.ceil(duration * 25)) + 50)].tobytes())
    file.seek(0)


def send_reference(sock, motion, slot):
    last = int(np.ceil(motion.duration * FRAME_RATE - 1e-9))
    if slot > last:
        return
    if slot == 0:
        if sock.recv(2) != b"G":
            raise RuntimeError("the controller did not ask for the motion")
        frames = np.arange(WINDOW + 1) / FRAME_RATE
    else:
        frames = (slot + WINDOW) / FRAME_RATE
    sock.send(HEADER.pack(slot, 0.0) + (motion.poses(frames).astype("<f8").tobytes() if slot < last else b""))


def run(controller, motion):
    """Returns the recorded poses, why the run ended, and the controller's own report."""
    world = World()
    sensors = world.stand(motion.poses(0.0)[0])
    here, there = socket.socketpair(socket.AF_UNIX, socket.SOCK_DGRAM)
    reference, reference_there = socket.socketpair(socket.AF_UNIX, socket.SOCK_DGRAM)
    recorded, fault = [], None
    with here, there, reference, reference_there, TemporaryFile() as times:
        planning_times(times, motion.duration)
        passed = [there.fileno(), reference_there.fileno(), times.fileno()]
        command = [str(controller), "--sim-fd", str(passed[0]), "--reference-fd", str(passed[1]), "--charge-fd", str(passed[2]),
                   "--virtual-time", *OPTIONS]
        with subprocess.Popen(command, pass_fds=passed, stdout=subprocess.PIPE, text=True) as process:
            there.close()
            reference_there.close()
            here.settimeout(30.0)
            reference.settimeout(30.0)
            try:
                if here.recv(2) != b"R":
                    raise RuntimeError("the controller did not start")
                packet, held = 0, None
                while True:
                    if packet and packet % 10 == 0:
                        send_reference(reference, motion, packet // 10)
                    here.send(SENSORS.pack(packet, world.time, *np.concatenate(sensors)))
                    packet += 1
                    if packet == 1:
                        send_reference(reference, motion, 0)
                    fault = world.fault(sensors)
                    if fault:
                        break
                    if world.steps % 2 == 0:
                        answer = here.recv(COMMAND.size + 1)
                        tick, _ = HEADER.unpack_from(answer)
                        if tick == -1:  # the controller has finished or stopped itself
                            here.send(b"D")
                            break
                        q, *rest = np.frombuffer(answer, "<f4", offset=HEADER.size).astype(float).reshape(5, 24)
                        held = Command(np.clip(q, world.lower, world.upper), *rest)
                    if world.steps % round(1 / FRAME_RATE / STEP) == 0:
                        recorded.append(world.data.qpos.copy())
                    world.command = world.limited(sensors, held)
                    world.step()
                    sensors = world.sense()
                here.close()
                report = json.loads(process.communicate(timeout=30)[0])
            finally:
                if process.poll() is None:
                    process.kill()
    reason = fault or report["reason"]
    return np.array(recorded), world.position_index, reason, report


def main():
    names = sorted(p.stem for p in MOTIONS.glob("*.npz"))
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--motion", choices=names, default="dance_54")
    parser.add_argument("--controller", type=Path, default=HERE.parent / "build/controller")
    parser.add_argument("--trace", type=Path, help="save the recorded poses as .npz")
    parser.add_argument("--video", type=Path, help="render an .mp4")
    args = parser.parse_args()
    if not args.controller.exists():
        parser.error(f"{args.controller} does not exist. Start run.sh instead")
    motion = Motion.load(args.motion).from_standing()
    print(f"Simulating {args.motion}, {motion.duration:.0f} s", flush=True)
    poses, index, reason, report = run(args.controller.resolve(), motion)
    target = motion.poses(np.arange(len(poses)) / FRAME_RATE)
    error = np.degrees(np.abs(poses[:, index] - target[:, 7:]).mean())
    finished = reason == "end"
    print(f"{'Finished the dance' if finished else 'Stopped: ' + reason} after {len(poses) / FRAME_RATE:.2f} s, "
          f"mean joint error {error:.1f} deg, planning time {report['plan_ms_p50']:.0f} ms (median, as on the robot)")
    if args.trace:
        args.trace.parent.mkdir(parents=True, exist_ok=True)
        np.savez(args.trace, poses=poses, target=target, joint_index=index)
    if args.video:
        from render import render
        render(args.video, poses, target, index, args.motion, reason)
    return 0 if finished else 1


if __name__ == "__main__":
    sys.exit(main())
