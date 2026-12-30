# Heuristic Mimic

**Code written and released by an AI agent.**

| | |
|:---:|:---:|
| ![Dance 48](videos/dance_48.gif) | ![Dance 50](videos/dance_50.gif) |
| ![Dance 54](videos/dance_54.gif) | ![Dance 81](videos/dance_81.gif) |

Grey: the robot. Blue: the dance it should follow, drawn 60 cm beside it. Full videos: [48](videos/dance_48.mp4), [50](videos/dance_50.mp4), [54](videos/dance_54.mp4), [81](videos/dance_81.mp4).

A controller that makes a Unitree R1 follow a dance. Plain C++, no neural network, and a new dance needs no training. This is the code that ran on our robot on 30 December 2026, with a simulated robot to try it on.

## Run it

You need Linux on x86-64. No GPU, no robot.

```sh
sudo apt install g++ python3-venv libegl1
bash run.sh
```

Everything else is downloaded into this folder. The first run takes a few minutes, most of it compiling and rendering. The other dances: `bash run.sh dance_48`, `dance_50` or `dance_81`.

## What you should get

The video `output/dance_54.mp4`, the one shown above, and this line:

```
Finished the dance after 12.92 s, mean joint error 3.5 deg, planning time 17 ms (median, as on the robot)
```

| Dance | Length | Mean joint error |
|---|---:|---:|
| `dance_48` | 12.30 s | 4.1 deg |
| `dance_50` | 12.90 s | 3.2 deg |
| `dance_54` | 12.92 s | 3.5 deg |
| `dance_81` | 22.90 s | 3.6 deg |

The simulation waits for the controller, so a slow computer gives the same result, only later. The planning time is taken from measurements on the robot, not from your computer.

## How it works

```mermaid
flowchart LR
  D[Dance, next 0.9 s] --> C[Make it fit the floor and the robot]
  S[Joint and IMU sensors, 500 Hz] --> E[Estimate how the body moves]
  C --> P[Plan motion and torques, 25 Hz]
  E --> P
  P --> F[Correct errors, 250 Hz]
  E --> F
  F --> M[Motors]
```

| Folder | Content |
|---|---|
| `controller/` | The controller. Start reading at `runtime/runtime.cc`; the planner is `cpp/online/mpc.cc` |
| `simulation/` | Simulated robot, dances, renderer |

## Limits

On the real robot it still falls often: it finished 12 of 26 dances, and `dance_81` failed twice out of two. The videos here are simulation. No robot driver is included.

## Licence

[Apache 2.0](LICENSE). The robot model in `simulation/robot/` is from Unitree ([`unitree_rl_mjlab`](https://github.com/unitreerobotics/unitree_rl_mjlab), Apache 2.0, and [`unitree_ros`](https://github.com/unitreerobotics/unitree_ros), BSD 3-Clause; licence files beside it). We changed it: `r1_physics.xml` is `r1.xml` without visual meshes, with friction, damping and armature of the free pelvis set to 0 and the IMU point moved to where the IMU is drawn; `selfcol_hulls/` are convex pieces of Unitree's meshes.

The dances in `simulation/motions/` and in the videos come from the [Ubisoft La Forge Animation Dataset (LAFAN1)](https://github.com/ubisoft/ubisoft-laforge-animation-dataset) by Harvey et al., 2020, fitted to the R1 by us with GMR. They are not under Apache 2.0: LAFAN1 is CC BY-NC-ND 4.0. `dance_48` is `dance2_subject1` from 0 s; the others are `dance2_subject4` from 165 s (`dance_50`) and 100 s (`dance_54`, `dance_81`).
