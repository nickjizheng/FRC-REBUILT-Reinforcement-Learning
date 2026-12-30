# Stage E · From one driver to an alliance

[Project home](../README.md) · [Alliance match · 1080p](https://github.com/nickjizheng/FRC-REBUILT-Reinforcement-Learning/releases/download/v1.1.0/FRC-729-1080p30.mp4) · [Solo telemetry](https://raw.githubusercontent.com/nickjizheng/FRC-REBUILT-Reinforcement-Learning/main/docs/media/stage-e/FRC-282-telemetry.mp4) · [Models and recordings](https://github.com/nickjizheng/FRC-REBUILT-Reinforcement-Learning/releases/tag/v1.1.0)

Three robots can see the same pile and choose the same way home. Stage E
asks how they can share the field while each one still drives from its own
cameras. The system builds on the [earlier solo experiments](TECHNICAL_REPORT.md)
with depth sensing, spatial memory and a shared team policy.

## The alliance match

[![Three simultaneous volleys in the blue alliance zone. Open the full recording.](media/stage-e/volley.webp)](https://raw.githubusercontent.com/nickjizheng/FRC-REBUILT-Reinforcement-Learning/main/docs/media/stage-e/FRC-729.mp4)

| Starting lane | AUTO | TELEOP | Total |
|:---|---:|---:|---:|
| Right TRENCH | 63 | 183 | 246 |
| Left TRENCH | 65 | 176 | 241 |
| Center, behind the HUB | 71 | 171 | 242 |
| **Alliance** | **199** | **530** | **729** |

Watch **1:00.6–1:04.7**. The two outside robots add 58 and 64 FUEL while
the center robot adds 59. Together they take the score from 199 to 380.
The flat sections show the time between scoring bursts, including stretches
when the HUB is inactive.

![Cumulative FUEL scored by video time, with the transition and shifts marked.](media/stage-e/scoring.png)

All three robots play on the same [welded field](FIELD.md) with 504 simulated
FUEL. HUB returns put pieces back into play, so the count can exceed 504.
The video runs **2:43** for 20 seconds of AUTO, three seconds disabled and
140 seconds of TELEOP. The match clock stops during the pause while physical
objects keep moving. The capture stores each robot and every FUEL at 10 Hz.
The 30 fps edition interpolates motion between those samples.

The recorded high comes from one frozen-policy evaluation with seed 10346
and no opponents. It counts credited FUEL in simulation. New physical runs
can diverge even at the same seed. Use the [recorded trajectories](https://github.com/nickjizheng/FRC-REBUILT-Reinforcement-Learning/releases/download/v1.1.0/stage-e-729-replay.zip)
for this exact match.

[Match metadata](../results/stage_e/match_729.json) · [HUB events](../results/stage_e/hub_729.json) · [10 Hz counters](../results/stage_e/replay_729.csv)

## The Houston final

The **729 FUEL** run set this project’s unopposed simulation record.
The 2026 FRC world champions, teams 4065, 4414 and 1323, scored **712 FUEL**
in the deciding Einstein final in Houston. Their human drivers controlled the
robots during TELEOP against an opposing alliance. FIRST credited all 712
points to FUEL. [Official match breakdown](https://frc-events.firstinspires.org/2026/CMPTX/playoffs/16)

| Alliance | AUTO | TELEOP | Total FUEL |
|:---|---:|---:|---:|
| Three simulated robots in NVIDIA Isaac Sim | 199 | 530 | **729** |
| 2026 FRC world champions in Houston | 177 | 535 | **712** |
| Simulation minus championship final | +22 | −5 | **+17** |

The simulated alliance gained 22 in its programmed opening. The champions
scored five more during TELEOP. The simulation ran unopposed, so these
numbers alone cannot establish how the trained policy would perform against
the champions on a real field.

FIRST’s scorecards for [Final 1](https://frc-events.firstinspires.org/2026/CMPTX/playoffs/14), [Final 2](https://frc-events.firstinspires.org/2026/CMPTX/playoffs/15) and the [tiebreaker](https://frc-events.firstinspires.org/2026/CMPTX/playoffs/16) show that 712 was the highest score in the finals series.

## The solo match

[![Single robot shooting in the 3D Isaac Sim rerun. Open all six trips.](media/stage-e/solo-field.webp)](https://raw.githubusercontent.com/nickjizheng/FRC-REBUILT-Reinforcement-Learning/main/docs/media/stage-e/FRC-282.mp4)

**[Full 3D rerun · 2:40](https://raw.githubusercontent.com/nickjizheng/FRC-REBUILT-Reinforcement-Learning/main/docs/media/stage-e/FRC-282.mp4)** · [1080p at 30 fps](https://github.com/nickjizheng/FRC-REBUILT-Reinforcement-Learning/releases/download/v1.1.0/FRC-282-1080p30.mp4) · [With all four cameras](https://github.com/nickjizheng/FRC-REBUILT-Reinforcement-Learning/releases/download/v1.1.0/FRC-282-route-rerun.mp4)

The original solo run scored **282 FUEL from 294 shots** (95.9%). It was
an exploratory training episode with the earlier solo policy and its phase
controller. The archive preserved the route and counters for all 160
seconds, but individual FUEL positions for only the final four.

Both 3D editions show a separate physical rerun of that route. Steering
corrections and a feeder targeting the original total produced **282 entries
on 292 shots**. The 1080p edition uses the same 1,600 recorded poses as the
four-camera edition, with two intermediate 3D frames per sample. All six
chapters follow that rerun.

### Original solo telemetry

[![Original solo route, load, shot count and score, sampled at 10 Hz.](media/stage-e/solo.webp)](https://raw.githubusercontent.com/nickjizheng/FRC-REBUILT-Reinforcement-Learning/main/docs/media/stage-e/FRC-282-telemetry.mp4)

The [original telemetry video](https://raw.githubusercontent.com/nickjizheng/FRC-REBUILT-Reinforcement-Learning/main/docs/media/stage-e/FRC-282-telemetry.mp4) and the
table below use the training episode’s counters.

| Trip | First to last score | Scored | Running total |
|---:|:---|---:|---:|
| 1 | 16.4–22.2 s | 63 | 63 |
| 2 | 57.9–61.2 s | 61 | 124 |
| 3 | 80.1–82.6 s | 34 | 158 |
| 4 | 107.9–110.5 s | 52 | 210 |
| 5 | 139.1–142.2 s | 54 | 264 |
| 6 | 158.9–159.8 s | 18 | **282** |

The solo run used an earlier contact model and included exploration.
Trip counts and scores across these two demonstrations do not measure the
effect of adding teammates. Neither match included an opposing alliance.

[Original time series](../results/stage_e/solo_282.csv) · [Solo run and rerun metadata](../results/stage_e/solo_282.json)

## Four cameras, one local map

[![Four cameras and the live RGB-D projection at the recorded poses of robot 1.](media/stage-e/vision.webp)](https://github.com/nickjizheng/FRC-REBUILT-Reinforcement-Learning/releases/download/v1.1.0/FRC-729-robot-1-vision.mp4)

**[Full vision replay · 2:43](https://github.com/nickjizheng/FRC-REBUILT-Reinforcement-Learning/releases/download/v1.1.0/FRC-729-robot-1-vision.mp4)** · [Still frame](media/stage-e/perception.png) · [Rebuild the map](https://github.com/nickjizheng/FRC-REBUILT-Reinforcement-Learning/releases/download/v1.1.0/stage-e-rgbd.zip)

This video follows robot 1 through the 729 FUEL match, including the disabled
transition. For each of the 1,630 recorded poses, Isaac Sim re-renders four
synchronized RGB-D views. The map on the right shows the RGB channels of
the current projection, before the network updates its memory. The arrow
and grid lines are annotations. The original capture stores physical
poses, so individual pixels can differ from the training frames.

At **25.2 seconds** of play, robot 1 carries 20 FUEL. Its intake camera
sees a loose cluster and the right camera sees two teammates. This corresponds to 28.2 seconds in the video.

1. **Project.** Each robot samples four synchronized 640 × 360 RGB-D views.
   The [projection code](../src/frc_rebuilt/rl/surround.py) uses axial depth,
   camera intrinsics and the measured slide positions. It takes every fourth
   pixel along each axis and transforms valid points into chassis coordinates.
2. **Fuse.** Each 5 cm cell retains the highest visible surface. The 160 × 160
   grid has five channels for red, green, blue, height and visibility. In this
   frame, 39,095 valid samples cover 7,627 cells. The remaining cells are
   unknown. The robot never receives a list of simulator FUEL coordinates.
3. **Remember.** The [8.64M-parameter collector](../src/frc_rebuilt/rl/spatial_model.py)
   aligns its previous memory to the new pose before updating a 128 × 20 × 20
   convolutional GRU. Hidden regions decay with a two-second half-life.
   An auxiliary 40 × 40 head learns local FUEL density. Each robot keeps its
   own memory even though all three use the same weights.

[Download the four RGB-D views and fused grid](https://github.com/nickjizheng/FRC-REBUILT-Reinforcement-Learning/releases/download/v1.1.0/stage-e-rgbd.zip) · [Camera order and coverage](../results/stage_e/observation_tick_0282.json)

## Training and control

| Layer | Role in the match |
|:---|:---|
| [Opening](../scripts/rl/team_opening.py) | A programmed [route](../examples/stage_e/validated_auto.json) splits the outside lanes and sends the center robot over a BUMP. TELEOP inherits the actual poses, hopper contents and scattered FUEL. |
| [Solo skills](../scripts/rl/train_spatial.py) | Recurrent PPO trains the visual collector. A [return policy](../src/frc_rebuilt/rl/return_ppo.py) and solo controller provide navigation and cycle decisions. Their weights stay fixed during team training. |
| [Team actor](../src/frc_rebuilt/rl/team_ppo.py) | At 10 Hz, a shared network adjusts the underlying drive command. When the controller offers a choice, it can leave, ferry or receive. It uses [local state and radio messages](../src/frc_rebuilt/rl/team_play.py) including relative positions, loads, phases and pass cues. |
| [Team training](../scripts/rl/train_team.py) | A centralized critic sees all three observation rows during PPO updates. Each actor gets its own features and pooled teammate information. Masks restrict updates to decisions that the actor controlled. |
| [Final steering fit](../scripts/rl/fit_harvest.py) | Offline fitting gives more weight to productive sweeps. It uses net pickup over the next second and steering 0.2–0.4 s ahead as training labels. The fit protects constrained motion and reduces the ferry logit by 0.85. Future frames are never inputs at play time. |
| [Mechanisms](../src/frc_rebuilt/competition_robot.py) | Programmed controllers handle aiming, feeder interlocks, folding, traffic and recovery. The [contact model](../src/frc_rebuilt/rl/match_contacts.py) distinguishes compliant FUEL contacts from the stiffer roller contacts. The HUB sensor and per-robot ownership history determine scoring. |

The [inference bundle](https://github.com/nickjizheng/FRC-REBUILT-Reinforcement-Learning/releases/download/v1.1.0/stage-e-models.npz) contains the collector,
navigator, solo controller and final team network used for the alliance
run. The [manifest](../results/stage_e/models.json) records the source
hashes and runtime settings. The earlier solo record uses a different
checkpoint. The release omits private training traces and optimizer state.

## Verify the recordings

From the repository root, run the following with Python 3.11 and NumPy.
The built-in check hashes all three compact videos, matches individual HUB
events to the credited robots, checks every alliance score sample and
reconciles the solo volleys against the original counters.

```bash
python scripts/rl/verify_stage_e.py
```

For a deeper check, install the [CPU dependencies](CPU_REPRO.md) and use
the GitHub CLI or download the three `stage-e-*` files from the
[release](https://github.com/nickjizheng/FRC-REBUILT-Reinforcement-Learning/releases/tag/v1.1.0) to `artifacts/stage-e/`.

```bash
gh release download v1.1.0 -R nickjizheng/FRC-REBUILT-Reinforcement-Learning -p "stage-e-*" -D artifacts/stage-e
python scripts/rl/verify_stage_e.py --replay artifacts/stage-e/stage-e-729-replay.zip --rgbd artifacts/stage-e/stage-e-rgbd.zip
python scripts/rl/stage_e.py check --models artifacts/stage-e/stage-e-models.npz
```

The extended check loads all 504 FUEL tracks and recomputes the five
map channels from the sample RGB-D views. The model check verifies the
bundle hash, loads all four state dictionaries and runs the visual and
team networks on a CPU.

## Run a new match

Use the [field importer](FIELD.md#rebuilding-the-local-cache) first. Then
switch to a Python 3.11 environment with NVIDIA Isaac Sim 5.1, CUDA-enabled
PyTorch 2.7, NumPy, Pillow and imageio-ffmpeg. Review and accept NVIDIA’s
license before starting Isaac. Use a fresh checkout or preserve any
previously exported template before running the export command.

```powershell
$env:FRC_FIELD = "official"
python scripts/rl/export_env_template.py --max-fuel 504 --out assets/rl/env_template_contact_v8.usd
python scripts/rl/stage_e.py play --models artifacts/stage-e/stage-e-models.npz --seed 10346 --out runs/stage-e-demo
```

The [launcher](../scripts/rl/stage_e.py) checks the field template, applies
the v15 contact settings and runs a headless match with frozen weights.
It only reads the model and [deployment settings](../examples/stage_e/).
It records a new score from live HUB events. Use a new output directory
each time. Its sibling `-audit` directory holds the physical capture.

### Render the recorded match

To render the exact recorded positions at their original 10 Hz sampling rate,
use the same Isaac environment and template. For the 30 fps edition, download
the [1080p video](https://github.com/nickjizheng/FRC-REBUILT-Reinforcement-Learning/releases/download/v1.1.0/FRC-729-1080p30.mp4).

```powershell
python scripts/rl/verify_stage_e.py --replay artifacts/stage-e/stage-e-729-replay.zip --render runs/replay729
python scripts/rl/stage_e_views.py --archive runs/replay729/team-audit/full_physics/seed_10346_qnje7wps.npy --out runs/views729 --robot 1 --ticks 282
python scripts/rl/stage_e_views.py --archive runs/replay729/team-audit/full_physics/seed_10346_qnje7wps.npy --video runs/robot-1-vision.mp4 --robot 1
```

The first command writes a field video and verification report to
`runs/replay729/video/`. The second renders the four camera views and fused
grid from the selected frame. The third writes the complete camera and map
video at 10 Hz. Graphics settings and drivers can change
individual pixels. Use the supplied RGB-D sample for a numerical comparison.
