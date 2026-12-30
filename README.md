# FRC REBUILT Reinforcement Learning

[![CPU regression tests](https://github.com/nickjizheng/FRC-REBUILT-Reinforcement-Learning/actions/workflows/cpu-tests.yml/badge.svg)](https://github.com/nickjizheng/FRC-REBUILT-Reinforcement-Learning/actions/workflows/cpu-tests.yml)
[![Stage E release](https://img.shields.io/badge/Stage_E-v1.1.0-147e82)](https://github.com/nickjizheng/FRC-REBUILT-Reinforcement-Learning/releases/tag/v1.1.0)
[![Isaac Sim 5.1](https://img.shields.io/badge/Isaac_Sim-5.1-426725)](docs/FIELD.md)

I trained **3 robots via reinforcement learning (RL) in NVIDIA Isaac Sim** to
score **729 FUEL autonomously** in an unopposed match, breaking the project’s
simulation record.

That’s **17 more** than the world champions’ **[712 FUEL](https://frc-events.firstinspires.org/2026/CMPTX/playoffs/16)**
in the deciding match of the **2026 FRC Championship finals in Houston**.
The champions faced another alliance, with human drivers taking over after
AUTO.

[How the policy works](docs/STAGE_E.md) · [Models and videos](https://github.com/nickjizheng/FRC-REBUILT-Reinforcement-Learning/releases/tag/v1.1.0) · [Verify the scores](docs/STAGE_E.md#verify-the-recordings)

<a id="stage-e--full-matches"></a>

## Stage E · Three robots · 729 FUEL

[![Three robots shoot together at the blue HUB. Open the full 729 FUEL match.](docs/media/stage-e/volley.webp)](https://raw.githubusercontent.com/nickjizheng/FRC-REBUILT-Reinforcement-Learning/main/docs/media/stage-e/FRC-729.mp4)

**[Full match · 2:43](https://raw.githubusercontent.com/nickjizheng/FRC-REBUILT-Reinforcement-Learning/main/docs/media/stage-e/FRC-729.mp4)** · [1080p at 30 fps](https://github.com/nickjizheng/FRC-REBUILT-Reinforcement-Learning/releases/download/v1.1.0/FRC-729-1080p30.mp4) · [Recorded trajectories](https://github.com/nickjizheng/FRC-REBUILT-Reinforcement-Learning/releases/download/v1.1.0/stage-e-729-replay.zip)

The difference came from the opening. The simulated alliance scored **199
in AUTO** and **530 in TELEOP**. In Houston, the champions scored **177**
and **535**. [Compare the two matches](docs/STAGE_E.md#the-houston-final).

## Single robot · 282 FUEL

[![The solo robot scores at the blue HUB in Isaac Sim. Open the full 3D route rerun.](docs/media/stage-e/solo-field.webp)](https://raw.githubusercontent.com/nickjizheng/FRC-REBUILT-Reinforcement-Learning/main/docs/media/stage-e/FRC-282.mp4)

**[Full 3D rerun · 2:40](https://raw.githubusercontent.com/nickjizheng/FRC-REBUILT-Reinforcement-Learning/main/docs/media/stage-e/FRC-282.mp4)** · [1080p at 30 fps](https://github.com/nickjizheng/FRC-REBUILT-Reinforcement-Learning/releases/download/v1.1.0/FRC-282-1080p30.mp4) · [Four-camera edition](https://github.com/nickjizheng/FRC-REBUILT-Reinforcement-Learning/releases/download/v1.1.0/FRC-282-route-rerun.mp4) · [Original telemetry](https://raw.githubusercontent.com/nickjizheng/FRC-REBUILT-Reinforcement-Learning/main/docs/media/stage-e/FRC-282-telemetry.mp4)

The solo policy scored **282 FUEL in six trips**. The original log kept
the entire route but only the final four seconds of individual FUEL motion.
The 3D video follows that route in PhysX with steering corrections and a
feeder targeting the recorded total. [See the original counters and the rerun details](docs/STAGE_E.md#the-solo-match).

## What the robot sees

[![Four onboard cameras and their fused map move together as robot 1 collects FUEL. Open the full vision replay.](docs/media/stage-e/vision.webp)](https://github.com/nickjizheng/FRC-REBUILT-Reinforcement-Learning/releases/download/v1.1.0/FRC-729-robot-1-vision.mp4)

**[Full camera and map replay · 2:43](https://github.com/nickjizheng/FRC-REBUILT-Reinforcement-Learning/releases/download/v1.1.0/FRC-729-robot-1-vision.mp4)** · [Inspect a single frame](docs/media/stage-e/perception.png) · [Download the RGB-D sample](https://github.com/nickjizheng/FRC-REBUILT-Reinforcement-Learning/releases/download/v1.1.0/stage-e-rgbd.zip)

At **0:28.2** in the alliance video, the front camera sees a pile of FUEL
and the right camera sees both teammates. The map combines all four views
into an **8 × 8 m** grid. The arrow points forward. A visibility mask lets
the policy distinguish bare carpet from places it cannot see.

I re-rendered the cameras at the recorded poses and rebuilt the map from
depth at 10 Hz. The video shows the RGB channels of each observation.
The policy also uses height, visibility and [spatial memory](docs/STAGE_E.md#four-cameras-one-local-map).

## How the alliance plays

- **AUTO** uses a planned 20-second opening. The two outside robots take the
  TRENCHES while the center robot crosses a BUMP. The same 504 FUEL stay in
  play through the three-second pause.
- **TELEOP** runs a shared policy trained with proximal policy optimization
  (PPO). Each robot keeps its own spatial memory. The team policy adjusts
  steering and decides when to leave a pile, ferry FUEL or receive a pass.
- **Mechanisms and scoring** use rule-based aiming, feeder timing and traffic
  guards. PhysX resolves contacts. HUB sensor events determine the count,
  and scored FUEL can return to the field.

[![Cumulative HUB entries for the full match, including a 181 FUEL burst early in the second shift.](docs/media/stage-e/scoring.png)](docs/STAGE_E.md#the-alliance-match)

Between **1:00.6** and **1:04.7**, the alliance scores 181 FUEL, taking the
total from 199 to 380. The [10 Hz score trace](results/stage_e/replay_729.csv) shows how each
robot contributes to that burst.

## Earlier work · Stages A–D

After the 2026 New York Regional, I wanted to see how much of driving an FRC
robot a policy could learn from experience. I built a field in NVIDIA Isaac Sim,
trained a robot to find and score FUEL, then put three robots on the same field
to see how they would share it.

The first system used three RGB cameras and a DrQ-v2 learner. It progressed
from collecting one pile to playing a full match on a 456-FUEL field.
Its single-robot high was **218 FUEL** under that earlier setup.

[Technical report](docs/TECHNICAL_REPORT.md) · [Experiment results](docs/EXPERIMENT_RESULTS.md) · [Checkpoint manifest](models/SELECTED_MODELS.tsv)

<details>
<summary><strong>Watch the early demos and inspect the Stage A–D evaluation data</strong></summary>

![FRC REBUILT field and competition robot running in NVIDIA Isaac Sim](docs/images/rebuilt-isaac-sim.jpg)

<a id="demo"></a>
## Demo — Stage D

https://github.com/user-attachments/assets/69a35520-672f-4d08-850a-ad8007041e9d

[Reproduction guide](docs/VIDEO_RENDER_WORKFLOW.md) ·
[Public provenance](docs/media/score201-public-provenance.json)

## Training progression

These short artifacts show how the task grew. Scores are not compared across
stages because duration, FUEL count, reset distribution, and learning objective
change with each contract.

**Early physics prototype** — primitive geometry used to validate contact,
motion, and camera observations before the detailed field; not learned-policy
evidence.

https://github.com/user-attachments/assets/9df55a7a-1672-49b1-ac67-1ba2833dac5c

**Stage A: visual acquisition** — matched 20-second, 32-FUEL replay. The frozen
checkpoint collected 17 FUEL on the selected shared reset key while the random
controller collected 0.

https://github.com/user-attachments/assets/8a15cf43-cda3-4fb2-8d54-3046949b891c

**Stage B: acquisition to scoring** — all 360 recorded rows from a historical
36-second, 96-FUEL diagnostic, presented as a top-down telemetry animation. The
selected episode collected and scored 32; this is process evidence, not a
formal Stage-B promotion claim or camera footage.

https://github.com/user-attachments/assets/b28d9601-418a-41a4-bf05-9f8be3c2eb3a

**Stage C: repeated cycles** — selected excerpts from an authentic exploratory
curriculum episode with three actor cameras and live phase telemetry. The
episode scored 90 and completed two cycles; it is not a fixed deterministic
benchmark.

https://github.com/user-attachments/assets/cd39028a-a5e0-45e3-8ba9-984948426925

## Technical report: Stage A–D experiment

**[Read the complete Stage A–D technical report →](docs/TECHNICAL_REPORT.md)**

[Concise results index](docs/EXPERIMENT_RESULTS.md) · [Machine-readable results](results/stage_abcd_experiment_results.json)

Results are grouped into four curriculum stages rather than treating every
score as one continuous metric. Each published evidence block uses a frozen
contract, but Stage C contains separate 90- and 120-second contracts that must
not be pooled.

![Stage A–D curriculum contracts](docs/figures/curriculum-contracts.svg)

| Stage | Frozen contract | Evidence | Headline result |
|---|---:|---|---|
| **A — basic collection** | 20 s, 32 FUEL | Fixed 6-episode diagnostic | Checkpoint collected **16.50 ± 2.59** FUEL versus **4.83 ± 5.23** for the random baseline. Scoring remained sparse: five of six checkpoint episodes scored zero. |
| **B — vectorized transition** | 36 s, 96 FUEL | Resume/training smoke run | **2,450 transitions**, **1,452 updates**, and **6.636 transitions/s** across six episodes. This validates the training pipeline, not fixed-policy performance. |
| **C — deterministic autonomy** | 90/120 s, 200 FUEL | Fixed deterministic blocks | The 90-second champion scored **41.50 ± 16.32** (`n=8`); the 120-second v2 block reached **68.80 ± 10.32** (`n=10`); the four-seed bank averaged **80.33 ± 6.35** across 6 healthy horizons of 8 total (all-row mean **77.25 ± 8.92**). |
| **D — full-match retention** | 160 s, 456 FUEL | Exact matched-seed paired evaluations | FSG8 had a **+20.41** higher observed paired mean than its source on the fixed block; FSG9 was **+9.20** over FSG8; FSG10 checkpoint 3270 was **−11.34** below FSG9 and was rejected. |

Values shown as mean ± spread use the sample standard deviation.

![Stage A fixed diagnostic](docs/figures/stage-a-diagnostic.svg)

![Stage C deterministic checkpoint results](docs/figures/stage-c-deterministic.svg)

### Stage-D checkpoint decisions

| Comparison | Common healthy pairs | Paired candidate mean | Paired baseline mean | Paired delta | Decision |
|---|---:|---:|---:|---:|---|
| FSG8 v3215 vs source v3185 | 44 | 121.16 | 100.75 | **+20.41** | Promoted |
| FSG9 v3230 vs FSG8 v3215 | 46 | 122.78 | 113.59 | **+9.20** | Promoted |
| FSG10 v3270 vs FSG9 v3230 | 41 | 117.73 | 129.07 | **−11.34** | Rejected |

![Stage-D paired score differences](docs/figures/stage-d-paired-deltas.svg)

Each Stage-D comparison requested 64 rows per model. Means use common healthy
keys and retain healthy zero-score episodes; full health counts are reported in
the technical report.

Raw scores are not directly comparable across Stages A–D because the contracts
change. The Stage-D confidence intervals cross zero, so promotion decisions are
evidence-based engineering gates rather than claims of statistical
significance. Stage B currently has smoke evidence only, independent
learner-seed replication has not yet been performed, and no simulation-to-real
validation is claimed.

Additional figures: [Stage A diagnostic](docs/figures/stage-a-diagnostic.svg) ·
[Stage A learning](docs/figures/stage-a-learning.svg) ·
[Stage C deterministic results](docs/figures/stage-c-deterministic.svg) ·
[Stage C checkpoint progression](docs/figures/stage-c-matched-progression.svg) ·
[Stage D evaluation health](docs/figures/stage-d-health.svg) ·
[Vectorized throughput](docs/figures/vectorized-throughput.svg)

</details>

## What is included

- A full-physics Isaac Sim field with both HUBS, BUMPS, TRENCHES, towers,
  sources, walls, AprilTag plates, dynamic FUEL, lighting, and scoring rules.
- A detailed swerve-drive robot with intake, hopper, feeder, turret, flywheel,
  compact/extended geometry, collision proxies, and calibrated shooting.
- Interactive manual operation with intake, shooting, ferrying, emergency stop,
  and live intake/shooter/navigation camera views.
- Camera-based PPO for spatial collection and alliance play, plus vectorized
  environments and distributed GPU collectors for the earlier DrQ-v2 policy.
- Full-match curricula, deterministic checkpoint evaluation, immutable
  checkpoint promotion, teacher-bank curation, and training dashboards.
- CPU-focused regression tests for policy, replay, distributed transport,
  curriculum, checkpoint custody, evaluation, and safety contracts.

## Quick start

Use the [Stage E guide](docs/STAGE_E.md#run-a-new-match) for the three-robot
policy and the [field setup](docs/FIELD.md) to import FIRST’s welded layout.
You can [verify the recordings](docs/STAGE_E.md#verify-the-recordings) on a CPU.

### Manual simulator

Local development prerequisites

- Windows 11
- NVIDIA Isaac Sim 5.1
- Isaac Lab
- Python 3.11 and a CUDA-enabled PyTorch build

After reviewing and accepting the NVIDIA license, run the simulator in the
Isaac environment. The example uses the development machine’s Python path.

```powershell
$env:OMNI_KIT_ACCEPT_EULA='YES'
& C:\il\venv\Scripts\python.exe .\run_sim.py --max-fuel 504
```

If you have compiled `tools/LaunchSimulator.cs` for the development machine
layout, you can also double-click the resulting `LaunchSimulator.exe` from the
repository root.

### Controls

- `W/S`: field-forward/back
- `A/D`: field-left/right
- left/right arrows: rotate
- `I`: intake
- `N`: compact/extend
- hold `SPACE`: aim and shoot into the blue HUB
- hold `F`: ferry toward the alliance zone
- `E`: emergency stop

## Training and evaluation

The [Stage E guide](docs/STAGE_E.md#training-and-control) explains how the
spatial policy, return navigator and team policy work together. Start with
[spatial PPO](scripts/rl/train_spatial.py), [shared-field training](scripts/rl/train_team.py)
or the [inference launcher](scripts/rl/stage_e.py).

<details>
<summary><strong>Earlier DrQ-v2 training and checkpoint workflow</strong></summary>

The earlier Foundation workflow uses one learner with distributed camera
collectors, a critic warm-up, interval-controlled actor updates and balanced
sampling from the opening, live play and endgame. It evaluates frozen
checkpoints for 160 seconds and records their hashes.

See [server setup](README_SERVER.md) for Linux GPU training.

```bash
# Train a local DrQ-v2 baseline
python scripts/rl/train_drqv2.py --stage B --num-envs 2 --minutes 120 \
  --out runs/drqv2_stageB

# Evaluate an immutable checkpoint
python scripts/rl/eval_checkpoint.py \
  --checkpoint /path/to/checkpoint.pt \
  --episodes 12 --episode-len-s 160 \
  --out runs/eval_checkpoint.json

# Open the local training dashboard
python scripts/rl/training_dashboard.py
```

</details>

## Verification

Use Python 3.11 and the [CPU test dependencies](docs/CPU_REPRO.md).

```powershell
python scripts/rl/verify_stage_e.py
python -m pytest -q
```

The test suite runs on a CPU. The optional simulator checks below require
Isaac Sim 5.1 and an NVIDIA GPU.

```powershell
& C:\il\venv\Scripts\python.exe tools\validate_competition_robot.py
& C:\il\venv\Scripts\python.exe tools\validate_robot_drive_intake.py
& C:\il\venv\Scripts\python.exe tools\validate_robot_trench_mode.py
& C:\il\venv\Scripts\python.exe tools\validate_hub.py
```

## Repository layout

| Path | Purpose |
|---|---|
| `src/frc_rebuilt/` | Field, rules, robot controller, and RL implementation |
| `scripts/rl/` | Training, evaluation, curation, launch, and monitoring tools |
| `tests/` | CPU and integration regression tests |
| `tools/` | Asset, geometry, and simulator validation utilities |
| `docs/` | Architecture, rules, audits, and runbooks |
| `assets/` | Runtime field and robot assets |
| `examples/stage_e/` | Opening route and deployment settings |
| `results/stage_e/` | Score events, time series and model provenance |
| `results/` | Sanitized experiment summaries |

## License and third-party material

Original project-authored source code and documentation are available under the
[MIT License](LICENSE). Extracted simulator interoperability data, supplied/vendor
CAD, derived meshes, documentation captures, trademarks, and separately
licensed dependencies are not relicensed under MIT. Review
[`THIRD_PARTY_NOTICES.md`](THIRD_PARTY_NOTICES.md) before redistributing assets.
