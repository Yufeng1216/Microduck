# 07 · Evaluation: clip-by-clip scores, GIFs, robustness, sim2sim

**English** · [简体中文](07_evaluation.zh-CN.md)

This chapter scores the trained PPO policy under fixed rules (§1–§2), renders what it does as GIFs (§3), checks whether it still works when conditions get worse (§4), and finally runs it in another simulator (§5).
Before: [chapter 4](04_tracking_task.md) (task and metrics), [chapter 6](06_training.md) (training).

## 1. Rules:

| Item | How |
|---|---|
| Environment | mjlab 1.6 + ported BAM, the task's play mode: no pushes, no random start states, no observation noise |
| Ducks | the startup domain randomization (foot friction, center of mass, encoder bias, battery voltage) is drawn once with a **fixed random seed** -> any other policy evaluated later faces the same 84 ducks |
| Exam | all 21 clips of the library, 4 ducks each, **starting at the clip's first frame** and running to its last (12 s) |
| Fall | the task's "body too low" or "body tilted too much" counts as a fall: that run fails, and its errors are averaged only up to the fall |

| Metric | Meaning |
|---|---|
| success | share of runs with no fall in 12 s |
| survival | mean seconds before falling (12 s if it never fell) |
| body-part error | how far the 9 tracked body parts are from the reference (mm) |
| joint error | how far the 14 joint angles are from the reference (rad) |
| root error | how far the body is from the reference in the world (m): grows if it doesn't keep up |

PS: errors stop counting at the fall, so a policy that falls quickly can show small errors -> when comparing policies, look at **success and survival first**, then errors.

```bash
bash scripts/evaluate.sh          # scores the newest run's last checkpoint by default -> results/ppo.json
```

## 2. Results:

`model_29999.pt` (30,000 iterations):

| Metric | Result |
|---|---|
| **Success** | **100%** (84/84) |
| Mean survival | 12.0 s |
| Body-part error | **4.3 mm** |
| Joint error | 0.16 rad |
| Root error | 2.5 cm |

Per motion:

| Motion | Success | Body-part error | Joint error | Root error |
|---|---|---|---|---|
| standing | 100% | 1.4 mm | 0.08–0.10 rad | 0.3 cm |
| forward (fast/slow) | 100% | 4.4–5.9 mm | 0.13–0.26 rad | 2.8–3.4 cm |
| backward (fast/slow) | 100% | 4.4–5.3 mm | 0.17–0.19 rad | 2.5–4.0 cm |
| sideways | 100% | 4.0–4.2 mm | 0.16–0.18 rad | 2.3–3.0 cm |
| turning in place | 100% | 3.0–4.2 mm | 0.13–0.17 rad | 1.1–2.2 cm |
| turning while walking | 100% | 4.8–5.4 mm | 0.14–0.17 rad | 2.5–3.6 cm |

None of the 21 clips fell. Standing, the body parts are only 1.4 mm off; walking 4–6 mm, about 4% of the duck's height.
The root error builds up to 2–4 cm over 12 s: a little off at every step adds up to a few centimetres of drift, but it keeps following the reference.

PS: the evaluation error (4.3 mm) is below the end-of-training log (9.7 mm) because the evaluation has no pushes or random starts.

## 3. What the policy does (GIFs):

The two rows of GIFs on the README front page are made here. The rows come from different places:

| | Where it comes from |
|---|---|
| Top: reference | the poses stored in the motion library, set frame by frame with no physics: the "answer key" |
| Bottom: PPO policy | the policy driving the 14 servos itself, in the physics simulation with BAM servos |

```bash
bash scripts/render_policy.sh
```

The script does two things:

1). Runs the §1 rules with only 1 duck per clip, and saves body position, orientation and the 14 joint angles at every step as a `.npz` in the motion-library format (in `~/projects/microduck_ws/data/rollouts/`).
2). Draws it with `render_motion.py`, the same script that draws the reference motions -> both rows have exactly the same camera and playback speed and can be compared directly.

PS: with 1 duck per clip, the ducks drawn at startup (friction, battery, ...) are not the same as §2's 84, so the GIFs are not a recording of the §2 scoring run; they are another run under the same rules (none of the 4 clips fell).

## 4. Robustness: does it still work when conditions get worse:

Why test this: on the real robot conditions never match the simulation: someone bumps it, the floor is slippery, the battery is low, commands arrive late.
Training used domain randomization (chapter 4 §2.2): each duck gets a random value for these conditions, so the policy learns to handle a range.
This section checks two things: does it still work at the **edge** of that range, and how far **past** the range does it start to fall?

Method: change one thing at a time; everything else is exactly as in §1 (21 clips × 4 ducks, fixed random seed). 12 conditions in all.

The 4 disturbances, and what they mean on the real robot:

| Disturbance | On the real robot |
|---|---|
| pushes | someone bumps it: every 1–3 s the body gets a velocity in a random direction, up to 0.2 m/s in training |
| foot friction | how slippery the floor is; smaller is more slippery |
| battery voltage | full or nearly empty battery. When the servos work hard the voltage drops a little more (sag). Lower voltage means weaker servos |
| command delay | time between the policy computing a command and the servo starting to execute it (1 physics step = 5 ms; training uses 3–6 steps = 15–30 ms) |

Results (the first row is the normal §2 evaluation, for comparison):

| Disturbance | Tested | Success | Body error | Joint error | Root error |
|---|---|---|---|---|---|
| none | | **100%** | 4.3 mm | 0.16 rad | 2.5 cm |
| pushes | as in training (up to 0.2 m/s) | **100%** | 4.9 mm | 0.19 rad | 2.7 cm |
|  | 2× training (0.4 m/s) | 82% | 6.6 mm | 0.30 rad | 5.1 cm |
|  | 3× training (0.6 m/s) | 33% | 8.0 mm | 0.39 rad | 6.3 cm |
| foot friction | 0.7 (training low end) | **100%** | 4.3 mm | 0.16 rad | 2.5 cm |
|  | 1.3 (training high end) | **100%** | 4.4 mm | 0.16 rad | 2.6 cm |
|  | 0.4 (more slippery than in training) | **100%** | 4.5 mm | 0.17 rad | 3.7 cm |
| battery voltage | 6.5 V, maximum sag (weakest case in training) | **100%** | 4.5 mm | 0.20 rad | 2.6 cm |
|  | 8.2 V, no sag (strongest case in training) | **100%** | 4.4 mm | 0.15 rad | 2.7 cm |
| command delay | 30 ms (training high end) | **100%** | 4.3 mm | 0.16 rad | 3.0 cm |
|  | 45 ms | **100%** | 4.9 mm | 0.19 rad | 4.8 cm |
|  | 60 ms (2× the training maximum) | 68% | 8.8 mm | 0.45 rad | 7.2 cm |

Takeaways:

- **Everything inside the training ranges is handled**: all 4 disturbances at the edge of their range give 100%, with almost the same errors.
- **Pushes hurt most**: at 2× the training push it starts falling; at 3× fewer than half make it.
- **Delay has some margin**: 50% longer than in training (45 ms) causes no falls, only more drift; twice as long (60 ms) and it starts falling.
- **Friction and battery barely matter**: even a floor more slippery than in training causes no falls.

PS: pushes have a random direction and timing, so the push rows are sensitive to the random numbers: after §5 fixed a small bug in `evaluate.py` and everything was re-run, 2× went from 85% to 82%, 3× from 39% to 33%, the 60 ms delay from 69% to 68%. Rows without pushes moved by at most 0.1 mm. The conclusions hold, but read these percentages as ± a few points.

```bash
bash scripts/robustness.sh        # the 12 conditions above -> results/robustness.json
```

## 5. Sim2sim: does it still work in another simulator:

What is sim2sim: training and the evaluation above use the same simulator (mjlab 1.6's MuJoCo Warp + our ported BAM). A policy may "exploit" that simulator: learn things that only hold in it.
-> So we run the trained policy unchanged in **another simulator**; if it still works, it learned the motion itself. This is also the last step before a real robot: deployment uses the ONNX file on a CPU.

| | GPU (training and evaluation) | CPU (sim2sim) |
|---|---|---|
| Simulator | MuJoCo Warp 4.0 (GPU, thousands of ducks at once) | standard MuJoCo 3.10 (CPU, one duck at a time) |
| Servo model | our BAM port to mjlab 1.6 | the **original** BAM package (`bam.mujoco`, as in microduck_rl's official CPU inference script) |
| Policy | PyTorch checkpoint | the **ONNX** file exported during training |

Method:

1). On the GPU, run once under fixed conditions (1 duck per clip) and record every step's state, the observation the policy saw, its action, and the errors. The conditions are the middle of each training range, nothing random: battery 7.35 V, sag gain 0.1, command delay 20 ms, foot friction 1.0.
2). **Check**: write the GPU-recorded states into the CPU MuJoCo as they are, compute the observation and errors with the CPU code, and compare term by term. No physics involved yet, so they should be identical; any difference means the CPU code is wrong.
3). **Run**: closed loop on the CPU: the observation comes from the CPU's own simulation, the action from ONNX, every clip from its first frame to its end, same rules as §1.

Check results (the largest difference over all 21 clips and all steps):

| Compared | Largest difference |
|---|---|
| the 8 observation terms (reference, relative pose of the reference body, IMU, joint angles/velocities, last action) | ≤ 4.2e-7 |
| ONNX vs PyTorch action | 6.6e-7 |
| the 4 error metrics | ≤ 5.4e-7 |

All at float32 precision -> the CPU side computes the same thing as mjlab.

PS: this step also found a small bug in `evaluate.py`: the step-0 observation was computed **before** the ducks were moved to the first frame of their clips. After the fix §2 and §4 were re-run with unchanged results (it only affected the first of 599 steps). Code details: [code walkthrough](code_walkthrough.md) §14.

Run results:

| | Success | Body-part error | Joint error | Root error |
|---|---|---|---|---|
| GPU (mjlab, MuJoCo Warp, ported BAM) | 100% | 4.20 mm | 0.150 rad | 2.35 cm |
| **CPU (standard MuJoCo, original BAM, ONNX)** | **100%** | **4.48 mm** | 0.162 rad | 2.49 cm |

- **None of the 21 clips fell**: with a different simulator, a different BAM implementation and a different inference runtime, the policy still does the motions.
- The error grows by only about 0.3 mm (7%). Clip by clip the CPU is 0–0.7 mm above the GPU, with no clip much worse.
- That 0.3 mm comes from the two simulators themselves (solver implementation, float32 vs float64, two codebases of BAM), not from a wrong observation (the check rules that out).

```bash
bash scripts/sim2sim.sh            # GPU recording -> check -> CPU closed loop -> results/sim2sim.json
bash scripts/sim2sim.sh check      # or a single step: gpu / check / run
```

## 6. Files:

| File | Purpose |
|---|---|
| `scripts/evaluate.py` | scores one policy: clip by clip, fixed seed, success/survival/errors, writes JSON |
| `scripts/evaluate.sh` | finds the newest run's last checkpoint and scores it |
| `results/ppo.json` | the §2 results, with per-clip detail |
| `scripts/render_policy.sh` / `.py` | record the policy's own runs and render them as `assets/ppo_*.gif` (§3) |
| `scripts/robustness.sh` / `.py` | the robustness check, written to `results/robustness.json` (§4) |
| `scripts/sim2sim.sh`, `sim2sim_gpu.py`, `sim2sim.py` | sim2sim: GPU recording, check, CPU closed loop -> `results/sim2sim.json` (§5) |
