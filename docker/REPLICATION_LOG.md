---
venue: IROS
year: 2024
repo: continual-dr__continual-dr
url: https://github.com/continual-dr/continual-dr
commit: "6558466"
paper: Continual Domain Randomization
languages: Python
ros: none
upstream_docker: docker/Dockerfile (not built; CUDA image with --privileged and --network host, replaced by an evaluation-only image)
replication_files: docker/Dockerfile.demo, docker/Dockerfile.demo.dockerignore, docker/demo/
base_image: python:3.7.17-slim-bookworm
gpu_required: "no"
data: bundled (authors' trained policies); simulator VTPRL v0.92cdr fetched at build time from its pinned commit
demo: evaluates the authors' final policies in their Unity simulator on a virtual display and compares with the Sim columns of Tables III and IV
run_command: docker build -f docker/Dockerfile.demo -t osrr/continual-dr__continual-dr:demo . && docker run --init --rm --network none osrr/continual-dr__continual-dr:demo
result: success
result_detail: "all 120 final policies (80 reacher, 40 grasper): 16 of 16 rows of the Sim columns inside the tolerance, ordering as in the paper; e.g. CDR-O NLT -128.82 +- 4.88 (paper -128.82 +- 4.88), grasp success 0.80 (paper 0.78); real robot not testable"
fixes: submodules fetched in the image; CPU-only torch and only the packages needed for evaluation; Xvfb with software rendering instead of the host display; no privileged mode or host network
image_size: 1.91 GB
build_minutes: 3
work_minutes: 264
date: "2026-12-27"
---

## Summary

The paper trains PPO policies under one randomization at a time (torque T, latency L, noise N) with continual
learning (EWC: CDR-λ; online EWC: CDR-Oλ), and compares with Ideal, Randomized and Finetuning. The repository has
the trained policies. We did no training. We ran all final policies in the authors' simulator, in the setting of
their `evaluate_model.py`, and obtained the simulation columns of Tables III and IV. For six of the eight reacher
rows the mean and the standard deviation are equal to the paper to two decimals.

## Repository

- `scripts/`: environments, simulator interface (gRPC), PPO with EWC, training and evaluation scripts.
- `experiments/`: policies. Submodules: VTPRL (`6a0e7bb`, BSD-3 licence, no acceptance or registration) and
  Stable-Baselines3 (`6b8905a`).
- Model folders: NJ = joints, STa = joint angles in the state, RT/RN/RL = torque/noise/latency randomized in that
  stage, S = seed, PM1 = continued from another model.
- `PM0--000`, `PM1--000`, `--001`... are not duplicates: `load_model_file_name` in `config.json` shows that each
  one continues the one before. Final model: `PM1--002` (reacher, 4 x 1M steps), `PM1--003` (grasper, 5 x 2M steps).
  The sequences end in RT1 for NLT and in RN1 for TLN.
- 10 seeds per method for the reacher and 5 for the grasper, as in the paper.

## Steps

1. The paper evaluates in simulation only without randomization; the other columns are from a real KUKA. So the
   targets are the "Sim" columns. The criterion was written before the first simulator run: 0.5 paper standard
   deviations or 1.5 (reacher) / 2.0 (grasper) for the reward, 0.01 for distance, 0.10 for grasp success, 0.01 /
   0.02 for continuity cost, and the ordering between methods.
2. Evaluation image with Python 3.7, torch 1.10.2 (CPU) and the upstream pins. It built at the first try; the first run failed on a name clash in our recorder (fixed).
3. `record_rollout.py` runs the authors' environment, model loader and `calculate_mean_reward`, and records the raw
   simulator answers. `metrics.py` computes reward, distance, continuity cost and grasp success from that record.
   Our reward and the authors' are equal to three decimals for all 120 policies.
4. Each policy ran in a fresh simulator: 50 environments, seed 17, same start and target. No policy was left out.
   The set was estimated at 4.7 h and took 3 h 40 min on 2 CPU cores, in containers of less than 60 min.
5. The first complete table printed `RESULT: FAIL` with 16 of 16 rows inside the tolerance. The cause was our own
   sanity check for the short demo (every reacher policy within 0.15 m), which two CDR-λ policies (run8, 0.20 and 0.18 m) do not meet.
   It was not part of the written criterion. With `--set all` the script now applies the written criterion. The
   recordings were not changed or repeated. The standard deviation was also changed to the sample form (n-1),
   which is the one that agrees with the paper.

## Result

```
reacher      n             reward             paper  distance/paper   contin./paper  ok
CDR-NLT     10   -140.59 +- 15.21  -140.59 +-15.21    0.064/0.06     0.000/0.00  yes
CDR-TLN     10   -140.27 +- 15.17  -140.37 +-15.15    0.060/0.06     0.001/0.00  yes
CDRO-NLT    10   -128.82 +-  4.88  -128.82 +- 4.88    0.019/0.02     0.001/0.00  yes
CDRO-TLN    10   -130.97 +-  4.26  -130.97 +- 4.26    0.028/0.03     0.001/0.00  yes
FT-NLT      10   -119.57 +-  0.29  -119.57 +- 0.29    0.001/0.00     0.005/0.01  yes
FT-TLN      10   -121.86 +-  1.09  -121.86 +- 1.09    0.009/0.01     0.004/0.00  yes
Ideal       10   -119.15 +-  0.14  -119.27 +- 0.38    0.001/0.00     0.009/0.01  yes
Randomized  10   -129.16 +-  1.94  -129.16 +- 1.94    0.017/0.02     0.001/0.00  yes

grasper      n             reward             paper     grasp/paper   contin./paper  ok
CDR-NLT      5    -25.87 +- 15.07   -25.84 +-15.10    0.400/0.40     0.056/0.06  yes
CDR-TLN      5    -27.80 +- 20.28   -27.63 +-20.25    0.400/0.40     0.078/0.08  yes
CDRO-NLT     5    -12.80 +-  6.89   -12.74 +- 6.34    0.800/0.78     0.053/0.05  yes
CDRO-TLN     5    -45.45 +- 31.81   -44.81 +-32.47    0.164/0.23     0.079/0.08  yes
FT-NLT       5    -13.27 +-  6.61   -12.96 +- 5.99    0.596/0.59     0.070/0.07  yes
FT-TLN       5    -42.96 +- 35.86   -42.88 +-35.37    0.348/0.33     0.081/0.08  yes
Ideal        5    -12.02 +-  7.20   -12.43 +- 7.69    0.788/0.77     0.056/0.06  yes
Randomized   5    -28.60 +-  6.13   -28.42 +- 6.00    0.200/0.20     0.044/0.04  yes
rows inside the tolerance: {'reacher': 8, 'grasper': 8}, ordering as in the paper: {'reacher': True, 'grasper': True}
[demo] RESULT: PASS
```

Checks (one policy each, outside the criterion):

| Check | Result |
|---|---|
| Reacher, same policy again; other display size; 1 CPU instead of 2 (299 s instead of 106 s) | all recorded values identical: no dependence on time or load |
| Reacher headless (`-batchmode -nographics`) | reward -133.71 instead of -119.11 |
| Grasper windowed, same policy again (Ideal run1, three times) | reward -19.52, -17.92, -18.05; success 0.92, 0.94, 0.92 |
| Grasper headless | success 0.56 instead of 0.92-0.94 (Ideal run1), 0.50 instead of 1.00 (CDR-Oλ NLT run1) |

The README's advice against headless mode is confirmed. In the headless reacher record the arm is behind by one or
more steps while the joint speed is the same, so some requests seem not to advance the physics.

## How to reproduce

```
git clone -b osrr-replication https://github.com/OpenSourceRoboticsRepos/continual-dr__continual-dr.git
cd continual-dr__continual-dr
docker build -f docker/Dockerfile.demo -t osrr/continual-dr__continual-dr:demo .
docker run --init --rm --network none osrr/continual-dr__continual-dr:demo      # 6 policies, about 10-15 min
mkdir -p out                                                                    # 120 policies, about 4 h
docker run --init --rm --network none --user "$(id -u):$(id -g)" -v "$PWD/out:/out" \
  osrr/continual-dr__continual-dr:demo docker/demo/run_demo.sh --set all --out /out
```
Repeat the last command until no policy is pending (each call stops after about 55 min).

## Limitations / notes

- Not tested: the training, the real robot columns (the sim-to-real claim, which is the main one of the paper),
  the learning curves (Figs. 4 and 5), and Figs. 3 and 6, whose policies are also in the repository.
- All 50 environments have the same start and target. For the reacher they are 50 copies of one episode, so the
  spread in the table is only between seeds. In the grasper some policies differ between environments through contact.
- Grasper numbers rest on 5 seeds, and most seeds either always or never grasp (success 1 or 0).
- Reacher Ideal: -119.15 +- 0.14 against -119.27 +- 0.38; inside the tolerance, but not equal as most other rows are.
- The paper gives an EWC buffer limit of 100; the `config.json` files have 500 (reacher) and 600 (grasper).
- `run_experiment.py` starts the grasper stages from `rl_model_4000000_steps`, and the repository has
  `rl_model_2000000_steps_buff.zip`. This is not an error, see "Test of this branch".

## Reviewer note (2026-12-27)

All 120 recordings are present and distinct. Reacher reward and distance and the grasper's lifting rate were recomputed with separate code from the raw simulator answers, and the grasper reward was averaged from the authors' own function: all agree with the table, and the paper's values were checked against its PDF. `success` stands for the simulation columns only. In the short default demo the single-seed grasper rows are marked `NO` against the five-seed means of the paper; its PASS only means that the reacher reaches its target.

## Test of this branch

Done on 2026-12-27 and 28 on another computer (2 CPU cores, 24 GB, no GPU used). No training was repeated, and the criterion is unchanged.

**Changes to the Docker files.** Only the printed output of `evaluate_policies.py` and its final check for selected rows:
- A row is now compared with the paper only if all seeds of the paper were run (10 or 5). Other rows say `not judged`, not `NO`, and
  have no standard deviation. (The reviewer note describes the earlier output.)
- The `RESULT` line says what was checked. In the default demo this is: all policies ran, and the reacher policies stay within 0.15 m of the target.
- With `--methods`, rows with all seeds are now checked against the tolerance.

**All 120 policies again.**
- Reacher (80 policies, 2 h 13 min): the table is identical to the one above, in every digit. `RESULT: PASS`, 8 of 8 rows.
- Grasper (40 policies, about 40 min): `RESULT: PASS`, 8 of 8 rows. The rows differ a little from the ones above:

```
grasper      n             reward             paper     grasp/paper   contin./paper  ok
CDR-NLT      5    -25.91 +- 15.01   -25.84 +-15.10    0.396/0.40     0.056/0.06  yes
CDR-TLN      5    -27.80 +- 20.28   -27.63 +-20.25    0.400/0.40     0.078/0.08  yes
CDRO-NLT     5    -12.80 +-  6.89   -12.74 +- 6.34    0.800/0.78     0.053/0.05  yes
CDRO-TLN     5    -44.77 +- 32.51   -44.81 +-32.47    0.232/0.23     0.079/0.08  yes
FT-NLT       5    -13.23 +-  6.64   -12.96 +- 5.99    0.600/0.59     0.070/0.07  yes
FT-TLN       5    -42.84 +- 35.96   -42.88 +-35.37    0.360/0.33     0.081/0.08  yes
Ideal        5    -13.06 +-  8.42   -12.43 +- 7.69    0.752/0.77     0.057/0.06  yes
Randomized   5    -28.77 +-  6.28   -28.42 +- 6.00    0.200/0.20     0.044/0.04  yes
```

- So the low grasp success of CDR-O TLN on the first computer (0.164 against 0.23) is variation of the contact between computers: the same
  files give 0.232 here. On this computer four grasper policies that we ran again gave the same values; on the first one, Ideal run1 varied.
- Ideal run1 is the most sensitive one: grasp success 0.78 here, and 0.92 to 0.94 on the first computer.

**The two reacher rows that are not equal to the paper.**
- Ideal: -119.15 +- 0.14 against -119.27 +- 0.38. CDR TLN: -140.27 +- 15.17 against -140.37 +- 15.15.
- An earlier checkpoint does not explain Ideal: the policies after 3M steps (`PM1--001`) give -119.15 +- 0.12.
- If one of the ten seeds had a reward about 1.2 (Ideal) or 1.0 (CDR TLN) lower, mean and standard deviation would both agree. Seed 10 fits in
  both rows (seed 5 also for Ideal). This is arithmetic only; we do not know the cause.

**Headless mode** (`--headless`, one run each):

| Policy | Windowed, here | Headless, here | Headless, first computer |
|---|---|---|---|
| Reacher, Ideal run1: reward | -119.11 | -136.64 | -133.71 |
| Grasper, Ideal run1: grasp success | 0.78 | 0.50 | 0.56 |
| Grasper, CDR-O NLT run1: grasp success | 1.00 | 0.94 | 0.50 |

In the headless reacher record, 25 of the first 200 steps return the same joint angles as the step before, although the joint speed is 0.35 rad/s. In the
windowed record this never happens. So some steps do not advance the physics, and the arm reaches the target later (step 212 instead of 184).

**Source checks.**
- EWC buffer limit: not only `config.json`, also the settings stored inside the policy files have 500 (reacher) and 600 (grasper). The paper says 100.
  `scripts/config.py` has 500 for both tasks.
- `rl_model_4000000_steps`: in a new training `run_experiment.py` first trains the Ideal model for 4M steps in one part and saves exactly this file, as in
  Fig. 5. The released Ideal models were trained in parts of 2M steps, so `PM1--000` is the same point (4M). The remark is withdrawn.
- Simulator: the VTPRL repository has a BSD-3 licence. The Dockerfile downloads it at build time, and this branch contains no part of it.
