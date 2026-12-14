# IONav: Evidence-Guided Decision Coordination for Indoor 3D Aerial Object-Goal Navigation

Chenglong Xu, Xun Yang, Xuejie Yang, and Yuxin Hou

IONav uses successive RGB-D observations to decide when an indoor aerial agent should move closer to a target, turn after a stalled approach, or stop. A depth camera measures the visible surface of an object. IONav uses those measurements to estimate the distance to the reference point that determines whether the agent has arrived.

On the iTHOR **18/4** and **14/8** splits, IONav succeeds on **574/600 (95.67%)** and **530/600 (88.33%)** Unseen tasks, respectively. The [main results](#main-results) and [efficiency benchmarks](#efficiency-benchmarks) come from separate evaluations.

![IONav framework showing the recurrent policy, three decision modules, and feedback from the executed action](docs/figures/ionav_framework.png)

*Figure 2 from the paper. The 3D scene illustrates the task. Online decisions use iTHOR target annotations and RGB-D observations without access to a ground-truth map or reference-point distance.*

## Contents

- [Main results](#main-results)
- [How IONav selects an action](#how-ionav-selects-an-action)
- [Installation](#installation)
- [Data and checkpoints](#data-and-checkpoints)
- [Evaluation](#evaluation)
- [Efficiency benchmarks](#efficiency-benchmarks)
- [Verify archived results](#verify-archived-results)
- [Training and calibration](#training-and-calibration)
- [Evaluation protocol and metrics](#evaluation-protocol-and-metrics)
- [Acknowledgments and licensing](#acknowledgments-and-licensing)

## Main results

Table 4 of the paper compares the released AION-g checkpoints with IONav under the same local evaluation protocol. The split labels give the numbers of Seen and Unseen **target categories**. Each subset contains 600 tasks paired by target, task ID, accepted starting pose, initial height, and action seed. IONav uses adaptation seed 1. Both methods use evaluation seed 1.

| Split | Subset | Method | Successes | SR (%) ↑ | SPL<sub>AION</sub> (%) ↑ | CR (%) ↓ |
|---|---|---|---:|---:|---:|---:|
| 18/4 | Seen | AION-g | 489/600 | 81.50 | 53.78 | 8.20 |
| 18/4 | Seen | **IONav** | **534/600** | **89.00** | **79.88** | **6.50** |
| 18/4 | Unseen | AION-g | 534/600 | 89.00 | 54.58 | 8.82 |
| 18/4 | Unseen | **IONav** | **574/600** | **95.67** | **83.14** | **5.59** |
| 14/8 | Seen | AION-g | 486/600 | 81.00 | 57.42 | 6.27 |
| 14/8 | Seen | **IONav** | **535/600** | **89.17** | **77.44** | **4.81** |
| 14/8 | Unseen | AION-g | 474/600 | 79.00 | 56.21 | 7.30 |
| 14/8 | Unseen | **IONav** | **530/600** | **88.33** | **76.62** | **6.62** |

The paired evaluator uses one action-sampling stream per task. The upstream evaluator uses one per room worker. Section 4.3 reports an unresolved gap between the local AION-g scores and the published aggregates.

- **Unseen performance.** Relative to local AION-g, IONav raises SR by **6.67** and **9.33** percentage points and SPL<sub>AION</sub> by **28.56** and **20.41** points on 18/4 and 14/8. CR falls by **3.23** and **0.68** points.
- **Contribution of the three modules.** With adapted weights and shared inference settings held fixed, enabling TAC, OGR, and RGS together adds 14 and 24 net successes, or **2.33** and **4.00** SR points (Table 5).
- **Endpoint distance.** Earlier stops can satisfy the success conditions while leaving the agent farther from the target. Mean Unseen navigation error increases by 0.308 m and 0.122 m on paired valid endpoints (Figure 4 and Section 4.3).

See [Evaluation protocol and metrics](#evaluation-protocol-and-metrics) for the success conditions and the endpoint-based definition of SPL<sub>AION</sub>.

## How IONav selects an action

Frozen DINOv2 and CLIP encoders provide visual features and patch-to-goal-text similarities. An LSTM actor–critic combines them with target-box geometry, altitude, depth scans, and the previous **executed** action. A soft centering penalty lowers the `Done` logit when the target centroid falls outside the acceptance window or is unavailable. The policy then samples a nominal action.

IONav checks the proposal in the order specified by Algorithm 1.

1. **Temporal Approach Correction (TAC)** uses a 10-feature classifier to check a proposed `Done` against two consecutive observations of the same target. If the target appears too far away and the centering, clearance, and budget checks pass, TAC issues one `Forward`, up to three times per episode. In the next frame, both the lower-quartile box depth and the median tracked depth must drop by at least 0.03 m. Tracking loss or a failed check disables further TAC corrections for that episode.
2. **The shared near-goal rule** combines TAC’s far-target scores from two consecutive valid frame pairs. Stable evidence over at least three frames can replace a left or right turn with `Done` once per episode. The same evidence can veto recovery.
3. **Observation-Gated Recovery (OGR)** checks an unchanged nominal `Forward` after three consecutive forward actions with unchanged RGB fingerprints and stable depth scans. OGR turns toward the side with the most measured clearance, provided clearance is at least 0.75 m, at least four actions remain, and no tie or near-goal veto applies. It allows at most two recovery turns per episode with a six-step cooldown.
4. **Range-Gated Stopping (RGS)** considers only an unchanged nonterminal action. A 14-feature classifier checks stopping eligibility. A regressor uses 13 geometric features from the inner region and outer ring of the target box to estimate reference-point distance. RGS adds `Done` only if the eligibility and depth checks pass, the estimate is nonnegative, and the estimate plus its calibrated margin is at most **1.5 m**.

A corrective `Forward` from TAC bypasses OGR and RGS. When recovery and stopping both qualify for the same nominal `Forward`, the recovery turn takes priority. RGS does not recheck `Done` actions from the policy or the shared rule. All three modules reuse existing observations without another encoder pass.

In the Pillow episode (Figure 10), the distance estimate is 1.464 m. Adding the 0.168 m margin gives 1.632 m, so RGS rejects the early stop. The actual distance at that step was 1.586 m. The agent later succeeds after eight actions.

## Installation

### Requirements

| Component | Reference environment |
|---|---|
| OS | Linux x86_64, glibc 2.35 |
| GPU | NVIDIA RTX 4090, physical GPU 0 |
| Python | 3.10.22 |
| PyTorch / torchvision | 2.5.1+cu124 / 0.20.1+cu124 |
| AI2-THOR | 5.0.0 |
| CloudRendering build | `f0825767cd50d69f666c7f282e54abfe58f1e917` |
| timm | 0.9.16 |
| CLIP package | clip-anytorch 2.6.0 |
| NumPy | 1.26.0 |

Navigation evaluation requires NVIDIA CUDA, Vulkan, and Xvfb. The simulator binaries target Linux x86_64. For archived metric verification and command validation, the reference scripts also support macOS with Python 3.9 or later.

Clone the [IONav repository](https://github.com/sunbeam-kkt/IONav) and unpack the [required assets](#data-and-checkpoints) at its root before running `prepare_assets.py`. Run the following commands in Bash from the repository root on Ubuntu 22.04 with a working NVIDIA driver.

```bash
sudo apt-get update
sudo apt-get install -y python3.10-venv xvfb xauth libvulkan1 vulkan-tools libgl1

bash environment/install_env.sh
source .venv/bin/activate
python reproduce/prepare_assets.py
```

The installer creates `.venv` and installs pinned dependencies from a package index. See `environment/reference_versions.json` for the reference versions and `environment/requirements-full-snapshot.lock` for the full package constraints. Model initialization and simulator execution use local assets.

## Data and checkpoints

The benchmark uses resources from [AION](https://github.com/Zichen-Yan/AION) and [AI2-THOR](https://ai2thor.allenai.org/). The repository retains the `AION/` directory for compatibility with upstream imports and data paths. The paper identifies the [IONav project repository](https://github.com/sunbeam-kkt/IONav) as the release location for the model weights and checkpoints.

**Evaluation requires more than the source checkout.** Obtain the split-specific checkpoints, calibration files, episode manifests, iTHOR data, encoder caches, and simulator build. Extract the complete reproduction archive at the repository root using the layout below.

```text
.
├── AION/                         # Policy, controllers, training, and evaluation
│   └── data/                     # iTHOR offline data and text embeddings
├── weights/
│   ├── 18_4/                     # final_online.dat and final_training.pt
│   ├── 14_8/                     # final_online.dat and final_training.pt
│   └── original/                 # Released AION-g checkpoints
├── inputs/
│   ├── calibrations/{18_4,14_8}/  # Four calibrated controller files per split
│   ├── manifests/                # Fixed Seen/Unseen episodes and start states
│   └── materials/                # Seven RGB-D frames for network benchmarks
├── assets/
│   ├── cache/{clip,huggingface}/  # CLIP RN50 and DINOv2 initialization caches
│   └── ai2thor/releases/          # Fixed Linux simulator builds
├── environment/                  # Pinned dependencies and installer
├── reproduce/                    # Portable entry points and verification tools
├── reference/                    # Raw reference runs and analysis scripts
└── provenance/                   # Training records and source provenance
```

### Checkpoint identities

| Split | IONav checkpoint | SHA-256 |
|---|---|---|
| 18/4 | `weights/18_4/final_online.dat` | `8af29d4ab722b4a2a347b12d67c9824773470d0feb27bea008080e5650276ed8` |
| 14/8 | `weights/14_8/final_online.dat` | `ce2b9e00c37378365b4d9e29925f955fd151e9438843696a262d65debe2ebc0a` |

The AION-g checkpoints are `weights/original/AION-g-18-4.dat` and `weights/original/AION-g-14-8.dat`. Complete registrations are stored in `reproduce/registered_inputs.json`.

Each split has its own `approach_calibrator.json`, `finish_calibrator.json`, `terminal_head.json`, and `terminal_range_guard.json`. The launchers verify the registered hashes and split-specific bindings. Keep checkpoints, calibration files, and episode manifests from the same split together.

`final_online.dat` is the evaluation state dictionary. `final_training.pt` retains the associated training state. The encoder caches are required by the model constructor even when a complete policy checkpoint is available.

## Evaluation

### Validate the configuration

Check the checkpoint, calibration, manifest, and resource paths without starting CUDA or Unity.

```bash
python reproduce/evaluate.py --split 18/4 --profile ionav --dry-run
python reproduce/evaluate.py --split 14/8 --profile ionav --dry-run
```

The launcher sets the working directory and local cache paths. The original runtime files and the small path/device portability changes are recorded in `provenance/unmodified_runtime/`, `provenance/PORTABILITY_PATCHES.json`, and `provenance/PORTABILITY.patch`.

### Run the main comparison

The Bash block below runs both checkpoint profiles on each split and subset in Table 4 (8 runs × 600 tasks). For a single 18/4 Unseen run of IONav, restrict the three loop lists to `18/4`, `unseen`, and `ionav`, respectively. Run from the repository root with the environment active and use fresh output directories.

```bash
(
  set -eo pipefail
  ionav_gpu_uuid="$(nvidia-smi --id=0 --query-gpu=uuid --format=csv,noheader | tr -d '[:space:]')"

  for split in 18/4 14/8; do
    split_directory="${split/\//_}"
    for subset in seen unseen; do
      for profile in original ionav; do
        python reproduce/evaluate.py \
          --split "$split" --subset "$subset" --profile "$profile" --seed 1 \
          --expected-gpu-uuid "$ionav_gpu_uuid" \
          --out "runs/main/${split_directory}_${subset}_${profile}_seed1"
      done
    done
  done
)
```

- `--profile original` loads the released AION-g weights for the selected split with the original controls. `--profile ionav` uses the adapted checkpoint and full IONav controller.
- `--seed` controls evaluation. The registered baseline uses seed 1. IONav also accepts evaluation seeds 2 and 3 with the same weights. See [Training and calibration](#training-and-calibration) for the separate adaptation-seed study.
- CUDA device 0 and Unity Vulkan device 0 must refer to the intended physical GPU. Use `--measure-efficiency` for the [separate timing experiment](#efficiency-benchmarks).

Unity and CUDA can produce small differences in observations and trajectories across runs, even with identical inputs and seeds. Retain the run metadata and report the measured scores.

### Outputs

| Output | Contents |
|---|---|
| `results.json` | Aggregate metrics and integrity checks |
| `run_meta.json` | Configuration, device identity, and source/input hashes |
| `episodes/*.jsonl` | Episode trajectories and navigation metrics |
| `start_pose/*.jsonl` | Simulator-accepted start states |
| `efficiency/` | Step timings and worker summaries when timing is enabled |
| `status.json` | Completion status and process cleanup |

Before reporting results, check the input hashes, accepted start states, worker completion, and integrity status. Each run should account for 600 unique tasks, including 150 per room type.

## Efficiency benchmarks

Table 10 combines two measurements on an RTX 4090. Four timed Unseen runs with 600 tasks each and four workers give the episode action counts and active times. A separate single-model benchmark measures network forward time.

| Split | Method | Network forward (ms) | Mean actions | Mean active (s) | Median active (s) | P95 active (s) |
|---|---|---:|---:|---:|---:|---:|
| 18/4 | AION-g | 8.95 ± 0.26 | 46.94 | 3.505 | 3.288 | 5.022 |
| 18/4 | IONav | 8.77 ± 0.15 | 29.22 | 2.409 | 1.980 | 5.082 |
| 14/8 | AION-g | 9.03 ± 0.28 | 48.45 | 3.993 | 3.177 | 6.488 |
| 14/8 | IONav | 9.19 ± 0.35 | 38.41 | 3.271 | 2.553 | 7.167 |

IONav uses **37.75%** and **20.73%** fewer actions per episode on average. Mean active time falls by **31.27%** and **18.07%**. The extra checks increase mean decision time per action, and the 95th percentile of episode active time rises on both splits.

### Time complete navigation episodes

Active time includes simulation and synchronization. It excludes scene reset, post-hoc metric computation, and log serialization. Step-level latency summaries exclude each worker’s first 10 steps. Episode action counts and active times include every step.

Run these commands in the archived order. Compare navigation scores from these timed runs with `reference/efficiency/`. The [main results](#main-results) come from separate runs.

```bash
ionav_gpu_uuid="$(nvidia-smi --id=0 --query-gpu=uuid --format=csv,noheader | tr -d '[:space:]')"

python reproduce/evaluate.py \
  --split 18/4 --subset unseen --profile original --seed 1 \
  --expected-gpu-uuid "$ionav_gpu_uuid" --measure-efficiency \
  --out runs/18_4_original_seed1

python reproduce/evaluate.py \
  --split 18/4 --subset unseen --profile ionav --seed 1 \
  --expected-gpu-uuid "$ionav_gpu_uuid" --measure-efficiency \
  --out runs/18_4_ionav_seed1

python reproduce/evaluate.py \
  --split 14/8 --subset unseen --profile ionav --seed 1 \
  --expected-gpu-uuid "$ionav_gpu_uuid" --measure-efficiency \
  --out runs/14_8_ionav_seed1

python reproduce/evaluate.py \
  --split 14/8 --subset unseen --profile original --seed 1 \
  --expected-gpu-uuid "$ionav_gpu_uuid" --measure-efficiency \
  --out runs/14_8_original_seed1
```

### Benchmark network forward time

The isolated benchmark measures one model’s forward latency and PyTorch allocator memory. It excludes model loading, agent preprocessing, host-to-device transfer, action sampling, controllers, Unity, and logging. Allocator memory excludes the simulator and driver.

Run one process for a quick check.

```bash
ionav_gpu_uuid="$(nvidia-smi --id=0 --query-gpu=uuid --format=csv,noheader | tr -d '[:space:]')"

python reproduce/benchmark_network.py \
  --split 18/4 --profile ionav --warmup 50 --iterations 350 \
  --expected-gpu-uuid "$ionav_gpu_uuid" \
  --out runs/network/18_4_ionav
```

Add `--dry-run` to validate the command without GPU execution. Each invocation starts one model process and writes `result.json` and `samples.csv`. The benchmark uses seven recorded RGB-D frames, a fixed nonzero recurrent state, batch size one, and the original model precision. Feature caching and shared inference are disabled for this microbenchmark.

For the full benchmark, repeat the AION-g, IONav, IONav, AION-g sequence three times per split.

```bash
(
  set -eo pipefail
  ionav_gpu_uuid="$(nvidia-smi --id=0 --query-gpu=uuid --format=csv,noheader | tr -d '[:space:]')"
  for split in 18/4 14/8; do
    split_directory="${split/\//_}"
    for repetition in 1 2 3; do
      position=0
      for profile in original ionav ionav original; do
        position=$((position + 1))
        python reproduce/benchmark_network.py \
          --split "$split" --profile "$profile" \
          --warmup 50 --iterations 350 \
          --expected-gpu-uuid "$ionav_gpu_uuid" \
          --out "runs/network/${split_directory}/rep${repetition}_${position}_${profile}"
      done
    done
  done
)
```

This produces 24 independent processes and 8,400 measured calls. The network column in Table 10 reports the mean and sample standard deviation across six process-level means per method and split. Run the benchmark on an otherwise idle GPU and report its hardware and software configuration.

## Verify archived results

The complete reproduction archive contains the original records and a SHA-256 inventory. Use Python 3.9 or later to check the files and recompute the logged metrics.

```bash
python3 reproduce/verify_files.py --root .
python3 reproduce/recompute_metrics.py --root . --out outputs/archived_metrics

python3 reference/efficiency/scripts/analyze_fresh_efficiency.py \
  --root reference/efficiency --out outputs/archived_efficiency
```

The navigation verifier independently rebuilds SR, SPL<sub>AION</sub>, and action-weighted CR from episode logs and checks paired tasks, accepted start states, and action seeds. It writes `reproduction_metrics.csv` and `reproduction_metrics.json` and exits with a nonzero status on inconsistency.

The efficiency analyzer reads the original coordinator protocols, four timed navigation runs, and 24 network processes in `reference/efficiency/`. Its scores describe the timed runs and can differ from Table 4. For new runs, use the generated `results.json`, timing logs, and network `result.json`.

Additional records in `reference/ablation/`, `reference/multisplit/`, and `reference/stop_range/` cover separate experiments. Check the checkpoint, subset, and seeds before comparing them. For example, the 18/4 ablations in Table 6 pool two evaluation seeds on the same 600 tasks, while the 14/8 ablations use evaluation seed 1 only.

## Training and calibration

### Policy adaptation

For each split, IONav starts from the corresponding released AION-g policy and adapts it for **8,192 executed actions** in two segments of 4,096. DINOv2 and CLIP stay frozen in evaluation mode. The adaptation layers, LSTM, and actor–critic heads contain 1,654,759 trainable parameters.

| Setting | Value |
|---|---|
| Optimizer | SharedAdam with AMSGrad, learning rate `3e-5`, betas `(0.9, 0.999)`, epsilon `0.001` |
| Workers / rollout length | 4 / 128 actions |
| Maximum actions per episode | 50 for adaptation, 100 for evaluation |
| Main comparison | Adaptation seed 1, evaluation seed 1 |

The policy continuation code is in `AION/aiong_recovery/training.py`. The training manifests record optimizer settings, checkpoint provenance, and completed budgets in `provenance/train18_4/run_manifest.json` and `provenance/train14_8/run_manifest.json`. The 18/4 reference run uses the `control` arm without the experimental predictive auxiliary head.

**Adaptation-seed sensitivity (Section 4.3).** With adaptation seeds 1, 101, and 201 and evaluation seed fixed at 1, mean Unseen SR is **94.72 ± 0.92%** on 18/4 and **89.00 ± 0.88%** on 14/8 (mean ± sample standard deviation). Each adapted checkpoint has a refitted stopping classifier and range model. TAC and the shared near-goal controller stay fixed. Changing `--seed` alone reuses the same checkpoint.

### Auxiliary models

Two logistic classifiers and a robust linear distance regressor are fitted offline. Each model uses disjoint physical scenes for fitting, calibration, and held-out replay. Fitting determines coefficients and feature normalization. Calibration selects decision thresholds and the range margin. All parameters remain fixed during evaluation.

- **18/4.** TAC and the shared near-goal rule use earlier Seen600 trajectories from the released policy. The adapted policy supplies trajectories for stopping eligibility (160 tasks) and range estimation (280 tasks). Keep this earlier use of Seen600 in mind when interpreting 18/4 Seen performance.
- **14/8.** All three models use a common 280-task development list from scenes separate from the formal evaluation. The released policy supplies TAC trajectories. The adapted policy supplies stopping and range trajectories.

The following settings are rounded as in Table 3. Use the split-specific JSON files for evaluation.

| Setting | 18/4 | 14/8 |
|---|---:|---:|
| TAC far-target threshold | 0.647 | 0.500 |
| Stable near-goal threshold | 0.030 | 0.040 |
| OGR near-goal veto threshold | 0.030 | 0.030 |
| RGS stopping-eligibility threshold | 0.797 | 0.985 |
| RGS range margin (m) | 0.168 | 0.433 |

The margin is empirical. In held-out replay, the first admitted stop was incorrect for 0 of 57 triggers on 18/4 and 1 of 44 on 14/8 (Table 7). Closed-loop SR uses all 600 evaluation tasks.

The archive supports checkpoint-based evaluation and includes policy continuation code. It does not provide a single portable command for refitting every controller. Retraining or recalibrating changes the configuration and requires a fresh evaluation.

## Evaluation protocol and metrics

**Task setup (Table 1).** Each subset has 150 tasks per room type across kitchens, living rooms, bedrooms, and bathrooms. Evaluation uses four workers, local inference, categorical sampling, and at most 100 actions per task. The agent observes 300 × 300 RGB-D images with a 90° field of view, a 30° downward pitch, and a camera offset of 0.20 m forward. `Up`, `Down`, and `Forward` translate by 0.15 m. `Turn Left` and `Turn Right` rotate by 30°. `Done` terminates the episode.

**Perception.** iTHOR supplies visibility and 2D target boxes. Ground-truth reference-point distance supplies offline labels and evaluation diagnostics. Online decisions use RGB-D, the goal category, altitude, target boxes, and action history. The repository does not include a learned object detector.

**Success rate (SR).** SR is the percentage of tasks on which the agent executes `Done` while all three conditions hold.

- The target is visible.
- The 3D Euclidean distance from the agent to the target reference point encoded in `objectId` is at most 1.5 m.
- All visible target boxes are combined into a union mask. Both normalized coordinates of the mask centroid lie in `[0.1, 0.9]` (`threshold=0.8`).

**Success-weighted translation efficiency (SPL<sub>AION</sub>).** Section 4.2 defines an endpoint-based score. For each task, let `H` be the straight-line horizontal displacement from the accepted start to the actual endpoint in meters, and `V` the absolute change in height in meters. Let `M` count all translation attempts, including blocked moves. Turns and `Done` are excluded.

```text
L = ceil((H + V) / 0.15)

score = 0                 if the task failed
        L / max(L, M)     if the task succeeded and M > 0
        1                 if the task succeeded and M = 0 and L = 0
        0                 if the task succeeded and M = 0 and L > 0

SPL_AION (%) = 100 * mean(score over all tasks)
```

The numerator depends on the endpoint reached by each policy. It does not measure an obstacle-aware shortest path to the target. The retained scoring function is `AION/runners/train_util.py::compute_spl`.

**Collision rate (CR).** Compute `100 × total collisions / total executed actions` across the subset. All actions, including turns and `Done`, enter the denominator. SR, SPL<sub>AION</sub>, and CR retain failures and simulator-interrupted episodes.

**Navigation error (NE).** After the final action, measure the 3D Euclidean distance in meters from the agent’s body position to the nearest reference point among all instances of the target category, including invisible instances. Paired comparisons use only endpoints valid for both methods and include successes and failures.

## Acknowledgments and licensing

This project builds on [AION](https://github.com/Zichen-Yan/AION), upstream commit `3aac2c500fc6c036372fdb22ff9b96a3a4864534`, and uses AI2-THOR, DINOv2, timm, and OpenAI CLIP. Upstream attribution and citation information are retained in `provenance/UPSTREAM_README.md`.

Third-party code, data, model weights, and simulator binaries retain their respective terms. See [THIRD_PARTY_NOTICES.md](THIRD_PARTY_NOTICES.md). No project-wide license is specified in this repository.
