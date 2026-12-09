# Policy_Chunking_ACT

**ACT (Action Chunking Transformer) on PushT and SoC-Reach - tensor test and convergence (PAI-SG VLM/VLA Wave 1)**

Part of the *Physical AI* reference series of the **Statera Working Group** (PAI-SG VLM/VLA Wave 1). Policy repository of the VLM/VLA Wave 1 comparison in [Benchmark_VLM_VLA_Integrity](https://github.com/Statera-Workshop/Benchmark_VLM_VLA_Integrity).

## Method

LeRobot 0.7.0 `ACTPolicy` (official configuration and training preset; ResNet-18 ImageNet backbone, CVAE transformer, chunk 100). Trained from scratch, batch 8. *n8* rows: the same checkpoints executed with `n_action_steps=8` instead of 100 (inference setting only; 100 steps = 10 s open loop at PushT's 10 Hz).

## Setup

Ubuntu, one RTX 4070 Laptop GPU (8 GB), Python 3.12, PyTorch 2.10+, LeRobot 0.7.0, transformers 5.22 (exact versions in `code/requirements.lock.txt`). Every job runs from a pause-safe single-GPU queue (`code/vq.sh`).

**PushT** (`lerobot/pusht`, MIT): 206 episodes / 25,650 frames, 96 x 96 image + 2-D state, 2-D target-position action, one instruction; last 10 % of episodes held out for the offline loss (`--dataset.eval_split=0.1`). Closed loop: `lerobot-eval` in `gym-pusht` on every saved checkpoint, env seeds from 100000 (disjoint from training), 50 episodes on the curve and 200 episodes at the published checkpoints; success = target coverage >= 95 %, *max coverage* = mean of the per-episode maximum coverage.

**SoC-Reach** (generated, `code/socreach.py`): Level-1 synthetic scene with six unique (shape, colour) primitives, an agent ring and an instruction naming one object (*move to the red T-shape*); 2,000 expert episodes / 24,947 frames (seeds 777000+). Closed loop on 200 unseen scenes (seeds 990000+): *success* = reach the instructed object; with the instruction swapped to another object of the same scene, *follow* = reach the newly named object and *habit* = reach the original target. A policy that ignores language cannot follow above chance; the expert oracle gives success = follow = 1.000 (evaluation gate).

**Tensor test** (`code/tensor_test_lerobot.py`, `code/tensor_test_hf.py`) - run before any training: T0 environment, T1 provenance (Hub revision, SHA-256, licence), T2 strict load (no missing / unexpected keys), T3 output shapes and dtype, T4 finite loss / gradients, T5 one optimiser step changes every trainable parameter and no frozen one (unchanged ones are split into *zero gradient = structural* and *non-zero gradient but no change = lost update*), T6 determinism and batch consistency, T7 GPU bf16 vs CPU fp32 greedy output, T8 latency and peak memory (training peak <= 7 GB), T9 checkpoint save -> perturb -> restore bit-exact (VLM), G1 dataset counts, G4 overfit a fixed small batch (loss <= 0.3 x start), Z0 zero-shot exact match on the synthetic VQA (VLM, the Delta reference).

## Results

### PushT (mean of seeds; range in brackets)

| Run | Budget (steps) | Seeds | Final success, % (range) | Episodes | Final max coverage | Best success on the 50-episode curve, % (step) | Held-out loss: min (step) -> final |
| --- | --- | --- | --- | --- | --- | --- | --- |
| `pusht_act` | 20000 | 2 | 0.0% (0.0) | 50 | 0.383 (0.006) | 1.0 (6000) | 0.427 (14000) -> 0.437 |
| `pusht_act` (n8) | 20000 | 2 | 1.0% (2.0) | 50 | 0.402 (0.010) | 6.0 (16000) | 0.427 (14000) -> 0.437 |

**Finding.** The training and held-out losses converge within the first third of the budget, but PushT success stays near zero (0.0 % at 20000 steps; max coverage 0.38). Executing 8 instead of 100 actions per chunk changes little. Kept as the language-free chunking baseline for SoC-Reach and the Diffusion Policy comparison.

### SoC-Reach language grounding (200 scenes, last checkpoint)

| Run | Execution | Seeds | Success, own instruction (range) | Follow, swapped instruction (range) | Habit, swapped (range) | Best follow (step) |
| --- | --- | --- | --- | --- | --- | --- |
| `socreach10k_act` | checkpoint value | 1 | 0.075 | 0.095 | 0.070 | 0.115 (12000) |
| `socreach50k_act` | checkpoint value | 1 | 0.075 | 0.075 | 0.075 | 0.130 (8000) |
| `socreach_act` | checkpoint value | 2 | 0.098 (0.005) | 0.092 (0.035) | 0.098 (0.005) | 0.128 (11000) |

### Tensor test

| Test | Verdict | T0 | T1 | T2 | T3 | T4 | T5 | T6 | T7 | T8 | T9 | G1 | G4 | Train peak GiB | Zero-shot EM | Notes |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| `act_pusht_v2` | **PASS** | PASS | PASS | INFO | PASS | PASS | PASS | PASS | INFO | PASS | - | PASS | PASS | 0.972 | - | 3 params with exactly zero gradient (structural) |

## Weights

Release **v1.0** (2 files, SHA-256 in `SHA256SUMS.txt`): `pusht_act_s777.tar` (20000 steps), `pusht_act_s778.tar` (20000 steps) - the LeRobot `pretrained_model` folder of the last checkpoint, including the normaliser statistics.

```python
import tarfile; tarfile.open('pusht_act_s777.tar').extractall('.')
from lerobot.policies.factory import get_policy_class
policy = get_policy_class('act').from_pretrained('pusht_act_s777')
```

**Licence.** Code, documentation and the released weights of this repository: Apache-2.0 (`LICENSE`, `NOTICE`). LeRobot (used unchanged, not included) is Apache-2.0; PushT data MIT. See THIRD_PARTY.md.

## Run

```bash
bash code/setup_env.sh
python code/tensor_test_lerobot.py --name act_pusht --type act --repo lerobot/pusht
bash code/run_lerobot.sh pusht_act_s777 --policy.type=act --dataset.repo_id=lerobot/pusht --dataset.eval_split=0.1 --steps=20000 --seed=777 --env_eval_freq=0
python code/eval_ckpts.py --run pusht_act_s777
```
Exact arguments of every run: `results/runs/<run>/train_config.json`.
