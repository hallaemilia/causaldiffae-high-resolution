# CausalDiffAE at Higher Resolutions

A standalone, installable fork of **CausalDiffAE** (Causal Diffusion
Autoencoders), extended to train at 64/96/128 px+ resolutions on Pendulum and
satellite/xView imagery.

- **Upstream**: [Akomand/CausalDiffAE](https://github.com/Akomand/CausalDiffAE)
  (unlicensed, see above), itself built on
  [openai/improved-diffusion](https://github.com/openai/improved-diffusion) (MIT).
- **Paper**: Komanduri, Zhao, Chen, Wu. *Causal Diffusion Autoencoders: Toward
  Counterfactual Generation via Diffusion Probabilistic Models*. ECAI 2024.

CausalDiffAE trains a diffusion autoencoder whose semantic encoder is
regularized to produce causally-structured, disentangled latent factors, so
that intervening on those factors and re-running the diffusion decoder
produces controllable counterfactual images. This fork extends the original
implementation to 64/96/128 px+ resolutions on Pendulum and satellite/xView
imagery, fixes a real Python packaging bug (an empty vestigial `configs.py`
silently shadowing the `configs/` directory), removes the sole remaining
dependency on the source dissertation's internal packages, and replaces the
original Weights & Biases integration with local stdout/CSV/JSON logging.

## What this fork changes, precisely

- **Package layout.** `scripts/*.py` + a flat `improved_diffusion/` directory
  become an installable `src/causaldiffae_highres` package with `train.py`,
  `evaluate.py`, `generate.py`, `checkpoint.py`, and `mechanism_audit.py` as
  the public entry points.
- **Configuration.** The seven `configs/*.sh` launcher scripts become
  `configs/*.json` parameter files, loaded with `--config <path.json>` (any
  explicit CLI flag still overrides the file).
- **Logging.** Weights & Biases (CLI flags, environment variables,
  `WandbOutputFormat`, metadata fields) is removed entirely. Training writes
  `config.json`, `metadata.json`, `training_summary.json`, and (on failure)
  `resource_failure_rank<N>.json` to the run directory, plus plain stdout logs.
- **Correctness properties preserved from the source codebase** (ported with
  import-path fixes only, not re-derived — see "Correctness properties" below
  for what they are and how they're tested here).

## Dataset support

| Dataset | Task | Resolutions | Channels | Label / factor format | Directory structure | Status |
|---|---|---|---|---|---|---|
| Pendulum | Causal representation learning, 4 factors (angle, light, shadow length, shadow position) | 64, 96, 128 | 3 (RGB) | Filename-encoded floats, or a hash-verified JSON manifest | `<data_dir>/{train,test}/<name>_<angle>_<light>_<shadow_len>_<shadow_pos>.png` (see docs/datasets.md) | **Tested** — real `train.py` smoke run + strict checkpoint round-trip in `tests/smoke_test.py`, one per resolution |
| Satellite / xView | Causal representation learning, 3 binary factors (buildings, roads, cars) | 64, 96, 128 | 3 (RGB) | CSV columns coerced to `{0, 1}` | `<data_dir>/labels.csv` + image tree (see docs/datasets.md) | Supported — loader is unit-tested (`tests/formal_contract_test.py::SatelliteLoaderContractTest`) but not covered by an end-to-end training smoke test in this repository |
| Satellite / xView | as above | 256 | 3 (RGB) | as above | as above | Experimental — architecturally supported, no bundled config verified, higher memory use |
| CelebA | — | — | — | — | — | **Not included.** Present in the source codebase's `image_datasets.py` as an unchanged upstream branch, but not referenced by any config, test, or this fork's high-resolution work. Not part of this repository's supported surface. |
| MorphoMNIST / CausalCircuit | — | — | — | — | — | **Removed.** Upstream toy-dataset classifiers and launchers were out of this dissertation's scope (Pendulum + satellite only, see `AGENTS.md` framing in the source repository) and have been dropped, not just left unwired. |

"Tested" means the training and checkpoint-reconstruction code path runs
correctly end-to-end on synthetic data (verified by this repository's own CPU
tests); it is not a claim about generated-image quality or a reproduction of
any published numbers, which are not included in this repository.

## Requirements

- Python >= 3.9 (tested locally with 3.9.6; CI additionally runs on Ubuntu with CPU-only PyTorch)
- PyTorch >= 2.0 (tested locally with 2.8.0)
- CPU is sufficient for the smoke tests and tiny runs in this README. Real
  training (thousands of diffusion steps at 64-128 px) is impractical on CPU
  and was developed against CUDA GPUs; multi-GPU/MPI training and Apple
  Silicon `mps` are supported by the code but not verified in this
  extraction — see "Known limitations."

## Installation

```bash
python3 -m venv .venv
source .venv/bin/activate
pip install -e ".[dev]"
```

Multi-process/multi-GPU training additionally needs `mpi4py`
(`pip install -e ".[mpi]"`); single-process training and all CPU tests in this
repository work without it — `train.py` falls back to single-process
execution when `mpi4py` isn't installed.

## Quick start

No dataset download required — this generates a tiny synthetic Pendulum-shaped
split, trains for one update, and reconstructs the model strictly from the
resulting checkpoint:

```bash
bash examples/quickstart.sh
```

Or run the pieces yourself:

```bash
python examples/generate_synthetic_pendulum.py --output-dir /tmp/pendulum_demo --image-size 64 --count 6

python -m causaldiffae_highres.train \
  --dataset_name pendulum --data_dir /tmp/pendulum_demo --image_size 64 \
  --in_channels 3 --n_vars 4 --rep_dim 8 --rep_cond true --causal_modeling true --masking true \
  --num_channels 32 --num_res_blocks 1 --attention_resolutions 16,8 --diffusion_steps 100 \
  --batch_size 2 --microbatch 2 --lr_anneal_steps 1 --save_interval 1 --log_interval 1 \
  --seed 0 --output-dir /tmp/pendulum_demo_run --exclusive_output true

python -c "
import json, torch
from pathlib import Path
from causaldiffae_highres.checkpoint import create_model
run_dir = Path('/tmp/pendulum_demo_run')
config = json.loads((run_dir / 'config.json').read_text())
checkpoint = sorted(run_dir.glob('model*.pt'))[-1]
model, diffusion = create_model(config, checkpoint, torch.device('cpu'))
print('Reconstructed model with', sum(p.numel() for p in model.parameters()), 'parameters.')
"
```

(`evaluate.py`'s paired-intervention tool is satellite-specific — see "Evaluation
and image generation" below — so the quick start demonstrates the
config.json-driven checkpoint reconstruction that both `evaluate.py` and
`mechanism_audit.py` use internally, rather than calling either directly on
Pendulum data.)

## Dataset preparation

See [docs/datasets.md](docs/datasets.md) for the exact directory layout, label
format, and manifest options each loader accepts. Real Pendulum data is
generated from factor renders (see the upstream DEAR/CausalDiffAE
documentation for the original data source); real satellite/xView tiles come
from the [xView dataset](http://xviewdataset.org/). Neither dataset is bundled
with this repository.

## Training

Config files in `configs/` hold the resolved arguments for each verified
dataset/resolution combination; `--config` loads one as defaults, and any
explicit CLI flag overrides it:

```bash
python -m causaldiffae_highres.train --config configs/pendulum_64.json  --data_dir /path/to/pendulum_64
python -m causaldiffae_highres.train --config configs/pendulum_96.json  --data_dir /path/to/pendulum_96
python -m causaldiffae_highres.train --config configs/pendulum_128.json --data_dir /path/to/pendulum_128

python -m causaldiffae_highres.train --config configs/satellite_64.json  --data_dir /path/to/xView_1
python -m causaldiffae_highres.train --config configs/satellite_96.json  --data_dir /path/to/xView_1
python -m causaldiffae_highres.train --config configs/satellite_128.json --data_dir /path/to/xView_1
```

Run `python -m causaldiffae_highres.train --help` for the full flag list.
Multi-process training is launched with `mpiexec -n <ranks> python -m
causaldiffae_highres.train ...` (requires the `mpi` extra); see
[docs/reproducibility.md](docs/reproducibility.md) for how per-rank stochastic
seeds are derived.

## Evaluation and image generation

**`evaluate.py` and `mechanism_audit.py` are satellite-specific in this
codebase.** Both are built around the trained three-factor
buildings/roads/cars causal graph (`checkpoint.causal_adjacency` requires
`n_vars == 3`) and load data via the satellite/xView CSV+image layout — they
do not currently accept Pendulum's four-factor graph. This is inherited
faithfully from the source implementation, not a limitation introduced by
this extraction; see "Known limitations."

`evaluate.py` is the causal paired-evaluation entry point for satellite
checkpoints: reconstruction, no-op checks, and do-intervention counterfactuals,
all replaying the same encoder draw and forward noise:

```bash
python -m causaldiffae_highres.evaluate \
  --task intervene --run-dir results/satellite_64 --checkpoint results/satellite_64/model015000.pt \
  --data-dir /path/to/xView_1 --output-dir results/satellite_64/eval_intervene \
  --num-samples 16 --batch-size 8 --timestep 400 \
  --factors all --values 0:1 --condition-mode source --device cpu
```

`mechanism_audit.py` is a latent-space-only diagnostic (no pixel sampling),
also satellite-specific, for checking how an intervention propagates through
the fixed causal graph:

```bash
python -m causaldiffae_highres.mechanism_audit \
  --run-dir results/satellite_64 --checkpoint results/satellite_64/model015000.pt \
  --data-dir /path/to/xView_1 --output-dir results/satellite_64/mechanism_audit --device cpu
```

`generate.py` is a plain unconditional/FID-style sampler (no reconstruction or
intervention logic) and works for **any** dataset the model was trained on,
including Pendulum — but unlike `evaluate.py`/`checkpoint.create_model`, it
does **not** read the run's `config.json`, so every architecture flag used at
training time (`--n_vars`, `--rep_dim`, `--encoder_normalization`, etc.) must
be passed explicitly and must match, or `load_state_dict` will fail:

```bash
python -m causaldiffae_highres.generate --model_path results/pendulum_64/model035000.pt \
  --image_size 64 --in_channels 3 --n_vars 4 --rep_dim 512 --rep_cond true --causal_modeling true \
  --encoder_normalization groupnorm --num_channels 128 --num_res_blocks 3 \
  --attention_resolutions 16,8 --diffusion_steps 1000 \
  --num_samples 16 --batch_size 16 --use_ddim true
```

## Checkpoints

See [docs/checkpoints.md](docs/checkpoints.md). In short: every run's
`config.json` records the exact factory arguments used to build the model, so
`evaluate`/`checkpoint.create_model` can reconstruct it from the checkpoint
directory alone; loading is always strict (`strict=True`, no silent partial
loads); and `--output-dir`/`--exclusive_output` make training fail if the
output directory already exists rather than silently overwriting it.

## Reproducibility and seeds

See [docs/reproducibility.md](docs/reproducibility.md) for the full
explanation of logical batches vs. physical microbatches, component seeds, and
distributed rank seeds. In short:

- Classifier-free representation masking uses inverse-keep-probability
  weighting by default (`representation_mask_weighting=inverse_probability`),
  which is provably invariant to how a logical batch is split into physical
  microbatches; `legacy_active_mean` remains available to reproduce
  historical checkpoints trained under the old batch-composition-dependent
  normalization.
- Microbatched training always applies logical-batch gradient normalization;
  disabling it while microbatching is a hard configuration error, not a
  silent option.
- New training defaults to batch-independent GroupNorm in the encoder
  (`encoder_normalization=groupnorm`); reconstructing a historical BatchNorm
  checkpoint is explicit, driven by the run's own recorded `config.json`.
- Distributed rank seeds use a collision-free `(training_seed << 16) | rank`
  bit-packing by default; the collision-prone legacy `base_seed + rank` policy
  remains available, explicitly, for reproducing historical runs.

## Output directory structure

```
<output-dir>/
  config.json                    # resolved CLI arguments for this run
  metadata.json                   # git commit, Python/Torch/CUDA versions, environment
  training_summary.json            # terminal summary: completed updates, final loss, timing
  resource_summary.json            # terminal peak CUDA memory across ranks (if any rank used CUDA)
  resource_failure_rank<N>.json    # written instead of resource_summary.json if rank N failed
  model<step>.pt                  # checkpoints, filename encodes completed update count
  ema_<rate>_<step>.pt             # EMA checkpoints, if ema_rate is set
```

Evaluation/generation output directories (`--output-dir` under `evaluate.py`,
`generate.py`, `mechanism_audit.py`) contain generated PNGs plus a
`metadata.json` describing the run that produced them.

## Correctness properties

These are the specific, tested behaviors this fork's test suite exists to
pin down — see [docs/reproducibility.md](docs/reproducibility.md) for the
full derivations:

- **Representation-mask weighting is partition-invariant.** The default
  `inverse_probability` weighting is a per-example scalar with no dependence
  on batch composition, so the accumulated gradient over a fixed logical
  batch is identical regardless of how it's chopped into microbatches
  (`tests/formal_contract_test.py::TrainingContractTest`).
- **Logical-batch gradient normalization is enforced, not optional.**
  `TrainLoop.__init__` raises `ValueError` at construction if microbatching is
  active and `normalize_microbatch_gradients` is disabled.
- **New training uses batch-independent GroupNorm**, not BatchNorm, in the
  encoder by default; reconstructing a historical BatchNorm checkpoint uses an
  explicit, recorded-config-driven path
  (`tests/formal_training_test.py::TinyMicrobatchStabilityTest`).
- **Distributed rank seeds are collision-free** by construction — `base_seed`
  and `rank` occupy disjoint 16-bit halves of one 32-bit integer, verified
  across seeds 49-55 and ranks 0-3
  (`tests/formal_training_test.py::DistributedSetupTest`). Model parameters
  are identical across ranks before any rank-specific seeding happens.
- **Paired intervention evaluation reuses the same encoder draw and forward
  noise** across reconstruction, no-op, and every intervention branch. The
  reverse sampler used for paired evaluation (`partial_ddim_sample`) has no
  `eta`/noise parameter at all — ancestral sampling is not merely disabled by
  default, it is structurally unreachable through this API — reinforced by two
  explicit runtime checks: identical reverse-timestep sequences across
  branches, and a numerical no-op tolerance when an intervention's target
  value equals the source's own label
  (`tests/checkpoint_evaluate_test.py`).

## Known limitations

- `evaluate.py` and `mechanism_audit.py` (the paired reconstruction/
  intervention tools) only support the satellite/xView three-factor causal
  graph in this codebase, not Pendulum. `generate.py` (plain sampling) works
  for any dataset but requires matching architecture flags rather than
  reading the run's `config.json`. See "Evaluation and image generation."
- This repository's licensing status is unresolved — see the notice at the
  top of this README, [LICENSE](LICENSE), and [NOTICE](NOTICE).
- No real-dataset training results are included in this repository; "tested"
  status (see the dataset table) refers only to the code path running
  correctly on synthetic data, not to model quality.
- Satellite/xView training is not covered by an end-to-end smoke test here,
  only by unit tests of the loader itself.
- 256 px satellite training is architecturally supported but not verified by
  any bundled config or test.
- CelebA and MorphoMNIST/CausalCircuit are not part of this repository's
  supported surface (see the dataset table).
- Multi-GPU/MPI distributed training and Apple Silicon `mps` were not
  re-verified when this repository was extracted; the collision-free rank
  seeding is unit-tested, but no actual multi-process run was executed
  locally.
- No quantitative disentanglement or image-quality metrics are included in
  this repository.

## Citation

If you use this software, see [CITATION.cff](CITATION.cff). Please also cite
the original CausalDiffAE paper for the underlying method:

```bibtex
@inproceedings{komanduri2024causaldiffae,
  title={Causal Diffusion Autoencoders: Toward Counterfactual Generation via Diffusion Probabilistic Models},
  author={Aneesh Komanduri and Chen Zhao and Feng Chen and Xintao Wu},
  booktitle={Proceedings of the 27th European Conference on Artificial Intelligence},
  year={2024}
}
```

## License

this repository is **not currently licensed for
redistribution**.
