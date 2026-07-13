# LeWorldModel

## Stable End-to-End Joint-Embedding Predictive Architecture from Pixels

[Lucas Maes*](https://x.com/lucasmaes_), [Quentin Le Lidec*](https://quentinll.github.io/), [Damien Scieur](https://scholar.google.com/citations?user=hNscQzgAAAAJ&hl=fr), [Yann LeCun](https://yann.lecun.com/) and [Randall Balestriero](https://randallbalestriero.github.io/)

**Abstract:** Joint Embedding Predictive Architectures (JEPAs) offer a compelling framework for learning world models in compact latent spaces, yet existing methods remain fragile, relying on complex multi-term losses, exponential moving averages, pretrained encoders, or auxiliary supervision to avoid representation collapse. In this work, we introduce LeWorldModel (LeWM), the first JEPA that trains stably end-to-end from raw pixels using only two loss terms: a next-embedding prediction loss and a regularizer enforcing Gaussian-distributed latent embeddings. This reduces tunable loss hyperparameters from six to one compared to the only existing end-to-end alternative. With ~15M parameters trainable on a single GPU in a few hours, LeWM plans up to 48× faster than foundation-model-based world models while remaining competitive across diverse 2D and 3D control tasks. Beyond control, we show that LeWM's latent space encodes meaningful physical structure through probing of physical quantities. Surprise evaluation confirms that the model reliably detects physically implausible events.

<p align="center">
   <b>[ <a href="https://arxiv.org/pdf/2603.19312v1">Paper</a> | <a href="https://huggingface.co/collections/quentinll/lewm">Checkpoints &amp; Data</a> | <a href="https://le-wm.github.io/">Website</a> ]</b>
</p>

<br>

<p align="center">
  <img src="assets/lewm.gif" width="80%" alt="lewm">
</p>

If you find this code useful, please reference it in your paper:

```bibtex
@article{maes_lelidec2026lewm,
  title={LeWorldModel: Stable End-to-End Joint-Embedding Predictive Architecture from Pixels},
  author={Maes, Lucas and Le Lidec, Quentin and Scieur, Damien and LeCun, Yann and Balestriero, Randall},
  journal={arXiv preprint},
  year={2026}
}
```

## Using the code

This codebase builds on [stable-worldmodel](https://github.com/galilai-group/stable-worldmodel) for environment management, planning, and evaluation, and [stable-pretraining](https://github.com/galilai-group/stable-pretraining) for training. Together they reduce this repository to its core contribution: the model architecture and training objective.

**Installation:**

```bash
uv sync
source .venv/bin/activate
```

## Data

Datasets use the HDF5 format for fast loading. `stable_worldmodel` treats
`$STABLEWM_HOME` as a cache root and looks for local datasets under
`$STABLEWM_HOME/datasets/`.

For this repository, a convenient local layout is:

```bash
export STABLEWM_HOME=$PWD
```

Then place the extracted HDF5 files at:

```bash
$STABLEWM_HOME/datasets/pusht_expert_train.h5
$STABLEWM_HOME/datasets/tworoom.h5
```

Download the data from [HuggingFace](https://huggingface.co/collections/quentinll/lewm).
Depending on the archive, decompress with one of:

```bash
zstd -d -k pusht_expert_train.h5.zst -o $STABLEWM_HOME/datasets/pusht_expert_train.h5
tar --zstd -xvf tworoom.tar.zst -C $STABLEWM_HOME/datasets
```

Training configs use file names such as `pusht_expert_train.h5` and
`tworoom.h5`. Evaluation configs use dataset stems such as
`pusht_expert_train`; `eval.py` passes them to `HDF5Dataset`, which appends
`.h5` and resolves them under `$STABLEWM_HOME/datasets/`.

## Training

`jepa.py` contains the PyTorch implementation of LeWM. Training is configured via [Hydra](https://hydra.cc/) config files under `config/train/`.

Before training, set your WandB `entity` and `project` in `config/train/lewm.yaml`:

```yaml
wandb:
  config:
    entity: your_entity
    project: your_project
```

To launch training:

```bash
python train.py data=pusht
```

The default training config keeps the original 100-epoch trainer horizon for
the learning-rate schedule, but stops the run after the paper-style training
budget:

```yaml
stop_epoch: 10
trainer:
  max_epochs: 100
```

This matches the paper's reported training budget more closely: training stops
after 10 epochs, while `LinearWarmupCosineAnnealingLR` is still parameterized as
if the full schedule lasted 100 epochs. Do not reproduce the paper by simply
changing `trainer.max_epochs` to 10 in an otherwise 100-epoch config; that also
compresses the cosine decay and drives the learning rate close to zero by epoch
10. To train longer without changing the LR horizon, override only
`stop_epoch`:

```bash
python train.py data=pusht stop_epoch=20
```

To change the LR horizon itself, override `trainer.max_epochs`.

Checkpoints are saved under `$STABLEWM_HOME/checkpoints/<output_model_name>/`.
By default, `output_model_name` is `${data.run_name}/lewm`, so each task gets
its own eval-ready folder. For PushT, training writes:

```text
$STABLEWM_HOME/checkpoints/pusht/lewm/config.json
$STABLEWM_HOME/checkpoints/pusht/lewm/weights.pt
$STABLEWM_HOME/checkpoints/pusht/lewm/epochs/config.json
$STABLEWM_HOME/checkpoints/pusht/lewm/epochs/weights_epoch_1.pt
```

The top-level `weights.pt` is overwritten at each save interval and can be
loaded directly by `eval.py`. Historical epoch snapshots are kept under
`epochs/`; load one explicitly with a path such as
`policy=pusht/lewm/epochs/weights_epoch_10.pt`.

To resume training from a Lightning checkpoint, pass an explicit checkpoint
path:

```bash
python train.py data=pusht resume_ckpt=/path/to/last.ckpt
```

For baseline scripts, see the stable-worldmodel [scripts](https://github.com/galilai-group/stable-worldmodel/tree/main/scripts/train) folder.

## Planning

Evaluation configs live under `config/eval/`. Set the `policy` field to a
checkpoint path **relative to `$STABLEWM_HOME/checkpoints/`**. The target must
be either a `.pt` file with a neighboring `config.json`, or a folder containing
exactly one `.pt` file and a `config.json`.

```bash
# ✓ correct
python eval.py --config-name=pusht.yaml policy=pusht/lewm

# ✗ incorrect
python eval.py --config-name=pusht.yaml policy=checkpoints/pusht/lewm
```

For `policy=pusht/lewm`, `eval.py` loads:

```text
$STABLEWM_HOME/checkpoints/pusht/lewm/config.json
$STABLEWM_HOME/checkpoints/pusht/lewm/weights.pt
```

Evaluation videos and metrics are written under `$STABLEWM_HOME/pusht/`.

## Pretrained Checkpoints

Pretrained LeWM checkpoints for each environment are mirrored on the Hugging Face
Hub (model repos), alongside the datasets (dataset repos) in the same collection:

- [`quentinll/lewm-pusht`](https://huggingface.co/quentinll/lewm-pusht)
- [`quentinll/lewm-cube`](https://huggingface.co/quentinll/lewm-cube)
- [`quentinll/lewm-tworooms`](https://huggingface.co/quentinll/lewm-tworooms)
- [`quentinll/lewm-reacher`](https://huggingface.co/quentinll/lewm-reacher)

The full baseline checkpoint suite (PLDM, LeJEPA, IVL, IQL, GCBC, DINO-WM, DINO-WM-noprop)
is available on [Google Drive](https://drive.google.com/drive/folders/1r31os0d4-rR0mdHc7OlY_e5nh3XT4r4e):

<div align="center">

| Method | two-room | pusht | cube | reacher |
|:---:|:---:|:---:|:---:|:---:|
| pldm | ✓ | ✓ | ✓ | ✓ |
| lejepa | ✓ | ✓ | ✓ | ✓ |
| ivl | ✓ | ✓ | ✓ | — |
| iql | ✓ | ✓ | ✓ | — |
| gcbc | ✓ | ✓ | ✓ | — |
| dinowm | ✓ | ✓ | — | — |
| dinowm_noprop | ✓ | ✓ | ✓ | ✓ |

</div>

## Loading a checkpoint

### Local loading format

The current `eval.py` uses `swm.wm.utils.load_pretrained(cfg.policy)`. In the
installed `stable_worldmodel` API, local checkpoint paths are resolved under
`$STABLEWM_HOME/checkpoints/` and use this layout:

```text
$STABLEWM_HOME/checkpoints/<task>/<name>/config.json
$STABLEWM_HOME/checkpoints/<task>/<name>/weights.pt
```

Load the model directly with:

```python
import stable_worldmodel as swm

model = swm.wm.utils.load_pretrained("pusht/lewm")
```

Older archives may contain serialized `_object.ckpt` files. Those are not the
format consumed by this repository's current `eval.py`; convert or re-export
them to the `config.json` + single `.pt` layout above before using
`policy=<task>/<name>`.

### From the Hugging Face mirror

The HF model repos ship the LeWM checkpoint as a `weights.pt` state dict plus a
`config.json` describing the model. Download them and place them under
`$STABLEWM_HOME/checkpoints/<task>/<name>/`:

```bash
# download weights.pt + config.json
hf download quentinll/lewm-pusht --local-dir $STABLEWM_HOME/datasets/hf_pusht_model

# convert/copy to the local checkpoint layout expected by eval.py
python tools/convert_hf_lewm.py \
  --src $STABLEWM_HOME/datasets/hf_pusht_model \
  --checkpoint-dir $STABLEWM_HOME/checkpoints/pusht/lewm
```

After conversion, run:

```bash
python eval.py --config-name=pusht.yaml policy=pusht/lewm
```

## Contact & Contributions

Feel free to open [issues](https://github.com/lucas-maes/le-wm/issues)! For questions or collaborations, please contact `lucas.maes@mila.quebec`
