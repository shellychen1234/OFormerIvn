# OFormerIvn

A **seismic full-waveform inversion (FWI) velocity-model reconstruction** project built on the OpenFWI data layout and the InversionNet decoder. The core idea is to feed source-position coordinates (or other conditioning such as frequency) as an additional input, inject them into the waveform feature encoder through **cross-attention**, and reconstruct the 2D velocity model with a convolutional decoder.

This document explains how to reproduce the training pipeline from scratch: set up the environment → download velocity models → forward-model the seismic data → configure data paths → train → evaluate and visualize.

---

## Directory Structure

| Path | Description |
| --- | --- |
| `train_L1.py` | Main training script: parses arguments, builds datasets/model/loss/optimizer, trains, and saves the best checkpoint on the validation set. |
| `config.py` | Path configuration: `DATA_ROOT` and `resolve_data_path()`, which map `/data/cxy/...` in annotations to the data root. |
| `network.py` | Model definitions: `InversionNet` decoder, `Encoder2D_CrossAttn` encoder and attention components, 3 `OFormerIvn_*` models, and the `model_dict` registry. |
| `OFormer_attention_module.py` / `OFormer_encoder_module.py` / `OFormer_cnn_module.py` / `Transformer.py` | OFormer attention, encoder, and positional-encoding modules imported by `network.py`. |
| `OFormer_decoder_module.py` | OFormer decoder module. |
| `dataset.py` | PyTorch `Dataset` implementations: `FWIDataset`, `LDataset` (waveform + source position + label), `L2dDataset` (source_x / source_z), `LNoTransform`, `LnoiseDataset`, `FLDataset`. |
| `data0.py` | Offline data loading and preprocessing script: loads `.npy` files batch by batch per dataset, applies `log_transform` + `minmax_normalize`, and returns `(branch, trunk)` with labels. |
| `loss.py` | Loss functions: `FocalFrequencyLoss` / `FocalFrequencyLoss0` (focal frequency loss, after ICCV 2021 FFL) and wrappers `FocalLoss`, `FocalLoss0`, `FocalLoss1`. |
| `transforms.py` | Data transforms: `LogTransform`, `MinMaxNormalize`, `AddNoise`, `RandomCrop`, etc., plus `minmax_normalize/denormalize` helpers. |
| `scheduler.py` | `WarmupMultiStepLR`: linear warmup + multi-step decay by iteration. |
| `utils.py` | Utilities: logging, `MetricLogger`, `mkdir`, distributed helpers, `save_on_master`, `cal_psnr`, etc. |
| `vis.py` | Visualization: velocity maps (`rainbow256.npy` colormap) and seismic gathers (prediction / ground truth / residual). |
| `pytorch_ssim.py` | SSIM implementation (from pytorch-ssim). |
| `dataset_config.json` | Per-dataset normalization ranges (`data_min/data_max`, `label_min/label_max`) and acquisition geometry (`dx/dt/nt/ns/ng/nbc/...`). |
| `rainbow256.npy` | 256-color palette for velocity visualization. |
| `plot.ipynb` | Paper figure scripts: MAE/RMSE/SSIM/RE curves under different noise/frequency settings and method comparisons. |
| `0-split_files/` | Dataset split annotation files (`*_train.txt` / `*_test.txt`) and the generator script `0.py`. |
| `openfwi_location/` | Pre-computed source-position coordinates for CVA / CFA / FVB / STA (each `.npy` has shape `(500, 5)`). |
| `data_gen_loc.py` | Forward modeling script: finite-difference forward modeling using the source positions in `loc*.npy` and the velocity model, producing seismic gathers `seismic/data*.npy`. |

---

## Data Format

Each line of an annotation file (`0-split_files/*.txt`) lists the paths of a group of `.npy` files separated by tabs `\t`; the number of columns depends on the task:

| Task `task` | Columns | Column order |
| --- | --- | --- |
| `loc` | 3 | seismic data · source position · velocity model label |
| `f` | 3 | seismic data · frequency · velocity model label |
| `loc_xz` / `loc_2dsr` | 4 | seismic data · source_x · source_z · velocity model label |
| `FL` | 4 | seismic data · frequency · source position · velocity model label |
| Noise variants (`*_noise_*.txt`) | 3–4 | Same order; seismic data points to `seismic/noise/`; `*_add_deviation.txt` adds a trailing noise deviation column `deviation_*.npy` |

- A single `.npy` file is treated as one "batch" containing `file_size` samples. During training, `file_size` is set to 20 when `datatype == 'marmousi'` and 500 for all other datasets.
- Normalization: waveforms are `log_transform`-ed and scaled to `[-1, 1]`; source positions are scaled to `[0, 700]` (x) / `[0, 50]` (z); labels are velocities in `[1500, 4500] m/s`.
- Annotation file naming: `<datatype>_<task>[_noise][_train|_test][_5_5].txt`. For `task=loc_xz`, files with the `_5_5` suffix are used by default.
- `datatype` values: `CVA`, `CFA`, `STA`, `FVB`, `marmousi`.

---

## Model Architecture

This implementation provides 3 models, all registered in `model_dict` in `network.py`. Main pipeline:

```
Input seismic gather x (bs, 5, 1000, 70) + source position pos (bs, 5)
        │
        ▼
Encoder2D_CrossAttn
  ├─ ConvBlock1D tokenizer: (bs, 350, 1000) → (bs, 350, 100)   [flatten spatial dims to 350 channels, 10× temporal downsampling]
  ├─ CrossLinearAttention (Q = position token, KV = waveform features, with relative positional encoding)
  ├─ residual + TransformerCat self-attention (depth-1 layers, Galerkin linear attention)
  └─ Linear projection to 70 dims → reshape (bs, 5, 70, 70)
        │
        ▼
InversionNet decoder (conv downsampling + transposed-conv upsampling) → velocity model (bs, 1, H, W)
```

| Model | Condition input | Encoder / Decoder |
| --- | --- | --- |
| `OFormerIvn_loc` | source x coordinates (5 sources) | `Encoder2D_CrossAttn` + `InversionNet` |
| `OFormerIvn_f` | frequency | `Encoder2D_CrossAttn` (`cat_dim=1`) + `InversionNet` |
| `OFormerIvn_loc_xz` | source x and z coordinates | `Encoder2D_CrossAttn` (`cat_dim=10`) + `InversionNet` |

Shared components: `ConvBlock` / `ConvBlock_Tanh` / `ConvBlock1D` / `DeconvBlock`, `InversionNet`, `RotaryEmbedding` with `rotate_half` / `apply_rotary_pos_emb` / `apply_2d_rotary_pos_emb`, `StandardAttention` / `FeedForward` / `ReLUFeedForward` / `LinearAttention` / `CrossLinearAttention` / `TransformerCat`, `NORM_LAYERS`, `replace_legacy`.

`network.py` depends on `OFormer_encoder_module.py` and `OFormer_attention_module.py` in the same directory (star imports, using `GeGELU`, `PreNorm`, etc.), which in turn import `Transformer.py`, `OFormer_cnn_module.py`, and `torch_cluster`. All of these files are included in this directory.

---

## Reproduction Steps

### 1. Install the environment

- Python 3.8+, PyTorch (with `torch.fft`, ≥ 1.8 recommended) and matching torchvision
- numpy, matplotlib, scikit-learn (used by PCA in `transforms.py`)
- einops, torch_cluster (used by `network.py` and its dependency modules)

```bash
pip install numpy matplotlib scikit-learn einops torch-cluster
```

Both forward modeling and training require a GPU (default `--device cuda:0`); install the CUDA build of PyTorch.

### 2. Download the velocity models

Download the **model (velocity model)** data for **CVA, CFA, FVB, STA** from the OpenFWI data page: <https://openfwi-lanl.github.io/docs/data.html>.

### 3. Forward-model the seismic data

Source-position coordinates are provided under `openfwi_location/`:

- `openfwi_location/CVA/`: `loc1..loc60.npy`, `sz_loc*.npy`
- `openfwi_location/CFA/`: `loc{i}_1_{j}.npy`, `sz_loc{i}_1_{j}.npy`
- `openfwi_location/FVB/`: `loc1..loc60.npy`, `sz_loc*.npy`
- `openfwi_location/STA/`: `loc*.npy`, `sz_loc*.npy`

Use `data_gen_loc.py` for finite-difference forward modeling on the velocity models:

1. Put the coordinate files of the chosen dataset under `./loc/` (using the script's naming, e.g. `loc1.npy`) and the velocity models under `./velocity/` (e.g. `model1.npy`);
2. Run `python data_gen_loc.py`;
3. The script performs FWM sample by sample and saves results to `./seismic/data{i}.npy` for `i = 1..60` (500 samples per file).

Default geometry matches `dataset_config.json`: `grids=70, nt=1000, dx=10, dt=1e-3, f=15, nbc=120, sz=10, gz=10`, 5 sources and 70 receivers. CFA (files named `{i}_1_{j}`) and STA use different file naming and samples-per-file; adjust the read/write paths and loop ranges in the script accordingly.

### 4. Organize data directories and configure paths

The forward-modeled gathers `data*.npy` are the model input, the downloaded velocity models `model*.npy` are the supervision labels, and the source positions `loc*.npy` are the conditioning input; together they form data pairs. The `/data/cxy/` prefix in annotations is mapped to the **data root** at read time by `resolve_data_path()` in `config.py`:

- Data root: set via the `OFORMER_DATA_ROOT` environment variable or the `--data_url` training argument (CLI argument takes precedence; default is the current directory `./`).
- Mapping rule: `/data/cxy/<rest>` in an annotation → `<data root>/<rest>`; no need to modify annotation files under `0-split_files/`.

By default, place the data under the project directory with the following layout (example: CVA + `loc` task):

```text
OFormerIvn-master/                                 # current directory, the default data root ./
└── OpenFWI/                                       # corresponds to the former /data/cxy/ tree
    ├── basic_data/curvevel1/model/model1..60.npy  # CVA velocity models (model data downloaded from OpenFWI)
    └── fourier-deeponet-fwi-main/fourier-deeponet-fwi-main/data/cva/
        ├── seismic/loc/data1..60.npy              # forward-modeled gathers from data_gen_loc.py
        └── loc/loc1..60.npy                       # source positions (from openfwi_location/CVA/)
```

- If the data lives elsewhere, point the root to it with `--data_url D:/OpenFWI_data` or `OFORMER_DATA_ROOT=D:/OpenFWI_data`; e.g. `/data/cxy/OpenFWI/basic_data/curvevel1/model/model1.npy` resolves to `D:/OpenFWI_data/OpenFWI/basic_data/curvevel1/model/model1.npy`.
- You can also write your own annotation files: one line per entry as `seismic path \t source position path \t velocity model path` (4 columns for `loc_xz`, with an extra `source_z` column), pointed to by `--anno-path <dir> --train_anno <filename>`; relative paths are resolved against the data root, while other absolute paths are used as-is.
- Annotation filenames are generated as `{datatype}_{task}_train[_5_5].txt`. Files in `0-split_files/` use lowercase prefixes (e.g. `cva_loc_train.txt`), so on Linux keep the case of `datatype` consistent with the file prefix.
- The `/data/cxy` paths in `data0.py`, `0-split_files/0.py`, and `openfwi_location/CVA/test_loc/a.py` are also controlled by `OFORMER_DATA_ROOT` (default `./`); `data_gen_loc.py` uses relative paths `./loc`, `./velocity`, `./seismic`.

### 5. Configure training

Model and dataset selection are configured in the `__main__` block at the end of `train_L1.py`:

```python
model = 'OFormerIvn_loc'
datatype = 'CVA'
ablation = False
task = 'loc'          # loc / f / loc_xz / loc_2dsr / FL
noise = False
if_no_focal = False   # False -> FocalLoss0 (MSE + frequency loss); True -> FocalLoss1 (MSE only)
```

Run training:

```bash
python train_L1.py
```

Or specify data/output directories:

```bash
python train_L1.py --data_url D:/OpenFWI_data --device cuda:0 --batch_size 32 --epoch 500 --workers 8
```

Common CLI arguments: `--device cuda:0`, `--lr 0.001`, `--weight-decay 1e-4`, `--batch_size 32`, `--epoch 500`, `--workers 8`, `--lr-warmup-epochs 100`, `--lr_milestones`, `--lr_gamma 0.1`, `--resume checkpoint.pth`, `--data_url`, `--train_model_out_path`, `--train_out_path`, etc.

Training procedure:

1. Read normalization ranges from `dataset_config.json` using `args.dataset`;
2. Select `LDataset` / `L2dDataset` / `FLDataset` according to `task`;
3. `random_split` divides train/validation at 8:1 (`manual_seed(0)`);
4. AdamW + `WarmupMultiStepLR` (stepped per iteration);
5. Evaluate on the validation set each epoch; save `checkpoint.pth` when validation loss improves, and save `epoch{N}.pth` every 50 epochs;
6. After training, save the train/validation loss curve to `loss/FocalLoss.png`.

Output locations (defaults; override via the `OFORMER_OUTPUT_ROOT` environment variable or CLI arguments):

- Checkpoints: `./outputs/models/<output_path>/checkpoint.pth` (`--train_model_out_path`)
- Logs and curves: `./outputs/<output_path>/loss/FocalLoss.png` (`--train_out_path`)

where `<output_path>` is `0-2-{datatype}-{task}-{model}` (with prefixes `0-ablation-` / `0-noise-` when `ablation` / `noise` is enabled).

### 6. Evaluation and visualization

- `vis.py` provides `plot_velocity`, `plot_seismic`, etc.; combine with `pytorch_ssim.py` to compute SSIM.
- Use `dataset_config.json` and `transform_label` in `dataset.py` to denormalize predicted velocity models back to `[1500, 4500] m/s`.
- `plot.ipynb` contains the paper figure scripts with metric curves and method comparisons for each dataset under different noise/frequency settings.
