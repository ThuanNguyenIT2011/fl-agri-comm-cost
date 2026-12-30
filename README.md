# Code for "The impact of communication constraints on federated learning algorithm selection for agri-food data collaboration"

This package contains the code used for every run reported in the manuscript:
- the federated-learning engine,
- the configurations,
- the data-preparation scripts that build the splits,
- the drivers that ran each experiment,
- the analysis scripts that produce the tables and figures from the run logs.

The code is the code that was run. Only file paths were changed, from the paths on our GPU machine to `data/`, and the comments were translated into English. Some progress messages printed at run time are in Vietnamese.

## Layout

| Folder | Content |
|---|---|
| `run.py` | Entry point. Runs one configuration for one or more seeds and writes `results/<name>/seed_<s>.json` |
| `src/` | Engine (`simple_fl.py`: FedAvg, FedProx, SCAFFOLD with option II control variates), data loading and partitioning (`data.py`), models (`models.py`: the small CNN `cnn_bn3` and `mobilenet_v2_imnet`), seeding |
| `configs/` | YAML configurations: `cifar_*`, `pv_*` (PlantVillage), `dw_*` (DeepWeeds); `*_full` = full participation, `*_pp` = partial participation |
| `data_prep/` | Builds the `.npz` inputs and split manifests from the public datasets |
| `splits/` | `deepweeds_manifest.csv`: participant (camera unit), capture-minute group and train/validation/test split of every DeepWeeds image |
| `experiments/` | Drivers that call `run.py` for each grid of the manuscript |
| `analysis/` | Scripts that read the run logs and write the tables, figures and the numbers quoted in the text. They never train |

## Installation

```bash
python -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt
```

The small network was trained with TensorFlow 2.10.1 on a single GPU. The MobileNetV2 runs used a cloud GPU with TensorFlow 2.21 and the Keras 2 interface (`tf-keras`), which `experiments/kaggle_dw_mobilenet.py` installs and enables itself.

## Data

Put the public datasets in `data/`:

| Dataset | Source | Preparation |
|---|---|---|
| CIFAR-10 | `cifar-10-python.tar.gz` from https://www.cs.toronto.edu/~kriz/cifar.html | none; read directly, md5 checked |
| PlantVillage | PlantVillage-Dataset (colour images and `leaf_grouping/leaf-map.json`), https://github.com/spMohanty/PlantVillage-Dataset | `python data_prep/prep_plantvillage_leaf.py --src <PlantVillage-Dataset-master> --out data` (split by leaf, 70/10/20, seed 43) |
| DeepWeeds | `images.zip` and `labels.csv`, https://github.com/AlexOlsen/DeepWeeds | `python data_prep/prep_deepweeds.py --zip <images.zip> --labels <labels.csv> --size 64` (participant = camera unit, images grouped by capture minute) |

`data_prep/prep_plantvillage.py` builds the earlier image-level PlantVillage split. It is used only for the appendix table on that split.

The DeepWeeds script writes `deepweeds64_manifest.csv`. The copy in `splits/` is the manifest of the reported runs. The MobileNetV2 branch reads it as `deepweeds_manifest.csv` and rebuilds 128 × 128 inputs from `images.zip`.

## Running

Run every command from the package root.

```bash
# one configuration, one seed
python run.py --config configs/dw_pp.yaml --name DW_PP_ADAM_scaffold --seeds 42 \
    --engine simple --set strategy.name=SCAFFOLD --set client_training.learning_rate=0.01
```

Any configuration key can be overridden with `--set key=value`. The drivers below build these commands.

| Manuscript part | Driver |
|---|---|
| PlantVillage split by leaf, 100 participants: learning-rate selection on validation, then 8 settings × 2 algorithms × 3 seeds on test | `experiments/run_pv_leaf.py` |
| DeepWeeds, small network: learning-rate selection, 4 settings × 2 algorithms × 3 seeds, centralised reference | `experiments/run_dw.py` |
| DeepWeeds checks after the main runs: SCAFFOLD with control variates held at zero (`FL_SCAFFOLD_ZERO=1`), correction-norm logging (`FL_SCAFFOLD_DEBUG=1`), extended learning-rate grid | `experiments/run_dw_diag.py`, `experiments/run_dw_sgd1.py` |
| DeepWeeds, MobileNetV2 initialised from ImageNet (`STEP = "sweep"`, then `"core:<seeds>"`) | `experiments/kaggle_dw_mobilenet.py`, `experiments/kaggle_dw_mobilenet_central.py` |
| CIFAR-10 grid used for the transfer comparison | `experiments/run_batch.py <batch 1-12>` |
| PlantVillage image-level grid (appendix) | `experiments/run_batch_pv.py <batch>` |

Each run writes one JSON file per seed. It holds:
- the full configuration and library versions;
- the data fingerprint and participant sizes;
- for every round: test accuracy, loss, macro-F1 where enabled, and wall time;
- per-participant and final test results.

## Analysis

The scripts in `analysis/` read the JSON logs and write LaTeX tables, figures and JSON files of the numbers quoted in the text.

| Script | Output |
|---|---|
| `make_assets.py` | shared settings and CIFAR-10 / image-level PlantVillage tables |
| `make_pvl.py`, `phan_tich_pvl.py`, `pv_numbers.py` | PlantVillage split by leaf: per-round, equal-traffic and traffic-to-target margins, t intervals, paired tests with Holm adjustment |
| `make_dw.py`, `dw_cnn_analysis.py`, `dwpt_analysis.py`, `make_dw_samples.py` | DeepWeeds tables, curves and sample figure |
| `make_links.py`, `make_reach_links.py`, `make_main_margins.py` | conversion of traffic into transmission time and data cost on the link profiles, break-even prices, summary figure |

The scripts expect the logs in the folder names used in the manuscript runs: `results/`, `results_pvl/`, `results_dw_win/`, `kaggle/dw_pt/out_core_<seed>/results/`. The run logs are available from the corresponding author on request.

## Determinism

The seeds are 42, 7 and 2024 for training and 43 for the partitions. Runs use GPU kernels that are not bit-for-bit deterministic, so a rerun reproduces the reported means within the seed-to-seed spread, not exactly.
