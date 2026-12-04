# PeriContext

**Contextualizing Time-Indexed Periodic Templates for Traffic Flow Forecasting**

Zekai Wu, Wentao Ma, Zhongwen Guo, and Chao Yang  
Ocean University of China

PyTorch research implementation of **PeriContext** for 12-step traffic flow forecasting on PEMS03, PEMS04, PEMS07, and PEMS08. The repository includes the forecasting model, the BasicTS training and evaluation framework, and **80 paper experiment configurations**: four datasets, four controlled formulations, and seeds 1–5.

[中文快速开始](#中文快速开始) · [Installation](#installation) · [Data](#data-preparation) · [Training](#training) · [Controlled experiments](#controlled-experiments) · [Results](#paper-results)

## Method

PeriContext builds daily and weekly periodic references and adjusts their contribution using the current observation history:

1. **Cross-period reference construction** uses directed interactions and gated exchange between daily and weekly templates. The same parameters construct the historical and future references.
2. **Residual forecasting** predicts the evolution of the difference between observed history and its historical periodic reference.
3. **Residual-conditioned periodic calibration** uses that historical residual to generate a gain and level shift for the future reference. The adjustments are node-specific and shared across the forecasting horizon.

The final forecast is the sum of the residual forecast and the calibrated periodic reference.

```text
Calendar features -> daily/weekly templates -> cross-period construction
                                                   |              |
                                             history reference  future reference
                                                   |              |
History flow -------------------------------> residual history    |
                                                   |              |
                                   +---------------+              |
                                   |               |              |
                            residual forecast   gain / shift -----+
                                   |               |
                                   +-------- sum <- calibrated reference
                                              |
                                           forecast
```

The implementation retains its original class and configuration names for compatibility:

| Paper concept | Implementation |
| --- | --- |
| PeriContext forecasting model | `baseline/arch/hyperd_arch.py`: `HyperD` |
| Cross-period reference construction / Mixer | `bie.py`: `CrossScaleBIE`, enabled by `use_bie` |
| Residual-conditioned calibration / Modulator | `instance_modulator.py`: `InstancePeriodicModulator`, enabled by `use_iam` |
| Residual forecasting backbone | `STFE.py`: `stfe` |
| Periodic–residual separation objective | `loss.py`: `dual_view_loss` |

## Installation

The source environment uses **Python 3.12**, **PyTorch 2.5.1**, and **EasyTorch 1.3.2**. Linux with an NVIDIA GPU is recommended for the benchmark training runs. A CPU-only synthetic check is also provided.

```bash
git clone https://github.com/suxinstar/PeriContext.git
cd PeriContext

conda create -n pericontext python=3.12 -y
conda activate pericontext
python -m pip install -r requirements.txt
```

Choose the PyTorch 2.5.1 build appropriate for your CUDA driver using the [official PyTorch installation instructions](https://pytorch.org/get-started/previous-versions/#v251). Run commands from the repository root. The bundled `basicts/` provides the framework version used by this implementation; a separate BasicTS installation is unnecessary.

To check the model without downloading any traffic data:

```bash
python scripts/smoke_test.py
```

This runs synthetic CPU checks of the four formulations, forward/backward finiteness, output shape, and independence of evaluation predictions from future target values. It does not measure benchmark accuracy.

## Data preparation

Obtain the **BasicTS 0.4.x-format** PEMS03, PEMS04, PEMS07, and PEMS08 datasets following the [version-pinned BasicTS dataset documentation](https://github.com/GestaltCogTeam/BasicTS/blob/f606324c70e832af31d34a06b9ca09d25ef849c4/tutorial/dataset_design.md). Its `all_data.zip` distribution includes the original combined flow/calendar format used here. BasicTS 1.x uses a different timestamp layout; use the linked 0.4.x instructions for this implementation. Raw datasets and trained checkpoints are not bundled in this source release.

Each dataset directory must contain:

```text
datasets/
  PEMS03/
    data.dat       # float32 memory-mapped array with shape given in desc.json
    adj_mx.pkl     # the corresponding sensor graph, in BasicTS format
    desc.json      # supplied metadata; keep it consistent with data.dat
  PEMS04/          # same layout
  PEMS07/          # same layout
  PEMS08/          # same layout
```

| Dataset | Time steps | Sensors | Features | Sampling interval |
| --- | ---: | ---: | ---: | --- |
| PEMS03 | 26,208 | 358 | 3 | 5 minutes |
| PEMS04 | 16,992 | 307 | 3 | 5 minutes |
| PEMS07 | 28,224 | 883 | 3 | 5 minutes |
| PEMS08 | 17,856 | 170 | 3 | 5 minutes |

Feature order is **`[traffic flow, time of day, day of week]`**. Before the runner normalizes traffic flow, the calendar channels must encode `time_of_day = slot / 288` and `day_of_week = weekday / 7`. A raw PeMS `.npz` cannot simply be renamed to `data.dat`.

Generate train-split statistical initialization for the learnable periodic templates:

```bash
python Initialization.py -d PEMS03
python Initialization.py -d PEMS04
python Initialization.py -d PEMS07
python Initialization.py -d PEMS08
```

This creates `daily_init.npy` with shape `[288, N]` and `weekly_init.npy` with shape `[2016, N]` in each dataset directory. The initialization script expects the original BasicTS calendar encoding and complete daily/weekly buckets in the training split; check that both arrays are finite if preparing a different dataset. Adjacency files use Python pickle, so load files from trusted dataset sources.

## Training

Train the full model, seed 1, on visible GPU 0:

```bash
python train.py --cfg baseline/PEMS03_base_s1.py --gpus 0
python train.py --cfg baseline/PEMS04_base_s1.py --gpus 0
python train.py --cfg baseline/PEMS07_base_s1.py --gpus 0
python train.py --cfg baseline/PEMS08_base_s1.py --gpus 0
```

Each command starts a separate training run; run them sequentially or choose GPUs according to available memory. The paper's full-model results use **`*_base_s1.py` through `*_base_s5.py`**, with independently trained seeds. The legacy `PEMS0X.py` files are retained as source references; use the explicit seeded configurations above for the paper protocol.

| Setting | Paper configurations |
| --- | --- |
| Input / forecast length | 12 / 12 steps, or 60 / 60 minutes |
| Split | Chronological 60% / 20% / 20% |
| Scaling | Global z-score of the flow channel, fitted on training data |
| Optimizer | AdamW, learning rate `1e-3`, weight decay `1e-4` |
| Schedule | Cosine annealing, minimum learning rate `1e-5` |
| Training budget | At most 40 epochs, early-stopping patience 10 |
| Batch size | 64 for training, validation, and testing |
| Model selection | Validation MAE |
| Seeds | 1, 2, 3, 4, 5 |
| Metrics | Inverse-scaled masked MAE, RMSE, MAPE; zero targets masked |

Training combines inverse-scaled masked MAE with the normalized periodic/residual separation loss. Its weight warms up over the first five epochs. Dataset-specific architecture and auxiliary-loss parameters are preserved in the configurations:

| Dataset | `alpha` | `F_low` | `embed_size` | `hidden_size` | `fc_hidden_size` | `iam_hidden` |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| PEMS03 | 2 | 1 | 64 | 128 | 128 | 32 |
| PEMS04 | 2 | 3 | 64 | 128 | 128 | 32 |
| PEMS07 | 2 | 1 | 16 | 32 | 64 | 32 |
| PEMS08 | 0.5 | 2 | 64 | 128 | 512 | 8 |

**Calendar lookup convention.** The reported configurations use `use_index_fix=False`: template retrieval is anchored at the **last historical time step**. For a history beginning at `t0`, the historical and future lookup starts are `t0 + L - 1` and `t0 + 2L - 1`, modulo the corresponding period. This matches the paper protocol. The optional `use_index_fix=True` probe changes this convention and is outside the reported comparison.

## Evaluation

Training evaluates the selected model and writes `test_metrics.json` in the configuration-specific checkpoint directory under `checkpoints/HyperD_BIE/`.

To evaluate an existing checkpoint explicitly:

```bash
python evaluate.py \
  --cfg baseline/PEMS04_base_s1.py \
  --ckpt path/to/HyperD_best_val_MAE.pt \
  --gpus 0
```

Use the same dataset, model switches, and seed configuration as the checkpoint. Results are stored as `overall.MAE`, `overall.RMSE`, and `overall.MAPE`. **MAPE is saved as a fraction; multiply by 100 to display percent.** The model returns `prediction` with shape `[B, 12, N, 1]`; the runner handles inverse scaling. The forward interface also accepts a future-data tensor for the training loss, while evaluation predictions depend only on history and calendar features.

For checkpoints created before the directory was renamed to `baseline/`, pass the existing file path explicitly with `--ckpt`. Module import paths contribute to the configuration hash, so automatically generated checkpoint directories can differ after the rename; model weight keys are unchanged.

## Controlled experiments

All four formulations share the same residual backbone and dataset-specific training protocol:

| Formulation | `use_bie` | `use_iam` | Configuration suffix on PEMS03 / PEMS07 | Suffix on PEMS04 / PEMS08 |
| --- | --- | --- | --- | --- |
| P00: additive reference / Backbone | `False` | `False` | `pcbackbone_sN.py` | `pcbackbone_sN.py` |
| P10: Mixer-only | `True` | `False` | `pcwoiam_sN.py` | `abl_wo_iam_sN.py` |
| P01: Modulator-only | `False` | `True` | `pcwobie_sN.py` | `abl_wo_bie_sN.py` |
| P11: full PeriContext | `True` | `True` | `base_sN.py` | `base_sN.py` |

Replace `N` by a seed from 1 to 5 and prepend the dataset name. For example, PEMS04 seed 1:

```bash
python train.py --cfg baseline/PEMS04_pcbackbone_s1.py --gpus 0
python train.py --cfg baseline/PEMS04_abl_wo_iam_s1.py --gpus 0
python train.py --cfg baseline/PEMS04_abl_wo_bie_s1.py --gpus 0
python train.py --cfg baseline/PEMS04_base_s1.py --gpus 0
```

`wo_iam` removes the Modulator and therefore leaves **Mixer-only**; `wo_bie` removes the Mixer and leaves **Modulator-only**. Optional experimental modules remain available because the architecture imports them, but PR-gate, PKP, PCKP, Kalman-main, and KDL are disabled in the paper configurations.

## Paper results

The following values are **reported in the accompanying PeriContext manuscript**. They summarize the original experiments; repository smoke checks do not rerun the 80 benchmark training jobs. Lower is better.

| Dataset | MAE | RMSE | MAPE (%) |
| --- | ---: | ---: | ---: |
| PEMS03 | 14.67 | 23.65 | 15.86 |
| PEMS04 | 18.13 | 29.93 | 12.37 |
| PEMS07 | 19.26 | 33.03 | 8.00 |
| PEMS08 | 13.54 | 23.23 | 8.88 |

Controlled five-seed MAE comparisons (mean ± standard deviation):

| Dataset | P00: Backbone | P10: Mixer-only | P01: Modulator-only | P11: Full |
| --- | --- | --- | --- | --- |
| PEMS03 | 14.8125 ± 0.0598 | 14.8189 ± 0.0463 | 14.6949 ± 0.0282 | **14.6673 ± 0.0360** |
| PEMS04 | 18.3251 ± 0.0498 | 18.1533 ± 0.0254 | 18.3233 ± 0.0430 | **18.1322 ± 0.0277** |
| PEMS07 | 19.3932 ± 0.0152 | 19.3238 ± 0.0293 | 19.3598 ± 0.0368 | **19.2590 ± 0.0213** |
| PEMS08 | 13.6117 ± 0.0652 | 13.5669 ± 0.0078 | 13.5981 ± 0.0468 | **13.5410 ± 0.0291** |

These controlled comparisons yield 0.52–1.05% lower mean MAE for the full formulation relative to P00. The manuscript's separate representative-method table uses previously published results for other methods.

## Repository layout

```text
baseline/arch/          Forecasting model and its component modules
baseline/               80 seeded paper configurations + 4 legacy configurations
basicts/                Bundled BasicTS training, scaling, evaluation, and metrics
datasets/*/desc.json     Dataset metadata (data files downloaded separately)
scripts/smoke_test.py    Synthetic CPU model checks
Initialization.py       Train-split periodic-template initialization
train.py                Training entry point
evaluate.py             Explicit checkpoint-evaluation entry point
requirements.txt        Pinned Python dependencies
THIRD_PARTY_NOTICES.md   Source attribution and third-party license information
```

## Citation and acknowledgments

If this implementation supports your research, cite the PeriContext manuscript:

```bibtex
@unpublished{wu2026pericontext,
  title  = {PeriContext: Contextualizing Time-Indexed Periodic Templates for Traffic Flow Forecasting},
  author = {Wu, Zekai and Ma, Wentao and Guo, Zhongwen and Yang, Chao},
  year   = {2026},
  note   = {Manuscript}
}
```

This implementation builds on [HyperD](https://github.com/ll121202/HyperD), [BasicTS](https://github.com/GestaltCogTeam/BasicTS), and [EasyTorch](https://github.com/cnstark/easytorch). Please also acknowledge the upstream work when using the corresponding components. See [third-party notices](THIRD_PARTY_NOTICES.md) for provenance and licensing. This source release does not assign a new blanket license to the combined codebase.

## 中文快速开始

本仓库是 PeriContext 交通流预测论文的研究代码，包含完整训练框架、模型、四个 PEMS 数据集的五种子完整模型及三种对照配置，共 80 个实验配置。代码保留 `HyperD`、`use_bie` 和 `use_iam` 等原有名称，便于对应原始实验。

1. 创建 Python 3.12 环境，执行 `python -m pip install -r requirements.txt`。
2. 从上方 BasicTS 数据说明获取数据，把 `data.dat`、`adj_mx.pkl` 和匹配的 `desc.json` 放入各数据集目录。
3. 对每个数据集执行 `python Initialization.py -d PEMS04` 等初始化命令。
4. 执行 `python train.py --cfg baseline/PEMS04_base_s1.py --gpus 0` 训练完整模型。
5. 从检查点目录的 `test_metrics.json` 查看结果；MAPE 乘以 100 后为百分数。

无需下载数据即可先运行 `python scripts/smoke_test.py` 检查模型前向和反向流程。原始数据、训练权重及服务器连接资料未包含在此仓库中。
