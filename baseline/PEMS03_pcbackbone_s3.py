import os
import sys
import torch
from easydict import EasyDict
sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from basicts.metrics import masked_mae, masked_mape, masked_rmse
from basicts.data import TimeSeriesForecastingDataset
from basicts.runners import SimpleTimeSeriesForecastingRunner
from basicts.scaler import ZScoreScaler
from basicts.utils import get_regular_settings, load_adj

from .arch import HyperD

############################## Hot Parameters ##############################
# Dataset & Metrics configuration
DATA_NAME = 'PEMS03'  # Dataset name
regular_settings = get_regular_settings(DATA_NAME)
INPUT_LEN = regular_settings['INPUT_LEN']  # Length of input sequence
OUTPUT_LEN = regular_settings['OUTPUT_LEN']  # Length of output sequence
TRAIN_VAL_TEST_RATIO = regular_settings['TRAIN_VAL_TEST_RATIO']  # Train/Validation/Test split ratios
NORM_EACH_CHANNEL = regular_settings['NORM_EACH_CHANNEL'] # Whether to normalize each channel of the data
RESCALE = regular_settings['RESCALE'] # Whether to rescale the data
NULL_VAL = regular_settings['NULL_VAL'] # Null value in the data
# Model architecture and parameters
MODEL_ARCH = HyperD
adj_mx, _ = load_adj('datasets/' + DATA_NAME + '/adj_mx.pkl', 'normlap')

MODEL_PARAM = {
    'seq_len': INPUT_LEN,
    'pred_len': OUTPUT_LEN,
    'num_nodes': 358,
    'init_path_daily': 'datasets/PEMS03/daily_init.npy',
    'init_path_weekly': 'datasets/PEMS03/weekly_init.npy',
    'adj': torch.tensor(adj_mx[0]),
    'alpha': 2,
    'F_low': 1,
    'embed_size': 64,
    'hidden_size': 128,
    'fc_hidden_size': 128,
    'time_of_day_size': 288,
    'day_of_week_size': 7,
    # ---- Instance-Adaptive Periodic Modulation (IAM) — architecture fix ----
    # Zero-init FiLM modulation on the periodic output S_out, conditioned on this
    # window's de-periodised residual (x - S_in), so the periodic component can
    # track today's instance-level offset. Starts identical to the verified
    # static-template baseline. All loss-level experiments are OFF (verified
    # neutral/negative on HyperD): clean masked_mae main loss + dual_view aux.
    # NOTE: use_pkp defaults to True in the arch, so it MUST be set False here.
    'use_pr_gate': False,
    'use_pkp': False,
    'use_pckp': False,
    'use_iam': True,
    'iam_hidden': 32,
    'iam_per_horizon': False,
}
NUM_EPOCHS = 40

############################## General Configuration ##############################
CFG = EasyDict()
# General settings
CFG.DESCRIPTION = 'HyperD cosine baseline on PEMS03'
CFG.GPU_NUM = 1 # Number of GPUs to use (0 for CPU mode)
# Runner
CFG.RUNNER = SimpleTimeSeriesForecastingRunner

############################## Environment Configuration ##############################
CFG.ENV = EasyDict() # Environment settings. Default: None
CFG.ENV.SEED = 3 # random seed

############################## Dataset Configuration ##############################
CFG.DATASET = EasyDict()
# Dataset settings
CFG.DATASET.NAME = DATA_NAME
CFG.DATASET.TYPE = TimeSeriesForecastingDataset
CFG.DATASET.PARAM = EasyDict({
    'dataset_name': DATA_NAME,
    'train_val_test_ratio': TRAIN_VAL_TEST_RATIO,
    'input_len': INPUT_LEN,
    'output_len': OUTPUT_LEN,
})

############################## Scaler Configuration ##############################
CFG.SCALER = EasyDict()
CFG.SCALER.TYPE = ZScoreScaler
CFG.SCALER.PARAM = EasyDict({
    'dataset_name': DATA_NAME,
    'train_ratio': TRAIN_VAL_TEST_RATIO[0],
    'norm_each_channel': NORM_EACH_CHANNEL,
    'rescale': RESCALE,
})

############################## Model Configuration ##############################
CFG.MODEL = EasyDict()
CFG.MODEL.NAME = MODEL_ARCH.__name__
CFG.MODEL.ARCH = MODEL_ARCH
CFG.MODEL.PARAM = MODEL_PARAM
CFG.MODEL.FORWARD_FEATURES = [0, 1, 2]
CFG.MODEL.TARGET_FEATURES = [0]

############################## Metrics Configuration ##############################
CFG.METRICS = EasyDict()
CFG.METRICS.FUNCS = EasyDict({
                                'MAE': masked_mae,
                                'RMSE': masked_rmse,
    'MAPE': masked_mape,
                            })
CFG.METRICS.TARGET = 'MAE'
CFG.METRICS.NULL_VAL = NULL_VAL

############################## Training Configuration ##############################
CFG.TRAIN = EasyDict()
CFG.TRAIN.NUM_EPOCHS = NUM_EPOCHS
CFG.TRAIN.CKPT_SAVE_DIR = os.path.join(
    'checkpoints',
    MODEL_ARCH.__name__ + '_BIE',
    '_'.join([DATA_NAME, str(CFG.TRAIN.NUM_EPOCHS), str(INPUT_LEN), str(OUTPUT_LEN)])
)
CFG.TRAIN.LOSS = masked_mae
CFG.TRAIN.EARLY_STOPPING_PATIENCE = 10

# Optimizer settings
CFG.TRAIN.OPTIM = EasyDict()
CFG.TRAIN.OPTIM.TYPE = 'AdamW'
CFG.TRAIN.OPTIM.PARAM = {
    'lr': 0.001,
    'weight_decay': 1e-4,
}

# Learning rate scheduler settings
CFG.TRAIN.LR_SCHEDULER = EasyDict()
CFG.TRAIN.LR_SCHEDULER.TYPE = 'CosineAnnealingLR'
CFG.TRAIN.LR_SCHEDULER.PARAM = {
    'T_max': NUM_EPOCHS,
    'eta_min': 1e-5,
}

CFG.TRAIN.CLIP_GRAD_PARAM = {
    'max_norm': 5.0
}
CFG.TRAIN.DATA = EasyDict()
CFG.TRAIN.DATA.BATCH_SIZE = 64
CFG.TRAIN.DATA.SHUFFLE = True

############################## Validation Configuration ##############################
CFG.VAL = EasyDict()
CFG.VAL.INTERVAL = 1
CFG.VAL.DATA = EasyDict()
CFG.VAL.DATA.BATCH_SIZE = 64

############################## Test Configuration ##############################
CFG.TEST = EasyDict()
CFG.TEST.INTERVAL = 1
CFG.TEST.DATA = EasyDict()
CFG.TEST.DATA.BATCH_SIZE = 64

############################## Evaluation Configuration ##############################
CFG.EVAL = EasyDict()
CFG.EVAL.HORIZONS = [3, 6, 12]
CFG.EVAL.USE_GPU = True


# ===== PeriContext P0 auto-generated override (gen_backbone_0307.py) =====
CFG.MODEL.PARAM['use_bie'] = False
CFG.MODEL.PARAM['use_iam'] = False
CFG.DESCRIPTION = 'PeriContext P0 [pcbackbone] use_bie=False, use_iam=False seed3'
