MODEL_DIR = './models'
# RAW_DATA_DIR = './raw_data'
# RAW_DATA_DIR = '/root/autodl-tmp/programs_processed_precond_nograb_morepreconds'
DATASPLITS_DIR = './runs/datasplit'
DATASET_DIR = './runs/dataset'
FINTUNE_DIR = './runs/finetune'
TEST_DIR = './runs/test'

import random, torch, os
import numpy as np


class Config:
    # to access a dict with object.key
    def __init__(self, dictionary):
        self.__dict__ = dictionary


def set_seed(seed_value):
    random.seed(seed_value)
    np.random.seed(seed_value)
    torch.manual_seed(seed_value)
    os.environ["PYTHONHASHSEED"] = str(seed_value)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False