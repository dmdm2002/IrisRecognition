import os
import gc
import time
import torch
from numba import cuda

# fkd_lambda = [0.05, 0.1, 0.2, 0.3]
# cls_lambda = [0.95, 0.9, 0.8, 0.7]

folds = ['1-fold']

for fold in folds:
    device = cuda.get_current_device()
    device.reset()

    torch.cuda.empty_cache()
    gc.collect()

    path = (f'E:/6th/backup/SwinV2-BNN/{fold}/')
    os.system(f'python ./main.py --path={path} --device=cuda --fold={fold}')

    time.sleep(3)
