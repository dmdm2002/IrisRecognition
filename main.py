from utils.config import get_configs
from run.train import Train

import argparse
import torch
import gc
import sys


if __name__ == '__main__':
    torch.cuda.empty_cache()
    gc.collect()

    parser = argparse.ArgumentParser(description='Train')
    parser.add_argument('--path', type=str, required=True, help='이미지 폴더 경로를 입력하세요')
    parser.add_argument('--device', type=str, default='cuda', help='Device to use')
    parser.add_argument('--fold', type=str, default='1-fold', help='Fold to use')

    args = parser.parse_args()

    config = get_configs('./config.yml')

    torch.manual_seed(config['seed'])
    torch.cuda.manual_seed(config['seed'])

    config['device'] = args.device
    config['fold'] = args.fold

    if args.fold == '1-fold':
        config['tr_dataset_path'] = f'E:/dataset/Ocular/Recognition/CASIA-Iris_Lamp/db1_classify'
        config['te_dataset_path'] = f'E:/dataset/Ocular/Recognition/CASIA-Iris_Lamp/db2_classify'
        config['enrolled_dataset_path'] = f'E:/dataset/Ocular/Recognition/CASIA-Iris_Lamp/enrolled_images/db2_classify'
        config['classes'] = 408
    else:
        config['tr_dataset_path'] = f'E:/dataset/Ocular/Recognition/CASIA-Iris_Lamp/db2_classify'
        config['te_dataset_path'] = f'E:/dataset/Ocular/Recognition/CASIA-Iris_Lamp/db1_classify'
        config['enrolled_dataset_path'] = f'E:/dataset/Ocular/Recognition/CASIA-Iris_Lamp/enrolled_images/db1_classify'
        config['classes'] = 408

    config['ckp_path'] = f'{args.path}/ckp'
    config['log_path'] = f'{args.path}/log'

    train = Train(config)
    train.fit()

    sys.exit()
