import torch
import torch.nn as nn

import tqdm
import os
import copy

from models import ConvNext
from data.dataset import get_loader
from utils.metrics import Metrics, euclidean_distance
from utils.config import get_configs
from utils.logger import logging_print


class Test:
    def __init__(self, config: dict):
        self.config = config
        self.device = config['device']
        self.model = ConvNext(use_bnn=self.config['use_bnn'], classes=self.config['classes']).to(self.device)

        # ----------------------------------------------------------------------------------------------
        # ------------------------------- Setting Train Param and Loader -------------------------------
        # ----------------------------------------------------------------------------------------------
        self.te_loader = get_loader(
            train=False,
            image_size=self.config['image_size'],
            batch_size=self.config['batch_size'],
            path=self.config['te_dataset_path'],
        )

        self.enrolled_loader = get_loader(
            train=False,
            image_size=self.config['image_size'],
            batch_size=self.config['batch_size'],
            path=self.config['enrolled_dataset_path'],
        )

        self.metrics = Metrics()

        if self.config['do_ckp_save']:
            os.makedirs(f"{self.config['ckp_path']}", exist_ok=True)

    def inference(self, loader, test_score, epoch):
        checkpoint = torch.load(f"{self.config['ckp_path']}/full/{epoch}.pth", map_location=self.config['device'])
        self.model.load_state_dict(checkpoint["model_state_dict"])
        # 모델 복사 및 분류기 제거
        eval_model = copy.deepcopy(self.model)
        eval_model.head = nn.Identity()
        eval_model = eval_model.to(self.device)
        eval_model.eval()

        # Step 1: Enroll feature bank
        enrolled_features = {}  # {label: feature}
        pbar_enrolled = tqdm.tqdm(self.enrolled_loader,
                                  desc=f"Build Enrollment Feature Bank[{epoch}/{self.config['num_epochs']}]")
        with torch.no_grad():
            for images, labels, img_names in pbar_enrolled:
                images = images.to(self.device)
                features = eval_model(images).cpu().numpy()
                for i in range(images.size(0)):
                    enrolled_features[labels[i].item()] = (features[i], img_names[i])

        # Step 2: Inference & Evaluation
        pbar_test = tqdm.tqdm(loader, desc=f"Inference[{epoch}/{self.config['num_epochs']}]")
        with torch.no_grad():
            for images, labels, img_names in pbar_test:
                images = images.to(self.device)
                features = eval_model(images).cpu().numpy()

                for i in range(len(images)):
                    label = labels[i].item()
                    feature = features[i]
                    test_img_name = img_names[i]

                    # Genuine
                    if label in enrolled_features:
                        enrolled_feat, enrolled_name = enrolled_features[label]

                        if test_img_name != enrolled_name:
                            dist = euclidean_distance(feature, enrolled_feat)
                            self.metrics.update(dist, 0)  # ✅ label=0: genuine

                    # Imposter (optional: sample or loop all)
                    for other_label, (other_feature, _) in enrolled_features.items():
                        if other_label != label:
                            dist = euclidean_distance(feature, other_feature)
                            self.metrics.update(dist, 1)  # ✅ label=1: imposter

            # Metric 계산
            eer, auc, eer_threshold = self.metrics.compute()
            test_score.update({
                'epoch': epoch,
                'eer': eer,
                'auc': auc,
                'eer_threshold': eer_threshold
            })

            self.metrics.reset()

        return test_score

    def fit(self):
        test_score = {'epoch': 0, 'loss': 0, 'eer': 0, 'auc': 0, 'eer_threshold': 0}

        for epoch in range(self.config['num_epochs']):
            test_score = self.inference(self.te_loader, test_score, epoch)

            if self.config['do_print']:
                print('=' * 100)
                logging_print(test_score, cate='Test')


if __name__ == '__main__':
    config = get_configs('E:/6th/backup/ConvNext/1-fold/log/train_parameters.yml')

    torch.manual_seed(config['seed'])
    torch.cuda.manual_seed(config['seed'])

    te = Test(config)
    te.fit()
