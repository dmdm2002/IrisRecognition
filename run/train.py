import torch
import torch.nn as nn
import torchbnn as bnn
import torch.optim as optim
import torch.nn.functional as F
from pandas.core.strings.accessor import cat_core
from torch.utils.tensorboard import SummaryWriter

import tqdm
import copy
import os
import  timm
import numpy as np

from models import ConvNext, SwinV2
from torchmetrics.classification import Accuracy
from data.dataset import get_loader
from utils.metrics import Metrics, euclidean_distance
from utils.config import save_configs
from utils.logger import logging_tensorboard, logging_txt, logging_print


class Train:
    def __init__(self, config: dict):
        self.config = config
        self.device = config['device']
        self.model = SwinV2(use_bnn=self.config['use_bnn'], classes=self.config['classes']).to(self.device)

        if self.config['use_bnn']:
            checkpoint = torch.load(f"E:/6th/backup/SwinV2/1-fold/ckp/full/29.pth", map_location=self.config['device'])
            self.model.load_state_dict(checkpoint["model_state_dict"])
            pretrained_fc1 = self.model.model.head[0].state_dict()
            pretrained_fc2 = self.model.model.head[1].state_dict()

            self.model.model.head = nn.Sequential(bnn.BayesLinear(prior_mu=0, prior_sigma=0.1,
                                                                  in_features=self.model.model.head[0].in_features, out_features=self.model.model.head[0].in_features),
                                                  bnn.BayesLinear(prior_mu=0, prior_sigma=0.1,
                                                                  in_features=self.model.model.head[1].in_features, out_features=self.config['classes']),
                                                  ).to(self.config['device'])

            # μ 값에 pretrained weight를 복사
            self.model.model.head[0].weight_mu.data.copy_(pretrained_fc1['weight'])
            self.model.model.head[0].bias_mu.data.copy_(pretrained_fc1['bias'])
            self.model.model.head[1].weight_mu.data.copy_(pretrained_fc2['weight'])
            self.model.model.head[1].bias_mu.data.copy_(pretrained_fc2['bias'])

        # self.model = timm.create_model('convnext_small.fb_in22k', pretrained=True, num_classes=self.config['classes']).to(self.device)
        print(self.model)

        # ----------------------------------------------------------------------------------------------
        # ------------------------------- Setting Train Param and Loader -------------------------------
        # ----------------------------------------------------------------------------------------------
        self.tr_loader = get_loader(
            train=True,
            image_size=self.config['image_size'],
            batch_size=self.config['batch_size'],
            path=self.config['tr_dataset_path'],
        )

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

        self.optimizer = optim.AdamW(self.model.parameters(), lr=float(self.config['lr']), weight_decay=0.0001)
        self.scheduler = torch.optim.lr_scheduler.StepLR(self.optimizer, step_size=7, gamma=0.1)

        self.criterion = nn.CrossEntropyLoss()
        self.kl_loss = bnn.BKLLoss(reduction='mean', last_layer_only=False)
        self.kl_weight = 0.01

        self.metrics = Metrics()
        self.accuracy = Accuracy(task="multiclass", num_classes=self.config['classes']).to(self.device)

        if self.config['do_logging']:
            os.makedirs(f"{self.config['log_path']}/tensorboard", exist_ok=True)
            self.summary = SummaryWriter(f"{self.config['log_path']}/tensorboard")
            save_configs(self.config)

        if self.config['do_ckp_save']:
            os.makedirs(f"{self.config['ckp_path']}", exist_ok=True)

    def fit_one_epoch(self, epoch: int, train_score: dict):
        self.model.train()
        
        loss_avg, acc_avg = 0, 0
        
        pbar = tqdm.tqdm(self.tr_loader, desc=f"Train[{epoch}/{self.config['num_epochs']}]")
        for step, (images, labels, _) in enumerate(pbar):
            images, labels = images.to(self.device), labels.to(self.device)

            logit = self.model(images)

            ce = self.criterion(logit, labels)
            kl = self.kl_loss(self.model)
            loss = ce + (self.kl_weight * kl)
            self.accuracy.update(logit.argmax(1), labels)

            loss_avg += loss.item()

            self.optimizer.zero_grad()
            loss.backward()
            self.optimizer.step()

            pbar.set_postfix({
                'loss': loss_avg / (step+1),
                'acc': self.accuracy.compute().item()
            })

        train_score.update({
            'epoch': epoch,
            'loss': loss_avg / len(self.tr_loader),
            'acc': self.accuracy.compute().item()
        })
        self.scheduler.step(epoch)
        self.accuracy.reset()

        return train_score

    def inference(self, loader, test_score, epoch):
        # 모델 복사 및 분류기 제거
        eval_model = copy.deepcopy(self.model)
        eval_model.model.head[1] = nn.Identity()
        eval_model = eval_model.to(self.device)
        eval_model.eval()

        # 전체 feature 추출
        features_list, labels_list, names_list = [], [], []
        pbar_test = tqdm.tqdm(loader, desc=f"Inference[{epoch}/{self.config['num_epochs']}]")
        with torch.no_grad():
            for images, labels, img_names in pbar_test:
                images = images.to(self.device)
                features = eval_model(images).cpu().numpy()
                features_list.append(features)
                labels_list.append(labels.cpu().numpy())
                names_list.extend(img_names)

        features = np.vstack(features_list)
        labels = np.hstack(labels_list)

        # 클래스별 center image index 선정
        enrolled_images = []
        for class_label in np.unique(labels):
            class_indices = np.where(labels==class_label)[0] # 특정 label index 찾기
            class_features = features[class_indices] # 특정 label feature indexing

            # 중심 이미지 찾기
            mean_dists = []
            for i in range(len(class_indices)):
                dists = [euclidean_distance(class_features[i], class_features[j])for j in range(len(class_indices)) if i!=j]
                mean_dists.append(np.mean(dists))

            center_idx = class_indices[np.argmin(mean_dists)]
            enrolled_images.append(center_idx)

        # enrolled 이미지 기준으로 genuine / imposter 비교
        for i, enrolled_index in enumerate(tqdm.tqdm(enrolled_images, desc='Compute EER, AUC')):
            anchor_feat = features[enrolled_index]
            anchor_label = labels[enrolled_index]

            # Genuine 비교 (등록 이미지는 제외)
            genuine_indices = np.where(labels == anchor_label)[0]
            for index in genuine_indices:
                if index == enrolled_index:
                    continue
                dist = euclidean_distance(anchor_feat, features[index])
                self.metrics.update(dist, 0)  # ✅ label=0: genuine

            # Imposter 비교 (등록 이미지는 제외)
            imposter_indices = np.where((labels != anchor_label) & (~np.isin(np.arange(len(labels)), enrolled_images)))[0]
            for index in imposter_indices:
                dist = euclidean_distance(anchor_feat, features[index])
                self.metrics.update(dist, 1)  # ✅ label=1: imposter

        # Metric 계산
        eer, auc, threshold = self.metrics.compute()
        test_score.update({
            'epoch': epoch,
            'eer': eer,
            'auc': auc,
            'eer_threshold': threshold
        })
        self.metrics.reset()

        return test_score

    def fit(self):
        train_score = {}
        test_score = {}
        best_score = {'epoch': 0, 'eer': 100000000, 'auc': 0, 'eer_threshold': 0}

        for epoch in range(self.config['num_epochs']+1):
            train_score = self.fit_one_epoch(epoch, train_score)
            test_score = self.inference(self.te_loader, test_score, epoch)

            if best_score['eer'] > test_score['eer']:
                best_score = copy.deepcopy(test_score)

            if self.config['do_logging']:
                logging_tensorboard(self.summary, train_score, epoch, cate='Train')
                logging_tensorboard(self.summary, test_score, epoch, cate='Test')
                logging_tensorboard(self.summary, best_score, epoch, cate='best')

            if self.config['do_logging_txt']:
                f = open(f"{self.config['log_path']}/ACC_LOSS_LOG.txt", 'a', encoding='utf-8')
                logging_txt(train_score, f, cate='Train')
                logging_txt(test_score, f, cate='Test')
                logging_txt(best_score, f, cate='best')
                f.close()

            if self.config['do_print']:
                print('=' * 50)
                logging_print(train_score, cate='Train')
                logging_print(test_score, cate='Test')
                logging_print(best_score, cate='best')
                print('=' * 50)

            if self.config['do_ckp_save']:
                os.makedirs(f"{self.config['ckp_path']}/full", exist_ok=True)
                os.makedirs(f"{self.config['ckp_path']}/head", exist_ok=True)
                torch.save(
                    {
                        "adam_state_dict": self.optimizer.state_dict(),
                        "epoch": epoch,
                        "model_state_dict": self.model.state_dict()
                    },
                    os.path.join(f"{self.config['ckp_path']}/full", f"{epoch}.pth"),
                )

                torch.save(
                    {
                        "epoch": epoch,
                        "model_head_state_dict": self.model.model.head[0].state_dict()
                    },
                    os.path.join(f"{self.config['ckp_path']}/head", f"{epoch}_head.pth"),
                )
        

