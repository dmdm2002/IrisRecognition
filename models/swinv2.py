import math

import torch
import torch.nn as nn
import torchbnn as bnn
from torchvision.models import swin_v2_s


class SwinV2(nn.Module):
    def __init__(self, use_bnn=False, classes=409):
        super().__init__()
        self.model = swin_v2_s(weights='IMAGENET1K_V1')
        self.model.head = nn.Sequential(
            nn.Linear(self.model.head.in_features, self.model.head.in_features),
            nn.Linear(self.model.head.in_features,classes),
        )

        # Head에 포함된 Linear layer만 초기화
        for layer in self.model.head:
            if isinstance(layer, nn.Linear):
                nn.init.kaiming_normal_(layer.weight, mode='fan_out', nonlinearity='relu')
                if layer.bias is not None:
                    nn.init.constant_(layer.bias, 0)

        print(self.model)

    def forward(self, x):
        return self.model(x)


if __name__ == '__main__':
    SwinV2(use_bnn=True, classes=409)

