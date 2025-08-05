import torch
import torch.nn as nn

import timm


class ConvNext(nn.Module):
    def __init__(self, use_bnn=False, classes=409):
        super().__init__()
        self.model = timm.create_model('convnext_base', pretrained=True, num_classes=classes)

    def forward(self, x):
        return self.model(x)



if __name__ == '__main__':
    ConvNext(use_bnn=False, classes=2)

