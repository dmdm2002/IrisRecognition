import torch
import torch.nn as nn
from torchvision.models import vit_b_16
from models.model_transform import cnn2bnn


class ViT(nn.Module):
    def __init__(self, bnn=False):
        super().__init__()
        self.model = vit_b_16(weights='IMAGENET1K_V1')

        if bnn:
            self.model.heads = cnn2bnn(self.model.heads)

    def forward(self, x):
        return self.model(x)



if __name__ == '__main__':
    ViT(bnn=True)

