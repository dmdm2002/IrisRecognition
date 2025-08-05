import torch.nn as nn

import torchbnn as bnn
from torchhk import transform_model



def cnn2bnn(model):
    # Convert Linear -> BayesLinear
    return transform_model(model, nn.Linear, bnn.BayesLinear,
                    args={"prior_mu": 0, "prior_sigma": 0.1, "in_features": ".in_features",
                          "out_features": ".out_features", "bias": ".bias"
                          },
                    attrs={"weight_mu": ".weight"})

