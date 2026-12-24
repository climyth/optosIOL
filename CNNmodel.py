import torchvision
import torch
import torch.nn as nn

# Backbone = EfficientNet B3 버전
class OptosModel(nn.Module):
    def __init__(self):
        super(OptosModel, self).__init__()
        self.encoder = torchvision.models.efficientnet_b3()
        self.fcn = nn.Sequential(
            nn.Linear(1001, 512),
            nn.ReLU(),
            nn.Linear(512, 128),
            nn.ReLU(),
            nn.Linear(128, 1),
            nn.Sigmoid()
            )

    def forward(self, x_img, x_age):
        cnn_out = self.encoder(x_img)
        combined = torch.cat((cnn_out, x_age), 1)
        out = self.fcn(combined)
        return out
