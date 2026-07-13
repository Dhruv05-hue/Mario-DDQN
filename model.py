import torch
import torch.nn as nn

class MarioNet(nn.Module):

    def __init__(self,action_dim):
        super().__init__()

        self.model = nn.Sequential(

            # Feature Extraction
            nn.Conv2d(4, 32, kernel_size=8, stride=4),
            nn.ReLU(),

            nn.Conv2d(32, 64, kernel_size=4, stride=2),
            nn.ReLU(),

            nn.Conv2d(64, 64, kernel_size=3, stride=1),
            nn.ReLU(),

            # Convert 64×7×7 → 3136
            nn.Flatten(),

            # Decision Making
            nn.Linear(3136, 512),
            nn.ReLU(),

            nn.Linear(512, action_dim)

        )

    def forward(self, x):
        return self.model(x)