import torch
from torch import nn
class QNetwork(nn.Module):

    def __init__(self, in_channels: int, n_actions: int):
        super().__init__()
        self.conv = nn.Conv2d(in_channels, 16, kernel_size=3, stride=1)
        self.fc = nn.Linear(16 * 8 * 8, 128)
        self.out = nn.Linear(128, n_actions)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        h = torch.relu(self.conv(x))
        h = torch.relu(self.fc(h.flatten(1)))
        return self.out(h)
