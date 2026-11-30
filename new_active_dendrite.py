import torch
import torch.nn as nn

class NewActiveDendrite(nn.Module):
    def __init__(self, in_features, num_branches, slope = 1.0):
        super().__init__()

        # Branch weights: maps inputs to dendritic compartments

        self.w_dend = nn.Parameter(torch.randn(num_branches, in_features) * 0.1)

        # Branch bias
        self.bias_dend = nn.Parameter(torch.zeros(num_branches))

        # Slope scaling parameter for active non-linearity
        self.slope = slope

    def forward(self, x):
        # Compute local denritic voltage: 
        v_dend = torch.matmul(x, self.w_dend.T) + self.bias_dend

        # Apply cont. active non-linear activation
        d_active = torch.sigmoid(self.slope * v_dend)

        return d_active