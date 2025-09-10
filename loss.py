import torch
import torch.nn as nn


class SinkhornLoss(nn.Module):
    """
    The loss function implemented by the Sinkhorn algorithm 
    is used to calculate the optimal transmission distance 
    between two distributions
    """

    def __init__(self, epsilon=0.01, max_iter=100, reduction='mean'):
        """
        Initialize the Sinkhorn loss function

        Parameters:
        epsilon: Regularization parameter, controlling the intensity of entropy regularization
        max_iter: The maximum number of iterations of Sinkhorn
        reduction: Loss reduction method, 'mean' or 'sum'
        """
        super(SinkhornLoss, self).__init__()
        self.epsilon = epsilon
        self.max_iter = max_iter
        self.reduction = reduction

    def forward(self, mu, nu, cost_matrix):
        """
        Calculate the Sinkhorn loss

        Parameters:
        mu: The first distribution, with the shape (batch_size, n)
        nu: The second distribution, with the shape of (batch_size, m)
        cost_matrix: Cost matrix, in the shape of (n, m) or (batch_size, n, m)
        """
        mu = self._normalize(mu)
        nu = self._normalize(nu)

        batch_size = mu.size(0)
        n = mu.size(1)
        m = nu.size(1)

        if cost_matrix.dim() == 2:
            cost_matrix = cost_matrix.unsqueeze(0).expand(batch_size, n, m)

        u = torch.ones_like(mu)
        v = torch.ones_like(nu)

        K = torch.exp(-cost_matrix / self.epsilon)

        for _ in range(self.max_iter):
            u = mu / (torch.bmm(K, v.unsqueeze(2)).squeeze(2) + 1e-8)
            v = nu / (torch.bmm(K.transpose(1, 2), u.unsqueeze(2)).squeeze(2) + 1e-8)

        transport_plan = u.unsqueeze(2) * K * v.unsqueeze(1)

        sinkhorn_dist = torch.sum(transport_plan * cost_matrix, dim=(1, 2))

        if self.reduction == 'mean':
            return torch.mean(sinkhorn_dist)
        elif self.reduction == 'sum':
            return torch.sum(sinkhorn_dist)
        else:
            return sinkhorn_dist

    def _normalize(self, x):

        x = torch.clamp(x, min=1e-8)  
        return x / x.sum(dim=1, keepdim=True)