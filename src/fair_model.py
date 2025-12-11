import torch
import torch.nn as nn
from sklearn.linear_model import Ridge  # Use Ridge instead of LinearRegression
from sklearn.preprocessing import StandardScaler
import numpy as np

class EcoFairEU(nn.Module):
    def __init__(self, fair_weight=1.0, use_hybrid=True):
        super().__init__()
        self.lstm = nn.LSTM(3, 32, batch_first=True)
        self.fc = nn.Linear(32, 1)

        self.use_hybrid = use_hybrid
        if use_hybrid:
            self.lin = Ridge(alpha=1.0)  # Ridge regression with regularization
            self.scaler = StandardScaler()
        else:
            self.lin = None
            self.scaler = None

        self.fair_weight = fair_weight  # FIXED hyperparameter (not trainable)

    def fit_shallow(self, X_train, y_train):
        """Fit scaler + linear regression outside forward pass."""
        if not self.use_hybrid:
            return

        X_flat = X_train.reshape(len(X_train), -1)
        X_scaled = self.scaler.fit_transform(X_flat)
        self.lin.fit(X_scaled, y_train)

    def forward(self, x, urban_mask, y_batch=None):
        lstm_out, (h, _) = self.lstm(x)
        deep = self.fc(h[-1]).squeeze()

        # Hybrid branch
        if self.use_hybrid:
            x_flat = x.reshape(x.shape[0], -1).cpu().numpy()
            x_scaled = self.scaler.transform(x_flat)
            shallow_np = self.lin.predict(x_scaled)
            shallow = torch.tensor(shallow_np, dtype=torch.float32, device=deep.device)
            pred = 0.7 * deep + 0.3 * shallow
        else:
            pred = deep

        # RMSE-based fairness
        if y_batch is not None:
            urban = urban_mask.bool()
            rural = ~urban

            if urban.any() and rural.any():
                u_pred = pred[urban]
                r_pred = pred[rural]
                u_true = y_batch[urban]
                r_true = y_batch[rural]

                u_rmse = torch.sqrt(torch.mean((u_pred - u_true) ** 2) + 1e-8)
                r_rmse = torch.sqrt(torch.mean((r_pred - r_true) ** 2) + 1e-8)

                fair_loss = self.fair_weight * torch.abs(r_rmse - u_rmse)
            else:
                fair_loss = torch.zeros(1, device=pred.device)
        else:
            fair_loss = torch.zeros(1, device=pred.device)

        return pred, fair_loss
