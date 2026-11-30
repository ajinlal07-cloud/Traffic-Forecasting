import torch
import torch.nn as nn
import torch.nn.functional as F

class AdaptiveTrafficRegimeModelling(nn.Module):
    """
    Adaptive Traffic Regime Modelling (ATRM) (Section 3.5).
    Learns dynamic transitions between traffic operating regimes:
    (free-flow, congestion formation, peak hour congestion, incident, recovery)
    via:
    1. Latent Regime Field: L_t = Upsilon(R_t)
    2. Regime Transition Field: T_t = Xi(L_t, L_{t-1})
    3. Adaptive Regime Memory: M_t^Reg = Gamma(T_t, M_{t-1}^Reg)
    4. Predictive Confidence Field: kappa_t = Omega(M_t^Reg)
    5. Regime-Aware Traffic Representation: Z_t = Lambda(M_t^Reg, kappa_t)
    """
    def __init__(self, hidden_dim=64, num_regimes=5, beta=0.80):
        super().__init__()
        self.hidden_dim = hidden_dim
        self.num_regimes = num_regimes
        self.beta = beta

        # Upsilon: Latent regime discovery function (Eq. 15)
        self.upsilon = nn.Sequential(
            nn.Linear(hidden_dim, num_regimes),
            nn.Softmax(dim=-1)
        )
        self.regime_embeddings = nn.Parameter(torch.randn(num_regimes, hidden_dim) * 0.05)

        # Xi: Regime transition reasoning function (Eq. 16)
        self.xi = nn.Sequential(
            nn.Linear(hidden_dim * 2, hidden_dim),
            nn.LayerNorm(hidden_dim),
            nn.GELU()
        )

        # Omega: Predictive confidence calibration function (Eq. 18)
        self.omega = nn.Sequential(
            nn.Linear(hidden_dim, hidden_dim // 2),
            nn.ReLU(),
            nn.Linear(hidden_dim // 2, 1),
            nn.Sigmoid()
        )

        # Lambda: Regime representation synthesis function (Eq. 19)
        self.lambda_synth = nn.Sequential(
            nn.Linear(hidden_dim * 2, hidden_dim),
            nn.LayerNorm(hidden_dim),
            nn.GELU()
        )

    def forward(self, Rt, H_seq=None):
        """
        Rt: (B, N, D) Environmental Intelligence Representation from ECIM
        Returns:
            Zt: (B, N, D) Regime-Aware Traffic Representation
            kappa: (B, N, 1) Predictive confidence values
            regime_probs: (B, N, num_regimes) Operating regime probabilities
        """
        B, N, D = Rt.shape

        # 1. Latent Regime Field L_t = Upsilon(R_t) (Eq. 15)
        regime_probs = self.upsilon(Rt) # (B, N, K)
        Lt = torch.matmul(regime_probs, self.regime_embeddings) # (B, N, D)

        # 2. Regime Transition Field T_t = Xi(L_t, L_{t-1}) (Eq. 16)
        if H_seq is not None and H_seq.size(1) >= 2:
            Rt_prev = H_seq[:, -2, :, :]
            probs_prev = self.upsilon(Rt_prev)
            Lt_prev = torch.matmul(probs_prev, self.regime_embeddings)
        else:
            Lt_prev = Lt

        Tt = self.xi(torch.cat([Lt, Lt_prev], dim=-1)) # (B, N, D)

        # 3. Adaptive Regime Memory (Eq. 17)
        Mt_reg = self.beta * Lt + (1.0 - self.beta) * Tt

        # 4. Predictive Confidence Field kappa_t = Omega(Mt_reg) (Eq. 18)
        kappa = self.omega(Mt_reg) # (B, N, 1)

        # 5. Regime-Aware Traffic Representation Z_t = Lambda(Mt_reg, kappa_t) (Eq. 19)
        calibrated_regime = Mt_reg * kappa + Rt * (1.0 - kappa)
        Zt = self.lambda_synth(torch.cat([calibrated_regime, Rt], dim=-1)) # (B, N, D)

        return Zt, kappa, regime_probs
