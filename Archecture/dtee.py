import torch
import torch.nn as nn
import torch.nn.functional as F

class DynamicTopologyEvolutionEngine(nn.Module):
    """
    Dynamic Topology Evolution Engine (DTEE) (Section 3.3).
    Models continuous topology reasoning via:
    1. Topology State Field: S_t = Psi(H_d)
    2. Structural Drift Tensor: D_t = S_t - S_{t-1}
    3. Topology Evolution Field: T_t = Phi(S_t, D_t)
    4. Adaptive Hyperedge Regeneration: E_t = Gamma(T_t, E)
    5. Structural Continuity Memory: M_t^Topo = lambda * S_t + (1 - lambda) * E_t
    """
    def __init__(self, hidden_dim=64, continuity_lambda=0.85):
        super().__init__()
        self.hidden_dim = hidden_dim
        self.continuity_lambda = continuity_lambda

        # Psi: Topology perception function (Eq. 5)
        self.psi = nn.Sequential(
            nn.Linear(hidden_dim, hidden_dim),
            nn.LayerNorm(hidden_dim),
            nn.Tanh()
        )

        # Phi: Topology evolution reasoning function (Eq. 7)
        self.phi = nn.Sequential(
            nn.Linear(hidden_dim * 2, hidden_dim),
            nn.LayerNorm(hidden_dim),
            nn.GELU(),
            nn.Linear(hidden_dim, hidden_dim)
        )

        # Gamma: Adaptive hyperedge regeneration projection (Eq. 8)
        self.gamma = nn.Sequential(
            nn.Linear(hidden_dim, hidden_dim),
            nn.LayerNorm(hidden_dim),
            nn.GELU()
        )

    def forward(self, Hd, H_seq=None):
        """
        Hd: (B, N, D) current dynamic hypergraph representation
        H_seq: (B, T, N, D) temporal sequence of hypergraph states
        Returns:
            Mt_topo: (B, N, D) dynamic traffic topology graph representation
        """
        B, N, D = Hd.shape

        # 1. Topology State Field S_t = Psi(Hd) (Eq. 5)
        St = self.psi(Hd) # (B, N, D)

        # 2. Structural Drift Tensor D_t = S_t - S_{t-1} (Eq. 6)
        if H_seq is not None and H_seq.size(1) >= 2:
            St_prev = self.psi(H_seq[:, -2, :, :])
            Dt = St - St_prev
        else:
            Dt = torch.zeros_like(St)

        # 3. Topology Evolution Field T_t = Phi(S_t, D_t) (Eq. 7)
        feat_cat = torch.cat([St, Dt], dim=-1)
        Tt = self.phi(feat_cat) # (B, N, D)

        # 4. Adaptive Hyperedge Regeneration E_t = Gamma(T_t, E) (Eq. 8)
        Et = self.gamma(Tt) # (B, N, D)

        # 5. Structural Continuity Memory update (Eq. 9)
        Mt_topo = self.continuity_lambda * St + (1.0 - self.continuity_lambda) * Et
        return Mt_topo
