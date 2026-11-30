import torch
import torch.nn as nn
import torch.nn.functional as F

class EnvironmentalCascadeIntelligenceModule(nn.Module):
    """
    Environmental Cascade Intelligence Module (ECIM) (Section 3.4).
    Models environmental causality across the transportation network via:
    1. Environmental Context Field: C_t = Theta(M_t^Topo, X_env)
    2. Disturbance Activation Field: A_t = Lambda(C_t)
    3. Contextual Evolution Field: P_t = Pi(A_t, M_t^Topo)
    4. Interaction Equilibrium Field: Q_t = Omega(P_t)
    5. Environmental Intelligence Representation: R_t = Phi(C_t, Q_t)
    """
    def __init__(self, hidden_dim=64, env_dim=6):
        super().__init__()
        self.hidden_dim = hidden_dim
        # Environmental feature projection
        self.env_proj = nn.Sequential(
            nn.Linear(env_dim, hidden_dim),
            nn.LayerNorm(hidden_dim),
            nn.GELU()
        )

        # Theta: Context perception function (Eq. 10)
        self.theta = nn.Sequential(
            nn.Linear(hidden_dim * 2, hidden_dim),
            nn.LayerNorm(hidden_dim),
            nn.GELU()
        )

        # Lambda: Disturbance activation reasoning function (Eq. 11)
        self.lambda_act = nn.Sequential(
            nn.Linear(hidden_dim, hidden_dim),
            nn.Sigmoid()
        )

        # Pi: Contextual evolution reasoning function (Eq. 12)
        self.pi = nn.Sequential(
            nn.Linear(hidden_dim * 2, hidden_dim),
            nn.LayerNorm(hidden_dim),
            nn.GELU()
        )

        # Omega: Interaction equilibrium reasoning function (Eq. 13)
        self.omega = nn.Sequential(
            nn.Linear(hidden_dim, hidden_dim),
            nn.LayerNorm(hidden_dim),
            nn.Tanh()
        )

        # Phi: Environmental intelligence synthesis function (Eq. 14)
        self.phi_synth = nn.Sequential(
            nn.Linear(hidden_dim * 2, hidden_dim),
            nn.LayerNorm(hidden_dim),
            nn.GELU()
        )

    def forward(self, Mt_topo, X_env):
        """
        Mt_topo: (B, N, D) dynamic traffic topology graph from DTEE
        X_env: (B, T, N, F_env) environmental feature observations
        Returns:
            Rt: (B, N, D) Environmental Intelligence Representation
        """
        B, N, D = Mt_topo.shape
        # Pool environmental features over temporal history
        if X_env.dim() == 4:
            env_mean = torch.mean(X_env, dim=1) # (B, N, F_env)
        else:
            env_mean = X_env

        env_feat = self.env_proj(env_mean) # (B, N, D)

        # 1. Environmental Context Field C_t = Theta(Mt_topo, X_env) (Eq. 10)
        Ct = self.theta(torch.cat([Mt_topo, env_feat], dim=-1)) # (B, N, D)

        # 2. Disturbance Activation Field A_t = Lambda(C_t) (Eq. 11)
        # Selectively activates influential disturbances (e.g. rainstorms, low visibility)
        gate = self.lambda_act(Ct)
        At = Ct * gate # (B, N, D)

        # 3. Contextual Evolution Field P_t = Pi(A_t, M_t^Topo) (Eq. 12)
        # Propagates activated disturbances across evolving higher-order topology
        Pt = self.pi(torch.cat([At, Mt_topo], dim=-1)) # (B, N, D)

        # 4. Interaction Equilibrium Field Q_t = Omega(P_t) (Eq. 13)
        # Evaluates balanced multi-cascade influence (reinforcement/attenuation)
        Qt = self.omega(Pt) # (B, N, D)

        # 5. Environmental Intelligence Representation R_t = Phi(C_t, Q_t) (Eq. 14)
        Rt = self.phi_synth(torch.cat([Ct, Qt], dim=-1)) # (B, N, D)
        return Rt
