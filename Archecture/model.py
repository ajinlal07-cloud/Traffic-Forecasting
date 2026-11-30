import torch
import torch.nn as nn
import torch.nn.functional as F

from .dht import DynamicHypergraphTransformer
from .dtee import DynamicTopologyEvolutionEngine
from .ecim import EnvironmentalCascadeIntelligenceModule
from .atrm import AdaptiveTrafficRegimeModelling

class MultiHorizonPredictionHead(nn.Module):
    """
    Unified Multi-Horizon Prediction Head (Section 3.6).
    Simultaneously forecasts traffic flow for 5-min, 15-min, 30-min, and 60-min horizons.
    Y = F(Z_t) = [Y_5, Y_15, Y_30, Y_60] in R^{B x 4 x N} (Eq. 20, 21).
    """
    def __init__(self, hidden_dim=64, num_horizons=4):
        super().__init__()
        self.num_horizons = num_horizons
        # Multi-horizon shared MLP representation
        self.shared_mlp = nn.Sequential(
            nn.Linear(hidden_dim, hidden_dim),
            nn.LayerNorm(hidden_dim),
            nn.GELU()
        )
        # Dedicated prediction projection for each forecasting horizon
        self.horizon_heads = nn.ModuleList([
            nn.Sequential(
                nn.Linear(hidden_dim, hidden_dim // 2),
                nn.Tanh(),
                nn.Linear(hidden_dim // 2, 1)
            ) for _ in range(num_horizons)
        ])

    def forward(self, Zt):
        """
        Zt: (B, N, D) Regime-Aware Traffic Representation
        Returns:
            delta_Y: (B, 4, N) multi-horizon flow variations
        """
        B, N, D = Zt.shape
        feat = self.shared_mlp(Zt) # (B, N, D)
        preds = []
        for head in self.horizon_heads:
            p = head(feat).squeeze(-1) # (B, N)
            preds.append(p)
        delta_Y = torch.stack(preds, dim=1) # (B, 4, N)
        return delta_Y


class AdaptiveEvolutionFeedback(nn.Module):
    """
    Adaptive Evolution Feedback (AEF) Mechanism (Section 3.7 & 3.8).
    Extracts optimization knowledge to refine the reasoning behavior of
    DTEE, ECIM, and ATRM in a closed-loop co-evolution formulation.
    """
    def __init__(self, hidden_dim=64):
        super().__init__()
        self.feedback_proj = nn.Sequential(
            nn.Linear(hidden_dim, hidden_dim),
            nn.Tanh()
        )

    def forward(self, Zt, loss_scalar=0.0):
        scale = torch.sigmoid(torch.tensor(loss_scalar, device=Zt.device)) if isinstance(loss_scalar, float) else torch.sigmoid(loss_scalar)
        feedback = self.feedback_proj(Zt) * scale
        return feedback


class DTEC_HLN(nn.Module):
    """
    Dynamic Topology Evolution and Context-Aware Hierarchical Learning Network (DTEC-HLN).
    Jointly models:
      1. Dynamic Topology Evolution Engine (DTEE)
      2. Environmental Cascade Intelligence Module (ECIM)
      3. Adaptive Traffic Regime Modelling (ATRM)
      4. Dynamic Hypergraph Transformer (DHT) Backbone
      5. Unified Multi-Horizon Prediction Head (5, 15, 30, 60 min)
      6. Adaptive Evolution Feedback (AEF) Closed-Loop Co-evolution
    """
    def __init__(
        self,
        num_nodes,
        in_dim=3,
        env_dim=6,
        hidden_dim=64,
        num_heads=4,
        num_layers=2,
        num_horizons=4,
        continuity_lambda=0.85,
        regime_beta=0.80,
        dropout=0.1
    ):
        super().__init__()
        self.num_nodes = num_nodes
        self.hidden_dim = hidden_dim

        # 1. DHT Backbone
        self.dht = DynamicHypergraphTransformer(
            in_dim=in_dim,
            hidden_dim=hidden_dim,
            num_heads=num_heads,
            num_layers=num_layers,
            dropout=dropout
        )

        # 2. Dynamic Topology Evolution Engine (DTEE)
        self.dtee = DynamicTopologyEvolutionEngine(
            hidden_dim=hidden_dim,
            continuity_lambda=continuity_lambda
        )

        # 3. Environmental Cascade Intelligence Module (ECIM)
        self.ecim = EnvironmentalCascadeIntelligenceModule(
            hidden_dim=hidden_dim,
            env_dim=env_dim
        )

        # 4. Adaptive Traffic Regime Modelling (ATRM)
        self.atrm = AdaptiveTrafficRegimeModelling(
            hidden_dim=hidden_dim,
            beta=regime_beta
        )

        # 5. Unified Multi-Horizon Prediction Head
        self.pred_head = MultiHorizonPredictionHead(
            hidden_dim=hidden_dim,
            num_horizons=num_horizons
        )

        # 6. Adaptive Evolution Feedback (AEF)
        self.aef = AdaptiveEvolutionFeedback(hidden_dim=hidden_dim)

    def forward(self, x, x_env, H_inc):
        """
        x: (B, T, N, F_traffic)
        x_env: (B, T, N, F_env)
        H_inc: (N, M) hyperedge incidence matrix
        Returns:
            Y: (B, 4, N) predicted traffic flow for 5, 15, 30, 60 min
            aux_outputs: dict with confidence, regimes, topology state
        """
        # Step 1: Dynamic Hypergraph Transformer Backbone
        Hd, H_seq = self.dht(x, H_inc)

        # Step 2: Dynamic Topology Evolution Engine
        Mt_topo = self.dtee(Hd, H_seq)

        # Step 3: Environmental Cascade Intelligence Module
        Rt = self.ecim(Mt_topo, x_env)

        # Step 4: Adaptive Traffic Regime Modelling
        Zt, kappa, regime_probs = self.atrm(Rt, H_seq)

        # Step 5: Unified Multi-Horizon Prediction Head with Physical Residual Anchoring
        # Base physical traffic flow: last observed timestep (B, N) expanded to (B, 4, N)
        base_flow = x[:, -1, :, 0].unsqueeze(1).expand(-1, 4, -1)
        delta_Y = self.pred_head(Zt)
        Y_pred = base_flow + delta_Y

        # Step 6: Feedback signal for closed-loop modulation
        feedback = self.aef(Zt)

        return Y_pred, {
            'confidence': kappa,
            'regimes': regime_probs,
            'Mt_topo': Mt_topo,
            'feedback': feedback
        }
