import math
import torch
import torch.nn as nn
import torch.nn.functional as F

class HypergraphConv(nn.Module):
    """
    Hypergraph Convolution Layer.
    Transforms node features using the hyperedge incidence matrix H:
    Node -> Hyperedge -> Node propagation with learnable feature projections.
    """
    def __init__(self, in_dim, out_dim):
        super().__init__()
        self.w_e = nn.Linear(in_dim, out_dim, bias=False)
        self.w_v = nn.Linear(out_dim, out_dim, bias=False)
        self.norm = nn.LayerNorm(out_dim)
        self.act = nn.GELU()

    def forward(self, x, H_inc):
        """
        x: (B, N, D)
        H_inc: (N, M) hyperedge incidence matrix
        """
        B, N, D = x.shape
        # Node to Hyperedge: H_inc^T @ x -> (B, M, D)
        H_t = H_inc.t().unsqueeze(0).expand(B, -1, -1) # (B, M, N)
        edge_feat = torch.bmm(H_t, x) # (B, M, D)
        edge_feat = self.w_e(edge_feat)
        edge_feat = self.act(edge_feat)

        # Hyperedge to Node: H_inc @ edge_feat -> (B, N, D_out)
        H_exp = H_inc.unsqueeze(0).expand(B, -1, -1) # (B, N, M)
        node_feat = torch.bmm(H_exp, edge_feat) # (B, N, D_out)
        node_feat = self.w_v(node_feat)
        out = self.norm(self.act(node_feat) + (x if x.shape[-1] == node_feat.shape[-1] else 0))
        return out


class DynamicHypergraphTransformer(nn.Module):
    """
    Dynamic Hypergraph Transformer (DHT) Backbone (Section 3.2).
    Jointly captures higher-order regional hyperedges and long-range temporal dependencies.
    """
    def __init__(self, in_dim=3, hidden_dim=64, num_heads=4, num_layers=2, dropout=0.1):
        super().__init__()
        self.hidden_dim = hidden_dim
        # Multi-source feature embedding E(X_p) (Eq. 3)
        self.embedding = nn.Sequential(
            nn.Linear(in_dim, hidden_dim),
            nn.LayerNorm(hidden_dim),
            nn.GELU()
        )
        # Temporal position embedding
        self.temporal_pos = nn.Parameter(torch.randn(1, 32, 1, hidden_dim) * 0.02)

        # Spatial-temporal hypergraph attention layers
        self.hyper_convs = nn.ModuleList([
            HypergraphConv(hidden_dim, hidden_dim) for _ in range(num_layers)
        ])

        # Temporal Multi-Head Self Attention
        self.temp_attn = nn.MultiheadAttention(
            embed_dim=hidden_dim,
            num_heads=num_heads,
            dropout=dropout,
            batch_first=True
        )
        self.norm1 = nn.LayerNorm(hidden_dim)
        self.norm2 = nn.LayerNorm(hidden_dim)
        self.dropout = nn.Dropout(dropout)

    def forward(self, x, H_inc):
        """
        x: (B, T, N, F) normalized traffic representation
        H_inc: (N, M) hyperedge incidence matrix
        Returns:
            Hd: (B, N, D) dynamic hypergraph representation (Eq. 4)
            H_seq: (B, T, N, D) embedded sequence for drift tracking
        """
        B, T, N, F = x.shape
        # Feature embedding H_0 = E(X_p)
        h = self.embedding(x) # (B, T, N, D)
        h = h + self.temporal_pos[:, :T, :, :]

        # 1. Temporal attention across history timesteps
        # Reshape to (B * N, T, D)
        h_flat = h.permute(0, 2, 1, 3).reshape(B * N, T, self.hidden_dim)
        attn_out, _ = self.temp_attn(h_flat, h_flat, h_flat)
        h_flat = self.norm1(h_flat + self.dropout(attn_out))
        h = h_flat.reshape(B, N, T, self.hidden_dim).permute(0, 2, 1, 3) # (B, T, N, D)

        # 2. Hypergraph spatial aggregation for each timestep
        h_out = []
        for t in range(T):
            ht = h[:, t, :, :] # (B, N, D)
            for conv in self.hyper_convs:
                ht = conv(ht, H_inc)
            h_out.append(ht)

        H_seq = torch.stack(h_out, dim=1) # (B, T, N, D)
        # Final dynamic hypergraph representation Hd (aggregated over temporal dimension)
        Hd = self.norm2(torch.mean(H_seq, dim=1)) # (B, N, D)
        return Hd, H_seq
