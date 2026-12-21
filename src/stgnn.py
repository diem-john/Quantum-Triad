"""Shared classical temporal convolution, graph attention, BiLSTM and attention backbone.

The historical QuantumSpatiotemporalGNN name is retained for compatibility.
The backbone itself has no quantum operations or PennyLane dependency.
"""
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch_geometric.nn import GATConv


def batched_edge_index(edge_index, num_graphs, num_nodes):
    """Build an offset edge list for disjoint identical graphs."""
    if (edge_index.ndim != 2 or edge_index.shape[0] != 2 or
        edge_index.dtype != torch.long or num_graphs < 1 or num_nodes < 1):
        raise ValueError("Invalid edge index or graph dimensions.")
    offsets = torch.arange(num_graphs, device=edge_index.device) * num_nodes
    return (edge_index[:, None, :] + offsets[None, :, None]).reshape(2, -1)


class TemporalAttention(nn.Module):
    """
    Calculates attention weights across the temporal dimension of the LSTM output,
    allowing the model to focus on the exact time-step where structural failure becomes inevitable.
    """

    def __init__(self, hidden_size):
        super(TemporalAttention, self).__init__()
        self.attention = nn.Sequential(
            nn.Linear(hidden_size, hidden_size // 2),
            nn.Tanh(),
            nn.Linear(hidden_size // 2, 1)
        )

    def forward(self, lstm_out):
        # lstm_out shape: (Batch*Nodes, seq_len, hidden_size)
        attn_weights = self.attention(lstm_out)
        attn_weights = F.softmax(attn_weights, dim=1)

        # Context vector: Weighted sum of LSTM outputs across time
        context = torch.sum(attn_weights * lstm_out, dim=1)
        return context, attn_weights


class QuantumSpatiotemporalGNN(nn.Module):
    """
    Shared entirely classical spatiotemporal backbone for raw, angle or quantum feature inputs:
    (Batch, Nodes, Channels, Sequence_Length)
    """

    def __init__(
        self, in_channels=4, seq_len=4, conv_out=16, gat_heads=2,
        lstm_hidden=32, dropout=0.2, fusion_a_channels=None,
        fusion_b_channels=None, fusion_b_weight=0.25,
    ):
        super(QuantumSpatiotemporalGNN, self).__init__()

        # Project A and B independently to a shared latent width, then blend
        # with complementary coefficients. For hybrid inputs, in_channels is
        # the fused width, not the raw concatenated input width.
        self.fusion_a_channels = int(fusion_a_channels) if fusion_a_channels is not None else None
        self.fusion_b_channels = int(fusion_b_channels) if fusion_b_channels is not None else None
        self.fusion_b_weight = float(fusion_b_weight)
        self.fusion_a_projection = None
        self.fusion_b_projection = None
        if self.fusion_a_channels is not None or self.fusion_b_channels is not None:
            if self.fusion_a_channels is None or self.fusion_b_channels is None:
                raise ValueError("Hybrid fusion requires both fusion_a_channels and fusion_b_channels.")
            if self.fusion_a_channels < 1 or self.fusion_b_channels < 1:
                raise ValueError("Hybrid branch channel counts must be positive.")
            if not 0.0 <= self.fusion_b_weight <= 1.0:
                raise ValueError("fusion_b_weight must be between 0 and 1.")
            self.fusion_a_projection = nn.Conv1d(self.fusion_a_channels, int(in_channels), kernel_size=1)
            self.fusion_b_projection = nn.Conv1d(self.fusion_b_channels, int(in_channels), kernel_size=1)

        # 1. TEMPORAL BOTTLENECK: Smooths the quantum features over time
        self.conv1 = nn.Conv1d(in_channels, conv_out, kernel_size=3, padding=1)
        self.bn = nn.BatchNorm1d(conv_out)

        # 2. SPATIAL ROUTING: Shares the smoothed features across the IEEE-33 power lines
        # Dropout added here to prevent spatial overfitting
        self.gat = GATConv(
            in_channels=conv_out,
            out_channels=conv_out,
            heads=gat_heads,
            concat=True,
            dropout=dropout
        )
        gat_out_dim = conv_out * gat_heads

        # 3. MOMENTUM EXTRACTION: Analyzes the spatially-aware sequence
        self.lstm = nn.LSTM(gat_out_dim, lstm_hidden, batch_first=True, bidirectional=True)

        # 4. INFLECTION POINT: Finds the critical moment of failure
        self.attention = TemporalAttention(hidden_size=lstm_hidden * 2)

        # Classification Head
        self.fc = nn.Sequential(
            nn.Dropout(dropout),
            nn.Linear(lstm_hidden * 2, lstm_hidden),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(lstm_hidden, 1),
            nn.Sigmoid()  # Required for BCELoss and Focal Loss downstream
        )

    def fusion_weights(self):
        """Return explicit complementary A/B fusion coefficients."""
        if self.fusion_a_projection is None:
            return []
        return [1.0 - self.fusion_b_weight, self.fusion_b_weight]

    def forward(self, x_seq, edge_index):
        # A-only input: (Batch, Nodes, A_channels, seq_len).
        # Hybrid input: (Batch, Nodes, A_channels + B_channels, seq_len).
        if x_seq.ndim != 4 or min(x_seq.shape) <= 0:
            raise ValueError("Expected nonempty (batch,nodes,channels,time) input.")
        b_size, n_nodes, input_channels, s_len = x_seq.shape
        if edge_index.device != x_seq.device:
            raise ValueError("Graph edges and input tensors must share a device.")

        if self.fusion_a_projection is not None:
            expected = self.fusion_a_channels + self.fusion_b_channels
            if input_channels != expected:
                raise ValueError(
                    f"Hybrid fusion expected {expected} input channels "
                    f"(A={self.fusion_a_channels}, B={self.fusion_b_channels}), "
                    f"received {input_channels}."
                )
            a = x_seq[:, :, :self.fusion_a_channels, :].reshape(
                b_size * n_nodes, self.fusion_a_channels, s_len
            )
            b = x_seq[:, :, self.fusion_a_channels:, :].reshape(
                b_size * n_nodes, self.fusion_b_channels, s_len
            )
            h_a = self.fusion_a_projection(a)
            h_b = self.fusion_b_projection(b)
            w_b = self.fusion_b_weight
            x_seq = ((1.0 - w_b) * h_a + w_b * h_b).reshape(
                b_size, n_nodes, int(h_a.shape[1]), s_len
            )
            in_c = int(h_a.shape[1])
        else:
            in_c = input_channels
            if in_c != self.conv1.in_channels:
                raise ValueError(
                    f"Model expects {self.conv1.in_channels} channels, received {in_c}."
                )

        # --- Step 1: Temporal Convolution ---
        # Temporarily merge Batch and Nodes so Conv1D treats them as independent series
        x_flat = x_seq.reshape(b_size * n_nodes, in_c, s_len)
        x_conv = F.relu(self.bn(self.conv1(x_flat)))  # (B*N, conv_out, seq_len)
        x_conv = x_conv.permute(0, 2, 1)  # (B*N, seq_len, conv_out)

        # Unfold back to 4D
        x_conv = x_conv.reshape(b_size, n_nodes, s_len, -1)  # (Batch, Nodes, seq_len, conv_out)

        # Disjoint-union graph batching: no edge connects different snapshots
        # or time steps. One GAT call replaces B*T small calls, preserving
        # the graph computation and avoiding per-graph CUDA launch overhead.
        graph_nodes = x_conv.permute(0, 2, 1, 3).reshape(b_size * s_len * n_nodes, -1)
        repeated_edges = batched_edge_index(edge_index, b_size * s_len, n_nodes)
        gat = F.elu(self.gat(graph_nodes, repeated_edges))
        x_spatial = gat.reshape(b_size, s_len, n_nodes, -1).permute(0, 2, 1, 3).contiguous()

        # --- Step 3 & 4: LSTM & Attention ---
        # Merge Batch and Nodes to process temporal momentum
        x_spatial_flat = x_spatial.view(b_size * n_nodes, s_len, -1)
        lstm_out, _ = self.lstm(x_spatial_flat)
        context, _ = self.attention(lstm_out)

        # Fully connected layer outputs (Batch * Nodes, 1)
        out = self.fc(context)

        # Reshape to strictly output (Batch, Nodes) to match the target labels
        return out.view(b_size, n_nodes)


SpatiotemporalGNN = QuantumSpatiotemporalGNN
