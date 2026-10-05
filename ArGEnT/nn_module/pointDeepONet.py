import torch
import torch.nn as nn
from  ..utils import record_init_params

# ============================================================
# 1. SIREN-style sine layer for high-frequency coordinate encoding
# ============================================================
class SineDenseLayer(nn.Module):
    """
    Fully connected layer followed by a sine activation.
    Commonly used for coordinate-based networks (SIREN).
    """
    def __init__(self, in_features, out_features, w0=1.0, is_first=False):
        super().__init__()
        self.in_features = in_features
        self.w0 = w0
        self.is_first = is_first
        self.linear = nn.Linear(in_features, out_features)
        self.init_weights()

    def init_weights(self):
        # Special initialization recommended for sine networks
        if self.is_first:
            nn.init.uniform_(self.linear.weight, -1 / self.in_features, 1 / self.in_features)
        else:
            bound = (6 / self.in_features) ** 0.5 / self.w0
            nn.init.uniform_(self.linear.weight, -bound, bound)

    def forward(self, x):
        return torch.sin(self.w0 * self.linear(x))


# ============================================================
# 2. PointNet + DeepONet hybrid model
# ============================================================
class PointDeepONet(nn.Module):
    """
    PointDeepONet: A hybrid DeepONet model integrating PointNet for geometry encoding.
    "Park, Jangseop, and Namwoo Kang. "Point-DeepONet: Predicting Nonlinear Fields on Non-Parametric Geometries under Variable Load Conditions." Neural Networks (2026): 108560."
    Inputs:
        cond  : (B, C_cond)              global condition parameters
        geom  : (B, N_geom, dim)           geometry point cloud (PointNet branch)
        trunk : (B, N_trunk, D_trunk)    query points (xyz + optional features)

    Output:
        yhat  : (B, N_trunk, D_out)      predicted field at each trunk point
    """
    @record_init_params()
    def __init__(
        self,
        C_cond: int, # number of global condition parameters
        D_trunk: int, # dimension of trunk input (xyz + optional features)
        D_out: int = 4, # output dimension
        dim: int = 3, # spatial dimension (2D or 3D)
        branch_hidden: int = 100,# hidden layer dimension of branch net
        trunk_hidden: int = 100, # hidden layer dimension of trunk net
        fc_hidden: int = 100, # hidden layer dimension of fully connected net after trunk-branch interaction
        trunk_enc_dim: int = 100, # dimension of trunk encoding
        w0: float = 10.0, # frequency parameter for first SIREN layer
    ):
        super().__init__()
        self.C_cond = C_cond      
        self.D_trunk = D_trunk
        self.D_out = D_out
        self.dim = dim
        self.branch_hidden = branch_hidden
        self.trunk_hidden = trunk_hidden
        self.fc_hidden = fc_hidden
        self.trunk_enc_dim = trunk_enc_dim
        self.w0 = w0
        self.act = nn.SiLU()
        self.tanh = nn.Tanh()
        self.dim = dim  
        


        # ----------------------------------------------------
        # Trunk coordinate encoder (xyz -> high-frequency features)
        # ----------------------------------------------------
        self.trunk_encoding = nn.Sequential(
            SineDenseLayer(self.dim, trunk_enc_dim, w0=w0, is_first=True),
            SineDenseLayer(trunk_enc_dim, trunk_enc_dim * 2, w0=w0),
            SineDenseLayer(trunk_enc_dim * 2, trunk_enc_dim, w0=w0),
        )

        # ----------------------------------------------------
        # Branch network for global conditions
        # ----------------------------------------------------
        self.branch_net_global = nn.Sequential(
            nn.Linear(C_cond, branch_hidden),
            self.act,
            nn.Linear(branch_hidden, branch_hidden * 2),
            self.act,
            nn.Linear(branch_hidden * 2, branch_hidden),
            self.act,
        )

        # ----------------------------------------------------
        # PointNet branch for geometry encoding
        # ----------------------------------------------------
        self.pointnet_branch = nn.Sequential(
            nn.Conv1d(self.dim, 32, 1),
            nn.BatchNorm1d(32),
            self.act,
            nn.Conv1d(32, 64, 1),
            nn.BatchNorm1d(64),
            self.act,
            nn.Conv1d(64, branch_hidden, 1),
            nn.BatchNorm1d(branch_hidden),
            self.act,
        )

        # ----------------------------------------------------
        # Trunk network producing basis functions
        # ----------------------------------------------------
        self.trunk_net = nn.Sequential(
            nn.Linear(trunk_enc_dim + (D_trunk - self.dim), trunk_hidden),
            self.act,
            nn.Linear(trunk_hidden, trunk_hidden * 2),
            self.act,
            nn.Linear(trunk_hidden * 2, trunk_enc_dim * D_out),
            self.act,
        )

        # ----------------------------------------------------
        # Post-processing branch after trunk-branch interaction
        # ----------------------------------------------------
        self.combined_branch = nn.Sequential(
            nn.Linear(trunk_enc_dim, fc_hidden),
            self.act,
            nn.Linear(fc_hidden, fc_hidden * 2),
            self.act,
            nn.Linear(fc_hidden * 2, fc_hidden),
            self.act,
        )

        # Project branch output to trunk encoding dimension
        self.branch_to_enc = nn.Linear(fc_hidden, trunk_enc_dim)

        # Learnable output bias
        self.bias = nn.Parameter(torch.zeros(D_out))

    def forward(self, cond, geom, trunk):
        """
        Forward pass of the operator network.
        """
        B, Ntr, Dtr = trunk.shape
        assert Dtr >= self.dim, f"First {self.dim} trunk dimensions must be coordinates."

        # -------------------------
        # Branch: global conditions
        # -------------------------
        b_global = self.branch_net_global(cond)  # (B, branch_hidden)

        # -------------------------
        # Branch: geometry (PointNet)
        # -------------------------
        geom_t = geom.transpose(2, 1)            # (B, self.dim, N_geom)
        geom_feat = self.pointnet_branch(geom_t)
        b_geom = geom_feat.max(dim=2)[0]         # (B, branch_hidden)

        # Combine global + geometry information
        b = b_global + b_geom                    # (B, branch_hidden)

        # -------------------------
        # Trunk: encode coordinates
        # -------------------------
        xyz = trunk[..., :self.dim].reshape(-1, self.dim)
        xyz_enc = self.trunk_encoding(xyz).reshape(B, Ntr, -1)

        other_feat = trunk[..., self.dim:]
        trunk_input = torch.cat([xyz_enc, other_feat], dim=-1)

        # -------------------------
        # Generate trunk basis functions
        # -------------------------
        basis = self.trunk_net(trunk_input.reshape(B * Ntr, -1))
        basis = basis.view(B, Ntr, xyz_enc.shape[-1], self.D_out)

        # -------------------------
        # DeepONet-style interaction
        # -------------------------
        mix = (xyz_enc * b.unsqueeze(1)).mean(dim=1)   # (B, enc_dim)
        mix = self.branch_to_enc(self.combined_branch(mix))

        # Linear combination of basis functions
        yhat = torch.einsum("be,bneo->bno", mix, basis) + self.bias

        return self.tanh(yhat)
