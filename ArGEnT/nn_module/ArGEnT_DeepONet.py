from typing import Optional, List
import torch
from .ArGEnT import ArGEnT
from .basis import FNN, MFNN
from ..utils import record_init_params

class ArGEnT_DeepONet(torch.nn.Module):
    # Combination of ArGEnT and DeepONet for arbitrary geometry and non-gemotric parameters
        # Arbitrary Geometry Embedding Transformer (ArGEnT) in the paper: "Chen, Wenqian, Wei, Zhi-Feng, Fu, Y., Penwarden, M., Roy, P., & Stinis, P. "ArGEnT: Arbitrary Geometry-encoded Transformer for Operator Learning." arXiv preprint arXiv:2602.11626 (2026)."
    @record_init_params()
    def __init__(self,                 
                 dim_Op: int = 101, # dimension of extra operator input (e.g., initial condition)
                 dim_query: int = 2,  # channels of query points
                 dim_kv: int = 2,    # channels of key/value points
                 dim_pos: int = 2,    # channels of positional encoding 
                 dim_out: int = 1,    # channels of output    
                 dim_emb: int = 128,  # embedding dim
                 num_heads: int = 4,  # number of attention heads
                 depth: int = 2,  # depth of transformer / how many layers of attention    (4)
                 max_freq: int = 64,  # maximum frequency for RoPE (RotaryEmbedding)   
                 use_MFNN: bool = False, # whether to use MFNN for embedding           
                 activation: callable = torch.relu, # the activation function for embedding and output MLP
                 use_relu_mlp: bool = False, # whether to use ReLU in attention MLP
                 axis_slices: Optional[List[int]] = None, # if None, split head_dim evenly across axes   
                 attention_type: str = 'self',
                 ):
        super(ArGEnT_DeepONet, self).__init__()
        self.dim_Op = dim_Op
        self.dim_out = dim_out
        if self.dim_Op <1: # if dim_Op < 1, then no operator input, namely, the model is a pure ArGEnT model without DeepONet branch
            self.dim_Op = 0
        self.argent = ArGEnT(
            dim_query=dim_query,
            dim_kv=dim_kv,
            dim_pos=dim_pos,
            dim_out=dim_out*dim_emb if self.dim_Op>0 else dim_emb, # if dim_Op=0, then no branch network, so the output dimension is dim_out
            dim_emb=dim_emb,
            num_heads=num_heads,
            depth=depth,
            max_freq=max_freq,
            use_MFNN=use_MFNN,
            activation=activation,
            use_relu_mlp=use_relu_mlp,
            axis_slices=axis_slices,
            attention_type=attention_type,
        )

        MLP = MFNN if use_MFNN else FNN
        if self.dim_Op>0: # bracnh network for DeepONet branch, if dim_Op=0, then no branch network is used
            self.branch_net = MLP(layers=[dim_Op] + [dim_emb]*5 + [dim_out*dim_emb], activation=activation)
        else: # dummy one-layer branch to convert ArGEnT output to final output
            self.branch_net = MLP(layers=[dim_emb,dim_out], activation=activation)
                    
    def forward(self, x_query, x_kv=None, OPParas=None, padding_kv=None):
        """
        Forward propagation of ArGEnT-DeepONet
        Inputs:
            x_query: tensor (B, N, dim_query), 
            x_kv: tensor (B, N, dim_kv) =None, 
            OPParas: tensor (B, 1, dim_Op)
            padding_kv: tensor (B, N, 1) =None
        Output:
            out: tensor (B, N, dim_out)
        """
        trunk_out = self.argent(x_query=x_query, x_kv=x_kv, padding_kv=padding_kv)  # (B, N, dim_out*dim_emb)
        if self.dim_Op==0: # if dim_Op=0
            return self.branch_net(trunk_out)
        branch_out = self.branch_net(OPParas)  # (B, 1, dim_out*dim_emb)
        out =  trunk_out*branch_out # (B, N, dim_out*dim_emb)
        out = out.view(trunk_out.shape[0], trunk_out.shape[1], -1, self.dim_out).sum(axis=2) # (B, N, dim_out)
        return out
        
        
        