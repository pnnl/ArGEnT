import torch 
import torch.nn as nn
import numpy as np
from typing import List, Optional, Tuple, Union
from .MultiHeadAttetnion import RotaryMHA_ND, FeedForward, ReLUFeedForward
from .basis import FNN, MFNN, Siren
from ..utils import record_init_params
from .basis import ACTIVATION_DICT

class ArGEnT(torch.nn.Module):
    # Arbitrary Geometry Embedding Transformer (ArGEnT) in the paper: "Chen, Wenqian, Wei, Zhi-Feng, Fu, Y., Penwarden, M., Roy, P., & Stinis, P. "ArGEnT: Arbitrary Geometry-encoded Transformer for Operator Learning." arXiv preprint arXiv:2602.11626 (2026)."
    @record_init_params()    
    def __init__(self,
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
                 attention_type: str='cross' # 'self', 'cross', 'hybrid')          
                 ):
        super(ArGEnT, self).__init__()
        self.dim_query = dim_query
        self.dim_kv = dim_kv
        self.dim_pos = dim_pos
        assert attention_type.lower() in ['self', 'cross', 'hybrid'], f"Unsupported attention type: {attention_type}"
        if callable(activation):
            self.activation = activation 
        elif isinstance(activation, str) and activation.lower() in ACTIVATION_DICT:
            self.activation = ACTIVATION_DICT[activation.lower()]
        else:
            raise ValueError(f"Unsupported activation function: {activation}")
        self.attention_type = attention_type.lower()
        MLP = MFNN if use_MFNN else FNN
        self.query_to_embedding = MLP([dim_query]+[dim_emb]*4, activation=self.activation)
        self.kv_to_embedding = MLP([dim_kv]+[dim_emb]*4, activation=self.activation) 
        self.to_out = MLP([dim_emb]*4+[dim_out], activation=self.activation)
        if axis_slices is None:
            axis_slices = [dim_emb // dim_pos]*dim_pos
        self.transformer = MultiHeadMultiLayerAttention(
            dim_inout=dim_emb,
            depth=depth,
            num_heads=num_heads,
            dim_head=dim_emb,
            dim_mlp=dim_emb,
            max_freq=max_freq,
            axis_slices=axis_slices,
            use_relu_mlp=use_relu_mlp
        )    
        if self.attention_type == 'hybrid':
            self.self_transformer = MultiHeadMultiLayerAttention(
                dim_inout=dim_emb,
                depth=depth,
                num_heads=num_heads,
                dim_head=dim_emb,
                dim_mlp=dim_emb,
                max_freq=max_freq,
                axis_slices=axis_slices,
                use_relu_mlp=use_relu_mlp
            )
        


    def forward(self, x_query, x_kv=None,padding_kv=None):
        # by default, use first dim_pos channels as positional encoding
        pos_query = x_query[..., :self.dim_pos]
        pos_kv = x_kv[..., :self.dim_pos]
        
        x_kv = self.kv_to_embedding(x_kv)
        x_query = self.query_to_embedding(x_query)
        

        x_query = self.transformer(x_query, x_kv, pos_q=pos_query, pos_kv=pos_kv, padding_kv = padding_kv if self.attention_type != 'hybrid' else None)
        if self.attention_type == 'hybrid':
            x_query = self.self_transformer(x_query, x_query, pos_q=pos_query, pos_kv=pos_query, padding_kv=padding_kv)
        x_query = self.to_out(x_query)
        return x_query  
    
class MultiHeadMultiLayerAttention(nn.Module):
    def __init__(self,
                dim_inout: int = 128,                    # dimesnion of input and output
                depth: int = 4,                        # number of layers
                dim_head: int=128,                       # dimension of one attention head
                num_heads: int=4,
                dim_mlp: int=256,                        # dimension of the feed forward network after attention
                axis_slices: Optional[List[int]] = None,  # if None, split head_dim evenly across axes
                dropout: float = 0.0,
                max_freq: float = 64,           # maximum frequency for RoPE (RotaryEmbedding)  
                use_relu_mlp: bool = False,      # whether to use ReLU in attention MLP
                 ):
        super().__init__()
        
        dim_axis = len(axis_slices)

        self.layers = nn.ModuleList([])                         
        for d in range(depth):
            attn_module = RotaryMHA_ND(dim_inout=dim_inout, num_heads=num_heads, dim_head=dim_head, 
                                      dropout=dropout,
                                      axis_slices=axis_slices,
                                       max_freq=max_freq,
                                       scale=max_freq/2**d, # scale down max_freq for higher layers
                                       )  
                   
            self.layers.append(                
                nn.ModuleList([
                                attn_module,
                                FeedForward(dim_inout, dim_mlp, dropout=dropout)
                                if not use_relu_mlp else ReLUFeedForward(dim_inout, dim_mlp, dropout=dropout)
                ]),
                )
    def forward(self,         
        x_q: torch.Tensor,                       # (B, Lq, E)
        x_kv: Optional[torch.Tensor] = None,     # (B, Lk, E) or None -> self
        pos_q: Optional[torch.Tensor] = None,    # (B, Lq, n_axes) or None
        pos_kv: Optional[torch.Tensor] = None,   # (B, Lk, n_axes) or None
        padding_kv: Optional[torch.Tensor] = None, # (B, Lk) where True == mask this KV
        ):
        for layer_no, attn_layer in enumerate(self.layers):
            [attn, ffn] = attn_layer
            x_q = attn(x_q, x_kv=x_kv, pos_q=pos_q, pos_kv=pos_kv,padding_kv=padding_kv) + x_q
            x_q = ffn(x_q) + x_q
        return x_q


