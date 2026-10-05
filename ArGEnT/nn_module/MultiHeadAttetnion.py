import math
import torch
import torch.nn as nn
import torch.nn.functional as F
from typing import List, Optional
from einops import rearrange, repeat


# Inline rotary embedding helpers
class RotaryEmbedding(nn.Module):
    def __init__(self, dim, max_freq=64, scale=1.0):
        super().__init__()
        inv_freq = 1. / (10000 ** (torch.arange(0, dim, 2).float() / dim))
        self.max_freq = max_freq
        self.scale = scale
        self.register_buffer('inv_freq', inv_freq)

    def forward(self, coordinates, device):
        # coordinates: (..., L) or (B, L)
        t = coordinates.to(device).type_as(self.inv_freq)
        t = t * (self.scale*self.max_freq)
        freqs = torch.einsum('... i , j -> ... i j', t, self.inv_freq)  # (..., L, dim/2)
        return torch.cat((freqs, freqs), dim=-1)  # (..., L, dim)


def rotate_half(x):
    """Rotate last dim: (x_even, x_odd) -> (-x_odd, x_even)."""
    d_half = x.shape[-1]//2
    x1, x2 = x[..., :d_half], x[..., d_half:]
    return torch.cat((-x2, x1), dim=-1).reshape(x.shape)


def apply_rotary_pos_emb(t, freqs):
    return (t * freqs.cos()) + (rotate_half(t) * freqs.sin())

def split_last_dim(x, splits: List[int]):
    """Split last dim of x into len(splits) chunks + optional remainder."""
    D = x.shape[-1]
    total = sum(splits)
    chunks = []
    start = 0
    for s in splits:
        chunks.append(x[..., start:start+s])
        start += s
    if start < D:  # leftover (untouched)
        chunks.append(x[..., start:])
    return chunks


class RotaryMHA_ND(nn.Module):
    """
    Multi-Head Attention with N-D RoPE.
    - Provide per-axis position ids for Q and K (lists of tensors).
    - Each axis consumes a slice of head_dim (given by axis_slices).
    - Unassigned leftover channels (if any) pass through without RoPE.

    Args:
      embed_dim: model dim
      num_heads: number of heads
      axis_slices: list of ints, per-axis slice size in channels for each head
                   (each must be even). sum(axis_slices) <= head_dim.
      rope_base: RoPE base per axis (can be scalar or list same length as axes)
      max_lens: max length per axis (scalar or list)
    """
    def __init__(
        self,
        dim_inout: int = 128,                    # dimesnion of input and output
        dim_head: int=128,                       # dimension of one attention head
        num_heads: int=4,
        axis_slices: Optional[List[int]] = None,  # if None, split head_dim evenly across axes
        dropout: float = 0.0,
        max_freq: float =64,           # maximum frequency for RoPE (RotaryEmbedding)
        scale: float = 1.0,
        dtype: torch.dtype = torch.float32,
        ):
        super().__init__()
        self.dtype = dtype
        self.dim_inout = dim_inout
        # here `dim_head` is the dimension of a single attention head; compute
        # the full model embedding dimension as dim_head * num_heads
        self.dim_head = dim_head
        self.num_heads = num_heads
        self.embed_dim = self.dim_head * self.num_heads
        # Default axis_slices to the full dim_head if not provided
        if axis_slices is None:
            axis_slices = [self.dim_head]
        assert sum(axis_slices) <= self.dim_head
        for s in axis_slices:
            assert s % 2 == 0, "Each axis slice must be even-sized."
        self.axis_slices = axis_slices
        self.n_axes = len(axis_slices)
        self.dropout = dropout


        # projections (use computed full embedding dimension)
        self.q_proj = nn.Linear(self.dim_inout, self.embed_dim, bias=False)
        self.kv_proj = nn.Linear(self.dim_inout, self.embed_dim * 2, bias=False)
        self.out_proj = nn.Linear(self.embed_dim, self.dim_inout, bias=True)
        
        # instance norm function
        
        self.k_norm = nn.LayerNorm(self.dim_head)
        self.v_norm = nn.LayerNorm(self.dim_head)
        self.k_norm_domain = lambda x: rearrange(
        self.k_norm(rearrange(x, 'b h n d -> (b h) n d')),
        '(b h) n d -> b h n d', b=x.shape[0])
        self.v_norm_domain = lambda x: rearrange(
        self.v_norm(rearrange(x, 'b h n d -> (b h) n d')),
        '(b h) n d -> b h n d', b=x.shape[0])



        # initialization
        init_gain =1/self.dim_head
        diagonal_weight =1/self.dim_head
        
        init_fn = torch.nn.init.orthogonal_        
        for param in self.kv_proj.parameters():
            for h in range(self.num_heads):
                # for k 
                init_fn(param[h*self.dim_head:(h+1)*self.dim_head, :], gain=init_gain)
                param.data[h*self.dim_head:(h+1)*self.dim_head, :] += diagonal_weight * torch.diag(torch.ones(
                                    param.size(-1), dtype=self.dtype))   
                # for v
                init_fn(param[2*h*self.dim_head:(2*h+1)*self.dim_head, :], gain=init_gain)
                param.data[2*h*self.dim_head:(2*h+1)*self.dim_head, :] += diagonal_weight * torch.diag(torch.ones(
                                        param.size(-1), dtype=self.dtype))   
        for param in self.q_proj.parameters():
            for h in range(self.num_heads):
                init_fn(param[h*self.dim_head:(h+1)*self.dim_head, :], gain=init_gain)
                param.data[h*self.dim_head:(h+1)*self.dim_head, :] += diagonal_weight * torch.diag(torch.ones(
                                            param.size(-1), dtype=self.dtype))         

        # per-axis RotaryEmbedding modules (use dim = axis slice size)
        self.rope_embeds = nn.ModuleList()
        for ax in range(self.n_axes):
            dim = self.axis_slices[ax]
            assert dim % 2 == 0
            self.rope_embeds.append(RotaryEmbedding(dim, max_freq=max_freq, scale=scale))



    def forward(
        self,
        x_q: torch.Tensor,                       # (B, Lq, E)
        x_kv: Optional[torch.Tensor] = None,     # (B, Lk, E) or None -> self
        pos_q: Optional[torch.Tensor] = None,    # (B, Lq, n_axes) or None
        pos_kv: Optional[torch.Tensor] = None,   # (B, Lk, n_axes) or None
        padding_kv: Optional[torch.Tensor] = None, # (B, Lk,1) where True == mask this KV        
    ) -> torch.Tensor:
        """
        q_pos / kv_pos: shape (B, Lq, n_axes) / (B, Lk, n_axes)
        Returns: (B, Lq, E)
        """
        if x_kv is None:
            x_kv = x_q
        B, Lq, E = x_q.shape
        Lk = x_kv.shape[1]
        device, dtype = x_q.device, x_q.dtype

        # Decide whether to apply RoPE. Behavior:
        # - Self-attention (x_kv is x_q): if q_pos is provided, apply RoPE and
        #   infer kv_pos = q_pos when kv_pos is None. If q_pos is None, skip RoPE.
        # - Cross-attention: require both q_pos and kv_pos to be provided to
        #   apply RoPE. Passing None disables RoPE.
        is_self = (x_kv is x_q)
        if is_self:
            if pos_q is None:
                use_rope = False
            else:
                # infer kv_pos from q_pos if not provided
                if pos_kv is None:
                    pos_kv = pos_q
                use_rope = True
        else:
            use_rope = (pos_q is not None) and (pos_kv is not None)

        if use_rope:
            # Expect tensor form (B, L, n_axes)
            assert isinstance(pos_q, torch.Tensor) and pos_q.ndim == 3 and pos_q.shape[2] == self.n_axes
            assert isinstance(pos_kv, torch.Tensor) and pos_kv.ndim == 3 and pos_kv.shape[2] == self.n_axes

            # Split into per-axis lists: q_pos_list[ax] has shape (B, Lq)
            q_pos_list = [pos_q[..., ax] for ax in range(self.n_axes)]
            kv_pos_list = [pos_kv[..., ax] for ax in range(self.n_axes)]


        # Project to Q,K,V
        q=self.q_proj(x_q)
        k,v=self.kv_proj(x_kv).chunk(2, dim=-1)
        q,k,v = tuple(rearrange(t, 'b l (h d) -> b h l d', h=self.num_heads) for t in (q,k,v))

        # apply normalization to k, v
        k = self.k_norm_domain(k)
        v = self.v_norm_domain(v)

        # Split last dim into [axis_0, axis_1, ..., leftover]
        q_chunks = split_last_dim(q, self.axis_slices)   # list of (B,H,Lq,Da) [+ leftover]
        k_chunks = split_last_dim(k, self.axis_slices)

        # Apply per-axis RoPE to Q/K chunks using RotaryEmbedding from attentions.py
        if use_rope:
            for ax in range(self.n_axes):
                Da = self.axis_slices[ax]
                # compute per-axis freqs: RopeEmbedding returns (B, L, D) where D==dim
                freqs = self.rope_embeds[ax](q_pos_list[ax], device)  # (B, Lq, Da)
                # repeat along head dim: freqs -> (B, H, Lq, Da)
                freqs = freqs.unsqueeze(1).repeat(1, self.num_heads, 1, 1)
                q_chunks[ax] = apply_rotary_pos_emb(q_chunks[ax], freqs)
                freqs_k = self.rope_embeds[ax](kv_pos_list[ax], device)  # (B, Lk, Da)
                freqs_k = freqs_k.unsqueeze(1).repeat(1, self.num_heads, 1, 1)
                k_chunks[ax] = apply_rotary_pos_emb(k_chunks[ax], freqs_k)

        # Concatenate back
        q = torch.cat(q_chunks, dim=-1)
        k = torch.cat(k_chunks, dim=-1)
        
        nPoint = x_kv.shape[-2]
        if padding_kv is not None:
            # normalise to (B, 1, N_kv, 1) — handles both (B,N) and (B,N,1) inputs
            padding_kv_head = padding_kv.reshape(padding_kv.shape[0], 1, -1, 1).float()
            k *= padding_kv_head
            v *= padding_kv_head
            nPoint = torch.sum(padding_kv_head, dim=-2, keepdim=True)
        dots = torch.matmul(k.transpose(-1, -2), v)
        #scale = 1. / math.sqrt(self.dim_head)
        out = torch.matmul(q, dots) * (1./nPoint) #*scale

        out = out.transpose(1, 2).contiguous().view(B, Lq, self.embed_dim)  # (B,Lq,E)
        return self.out_proj(out)


class GeGELU(nn.Module):
    """https: // paperswithcode.com / method / geglu"""
    def __init__(self):
        super().__init__()
        self.fn = nn.GELU()

    def forward(self, x):
        c = x.shape[-1]  # channel last arrangement
        return self.fn(x[..., :int(c//2)]) * x[..., int(c//2):]

class FeedForward(nn.Module):
    def __init__(self, dim, hidden_dim, dropout = 0.):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(dim, hidden_dim*2),
            GeGELU(),
            nn.Dropout(dropout),
            nn.Linear(hidden_dim, dim),
            nn.Dropout(dropout)
        )

    def forward(self, x):
        return self.net(x)


class ReLUFeedForward(nn.Module):
    def __init__(self, dim, hidden_dim, dropout = 0.):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(dim, hidden_dim),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(hidden_dim, dim),
            nn.Dropout(dropout)
        )

    def forward(self, x):
        return self.net(x)

    
