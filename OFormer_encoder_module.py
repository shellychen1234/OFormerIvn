import torch
from torch import nn
import torch.nn.functional as F
import numpy as np
from einops import rearrange, repeat, reduce
from einops.layers.torch import Rearrange
from torch.nn.init import xavier_uniform_, constant_, xavier_normal_
from OFormer_attention_module import * # pair, PreNorm, PostNorm,StandardAttention, FeedForward, LinearAttention, LinearAttention_v_pos, ReLUFeedForward,CrossLinearAttention
from OFormer_cnn_module import PeriodicConv2d, PeriodicConv3d, UpBlock
from Transformer import PositionalEncoding
# helpers
 

class Transformer(nn.Module):
    def __init__(self,
                 dim,
                 depth,
                 heads,
                 dim_head,
                 attn_type,               # ['standard', 'galerkin', 'fourier']
                 mlp_dim, dropout=0.):
        super().__init__()
        assert attn_type in ['standard', 'galerkin', 'fourier']
        self.layers = nn.ModuleList([])

        if attn_type == 'standard':
            for _ in range(depth):
                self.layers.append(nn.ModuleList([
                    PreNorm(dim, StandardAttention(dim, heads=heads, dim_head=dim_head, dropout=dropout)),
                    PreNorm(dim, FeedForward(dim, mlp_dim, dropout=dropout))
                ]))
        else:

            for _ in range(depth):
                if attn_type == 'galerkin':
                    attn_module = LinearAttention(dim, attn_type='galerkin', heads=heads, dim_head=dim_head, dropout=dropout)
                else:           # attn_type == 'fourier'
                    attn_module = LinearAttention(dim, heads=heads, attn_type = 'fourier', dim_head=dim_head, dropout=dropout)

                attn_module._init_params()

                self.layers.append(nn.ModuleList([
                    PreNorm(dim, attn_module),
                    FeedForward(dim, mlp_dim, dropout=dropout)
                ]))

    def forward(self, x, pos_embedding=None):
        for attn, ff in self.layers:
            if pos_embedding is not None:
                x = x + pos_embedding
            x = attn(x) + x
            x = ff(x) + x
        return x
 

class STTransformer(nn.Module):
    def __init__(self,
                 dim,
                 depth,
                 heads,
                 dim_head,
                 mlp_dim,
                 attn_type,  # ['standard', 'galerkin', 'fourier']
                 dropout=0.):
        super().__init__()
        assert attn_type in ['standard', 'galerkin', 'fourier']
        self.layers = nn.ModuleList([])
        self.attn_type = attn_type
        if attn_type == 'standard':
            for _ in range(depth):
                self.layers.append(nn.ModuleList([
                    # spatial
                    PreNorm(dim, StandardAttention(dim, heads=heads, dim_head=dim_head, dropout=dropout)),
                    PreNorm(dim, FeedForward(dim, mlp_dim, dropout=dropout)),
                    # temporal
                    PreNorm(dim, StandardAttention(dim, heads=heads, dim_head=dim_head, dropout=dropout)),
                    PreNorm(dim, FeedForward(dim, mlp_dim, dropout=dropout)),
                ]))
        else:

            for _ in range(depth):
                if attn_type == 'galerkin':
                    attn_module1 = LinearAttention(dim, heads=heads, dim_head=dim_head, attn_type=attn_type, dropout=dropout)
                    attn_module2 = LinearAttention(dim, heads=heads, dim_head=dim_head, attn_type=attn_type,dropout=dropout)

                else:  # attn_type == 'fourier'
                    attn_module1 = LinearAttention(dim, heads=heads, dim_head=dim_head, attn_type=attn_type, dropout=dropout)
                    attn_module2 = LinearAttention(dim, heads=heads, dim_head=dim_head, attn_type=attn_type, dropout=dropout)

                self.layers.append(nn.ModuleList([
                    PreNorm(dim, attn_module1),
                    FeedForward(dim, mlp_dim, dropout=dropout),
                    PreNorm(dim, attn_module2),
                    FeedForward(dim, mlp_dim, dropout=dropout),
                ]))

    def forward(self, x, temp_embedding, pos_embedding):
        b, c, t, h, w = x.shape
        for layer_no, (spa_attn, ff1, temp_attn, ff2) in enumerate(self.layers):
            if layer_no == 0:
                x = rearrange(x, 'b c t h w -> (b t) (h w) c')
            else:
                x = rearrange(x, '(b h w) t c -> (b t) (h w) c', h=h, w=w)
            x = x + pos_embedding

            x = spa_attn(x) + x
            x = x + pos_embedding
            x = ff1(x) + x

            x = rearrange(x, '(b t) (h w) c -> (b h w) t c', t=t, h=h)

            x = x + temp_embedding
            x = temp_attn(x) + x
            x = x + temp_embedding
            x = ff2(x) + x

            if layer_no == len(self.layers) - 1:
                x = rearrange(x, '(b h w) t c -> b c t h w', h=h, w=w)

        return x

    def forward_with_clstoken(self, x, x_cls, temp_embedding, pos_embedding):
        b, c, t, h, w = x.shape
        for layer_no, (spa_attn, ff1, temp_attn, ff2) in enumerate(self.layers):
            if layer_no == 0:
                x = rearrange(x, 'b c t h w -> (b t) (h w) c')
            else:
                x = rearrange(x, '(b h w) t c -> (b t) (h w) c', h=h, w=w)

            x = x + pos_embedding
            x = spa_attn(x) + x
            x = ff1(x) + x

            x = rearrange(x, '(b t) (h w) c -> (b h w) t c', t=t, h=h)
            if layer_no == 0:
                x_cls = repeat(x_cls, '() n d -> b n d', b=x.shape[0])
            x = torch.cat([x_cls, x], dim=1)  # [bhw, t+1, d]

            x = x + temp_embedding
            x = temp_attn(x) + x

            x = ff2(x) + x
            x = x[:, 1:]
            x_cls = x[:, 0:1]
            if layer_no == len(self.layers) - 1:
                x = rearrange(x, '(b h w) t c -> b c t h w', h=h, w=w)
                x_cls = rearrange(x_cls, '(b h w) t c -> b c (t h w)', h=h, w=w)  # here t=1
                x_cls = x_cls.mean(dim=-1)
        return x, x_cls


class STTransformerCat(nn.Module):
    def __init__(self,
                 dim,
                 depth,
                 heads,
                 dim_head,
                 mlp_dim,
                 attn_type,  # ['standard', 'galerkin', 'fourier']
                 dropout=0.,
                 attention_init='xavier'):
        super().__init__()
        assert attn_type in ['standard', 'galerkin', 'fourier']
        self.layers = nn.ModuleList([])
        self.attn_type = attn_type
        if attn_type == 'standard':
            for _ in range(depth):
                self.layers.append(nn.ModuleList([
                    # spatial
                    nn.ModuleList([
                    nn.LayerNorm(dim),
                    StandardAttention(dim+2, heads=heads, dim_head=dim_head, dropout=dropout),
                    nn.Linear(dim+2, dim),
                    PreNorm(dim, FeedForward(dim, mlp_dim, dropout=dropout))]),
                    # temporal
                    nn.ModuleList([
                    nn.LayerNorm(dim),
                    StandardAttention(dim+1, heads=heads, dim_head=dim_head, dropout=dropout),
                    nn.Linear(dim + 2, dim),
                    PreNorm(dim, FeedForward(dim, mlp_dim, dropout=dropout))]),
                ]))
        else:

            for d in range(depth):
                if attn_type == 'galerkin':
                    attn_module1 = LinearAttention(dim+2, heads=heads, dim_head=dim_head, dropout=dropout, attn_type=attn_type,
                                                     relative_emb=True, scale=32/(4**d), init_method=attention_init)
                    attn_module2 = LinearAttention(dim+1, heads=heads, dim_head=dim_head, dropout=dropout, attn_type=attn_type,
                                                       relative_emb=True, init_method=attention_init)

                else:  # attn_type == 'fourier'
                    attn_module1 = LinearAttention(dim+2, heads=heads, dim_head=dim_head,  attn_type=attn_type, dropout=dropout)
                    attn_module2 = LinearAttention(dim+1, heads=heads, dim_head=dim_head,  attn_type=attn_type,  dropout=dropout)

                self.layers.append(nn.ModuleList([
                    # spatial
                    nn.ModuleList([
                    nn.LayerNorm(dim),
                    attn_module1,
                    nn.Linear(dim+2, dim),
                    FeedForward(dim, mlp_dim, dropout=dropout)]),

                    # temporal
                    nn.ModuleList([
                    nn.LayerNorm(dim),
                    attn_module2,
                    nn.Linear(dim + 1, dim),
                    FeedForward(dim, mlp_dim, dropout=dropout)]),
                ]))

    def forward(self, x, x_cls, temp_embedding, pos_embedding):
        # x in [b t n c]
        b, t, n, c = x.shape
        pos_embedding = repeat(pos_embedding, 'b n c -> (b repeat) n c', repeat=t)  # [b*t, n, c]

        temp_embedding = repeat(temp_embedding, '() t c -> b t c', b=b*n)
        for layer_no, (spa_attn, temp_attn) in enumerate(self.layers):

            if layer_no == 0:
                x = rearrange(x, 'b t n c -> (b t) n c')
            else:
                x = rearrange(x, '(b n) t c -> (b t) n c', n=n)

            # spatial attention
            [ln, attn, proj, ffn] = spa_attn

            x = ln(x)
            x = torch.cat((x, pos_embedding), dim=-1)  # [b, n, c+2]
            x = attn(x, pos_embedding) + x
            x = proj(x)
            x = ffn(x) + x

            # temporal attention
            x = rearrange(x, '(b t) n c -> (b n) t c', t=t)
            if layer_no == 0:
                x_cls = repeat(x_cls, '() n d -> b n d', b=x.shape[0])  # n=1
            [ln, attn, proj, ffn] = temp_attn

            x = ln(x)
            x = torch.cat([x_cls, x], dim=1)  # [bhw, t+1, c]
            x = torch.cat((x, temp_embedding), dim=-1)  # [b, n, c+1]
            x = attn(x) + x
            x = proj(x)
            x = ffn(x) + x

            x = x[:, 1:]
            x_cls = x[:, 0:1]
            if layer_no == len(self.layers) - 1:
                x = rearrange(x, '(b n) t c -> b n t c', n=n)
                x_cls = rearrange(x_cls, '(b n) t c -> b c (t n)', n=n)  # here t=1, n=number of pivotal points
                x_cls = x_cls.mean(dim=-1)
        return x, x_cls


class STTransformerCatNoCls(nn.Module):
    def __init__(self,
                 dim,
                 depth,
                 heads,
                 dim_head,
                 mlp_dim,
                 attn_type,  # ['standard', 'galerkin', 'fourier']
                 use_ln=False,
                 scale=32,  # can be list, or an int
                 dropout=0.,
                 relative_emb_dim=2,
                 min_freq=1/64,
                 attention_init='orthogonal'):
        super().__init__()
        assert attn_type in ['standard', 'galerkin', 'fourier']

        if isinstance(scale, int):
            scale = [scale] * depth

        self.layers = nn.ModuleList([])
        self.attn_type = attn_type
        self.use_ln = use_ln

        if attn_type == 'standard':
            for _ in range(depth):
                self.layers.append(nn.ModuleList([
                    # spatial
                    nn.ModuleList([
                    PreNorm(dim, StandardAttention(dim, heads=heads, dim_head=dim_head, dropout=dropout)),
                    PreNorm(dim, FeedForward(dim, mlp_dim, dropout=dropout))]),
                    # temporal
                    nn.ModuleList([
                    PreNorm(dim, StandardAttention(dim+1, heads=heads, dim_head=dim_head, dropout=dropout)),
                    PreNorm(dim, FeedForward(dim, mlp_dim, dropout=dropout))]),
                ]))
        else:

            for d in range(depth):
                # spatial
                attn_module1 = LinearAttention(dim, attn_type,
                                               heads=heads, dim_head=dim_head, dropout=dropout,
                                               relative_emb=True, scale=scale[d],
                                               relative_emb_dim=relative_emb_dim,
                                               min_freq=min_freq,
                                               init_method=attention_init
                                                )
                # temporal
                attn_module2 = LinearAttention(dim, attn_type,
                                               heads=heads, dim_head=dim_head, dropout=dropout,
                                               relative_emb=True, scale=1,
                                               relative_emb_dim=1,
                                               min_freq=1,
                                               init_method=attention_init)
                if not use_ln:

                    self.layers.append(nn.ModuleList([
                        # spatial
                        nn.ModuleList([
                        attn_module1,
                        FeedForward(dim, mlp_dim, dropout=dropout)]),

                        # temporal
                        nn.ModuleList([
                        attn_module2,
                        FeedForward(dim, mlp_dim, dropout=dropout)]),
                    ]))
                else:
                    self.layers.append(nn.ModuleList([
                        # spatial
                        nn.ModuleList([
                            nn.LayerNorm(dim),
                            attn_module1,
                            FeedForward(dim, mlp_dim, dropout=dropout),
                        ]),

                        # temporal
                        nn.ModuleList([
                            nn.LayerNorm(dim),
                            attn_module2,
                            FeedForward(dim, mlp_dim, dropout=dropout),
                        ]),
                    ]))

    def forward(self, x, pos_embedding):
        # x in [b t n c]
        b, t, n, c = x.shape
        pos_embedding = repeat(pos_embedding, 'b n c -> (b repeat) n c', repeat=t)  # [b*t, n, c]
        temp_embedding = torch.arange(t).float().to(x.device).view(1, t, 1)
        temp_embedding = repeat(temp_embedding, '() t c -> b t c', b=b*n)

        for layer_no, (spa_attn, temp_attn) in enumerate(self.layers):
            if layer_no == 0:
                x = rearrange(x, 'b t n c -> (b t) n c')
            else:
                x = rearrange(x, '(b n) t c -> (b t) n c', n=n)

            # spatial attention
            if not self.use_ln:
                [attn, ffn] = spa_attn

                x = attn(x, pos_embedding) + x
                x = ffn(x) + x

            else:
                [ln, attn, ffn] = spa_attn
                x = ln(x)
                x = attn(x, pos_embedding) + x
                x = ffn(x) + x

            # temporal attention
            x = rearrange(x, '(b t) n c -> (b n) t c', t=t)

            if not self.use_ln:
                [attn, ffn] = temp_attn

                x = attn(x, temp_embedding) + x
                x = ffn(x) + x
            else:
                [ln, attn, ffn] = temp_attn
                x = ln(x)
                x = attn(x, temp_embedding, not_assoc=True) + x
                x = ffn(x) + x

            if layer_no == len(self.layers) - 1:
                x = rearrange(x, '(b n) t c -> b n t c', n=n)
        return x


class TransformerCat(nn.Module):
    def __init__(self,
                 dim,
                 depth,
                 heads,
                 dim_head,
                 mlp_dim,
                 attn_type,  # ['standard', 'galerkin', 'fourier']
                 scale=16,
                 dropout=0.,
                 attention_init='xavier'):
        super().__init__()
        assert attn_type in ['standard', 'galerkin', 'fourier']

        if isinstance(scale, int):
            scale = [scale] * depth

        self.layers = nn.ModuleList([])
        self.attn_type = attn_type
        if attn_type == 'standard':
            for _ in range(depth):
                self.layers.append(
                    nn.ModuleList([
                    nn.LayerNorm(dim),
                    StandardAttention(dim+2, heads=heads, dim_head=dim_head, dropout=dropout),
                    nn.Linear(dim+2, dim),
                    PreNorm(dim, FeedForward(dim, mlp_dim, dropout=dropout))]),
                )
        else:

            for d in range(depth):
                if attn_type == 'galerkin':
                    attn_module1 = LinearAttention(dim+2, heads=heads, dim_head=dim_head, dropout=dropout,
                                                     relative_emb=True, scale=scale[d], init_method=attention_init)

                else:  # attn_type == 'fourier'
                    attn_module1 = LinearAttention(dim+2, heads=heads, dim_head=dim_head, attn_type=attn_type, dropout=dropout)

                self.layers.append(
                    # spatial
                    nn.ModuleList([
                    nn.LayerNorm(dim),
                    attn_module1,
                    nn.Linear(dim+2, dim),
                    FeedForward(dim, mlp_dim, dropout=dropout)]),
                    )

    def forward(self, x, x_cls, pos_embedding, cls_embedding):
        # x in [b n c], pos_embedding in [b n 2], x_cls in [b c], cls_emb in [b 1 2]
        b, n, c = x.shape
        x_cls = rearrange(x_cls, 'b c -> b 1 c')
        if x_cls.shape[0] != b:
            x_cls = repeat(x_cls, '1 1 c -> b 1 c', b=b)
        cls_embedding = repeat(cls_embedding, '() 1 c -> b 1 c', b=b)
        pos_embedding = torch.cat((pos_embedding,
                                   cls_embedding), dim=1)
        x = torch.cat((x_cls, x), dim=1)  # [b, n+1, c]
        for layer_no, attn in enumerate(self.layers):

            [ln, attn, proj, ffn] = attn

            x = ln(x)
            x = torch.cat((x, pos_embedding), dim=-1)  # [b, n, c+2]
            x = attn(x, pos_embedding) + x
            x = proj(x)
            x = ffn(x) + x

        x = x[:, 1:]
        x_cls = x[:, 0:1]
        return x, x_cls
    
class TransformerCatNoCls_CrossAttn(nn.Module):
    def __init__(self,
                 dim, 
                 depth,
                 heads,
                 dim_head,
                 mlp_dim,
                 attn_type,  # ['standard', 'galerkin', 'fourier']
                 use_ln=False,
                 scale=16,     # can be list, or an int
                 dropout=0.,
                 relative_emb_dim=2,
                 min_freq=1/64,
                 attention_init='orthogonal',
                 init_gain=None,
                 use_relu=False,
                 cat_pos=False,
                 ):
        super().__init__()
        assert attn_type in ['standard', 'galerkin', 'fourier']

        if isinstance(scale, int):
            scale = [scale] * depth
        assert len(scale) == depth

        self.layers = nn.ModuleList([])
        self.attn_type = attn_type
        self.use_ln = use_ln

        # first layer uses cross-attention, remaining layers use self-attention
        if depth > 0:
            # first layer: cross-attention
            cross_attn = CrossLinearAttention(
                dim, attn_type,
                heads=heads, dim_head=dim_head, dropout=dropout,
                relative_emb=True, scale=scale[0],
                relative_emb_dim=relative_emb_dim,
                min_freq=min_freq,
                init_method=attention_init,
                init_gain=init_gain
            )
            if not use_ln:
                self.layers.append(
                    nn.ModuleList([
                        cross_attn,
                        FeedForward(dim, mlp_dim, dropout=dropout)
                        if not use_relu else ReLUFeedForward(dim, mlp_dim, dropout=dropout)
                    ]),
                )
            else:
                self.layers.append(
                    nn.ModuleList([
                        nn.LayerNorm(dim),
                        cross_attn,
                        nn.LayerNorm(dim),
                        FeedForward(dim, mlp_dim, dropout=dropout)
                        if not use_relu else ReLUFeedForward(dim, mlp_dim, dropout=dropout),
                    ]),
                )

        # remaining layers: self-attention
        for d in range(1, depth):
            if scale[d] != -1 or cat_pos:
                attn_module = LinearAttention(dim, attn_type,
                                               heads=heads, dim_head=dim_head, dropout=dropout,
                                               relative_emb=True, scale=scale[d],
                                               relative_emb_dim=relative_emb_dim,
                                               min_freq=min_freq,
                                               init_method=attention_init,
                                               init_gain=init_gain
                                               )
            else:
                attn_module = LinearAttention(dim, attn_type,
                                              heads=heads, dim_head=dim_head, dropout=dropout,
                                              cat_pos=True,
                                              pos_dim=relative_emb_dim,
                                              relative_emb=False,
                                              init_method=attention_init,
                                              init_gain=init_gain
                                              )
            if not use_ln:
                self.layers.append(
                    nn.ModuleList([
                                    attn_module,
                                    FeedForward(dim, mlp_dim, dropout=dropout)
                                    if not use_relu else ReLUFeedForward(dim, mlp_dim, dropout=dropout)
                    ]),
                    )
            else: 
                self.layers.append(
                    nn.ModuleList([
                        nn.LayerNorm(dim),
                        attn_module,
                        nn.LayerNorm(dim),
                        FeedForward(dim, mlp_dim, dropout=dropout)
                        if not use_relu else ReLUFeedForward(dim, mlp_dim, dropout=dropout),
                    ]),
                )

    def forward(self, x, pos_embedding, z=None, z_pos=None):
        # forward pass supporting cross-attention
        # if z and z_pos are provided, use cross-attention in the first layer, else self-attention
        
        b, n, c = x.shape

        for layer_no, attn_layer in enumerate(self.layers):
            if not self.use_ln:
                [attn, ffn] = attn_layer
                
                if layer_no == 0 and z is not None:
                    # cross-attention in the first layer
                    x = attn(x, z, x_pos=pos_embedding, z_pos=z_pos) + x
                else:
                    # self-attention in the other layers
                    x = attn(x, pos_embedding) + x
                    
                x = ffn(x) + x
            else:
                [ln1, attn, ln2, ffn] = attn_layer
                
                if layer_no == 0 and z is not None:
                    # cross-attention in the first layer
                    x = ln1(x)
                    x = attn(x, z, x_pos=pos_embedding, z_pos=z_pos) + x
                else:
                    # self-attention in the other layers
                    x = ln1(x)
                    x = attn(x, pos_embedding) + x
                    
                x = ln2(x)
                x = ffn(x) + x
        return x
# TransformerCatNoCls with gated attention support
class GatedTransformerCatNoCls(nn.Module):
    def __init__(self,
                 dim, 
                 depth,
                 heads,
                 dim_head,
                 mlp_dim,
                 attn_type,  # ['standard', 'galerkin', 'fourier']
                 use_ln=False,
                 scale=16,     # can be list, or an int
                 dropout=0.,
                 relative_emb_dim=2,
                 min_freq=1/64,
                 attention_init='orthogonal',
                 init_gain=None,
                 use_relu=False,
                 cat_pos=False,
                 use_gating=True,  # whether to use gating
                 gating_activation='sigmoid',  # gate activation
                 gating_bias=True,  # whether the gate linear layer uses bias
                 gating_dim=None,  # gate hidden dimension
                 ):
        super().__init__()
        assert attn_type in ['standard', 'galerkin', 'fourier']

        if isinstance(scale, int):
            scale = [scale] * depth
        assert len(scale) == depth

        self.layers = nn.ModuleList([])
        self.attn_type = attn_type # Galerkin
        self.use_ln = use_ln

        if attn_type == 'standard':
            # standard attention does not support gating yet
            for _ in range(depth):
                self.layers.append(
                    nn.ModuleList([ 
                    PreNorm(dim, StandardAttention(dim, heads=heads, dim_head=dim_head, dropout=dropout)),
                    PreNorm(dim,  FeedForward(dim, mlp_dim, dropout=dropout)
                                  if not use_relu else ReLUFeedForward(dim, mlp_dim, dropout=dropout))]),
                )
        else:
            for d in range(depth):
                if scale[d] != -1 or cat_pos:
                    attn_module = GatedLinearAttention(
                        dim, attn_type,
                        heads=heads, 
                        dim_head=dim_head, 
                        dropout=dropout,
                        relative_emb=True, 
                        scale=scale[d], 
                        relative_emb_dim=relative_emb_dim,
                        min_freq=min_freq,
                        init_method=attention_init
                    )
                else:
                    attn_module = GatedLinearAttention(
                        dim, attn_type,
                        heads=heads, 
                        dim_head=dim_head, 
                        dropout=dropout,
                        cat_pos=True,
                        pos_dim=relative_emb_dim,
                        relative_emb=False,
                        init_method=attention_init,
                        init_gain=init_gain
                    )
                if not use_ln:
                    self.layers.append(
                        nn.ModuleList([
                                        attn_module,
                                        FeedForward(dim, mlp_dim, dropout=dropout)
                                        if not use_relu else ReLUFeedForward(dim, mlp_dim, dropout=dropout)
                        ]),
                        )
                else: 
                    self.layers.append(
                        nn.ModuleList([
                            nn.LayerNorm(dim),
                            attn_module,
                            nn.LayerNorm(dim),
                            FeedForward(dim, mlp_dim, dropout=dropout)
                            if not use_relu else ReLUFeedForward(dim, mlp_dim, dropout=dropout),
                        ]),
                    )

    def forward(self, x, pos_embedding):
        b, n, c = x.shape

        for layer_no, attn_layer in enumerate(self.layers):
            if not self.use_ln:
                [attn, ffn] = attn_layer
                x = attn(x, pos_embedding) + x
                x = ffn(x) + x
            else:
                [ln1, attn, ln2, ffn] = attn_layer
                x = ln1(x)
                x = attn(x, pos_embedding) + x
                x = ln2(x)
                x = ffn(x) + x
        return x
     
class TransformerCatNoCls(nn.Module):
    def __init__(self,
                 dim, 
                 depth,
                 heads,
                 dim_head,
                 mlp_dim,
                 attn_type,  # ['standard', 'galerkin', 'fourier']
                 use_ln=False,
                 scale=16,     # can be list, or an int
                 dropout=0.,
                 relative_emb_dim=2,
                 min_freq=1/64,
                 attention_init='orthogonal',
                 init_gain=None,
                 cat_dim = 5,
                 use_relu=False,
                 cat_pos=False,
                 ):
        super().__init__()
        assert attn_type in ['standard', 'galerkin', 'fourier']

        if isinstance(scale, int):
            scale = [scale] * depth
        assert len(scale) == depth
        # if a single scale is given, expand it to depth layers
        self.cat_dim = cat_dim
        self.layers = nn.ModuleList([])
        self.attn_type = attn_type # Galerkin
        self.use_ln = use_ln

        if attn_type == 'standard':
            for _ in range(depth):
                self.layers.append(
                    nn.ModuleList([ 
                    PreNorm(dim, StandardAttention(dim, heads=heads, dim_head=dim_head, dropout=dropout)),
                    PreNorm(dim,  FeedForward(dim, mlp_dim, dropout=dropout)
                                  if not use_relu else ReLUFeedForward(dim, mlp_dim, dropout=dropout))]),
                )
        else:
            for d in range(depth):
                if scale[d] != -1 or cat_pos:
                    attn_module = LinearAttention(dim, attn_type,
                                                   heads=heads, dim_head=dim_head, dropout=dropout,
                                                   relative_emb=True, scale=scale[d],
                                                   relative_emb_dim=relative_emb_dim,
                                                   min_freq=min_freq,
                                                   cat_dim = cat_dim,
                                                   init_method=attention_init,
                                                   init_gain=init_gain
                                                   )
                else:
                    attn_module = LinearAttention(dim, attn_type,
                                                  heads=heads, dim_head=dim_head, dropout=dropout,
                                                  cat_pos=True,
                                                  cat_dim = cat_dim,
                                                  pos_dim=relative_emb_dim,
                                                  relative_emb=False,
                                                  init_method=attention_init,
                                                  init_gain=init_gain
                                                  )
                if not use_ln:
                    self.layers.append(
                        nn.ModuleList([
                                        attn_module,
                                        FeedForward(dim, mlp_dim, dropout=dropout)
                                        if not use_relu else ReLUFeedForward(dim, mlp_dim, dropout=dropout)
                        ]),
                        )
                else: 
                    self.layers.append(
                        nn.ModuleList([
                            nn.LayerNorm(dim),
                            attn_module,
                            nn.LayerNorm(dim),
                            FeedForward(dim, mlp_dim, dropout=dropout)
                            if not use_relu else ReLUFeedForward(dim, mlp_dim, dropout=dropout),
                        ]),
                    )

    def forward(self, x, pos_embedding):
        # x in [b n c], pos_embedding in [b n 2]

        b, n, c = x.shape

        for layer_no, attn_layer in enumerate(self.layers):
            if not self.use_ln:
                [attn, ffn] = attn_layer

                x = attn(x, pos_embedding) + x
                x = ffn(x) + x
            else:
                [ln1, attn, ln2, ffn] = attn_layer
                x = ln1(x)
                x = attn(x, pos_embedding) + x
                x = ln2(x)
                x = ffn(x) + x
        return x
    
    
class TransformerCatNoCls_v_pos(nn.Module):
    def __init__(self,
                 dim, 
                 depth,
                 heads,
                 dim_head,
                 mlp_dim,
                 attn_type,  # ['standard', 'galerkin', 'fourier']
                 use_ln=False,
                 scale=16,     # can be list, or an int
                 dropout=0.,
                 relative_emb_dim=2,
                 min_freq=1/64,
                 attention_init='orthogonal',
                 init_gain=None,
                 use_relu=False,
                 cat_pos=False,
                 ):
        super().__init__()
        assert attn_type in ['standard', 'galerkin', 'fourier']

        if isinstance(scale, int):
            scale = [scale] * depth
        assert len(scale) == depth
        # if a single scale is given, expand it to depth layers

        self.layers = nn.ModuleList([])
        self.attn_type = attn_type # Galerkin
        self.use_ln = use_ln

        if attn_type == 'standard':
            for _ in range(depth):
                self.layers.append(
                    nn.ModuleList([ 
                    PreNorm(dim, StandardAttention(dim, heads=heads, dim_head=dim_head, dropout=dropout)),
                    PreNorm(dim,  FeedForward(dim, mlp_dim, dropout=dropout)
                                  if not use_relu else ReLUFeedForward(dim, mlp_dim, dropout=dropout))]),
                )
        else:
            for d in range(depth):
                if scale[d] != -1 or cat_pos:
                    attn_module = LinearAttention_v_pos(dim, attn_type,
                                                   heads=heads, dim_head=dim_head, dropout=dropout,
                                                   relative_emb=True, scale=scale[d],
                                                   relative_emb_dim=relative_emb_dim,
                                                   min_freq=min_freq,
                                                   init_method=attention_init,
                                                   init_gain=init_gain
                                                   )
                else:
                    attn_module = LinearAttention_v_pos(dim, attn_type,
                                                  heads=heads, dim_head=dim_head, dropout=dropout,
                                                  cat_pos=True,
                                                  pos_dim=relative_emb_dim,
                                                  relative_emb=False,
                                                  init_method=attention_init,
                                                  init_gain=init_gain
                                                  )
                if not use_ln:
                    self.layers.append(
                        nn.ModuleList([
                                        attn_module,
                                        FeedForward(dim, mlp_dim, dropout=dropout)
                                        if not use_relu else ReLUFeedForward(dim, mlp_dim, dropout=dropout)
                        ]),
                        )
                else: 
                    self.layers.append(
                        nn.ModuleList([
                            nn.LayerNorm(dim),
                            attn_module,
                            nn.LayerNorm(dim),
                            FeedForward(dim, mlp_dim, dropout=dropout)
                            if not use_relu else ReLUFeedForward(dim, mlp_dim, dropout=dropout),
                        ]),
                    )

    def forward(self, x, pos_embedding):
        # x in [b n c], pos_embedding in [b n 2]

        b, n, c = x.shape

        for layer_no, attn_layer in enumerate(self.layers):
            if not self.use_ln:
                [attn, ffn] = attn_layer

                x = attn(x, pos_embedding) + x
                x = ffn(x) + x
            else:
                [ln1, attn, ln2, ffn] = attn_layer
                x = ln1(x)
                x = attn(x, pos_embedding) + x
                x = ln2(x)
                x = ffn(x) + x
        return x

class LocalTransformer(nn.Module):
    def __init__(self,
                 dim,
                 depth,
                 heads,
                 dim_head,
                 mlp_dim,
                 attn_type,  # ['standard', 'galerkin', 'fourier']
                 dropout=0.):
        super().__init__()
        assert attn_type in ['standard', 'galerkin', 'fourier']
        self.layers = nn.ModuleList([])
        self.attn_type = attn_type
        if attn_type == 'standard':
            for _ in range(depth):
                self.layers.append(
                    # spatial
                    nn.ModuleList([
                        nn.LayerNorm(dim),
                        StandardAttention(dim + 2, heads=heads, dim_head=dim_head, dropout=dropout),
                        nn.Linear(dim + 2, dim),
                        PreNorm(dim, FeedForward(dim, mlp_dim, dropout=dropout))]),
                    )
        else:

            for _ in range(depth):
                if attn_type == 'galerkin':
                    attn_module1 = LinearAttention_v_pos(dim + 2, heads=heads, dim_head=dim_head,attn_type=attn_type, dropout=dropout)

                else:  # attn_type == 'fourier'
                    attn_module1 = LinearAttention_v_pos(dim + 2, heads=heads, dim_head=dim_head, attn_type=attn_type, dropout=dropout)

                self.layers.append(
                    nn.ModuleList([
                        nn.LayerNorm(dim),
                        attn_module1,
                        nn.Linear(dim + 2, dim),
                        FeedForward(dim, mlp_dim, dropout=dropout)]),
                )

    def forward(self, x, pos_embedding):
        # x in [b, t, p, n, c]
        # pos_embedding in [b, p, n, 2]
        b, t, p, n, c = x.shape   # p: num of patches, n: num of points inside each patch (padded)

        pos_embedding = rearrange(
            repeat(pos_embedding, 'b p n c -> (b repeat) p n c', repeat=t),
            'bt p n c -> (bt p) n c')                       # [b*t*p, n, c]

        x = rearrange(x, 'b t p n c -> (b t p) n c')

        for layer_no, [ln, attn, proj, ffn] in enumerate(self.layers):

            x = ln(x)
            x = torch.cat((x, pos_embedding), dim=-1)  # [b, n, c+2]
            x = attn(x) + x
            x = proj(x)
            x = ffn(x) + x

        x = rearrange(x, '(b t p) n c -> b t p n c', b=b, t=t, p=p)

        return x


class CNNEncoder(nn.Module):
    def __init__(self,
                 input_channels,           # how many channels
                 in_grid_size,             # this should be the input image height/width
                 seq_len,                  # this should be the input sequence length
                 in_emb_dim,               # embedding dim of token                 (how about 512)
                 out_seq_emb_dim,          # embedding dim of encoded sequence      (how about 256)
                 depth,                    # depth of transformer / how many layers of attention    (4)
                 emb_dropout=0.1,           # dropout of embedding
                 ):
        super().__init__()
        h, w = pair(in_grid_size // 4)
        t = seq_len
        self.in_grid_size = in_grid_size

        self.to_embedding = nn.Sequential(
            PeriodicConv3d(input_channels, 64, kernel_size=(3, 3, 3), stride=(1, 1, 1),
                           spatial_pad=1, temp_pad=1, bias=False),
            nn.GELU(),
            PeriodicConv3d(64, in_emb_dim, kernel_size=(1, 3, 3), stride=(1, 2, 2),
                           spatial_pad=1, temp_pad=0, bias=False),    # [t, h/2, w/2]
            nn.GELU(),
            PeriodicConv3d(in_emb_dim, in_emb_dim, kernel_size=(1, 3, 3), stride=(1, 2, 2),
                           spatial_pad=1, temp_pad=0, bias=False),   # [t, h/4, w/4]
        )
        self.dropout = nn.Dropout(emb_dropout)

        self.net = nn.ModuleList([nn.Sequential(
                                PeriodicConv3d(in_emb_dim, in_emb_dim//4, kernel_size=(1, 1, 1), stride=(1, 1, 1),
                                               spatial_pad=0, temp_pad=0, bias=False),
                                nn.GELU(),
                                PeriodicConv3d(in_emb_dim//4, in_emb_dim//4, kernel_size=(3, 3, 3), stride=(1, 1, 1),
                                               spatial_pad=1, temp_pad=1, bias=False),
                                nn.GELU(),
                                PeriodicConv3d(in_emb_dim//4, in_emb_dim, kernel_size=(1, 1, 1), stride=(1, 1, 1),
                                               spatial_pad=0, temp_pad=0, bias=False),)
                                for _ in range(depth) ])

        # squeeze the temporal dimension
        self.to_init1 = nn.Sequential(
            nn.Conv3d(in_emb_dim, in_emb_dim,
                      kernel_size=(t, 1, 1), stride=(1, 1, 1), padding=(0, 0, 0), bias=False),
            nn.GELU()
        )

        self.to_init2 = nn.Sequential(
            nn.Conv2d(in_emb_dim, in_emb_dim, kernel_size=1, stride=1, padding=0, bias=False))

        # upsample the space resolution and go back to the original resolution
        self.up_block_num = 2
        self.up_layers = []
        for _ in range(self.up_block_num):
            self.up_layers.append(UpBlock(in_emb_dim, in_emb_dim))
        self.up_layers = nn.Sequential(*self.up_layers)

        self.to_out = nn.Sequential(
            nn.Conv2d(in_emb_dim, in_emb_dim, 1, 1, 0, bias=False),
            nn.GELU(),
            nn.Conv2d(in_emb_dim, in_emb_dim, 1, 1, 0, bias=False),
            nn.GELU(),
            nn.Conv2d(in_emb_dim, out_seq_emb_dim, 1, 1, 0, bias=False),
            nn.InstanceNorm2d(out_seq_emb_dim))

        self.to_cls = nn.Sequential(
            nn.AdaptiveAvgPool2d((4, 4)),
            nn.Conv2d(in_emb_dim, in_emb_dim, 4, 4, 0, bias=False),
            nn.GELU(),
            nn.Conv2d(in_emb_dim, out_seq_emb_dim, 1, 1, 0, bias=False),
            Rearrange('b c h w -> b (h w) c'),
            nn.LayerNorm(out_seq_emb_dim))

    def forward(self, x):
        x = self.to_embedding(x)
        x = self.dropout(x)
        for layer in self.net:
            x = layer(x) + x
        x = rearrange(self.to_init1(x), 'b c 1 h w -> b c h w')   # [b, c, h, w]
        x = self.to_init2(x)
        x_cls = self.to_cls(x).view(x.shape[0], -1)
        x = self.up_layers(x)
        x = self.to_out(x)
        return x, x_cls


class GraphEncoder(nn.Module):
    def __init__(self,
                 input_channels,           # how many channels
                 seq_len,                  # this should be the input sequence length
                 in_emb_dim,               # embedding dim of token                 (how about 512)
                 out_seq_emb_dim,          # embedding dim of encoded sequence      (how about 256)
                 depth,                    # depth of transformer / how many layers of attention    (4)
                 emb_dropout=0.1,           # dropout of embedding
                 ):
        super().__init__()

        t = seq_len
        self.dropout = nn.Dropout(emb_dropout)
        self.temp_embedding = nn.Parameter(
            torch.cat((torch.tensor([-1.]), torch.linspace(0, 1, t)), dim=0).view(1, t+1, 1), requires_grad=False)   # [b, t, 1]
        self.cls_token = nn.Parameter(torch.randn(1, 1, in_emb_dim), requires_grad=True)
        self.gamma = nn.Parameter(torch.tensor([0.]), requires_grad=True)
        # define the model
        self.encoder = CNNEncoder(input_channels, in_emb_dim, 3)

        self.transformer = STTransformerCat(in_emb_dim, depth, 8, 64, in_emb_dim, 'galerkin')

        self.to_cls = nn.Sequential(
            nn.Linear(in_emb_dim, out_seq_emb_dim, bias=False),
            nn.LayerNorm(out_seq_emb_dim))

        self.project_to_latent = nn.Sequential(
            nn.InstanceNorm1d(in_emb_dim),
            nn.Linear(in_emb_dim, in_emb_dim, bias=False),
            nn.GELU(),
            nn.Linear(in_emb_dim, in_emb_dim, bias=False),
            nn.GELU(),
            nn.Linear(in_emb_dim, out_seq_emb_dim, bias=False),
            nn.InstanceNorm1d(out_seq_emb_dim))

    def forward(self, x,
                input_pos, pivotal_pos,
                input2input_graph, input2pivot_graph,
                input2input_cutoff, input2pivot_cutoff
                ):
        # x in shape [b, c, t, n]
        # first, we encode the information from input nodes to pivotal nodes
        x = self.encoder.forward(x, input_pos, pivotal_pos, input2input_graph, input2pivot_graph,
                                 input2input_cutoff, input2pivot_cutoff)  # expect x back in [b, c, t, n]
        x = self.dropout(x)
        x, x_cls = self.transformer.forward(x,
                                          self.cls_token,
                                          self.temp_embedding, pivotal_pos)
        # squeeze the temporal embedding
        # x: [b n t c]
        x = torch.sum(x, dim=2)  # [b, n, c]

        x, x_cls = self.project_to_latent(x), self.to_cls(x_cls) * self.gamma
        return x, x_cls


class FullyAttentionEncoder(nn.Module):
    def __init__(self,
                 input_channels,           # how many channels
                 seq_len,                  # this should be the input sequence length
                 in_emb_dim,               # embedding dim of token                 (how about 512)
                 out_seq_emb_dim,          # embedding dim of encoded sequence      (how about 256)
                 depth,                    # depth of transformer / how many layers of attention    (4)
                 n_patch=16,
                 out_grid=64,
                 emb_dropout=0.1,           # dropout of embedding
                 ):
        super().__init__()
        self.n_patch = n_patch
        self.out_grid = out_grid

        t = seq_len
        self.dropout = nn.Dropout(emb_dropout)

        self.to_embedding = nn.Sequential(
            nn.Linear(input_channels, in_emb_dim, bias=False),
            nn.GELU(),
            nn.Linear(in_emb_dim, in_emb_dim, bias=False))

        self.encoding_transformer = LocalTransformer(in_emb_dim, 2, 8, 64, in_emb_dim, 'galerkin')

        self.temp_embedding = nn.Parameter(
            torch.cat((torch.tensor([-1.]), torch.linspace(0, 1, t)), dim=0).view(1, t+1, 1), requires_grad=False)   # [b, t, 1]
        self.cls_token = nn.Parameter(torch.randn(1, 1, in_emb_dim), requires_grad=True)
        self.gamma = nn.Parameter(torch.tensor([0.]), requires_grad=True)

        self.transformer = STTransformerCat(in_emb_dim, depth, 8, 64, in_emb_dim, 'galerkin')
        self.temporal_norm = nn.LayerNorm(t)

        self.to_cls = nn.Sequential(
            nn.Linear(in_emb_dim, out_seq_emb_dim, bias=False),
            nn.LayerNorm(out_seq_emb_dim))

        self.project_to_latent = nn.Sequential(
            nn.Linear(in_emb_dim, in_emb_dim, bias=False),
            nn.InstanceNorm1d(in_emb_dim))

        # upsample the space resolution and go back to the original resolution
        self.up_block_num = int(np.log2(out_grid//n_patch))
        self.up_layers = []
        for _ in range(self.up_block_num):
            self.up_layers.append(UpBlock(in_emb_dim, in_emb_dim))
        self.up_layers = nn.Sequential(*self.up_layers)

        self.to_out = nn.Sequential(
            nn.Conv2d(in_emb_dim, out_seq_emb_dim, 1, 1, 0, bias=False),
            nn.InstanceNorm2d(out_seq_emb_dim))


    def forward(self,
                x,  # [b, t, p, n_p, c]
                dist2patch_center,  # [b, p, n_p, 2]
                patch_pos,   # [b, p, 2]
                num_of_points_per_patch   # [b, p]
                ):
        b, t = x.shape[0:2]  # num of frames
        x = self.to_embedding(x)
        x = self.dropout(x)
        x = self.encoding_transformer.forward(x, dist2patch_center)    # [b, t, p, n_p, c]

        # performing mean pooling, result in shape: [b, t, p, c]
        x = x.sum(dim=-2) / repeat(num_of_points_per_patch.view((b, 1, -1, 1)), 'b () p 1 -> b repeat p 1', repeat=t)

        x, x_cls = self.transformer.forward(x,
                                            self.cls_token,
                                            self.temp_embedding, patch_pos)
        # squeeze the temporal embedding
        # x: [b n t c]
        x = rearrange(x, 'b n t c -> b n c t')
        x = self.temporal_norm(x)
        x = torch.sum(x, dim=-1)  # [b, n, c]

        x, x_cls = self.project_to_latent(x), self.to_cls(x_cls) * self.gamma

        # x: [b n c]
        x = rearrange(x, 'b (h w) c -> b c h w', h=self.n_patch)
        x = self.up_layers(x)
        x = self.to_out(x)
        return x, x_cls


class PureAttentionEncoder(nn.Module):
    def __init__(self,
                 input_channels,           # how many channels
                 seq_len,                  # this should be the input sequence length
                 in_emb_dim,               # embedding dim of token                 (how about 512)
                 out_seq_emb_dim,          # embedding dim of encoded sequence      (how about 256)
                 depth,                    # depth of transformer / how many layers of attention    (4)
                 n_patch=16,
                 out_grid=64,
                 emb_dropout=0.1,           # dropout of embedding
                 ):
        super().__init__()
        self.n_patch = n_patch
        self.out_grid = out_grid

        t = seq_len
        self.dropout = nn.Dropout(emb_dropout)

        self.to_embedding = nn.Sequential(
            nn.Linear(input_channels, in_emb_dim, bias=False),
            nn.GELU(),
            nn.Linear(in_emb_dim, in_emb_dim, bias=False),
            nn.GELU(),
            nn.Linear(in_emb_dim, in_emb_dim, bias=False),
        )

        self.temp_embedding = nn.Parameter(
            torch.cat((torch.tensor([-1.]), torch.linspace(0, 1, t)), dim=0).view(1, t+1, 1), requires_grad=False)   # [b, t, 1]
        self.cls_token = nn.Parameter(torch.randn(1, 1, in_emb_dim), requires_grad=True)
        self.cls_emb = nn.Parameter(torch.randn(1, 1, 2), requires_grad=True)
        self.gamma = nn.Parameter(torch.tensor([0.1]), requires_grad=True)

        self.st_transformer = STTransformerCat(in_emb_dim, depth-1, 4, 64, in_emb_dim, 'galerkin')

        self.s_transformer = TransformerCat(in_emb_dim*2, 1, 4, 64, in_emb_dim*2, 'galerkin')

        self.to_cls = nn.Sequential(
            nn.Linear(2*in_emb_dim, out_seq_emb_dim, bias=False),
            nn.GELU(),
            nn.Linear(out_seq_emb_dim, out_seq_emb_dim, bias=False),
            nn.GELU(),
            nn.Linear(out_seq_emb_dim, out_seq_emb_dim, bias=False),
            nn.LayerNorm(out_seq_emb_dim))

        self.shrink_temporal = nn.Sequential(
            Rearrange('b n t c -> b n (t c)'),
            nn.Linear(t*in_emb_dim, in_emb_dim, bias=False),
        )
        self.expand_feat = nn.Linear(in_emb_dim, 2*in_emb_dim)

        self.project_to_latent = nn.Sequential(
            nn.Linear(2*in_emb_dim, out_seq_emb_dim, bias=False),
            nn.GELU(),
            nn.Linear(out_seq_emb_dim, out_seq_emb_dim, bias=False),
            nn.GELU(),
            nn.Linear(out_seq_emb_dim, out_seq_emb_dim, bias=False),
            nn.InstanceNorm1d(in_emb_dim))

    def forward(self,
                x,  # [b, c, t, n]
                input_pos,  # [b, n, 2]
                ):
        x = rearrange(x, 'b c t n-> b t n c')
        x = self.to_embedding(x)
        x = self.dropout(x)

        x, x_cls = self.st_transformer.forward(x,
                                             self.cls_token,
                                             self.temp_embedding,
                                             input_pos)
        x = self.shrink_temporal(x)
        x, x_cls = self.expand_feat(x), self.expand_feat(x_cls)
        x, x_cls = self.s_transformer.forward(x, x_cls, input_pos, self.cls_emb)
        x, x_cls = self.project_to_latent(x), self.to_cls(x_cls) * self.gamma

        return x, x_cls


class PoolingAttentionEncoder(nn.Module):
    def __init__(self,
                 input_channels,           # how many channels
                 seq_len,                  # this should be the input sequence length
                 in_emb_dim,               # embedding dim of token                 (how about 512)
                 out_seq_emb_dim,          # embedding dim of encoded sequence      (how about 256)
                 depth,                    # depth of transformer / how many layers of attention    (4)
                 n_patch=16,
                 out_grid=64,
                 emb_dropout=0.1,           # dropout of embedding
                 ):
        super().__init__()
        self.n_patch = n_patch
        self.out_grid = out_grid

        t = seq_len
        self.dropout = nn.Dropout(emb_dropout)

        self.to_embedding = nn.Sequential(
            nn.Linear(input_channels, in_emb_dim, bias=False),
            nn.GELU(),
            nn.Linear(in_emb_dim, in_emb_dim, bias=False),
            nn.GELU(),
            nn.Linear(in_emb_dim, in_emb_dim, bias=False),
            nn.LayerNorm(in_emb_dim)
        )


        self.temp_embedding = nn.Parameter(
            torch.cat((torch.tensor([-1.]), torch.linspace(0, 1, t)), dim=0).view(1, t+1, 1), requires_grad=False)   # [b, t, 1]
        self.cls_token = nn.Parameter(torch.randn(1, 1, in_emb_dim), requires_grad=True)
        self.cls_emb = nn.Parameter(torch.randn(1, 1, 2), requires_grad=True)
        self.gamma = nn.Parameter(torch.tensor([0.1]), requires_grad=True)

        self.st_transformer = STTransformerCat(in_emb_dim, 2, 4, 64, in_emb_dim, 'galerkin')

        self.s_transformer = TransformerCat(in_emb_dim*2, 1, 4, 64, in_emb_dim*2, 'galerkin')

        self.to_cls = nn.Sequential(
            nn.Linear(2*in_emb_dim, out_seq_emb_dim, bias=False),
            nn.GELU(),
            nn.Linear(out_seq_emb_dim, out_seq_emb_dim, bias=False),
            nn.GELU(),
            nn.Linear(out_seq_emb_dim, out_seq_emb_dim, bias=False),
            nn.LayerNorm(out_seq_emb_dim))

        self.shrink_temporal = nn.Sequential(
            Rearrange('b n t c -> b n (t c)'),
            nn.Linear(t*in_emb_dim, in_emb_dim, bias=False),
        )
        self.expand_feat = nn.Linear(in_emb_dim, 2*in_emb_dim)

        self.project_to_latent = nn.Sequential(
            nn.Linear(2*in_emb_dim, out_seq_emb_dim, bias=False),
            nn.GELU(),
            nn.Linear(out_seq_emb_dim, out_seq_emb_dim, bias=False),
            nn.GELU(),
            nn.Linear(out_seq_emb_dim, out_seq_emb_dim, bias=False),
            nn.InstanceNorm1d(in_emb_dim))

    def forward(self,
                x,  # [b, c, t, n]
                input_pos,  # [b, n, 2]
                ):
        x = rearrange(x, 'b c t n-> b t n c')
        x = self.to_embedding(x)
        x = self.dropout(x)

        x, input_pos = self.pooling_layer(x, input_pos)  # [b t n c] -> [b t n//8 c]
        x, x_cls = self.st_transformer.forward(x,
                                             self.cls_token,
                                             self.temp_embedding,
                                             input_pos)
        x = self.shrink_temporal(x)
        x, x_cls = self.expand_feat(x), self.expand_feat(x_cls)
        x, x_cls = self.s_transformer.forward(x, x_cls, input_pos, self.cls_emb)
        x, x_cls = self.project_to_latent(x), self.to_cls(x_cls) * self.gamma

        return x, x_cls, input_pos


class SimpleAttentionEncoder(nn.Module):
    def __init__(self,
                 input_channels,           # how many channels
                 seq_len,                  # this should be the input sequence length
                 in_emb_dim,               # embedding dim of token                 (how about 512)
                 out_seq_emb_dim,          # embedding dim of encoded sequence      (how about 256)
                 depth,                    # depth of transformer / how many layers of attention    (4)
                 n_patch=16,
                 out_grid=64,
                 emb_dropout=0.1,           # dropout of embedding
                 attention_init='xavier',
                 ):
        super().__init__()
        self.n_patch = n_patch
        self.out_grid = out_grid

        t = seq_len
        self.dropout = nn.Dropout(emb_dropout)

        self.to_embedding = nn.Sequential(
            nn.Linear(input_channels, in_emb_dim, bias=False),
            nn.GELU(),
            nn.Linear(in_emb_dim, in_emb_dim, bias=False),
            nn.GELU(),
            nn.Linear(in_emb_dim, in_emb_dim, bias=False),
        )

        self.temp_embedding = nn.Parameter(
            torch.cat((torch.tensor([-1.]), torch.linspace(0, 1, t)), dim=0).view(1, t+1, 1), requires_grad=False)   # [b, t, 1]
        self.cls_token = nn.Parameter(torch.randn(1, 1, in_emb_dim), requires_grad=True)
        self.cls_emb = nn.Parameter(torch.randn(1, 1, 2), requires_grad=True)
        self.gamma = nn.Parameter(torch.tensor([0.1]), requires_grad=True)

        self.st_transformer = STTransformerCat(in_emb_dim, 1, 4, 64, in_emb_dim, 'galerkin', attention_init=attention_init)

        self.s_transformer = TransformerCat(in_emb_dim*2, depth-1, 4, 64, in_emb_dim*2, 'galerkin', attention_init=attention_init)

        self.to_cls = nn.Sequential(
            nn.LayerNorm(2*in_emb_dim),
            nn.Linear(2*in_emb_dim, out_seq_emb_dim, bias=True)
            )

        self.shrink_temporal = nn.Sequential(
            Rearrange('b n t c -> b n (t c)'),
            nn.Linear(t*in_emb_dim, 2*in_emb_dim, bias=False),
        )
        self.expand_feat = nn.Linear(in_emb_dim, 2*in_emb_dim)

        self.project_to_latent = nn.Sequential(
            nn.Linear(2*in_emb_dim, out_seq_emb_dim, bias=False))

    def forward(self,
                x,  # [b, c, t, n]
                input_pos,  # [b, n, 2]
                ):
        x = rearrange(x, 'b c t n-> b t n c')
        x = self.to_embedding(x)
        x = self.dropout(x)

        x, x_cls = self.st_transformer.forward(x,
                                             self.cls_token,
                                             self.temp_embedding,
                                             input_pos)
        x = self.shrink_temporal(x)
        x_cls = self.expand_feat(x_cls)
        x, x_cls = self.s_transformer.forward(x, x_cls, input_pos, self.cls_emb)
        x, x_cls = self.project_to_latent(x), self.to_cls(x_cls) * self.gamma

        return x, x_cls


class NoSTAttentionEncoder(nn.Module):
    def __init__(self,
                 input_channels,           # how many channels
                 seq_len,                  # this should be the input sequence length
                 in_emb_dim,               # embedding dim of token                 (how about 512)
                 out_seq_emb_dim,          # embedding dim of encoded sequence      (how about 256)
                 depth,                    # depth of transformer / how many layers of attention    (4)
                 emb_dropout=0.1,           # dropout of embedding
                 ):
        super().__init__()

        t = seq_len
        self.dropout = nn.Dropout(emb_dropout)

        self.to_embedding = nn.Sequential(
            nn.Linear(input_channels, in_emb_dim, bias=False),
            nn.GELU(),
            nn.Linear(in_emb_dim, in_emb_dim, bias=False),
            nn.GELU(),
            nn.Linear(in_emb_dim, in_emb_dim, bias=False),
        )

        self.cls_token = nn.Parameter(torch.randn(1, 2*in_emb_dim), requires_grad=True)
        self.cls_emb = nn.Parameter(torch.randn(1, 1, 2), requires_grad=True)
        self.gamma = nn.Parameter(torch.tensor([0.1]), requires_grad=True)

        self.shrink_temporal = nn.Sequential(
            Rearrange('b t n c -> b n (t c)'),
            nn.Linear(t * in_emb_dim, 2 * in_emb_dim, bias=False),
        )
        self.s_transformer = TransformerCat(in_emb_dim*2, depth, 4, 64, in_emb_dim*2, 'galerkin', init_scale=32)

        self.to_cls = nn.Sequential(
            nn.Linear(2*in_emb_dim, out_seq_emb_dim, bias=False),
            nn.GELU(),
            nn.Linear(out_seq_emb_dim, out_seq_emb_dim, bias=False),
            nn.GELU(),
            nn.Linear(out_seq_emb_dim, out_seq_emb_dim, bias=False),
            nn.LayerNorm(out_seq_emb_dim))

        self.project_to_latent = nn.Sequential(
            nn.Linear(2*in_emb_dim, out_seq_emb_dim, bias=False),
            nn.GELU(),
            nn.Linear(out_seq_emb_dim, out_seq_emb_dim, bias=False),
            nn.GELU(),
            nn.Linear(out_seq_emb_dim, out_seq_emb_dim, bias=False),
            nn.InstanceNorm1d(in_emb_dim))

    def forward(self,
                x,  # [b, c, t, n]
                input_pos,  # [b, n, 2]
                ):
        x = rearrange(x, 'b c t n-> b t n c')
        x = self.to_embedding(x)
        x = self.dropout(x)
        x = self.shrink_temporal(x)

        x, x_cls = self.s_transformer.forward(x, self.cls_token, input_pos, self.cls_emb)
        x, x_cls = self.project_to_latent(x), self.to_cls(x_cls) * self.gamma

        return x, x_cls
    
def zscore_normalize_features(X):
    """
    Z-Score 标准化 (PyTorch 版本)
    
    参数:
        X (torch.Tensor): 形状 (m, n) 输入数据，m 个样本，n 个特征
    
    返回:
        X_norm (torch.Tensor): 形状 (m, n) 按列标准化后的输入
        mu (torch.Tensor): 形状 (n,) 每个特征的均值
        sigma (torch.Tensor): 形状 (n,) 每个特征的标准差
    """
    # compute mean and std of each column
    mu = torch.mean(X, dim=0)
    
    sigma = torch.std(X, dim=0, unbiased=False)  # population std (same as numpy std)
    
    # avoid division by zero: replace zero std with 1
    sigma = torch.where(sigma == 0, torch.ones_like(sigma), sigma)
    
    # standardize
    X_norm = (X - mu) / sigma
    return X_norm

def paa(ts, paa_size):
    """
    分段聚合近似 (PAA) 算法 (PyTorch 版本)
    将时间序列 ts 降维到 paa_size 个分段
    
    参数:
        ts (torch.Tensor): 时间序列 (一维张量)
        paa_size (int): 目标分段数量
    
    返回:
        torch.Tensor: 包含每个分段均值的张量
    """
    n = ts.shape[0]
    
    # case 1: sequence length equals number of segments
    if n == paa_size:
        return ts.clone()
    
    # case 2: sequence length is divisible by number of segments
    elif n % paa_size == 0:
        seg_length = n // paa_size
        # reshape to (paa_size, seg_length) and compute row means
        ts = torch.tensor(ts.reshape(paa_size, seg_length))
        return torch.mean(ts,dim = 1)
    
    # case 3: sequence length is not divisible
    else:
        # compute each segment length
        remainder = n % paa_size
        seg_lengths = [n // paa_size + 1] * remainder + [n // paa_size] * (paa_size - remainder)
        
        # compute start and end indices of each segment
        indices = [0]
        for seg_len in seg_lengths:
            indices.append(indices[-1] + seg_len)
        
        # compute the mean of each segment
        segments = []
        for i in range(paa_size):
            segment = ts[indices[i]:indices[i+1]]
            segments.append(torch.mean(segment))
        
        return torch.stack(segments)


class SpatialTemporalEncoder2D_nope(nn.Module):
    def __init__(self,
                 input_channels,           # how many channels
                 in_emb_dim,               # embedding dim of token                 (how about 512)
                 out_seq_emb_dim,          # embedding dim of encoded sequence      (how about 256)
                 heads,
                 depth,                    # depth of transformer / how many layers of attention    (4)
                 window_size,
                 stride
                 ):
        super().__init__()
        self.window_size = window_size
        self.stride = stride
        
        num_windows = (1000 - self.window_size) // self.stride + 1 
        
        self.to_embedding = nn.Sequential(
            nn.Linear(num_windows, in_emb_dim, bias=False),
        )
        if depth > 4:
            self.s_transformer = TransformerCatNoCls(in_emb_dim, depth, heads, in_emb_dim, in_emb_dim,
                                                     'galerkin', True, scale=[32, 16, 8, 8] +
                                                                             [1] * (depth - 4),
                                                     attention_init='orthogonal')
        else:
            self.s_transformer = TransformerCatNoCls(in_emb_dim, depth, heads, in_emb_dim, in_emb_dim,
                                                     'galerkin', True, scale=[32] + [16]*(depth-2) + [1],
                                                     attention_init='orthogonal')

        self.project_to_latent = nn.Sequential(
            nn.Linear(in_emb_dim, out_seq_emb_dim, bias=False))
        self.linear0 = nn.Linear(self.window_size, 1, bias=False)

    def forward(self,
                x,  # [b, t(*c)+2, n] # [-1, 1000(*70)+2, 5]
                input_pos,  # [b, n, 2] # [-1, 5, 2]
                ):
        # tokenizer:
        left, right = 0, self.window_size
        bs, source_and_receiver, timelength = x.shape[0], x.shape[1],  x.shape[2]
        x = x.flatten(0,1)
        n = len(x[0])

        num_windows = (n - self.window_size) // self.stride + 1 
        output = torch.zeros((x.shape[0], num_windows))
        i = 0
        while right < n:
            s = self.linear0(x[:,left:right]).squeeze(-1)
            output[:,i] = s
            left += self.stride
            right += self.stride
            i+=1
        x = output
        x = x.reshape((bs, source_and_receiver,-1))
        device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")
        x = x.to(device)
        x = self.to_embedding(x)
        x = self.s_transformer.forward(x, input_pos)
        x = self.project_to_latent(x)

        return x
class SpatialTemporalEncoder2D_with_pe(nn.Module):
    def __init__(self,
                 input_channels,           # how many channels
                 in_emb_dim,               # embedding dim of token                 (how about 512)
                 out_seq_emb_dim,          # embedding dim of encoded sequence      (how about 256)
                 heads,
                 depth,                    # depth of transformer / how many layers of attention    (4)
                 window_size,
                 stride
                 ):
        super().__init__()
        self.window_size = window_size
        self.stride = stride
        
        num_windows = (1000 - self.window_size) // self.stride + 1 
        
        self.to_embedding = nn.Sequential(
            nn.Linear(num_windows, in_emb_dim, bias=False),
        )
        if depth > 4:
            self.s_transformer = TransformerCatNoCls(in_emb_dim, depth, heads, in_emb_dim, in_emb_dim,
                                                     'galerkin', True, scale=[32, 16, 8, 8] +
                                                                             [1] * (depth - 4),
                                                     attention_init='orthogonal')
        else:
            self.s_transformer = TransformerCatNoCls(in_emb_dim, depth, heads, in_emb_dim, in_emb_dim,
                                                     'galerkin', True, scale=[32] + [16]*(depth-2) + [1],
                                                     attention_init='orthogonal')

        self.project_to_latent = nn.Sequential(
            nn.Linear(in_emb_dim, out_seq_emb_dim, bias=False))
        self.linear0 = nn.Linear(self.window_size, 1, bias=False)

    def forward(self,
                x,  # [b, t(*c)+2, n] # [-1, 1000(*70)+2, 5]
                input_pos,  # [b, n, 2] # [-1, 5, 2]
                ):
        # tokenizer:
        left, right = 0, self.window_size
        bs, source_and_receiver, timelength = x.shape[0], x.shape[1],  x.shape[2]
        n = timelength

        num_windows = (n - self.window_size) // self.stride + 1 
        output = torch.zeros((x.shape[0],x.shape[1], num_windows))
        i = 0
        while right < n:
            s = self.linear0(x[:,:,left:right]).squeeze(-1)
            output[:,:,i] = s
            left += self.stride
            right += self.stride
            i+=1
        
        x = output
        
        seq_len = num_windows # 20
        d_model = 5 * 70  # 350
        device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")

        # generate positional encoding
        pos_encoding = PE(seq_len, d_model, device)  # [20, 350]

        # apply directly to data (transpose first)
        x = x.transpose(1, 2)  # [bs, 20, 350]
        x = x.to(device)
        x = x + 0.1 * pos_encoding.unsqueeze(0)  # add positional encoding
        x = x.transpose(1, 2)  # transpose back to [bs, 350, 20]


        x = self.to_embedding(x)
        x = self.s_transformer.forward(x, input_pos)
        x = self.project_to_latent(x)

        return x
def PE0(seq_len, d_model):
    pos = np.arange(seq_len)[:, np.newaxis] # [pos]
    i = np.arange(d_model)[np.newaxis, :]
    angle_rates = 1 / np.power(10000, (2 * (i // 2)) / np.float32(d_model)) # [d_model]
    angle_rads = pos * angle_rates # [pos, d_model]

    # apply sin to even indices, cos to odd indices
    pos_encoding = np.zeros_like(angle_rads)
    pos_encoding[:, 0::2] = np.sin(angle_rads[:, 0::2])
    pos_encoding[:, 1::2] = np.cos(angle_rads[:, 1::2])
    # [d_model, seq_len]
    return pos_encoding
class SpatialTemporalEncoder2D_with_pe0(nn.Module):
    def __init__(self,
                 input_channels,           # how many channels
                 in_emb_dim,               # embedding dim of token                 (how about 512)
                 out_seq_emb_dim,          # embedding dim of encoded sequence      (how about 256)
                 heads,
                 depth,                    # depth of transformer / how many layers of attention    (4)
                 window_size,
                 stride
                 ):
        super().__init__()
        self.window_size = window_size
        self.stride = stride
        
        num_windows = (1000 - self.window_size) // self.stride + 1 
        
        self.to_embedding = nn.Sequential(
            nn.Linear(num_windows, in_emb_dim, bias=False),
        )
        if depth > 4:
            self.s_transformer = TransformerCatNoCls(in_emb_dim, depth, heads, in_emb_dim, in_emb_dim,
                                                     'galerkin', True, scale=[32, 16, 8, 8] +
                                                                             [1] * (depth - 4),
                                                     attention_init='orthogonal')
        else:
            self.s_transformer = TransformerCatNoCls(in_emb_dim, depth, heads, in_emb_dim, in_emb_dim,
                                                     'galerkin', True, scale=[32] + [16]*(depth-2) + [1],
                                                     attention_init='orthogonal')

        self.project_to_latent = nn.Sequential(
            nn.Linear(in_emb_dim, out_seq_emb_dim, bias=False))
        self.linear0 = nn.Linear(self.window_size, 1, bias=False)

    def forward(self,
                x,  # [b, t(*c)+2, n] # [-1, 1000(*70)+2, 5]
                input_pos,  # [b, n, 2] # [-1, 5, 2]
                ):
        # tokenizer:
        left, right = 0, self.window_size
        
        bs, source_and_receiver, timelength = x.shape[0], x.shape[1],  x.shape[2]
        n = 1000
        num_windows = (n - self.window_size) // self.stride + 1 

        output = torch.zeros((x.shape[0],x.shape[1],num_windows))
        i = 0
        while right < n:
            s = self.linear0(x[:,:,left:right]).squeeze(-1)
            output[:,:,i] = s
            left += self.stride
            right += self.stride
            i+=1
        x = output

        seq_len = num_windows # 20
        d_model = 5 * 70  # 350
        device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")

        # generate positional encoding
        pos_encoding = PE(seq_len, d_model, device)  # [20, 350]

        # apply directly to data (transpose first)
        x = x.transpose(1, 2)  # [bs, 20, 350]
        x = x.to(device)
        x = x + 0.01 * pos_encoding.unsqueeze(0)  # add positional encoding
        x = x.transpose(1, 2)  # transpose back to [bs, 350, 20]

        x = self.to_embedding(x)
        x = self.s_transformer.forward(x, input_pos)
        x = self.project_to_latent(x)
        x = x.reshape(bs, 5, 70, -1)
        return x
    
NORM_LAYERS = { 'bn': nn.BatchNorm2d, 'in': nn.InstanceNorm2d, 'ln': nn.LayerNorm }

class ConvBlock(nn.Module):
    def __init__(self, in_fea, out_fea, kernel_size=3, stride=1, padding=1, norm='bn', relu_slop=0.2, dropout=None):
        super(ConvBlock,self).__init__()
        layers = [nn.Conv2d(in_channels=in_fea, out_channels=out_fea, kernel_size=kernel_size, stride=stride, padding=padding)]
        if norm in NORM_LAYERS:
            layers.append(NORM_LAYERS[norm](out_fea))
        layers.append(nn.LeakyReLU(relu_slop, inplace=True))
        if dropout:
            layers.append(nn.Dropout2d(0.8))
        self.layers = nn.Sequential(*layers)

    def forward(self, x):
        return self.layers(x) 
    
class ConvBlock1D(nn.Module):
    def __init__(self, in_fea, out_fea, kernel_size=3, stride=1, padding=1, norm='bn', relu_slop=0.2, dropout=None):
        super(ConvBlock1D,self).__init__()
        layers = [nn.Conv1d(in_channels=in_fea, out_channels=out_fea, kernel_size=kernel_size, stride=stride, padding=padding)]
        layers.append(nn.GELU())
        """if norm in NORM_LAYERS:
            layers.append(NORM_LAYERS[norm](out_fea))
        if dropout:
            layers.append(nn.Dropout2d(0.8))"""
        self.layers = nn.Sequential(*layers)


    def forward(self, x):
        return self.layers(x) 

class SpatialTemporalEncoder2D_CNN_nope(nn.Module):
    def __init__(self,
                 in_emb_dim,               # embedding dim of token                 (how about 512)
                 out_seq_emb_dim,          # embedding dim of encoded sequence      (how about 256)
                 heads,
                 depth,
                 ):
        super().__init__()

        self.convblock0 =  ConvBlock1D(350, 512, kernel_size = (10,), stride = (5,), padding = (3,))
        self.convblock1 =  ConvBlock1D(512, 512, kernel_size = (3,), stride = (2,), padding = (1,))
        self.convblock2 =  ConvBlock1D(512, 350, kernel_size = (3,), stride = (1,), padding = (1,))
        
        self.to_embedding = nn.Sequential(nn.Linear(100, in_emb_dim, bias=False),)
        if depth > 4:
            self.s_transformer = TransformerCatNoCls(in_emb_dim, depth, heads, in_emb_dim, in_emb_dim,
                                                     'galerkin', True, scale=[32, 16, 8, 8] +
                                                                             [1] * (depth - 4),
                                                     attention_init='orthogonal')
        else:
            self.s_transformer = TransformerCatNoCls(in_emb_dim, depth, heads, in_emb_dim, in_emb_dim,
                                                     'galerkin', True, scale=[32] + [16]*(depth-2) + [1],
                                                     attention_init='orthogonal')

        self.project_to_latent = nn.Sequential(
            nn.Linear(in_emb_dim, out_seq_emb_dim, bias=False))
        
    def forward(self,
                x,  # [b, t(*c)+2, n] # [-1, 1000(*70)+2, 5]
                input_pos,  # [b, n, 2] # [-1, 5, 2]
                ):
        bs, _, _, time_length = x.shape
        x = x.permute(0,1,3,2)
        x = x.flatten(1,2)
        x = self.convblock0(x) # (bs, 350, 500)
        x = self.convblock1(x) # (bs, 350, 250)
        x = self.convblock2(x) # (bs, 350, 250)
        x = self.s_transformer.forward(x, input_pos)
        x = self.project_to_latent(x)
        x = x.reshape(bs, 5, 70, 100)
        return x
    
class SpatialTemporalEncoder2D_CNN_vpos_nope(nn.Module):
    def __init__(self,
                 in_emb_dim,               # embedding dim of token                 (how about 512)
                 out_seq_emb_dim,          # embedding dim of encoded sequence      (how about 256)
                 heads,
                 depth,
                 ):
        super().__init__()

        self.convblock0 =  ConvBlock1D(350, 512, kernel_size = (10,), stride = (5,), padding = (3,))
        self.convblock1 =  ConvBlock1D(512, 512, kernel_size = (3,), stride = (2,), padding = (1,))
        self.convblock2 =  ConvBlock1D(512, 350, kernel_size = (3,), stride = (1,), padding = (1,))
        
        self.to_embedding = nn.Sequential(nn.Linear(100, in_emb_dim, bias=False),)
        if depth > 4:
            self.s_transformer = TransformerCatNoCls_v_pos(in_emb_dim, depth, heads, in_emb_dim, in_emb_dim,
                                                     'galerkin', True, scale=[32, 16, 8, 8] +
                                                                             [1] * (depth - 4),
                                                     attention_init='orthogonal')
        else:
            self.s_transformer = TransformerCatNoCls_v_pos(in_emb_dim, depth, heads, in_emb_dim, in_emb_dim,
                                                     'galerkin', True, scale=[32] + [16]*(depth-2) + [1],
                                                     attention_init='orthogonal')

        self.project_to_latent = nn.Sequential(
            nn.Linear(in_emb_dim, out_seq_emb_dim, bias=False))
        
    def forward(self,
                x,  # [b, t(*c)+2, n] # [-1, 1000(*70)+2, 5]
                input_pos,  # [b, n, 2] # [-1, 5, 2]
                ):
        bs, _, _, time_length = x.shape
        x = x.permute(0,1,3,2)
        x = x.flatten(1,2)
        x = self.convblock0(x) # (bs, 350, 500)
        x = self.convblock1(x) # (bs, 350, 250)
        x = self.convblock2(x) # (bs, 350, 250)
        x = self.s_transformer.forward(x, input_pos)
        x = self.project_to_latent(x)
        x = x.reshape(bs, 5, 70, 100)
        return x
    
class wav2conv2(nn.Module):
    def __init__(self):
        super(wav2conv2, self).__init__()
        self.convblock1 = ConvBlock1D(1, 32, kernel_size=(10,), stride=(5,), padding = (1,))
        self.convblock2 = ConvBlock1D(32, 32, kernel_size=(3,), stride=(2,), padding = (1,))
        self.convblock3 = ConvBlock1D(32, 32, kernel_size=(3,), stride=(2,), padding = (1,))
        self.convblock4 = ConvBlock1D(32, 32, kernel_size=(3,), stride=(2,), padding = (1,))
        self.convblock5 = ConvBlock1D(32, 32, kernel_size=(3,), stride=(2,), padding = (0,))
        self.convblock6 = ConvBlock1D(32, 32, kernel_size=(3,), stride=(2,), padding = (0,))

    def forward(self,x):
        x = self.convblock1(x)
        x = self.convblock2(x)
        x = self.convblock3(x)
        x = self.convblock4(x)
        x = self.convblock5(x)
        x = self.convblock6(x)
        return x
    
class SpatialTemporalEncoder2D_CNN_with_pe(nn.Module):
    def __init__(self,
                 in_emb_dim,               # embedding dim of token                 (how about 512)
                 out_seq_emb_dim,          # embedding dim of encoded sequence      (how about 256)
                 heads,
                 depth,
                 ):
        super().__init__()

        self.convblock0 =  ConvBlock1D(350, 512, kernel_size = (10,), stride = (5,), padding = (3,))
        self.convblock1 =  ConvBlock1D(512, 512, kernel_size = (3,), stride = (2,), padding = (1,))
        self.convblock2 =  ConvBlock1D(512, 350, kernel_size = (3,), stride = (1,), padding = (1,))
        
        self.to_embedding = nn.Sequential(nn.Linear(100, in_emb_dim, bias=False),)
        if depth > 4:
            self.s_transformer = TransformerCatNoCls(in_emb_dim, depth, heads, in_emb_dim, in_emb_dim,
                                                     'galerkin', True, scale=[32, 16, 8, 8] +
                                                                             [1] * (depth - 4),
                                                     attention_init='orthogonal')
        else:
            self.s_transformer = TransformerCatNoCls(in_emb_dim, depth, heads, in_emb_dim, in_emb_dim,
                                                     'galerkin', True, scale=[32] + [16]*(depth-2) + [1],
                                                     attention_init='orthogonal')

        self.project_to_latent = nn.Sequential(
            nn.Linear(in_emb_dim, out_seq_emb_dim, bias=False))
        
    def forward(self,
                x,  # [b, t(*c)+2, n] # [-1, 1000(*70)+2, 5]
                input_pos,  # [b, n, 2] # [-1, 5, 2]
                ):
        bs, _, _, time_length = x.shape
        x = x.permute(0,1,3,2)
        x = x.flatten(1,2)
        x = self.convblock0(x) # (bs, 512, 250)
        x = self.convblock1(x) # (bs, 512, 100)
        x = self.convblock2(x) # (bs, 350, 100)
        
        seq_len = x.shape[-1]
        d_model = 5 * 70  # 350
        device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")

        # generate positional encoding
        pos_encoding = PE(seq_len, d_model, device)  # [20, 350]

        # apply directly to data (transpose first)
        x = x.transpose(1, 2)  # [bs, 20, 350]
        x = x.to(device)
        x = x + 0.01 * pos_encoding.unsqueeze(0)  # add positional encoding
        x = x.transpose(1, 2)  # transpose back to [bs, 350, 20]

        x = self.s_transformer.forward(x, input_pos)
        x = self.project_to_latent(x)
        x = x.reshape(bs, 5, 70, 100)
        return x

class LearnedPositionEmbedding(nn.Module):
    def __init__(self, seq_length, d_model):
        super().__init__()
        self.seq_length = seq_length
        self.position_embedding = nn.Embedding(seq_length, d_model)
        
    def forward(self, x):
        batch_size, seq_len = x.size(0), x.size(1)
        
        
        if seq_len > self.seq_length:
            raise ValueError(f"输入序列长度{seq_len}超过最大位置{self.seq_length}")
        
        # create position indices
        positions = torch.arange(0, seq_len, dtype=torch.long)
        # expand to match batch: [seq_len] -> [batch_size, seq_len]
        positions = positions.unsqueeze(0).expand(batch_size, seq_len)

        # get positional embeddings
        position_embedding = self.position_embedding(positions)
        return position_embedding

    
class SpatialTemporalEncoder2D_with_learning_pe(nn.Module):
    def __init__(self,
                 input_channels,           # how many channels
                 in_emb_dim,               # embedding dim of token                 (how about 512)
                 out_seq_emb_dim,          # embedding dim of encoded sequence      (how about 256)
                 heads,
                 depth,                    # depth of transformer / how many layers of attention    (4)
                 window_size,
                 stride
                 ):
        super().__init__()
        self.window_size = window_size
        self.stride = stride
        n = 1000
        num_windows =  (n - self.window_size) // self.stride + 1 
        
        self.to_embedding = nn.Sequential(
            nn.Linear(num_windows, in_emb_dim, bias=False),
        )
        if depth > 4:
            self.s_transformer = TransformerCatNoCls(in_emb_dim, depth, heads, in_emb_dim, in_emb_dim,
                                                     'galerkin', True, scale=[32, 16, 8, 8] +
                                                                             [1] * (depth - 4),
                                                     attention_init='orthogonal')
        else:
            self.s_transformer = TransformerCatNoCls(in_emb_dim, depth, heads, in_emb_dim, in_emb_dim,
                                                     'galerkin', True, scale=[32] + [16]*(depth-2) + [1],
                                                     attention_init='orthogonal')

        self.project_to_latent = nn.Sequential(
            nn.Linear(in_emb_dim, out_seq_emb_dim, bias=False))
        self.linear0 = nn.Linear(self.window_size, 1, bias=False)

    def forward(self,
                x,  # [b, t(*c)+2, n] # [-1, 1000(*70)+2, 5]
                input_pos,  # [b, n, 2] # [-1, 5, 2]
                ):
        # tokenizer:
        left, right = 0, self.window_size
        bs, source_and_receiver, timelength = x.shape[0], x.shape[1],  x.shape[2]
        n = 1000

        num_windows = (n - self.window_size) // self.stride + 1 
        stack_num = x.shape[0]
        output = torch.zeros((x.shape[0],x.shape[1],num_windows))
        i = 0
        while right < n:
            s = self.linear0(x[:,:,left:right]).squeeze(-1)
            output[:,:,i] = s
            left += self.stride
            right += self.stride
            i+=1
        device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")
        x = output.to(device)

        # generate positional encoding
        # initialize position embedding layer
        pos_embed = LearnedPositionEmbedding(seq_length=350, d_model=num_windows)
        # get positional embeddings
        position_embeddings = pos_embed(x).to(device)  # output: [16, 350, 70]
        # add positional embedding to input (standard Transformer practice)
        x += 0.01*position_embeddings

        x = self.to_embedding(x)
        x = self.s_transformer.forward(x, input_pos)
        x = self.project_to_latent(x)
        x = x.reshape(bs, 5, 70, 100)

        return x
    
def PE(seq_len, d_model, device):
    """
    直接使用PyTorch生成位置编码
    """
    position = torch.arange(seq_len, dtype=torch.float32, device=device).unsqueeze(1)  # [20, 1]
    div_term = torch.exp(torch.arange(0, d_model, 2, dtype=torch.float32, device=device) * 
                        (-torch.log(torch.tensor(10000.0)) / d_model))  # [d_model/2]
    
    pe = torch.zeros(seq_len, d_model, device=device)  # [20, 350]
    pe[:, 0::2] = torch.sin(position * div_term)       # sin for even positions
    pe[:, 1::2] = torch.cos(position * div_term)       # cos for odd positions
    
    return pe  # [20, 350]

class SpatialTemporalEncoder2D_v_pos_with_pe(nn.Module):
    def __init__(self,
                 input_channels,           # how many channels
                 in_emb_dim,               # embedding dim of token                 (how about 512)
                 out_seq_emb_dim,          # embedding dim of encoded sequence      (how about 256)
                 heads,
                 depth,                    # depth of transformer / how many layers of attention    (4)
                 window_size,
                 stride
                 ):
        super().__init__()
        self.window_size = window_size
        self.stride = stride
        
        num_windows = (1000 - self.window_size) // self.stride + 1 
        
        self.to_embedding = nn.Sequential(
            nn.Linear(num_windows, in_emb_dim, bias=False),
        )
        if depth > 4:
            self.s_transformer = TransformerCatNoCls_v_pos(in_emb_dim, depth, heads, in_emb_dim, in_emb_dim,
                                                     'galerkin', True, scale=[32, 16, 8, 8] +
                                                                             [1] * (depth - 4),
                                                     attention_init='orthogonal')
        else:
            self.s_transformer = TransformerCatNoCls_v_pos(in_emb_dim, depth, heads, in_emb_dim, in_emb_dim,
                                                     'galerkin', True, scale=[32] + [16]*(depth-2) + [1],
                                                     attention_init='orthogonal')

        self.project_to_latent = nn.Sequential(
            nn.Linear(in_emb_dim, out_seq_emb_dim, bias=False))
        self.linear0 = nn.Linear(self.window_size, 1, bias=False)

    def forward(self,
                x,  # [b, t(*c)+2, n] # [-1, 1000(*70)+2, 5]
                input_pos,  # [b, n, 2] # [-1, 5, 2]
                ):
        # tokenizer:
        left, right = 0, self.window_size
        num_windows = (n - self.window_size) // self.stride + 1 
        n = x.shape[0]
        output = torch.zeros((x.shape[0], num_windows))
        i = 0
        while right < n:
            s = self.linear0(x[:,left:right]).squeeze(-1)
            output[:,i] = s
            left += self.stride
            right += self.stride
            i+=1
        x = output
 
        seq_len = num_windows # 20
        d_model = 5 * 70  # 350
        device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")

        # generate positional encoding
        pos_encoding = PE(seq_len, d_model, device)  # [20, 350]

        # apply directly to data (transpose first)
        x = x.transpose(1, 2)  # [bs, 20, 350]
        x = x + 0.1 * pos_encoding.unsqueeze(0)  # add positional encoding
        x = x.transpose(1, 2)  # transpose back to [bs, 350, 20]

        x = self.to_embedding(x)
        x = self.s_transformer.forward(x, input_pos)
        x = self.project_to_latent(x)

        return x
class SpatialTemporalEncoder2D_v_pos_nope(nn.Module):
    def __init__(self,
                 input_channels,           # how many channels
                 in_emb_dim,               # embedding dim of token                 (how about 512)
                 out_seq_emb_dim,          # embedding dim of encoded sequence      (how about 256)
                 heads,
                 depth,                    # depth of transformer / how many layers of attention    (4)
                 window_size,
                 stride
                 ):
        super().__init__()
        self.window_size = window_size
        self.stride = stride
        
        num_windows = (1000 - self.window_size) // self.stride + 1 
        
        self.to_embedding = nn.Sequential(
            nn.Linear(num_windows, in_emb_dim, bias=False),
        )
        if depth > 4:
            self.s_transformer = TransformerCatNoCls_v_pos(in_emb_dim, depth, heads, in_emb_dim, in_emb_dim,
                                                     'galerkin', True, scale=[32, 16, 8, 8] +
                                                                             [1] * (depth - 4),
                                                     attention_init='orthogonal')
        else:
            self.s_transformer = TransformerCatNoCls_v_pos(in_emb_dim, depth, heads, in_emb_dim, in_emb_dim,
                                                     'galerkin', True, scale=[32] + [16]*(depth-2) + [1],
                                                     attention_init='orthogonal')

        self.project_to_latent = nn.Sequential(
            nn.Linear(in_emb_dim, out_seq_emb_dim, bias=False))
        self.linear0 = nn.Linear(self.window_size, 1, bias=False)

    def forward(self,
                x,  # [b, t(*c)+2, n] # [-1, 1000(*70)+2, 5]
                input_pos,  # [b, n, 2] # [-1, 5, 2]
                ):
        # tokenizer:
        left, right = 0, self.window_size
        bs, source_and_receiver, timelength = x.shape[0], x.shape[1],  x.shape[2]
        x = x.flatten(0,1)
        n = len(x[0])

        num_windows = (n - self.window_size) // self.stride + 1 
        stack_num = x.shape[0]
        output = torch.zeros((x.shape[0], num_windows))
        i = 0
        while right < n:
            s = self.linear0(x[:,left:right]).squeeze(-1)
            output[:,i] = s
            left += self.stride
            right += self.stride
            i+=1
        
        x = output
        x = x.reshape((bs, source_and_receiver,-1))
        device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")
        x = x.to(device)
        x = self.to_embedding(x)
        x = self.s_transformer.forward(x, input_pos)
        print("project_tp_latent:",self.project_to_latent.weight.shape)
        x = self.project_to_latent(x)

        return x
class SpatialTemporalEncoder2D_CNN_nope_CrossAttn(nn.Module):
    def __init__(self,
                 in_emb_dim,               # embedding dim of token                 (how about 512)
                 out_seq_emb_dim,          # embedding dim of encoded sequence      (how about 256)
                 heads,
                 depth,
                 cat_dim,
                 ):
        super().__init__()
        self.out_seq_emb_dim = out_seq_emb_dim
        self.convblock0 =  ConvBlock1D(350, 512, kernel_size = (10,), stride = (5,), padding = (3,))
        self.convblock1 =  ConvBlock1D(512, 512, kernel_size = (3,), stride = (2,), padding = (1,))
        self.convblock1_1 =  ConvBlock1D(512, 512, kernel_size = (3,), stride = (1,), padding = (1,))
        self.convblock2 =  ConvBlock1D(512, 350, kernel_size = (3,), stride = (1,), padding = (1,))
        
        self.to_embedding = nn.Sequential(nn.Linear(100, in_emb_dim, bias=False),)
        if cat_dim >1:
            relative_emb_dim = 2
        else:
            relative_emb_dim = 1
        # hybrid attention architecture
        self.cross_attention = CrossLinearAttention(
            dim=in_emb_dim,
            attn_type='galerkin',  # keep the same attention type as before
            heads=heads, 
            dim_head=in_emb_dim // heads,
            dropout=0.,
            cat_dim=cat_dim,
            relative_emb=True,
            scale=32,  # larger attention window for cross-attention
            relative_emb_dim=relative_emb_dim,
            min_freq=1/64
        )
        
        # remaining self-attention layers
        if depth - 1 > 4:
            self.self_transformer = TransformerCatNoCls(in_emb_dim, depth-1, heads, in_emb_dim, in_emb_dim,
                                                       'galerkin', True, scale=[16, 8, 8] + [1] * (depth - 4),
                                                       attention_init='orthogonal',cat_dim=cat_dim, relative_emb_dim=relative_emb_dim)
        else:
            self.self_transformer = TransformerCatNoCls(in_emb_dim, depth-1, heads, in_emb_dim, in_emb_dim,
                                                       'galerkin', True, scale=[16] * (depth-2) + [1],
                                                       attention_init='orthogonal',cat_dim=cat_dim, relative_emb_dim=relative_emb_dim)

        self.project_to_latent = nn.Sequential(
            nn.Linear(in_emb_dim, out_seq_emb_dim, bias=False))
        
    def forward(self,
                x,  # [b, t(*c)+2, n] # [-1, 1000(*70)+2, 5]
                input_pos,  # [b, n, 2] # [-1, 5, 2]
                ):
        bs, _, _, time_length = x.shape
        
        x = x.permute(0,1,3,2)
        x = x.flatten(1,2)
        # CNN feature extraction
        x = self.convblock0(x) # (bs, 350, 500)
        x = self.convblock1(x) # (bs, 350, 250)
        x = self.convblock1_1(x) # (bs, 512, 250)
        x = self.convblock2(x) # (bs, 350, 250)
        
        # added cross-attention layer
        # use position embeddings as queries
        b, n, c = x.shape # 12, 350, 100
        pos_embedding_expanded = input_pos
        # cross-attention: positions as Q, features x as KV
        cross_attn_output = self.cross_attention(
            pos=pos_embedding_expanded,  # Q: position embeddings
            z=x,                       # KV: features
            x_pos=input_pos,           # Q positional encoding
            z_pos=input_pos            # KV positional encoding
        )
        
        # residual connection: fuse cross-attention output with features
        x = x + cross_attn_output
        
        # remaining self-attention layers
        x = self.self_transformer.forward(x, input_pos)
        x = self.project_to_latent(x)
        x = x.reshape(bs, 5, 70, self.out_seq_emb_dim)
        return x
    
class SpatialTemporalEncoder2D_CNN_nope_CrossAttn_for_breast(nn.Module):
    def __init__(self,
                 in_emb_dim,               # embedding dim of token                 (how about 512)
                 out_seq_emb_dim,          # embedding dim of encoded sequence      (how about 256)
                 heads,
                 depth,
                 ):
        super().__init__()
        self.out_seq_emb_dim = out_seq_emb_dim
        self.convblock0 =  ConvBlock1D(25200, 8192, kernel_size = (8,), stride = (2,), padding = (3,)) # 2500->1250
        self.convblock1 =  ConvBlock1D(8192, 1024, kernel_size = (4,), stride = (2,), padding = (1,)) # 1250->625
        self.convblock1_1 =  ConvBlock1D(1024, 8192, kernel_size = (3,), stride = (1,), padding = (1,))
        self.convblock2 =  ConvBlock1D(8192, 25200, kernel_size = (3,), stride = (1,), padding = (1,))
        
        self.to_embedding = nn.Sequential(nn.Linear(in_emb_dim, in_emb_dim, bias=False),)
        
        # hybrid attention architecture
        self.cross_attention = CrossLinearAttention(
            dim=in_emb_dim,
            attn_type='galerkin',  # keep the same attention type as before
            cat_dim=1,
            heads=heads,
            dim_head=in_emb_dim // heads,
            dropout=0.,
            relative_emb=True,
            scale=32,  # larger attention window for cross-attention
            relative_emb_dim=2,
            min_freq=1/64
        )
        
        # remaining self-attention layers
        if depth - 1 > 4:
            self.self_transformer = TransformerCatNoCls(in_emb_dim, depth-1, heads,  in_emb_dim, in_emb_dim,
                                                       'galerkin', True, scale=[16, 8, 8] + [1] * (depth - 4),
                                                       attention_init='orthogonal')
        else:
            self.self_transformer = TransformerCatNoCls(in_emb_dim, depth-1, heads, in_emb_dim, in_emb_dim,
                                                       'galerkin', True, scale=[16] * (depth-2) + [1],
                                                       attention_init='orthogonal')

        self.project_to_latent = nn.Sequential(
            nn.Linear(in_emb_dim, out_seq_emb_dim, bias=False))
        
    def forward(self,
                x,  # [b, t(*c)+2, n] # [-1, 1000(*70)+2, 5]
                input_pos,  # [b, n, 2] # [-1, 5, 2]
                ):
        bs, _, _, time_length = x.shape
        x = x.permute(0,1,3,2)
        x = x.flatten(1,2)
        input_pos = input_pos.flatten(1,2)
        # CNN feature extraction
        x = self.convblock0(x) # (bs, 8192, 500)
        x = self.convblock1(x) # (bs, 1024, 250)
        x = self.convblock1_1(x) # (bs, 8192, 250)
        x = self.convblock2(x) # (bs, 25200, 250)
        
        # added cross-attention layer
        # use position embeddings as queries
        b, n, c = x.shape # 12, 350, 100
        pos_embedding_expanded = input_pos
        # cross-attention: positions as Q, features x as KV
        
        input_pos = input_pos.squeeze(0)
        input_pos = input_pos.permute(0,2,1)
        pos_embedding_expanded = input_pos
        cross_attn_output = self.cross_attention(
            pos=pos_embedding_expanded,  # Q: position embeddings
            z=x,                       # KV: features
            x_pos=input_pos,           # Q positional encoding
            z_pos=input_pos,            # KV positional encoding
        )
        
        # residual connection: fuse cross-attention output with features
        x = x + cross_attn_output
        
        # remaining self-attention layers
        x = self.self_transformer.forward(x, input_pos)
        
        x = self.project_to_latent(x)
        x = x.reshape(bs, 36, 700, self.out_seq_emb_dim)
        return x
class SpatialTemporalEncoder2D_CNN_nope_CrossAttn_2layerSelf(nn.Module):
    def __init__(self,
                 in_emb_dim,               # embedding dim of token                 (how about 512)
                 out_seq_emb_dim,          # embedding dim of encoded sequence      (how about 256)
                 heads,
                 depth,
                 ):
        super().__init__()

        self.convblock0 =  ConvBlock1D(350, 512, kernel_size = (10,), stride = (5,), padding = (3,))
        self.convblock1 =  ConvBlock1D(512, 512, kernel_size = (3,), stride = (2,), padding = (1,))
        self.convblock2 =  ConvBlock1D(512, 350, kernel_size = (3,), stride = (1,), padding = (1,))
        
        self.to_embedding = nn.Sequential(nn.Linear(100, in_emb_dim, bias=False),)
        
        # hybrid attention architecture
        self.cross_attention = CrossLinearAttention(
            dim=in_emb_dim,
            attn_type='galerkin',  # keep the same attention type as before
            heads=heads,
            dim_head=in_emb_dim // heads,
            dropout=0.,
            relative_emb=True,
            scale=32,  # larger attention window for cross-attention
            relative_emb_dim=2,
            min_freq=1/64
        )
        
        # remaining self-attention layers
        if depth - 1 > 4:
            self.self_transformer = TransformerCatNoCls(in_emb_dim, depth-1, heads, in_emb_dim, in_emb_dim,
                                                       'galerkin', True, scale=[16, 8, 8] + [1] * (depth - 4),
                                                       attention_init='orthogonal')
        else:
            self.self_transformer = TransformerCatNoCls(in_emb_dim, depth-1, heads, in_emb_dim, in_emb_dim,
                                                       'galerkin', True, scale=[16] * (depth-2) + [1],
                                                       attention_init='orthogonal')

        self.project_to_latent = nn.Sequential(
            nn.Linear(in_emb_dim, out_seq_emb_dim, bias=False))
        
    def forward(self,
                x,  # [b, t(*c)+2, n] # [-1, 1000(*70)+2, 5]
                input_pos,  # [b, n, 2] # [-1, 5, 2]
                ):
        bs, _, _, time_length = x.shape
        x = x.permute(0,1,3,2)
        x = x.flatten(1,2)
        # CNN feature extraction
        x = self.convblock0(x) # (bs, 350, 500)
        x = self.convblock1(x) # (bs, 350, 250)
        x = self.convblock2(x) # (bs, 350, 250)
        
        # added cross-attention layer
        # use position embeddings as queries
        b, n, c = x.shape # 12, 350, 100
        pos_embedding_expanded = input_pos
        
        # cross-attention: positions as Q, features x as KV
        cross_attn_output = self.cross_attention(
            pos=pos_embedding_expanded,  # Q: position embeddings
            z=x,                       # KV: features
            x_pos=input_pos,           # Q positional encoding
            z_pos=input_pos            # KV positional encoding
        )
        
        # residual connection: fuse cross-attention output with features
        x = x + cross_attn_output
        
        # remaining self-attention layers
        x = self.self_transformer.forward(x, input_pos)
        
        x = self.project_to_latent(x)
        x = x.reshape(bs, 5, 70, 100)
        return x

class SpatialTemporalEncoder2D_CNN_nope_CrossAttn_KV(nn.Module):
    def __init__(self,
                 in_emb_dim,               # embedding dim of token                 (how about 512)
                 out_seq_emb_dim,          # embedding dim of encoded sequence      (how about 256)
                 heads,
                 depth,
                 ):
        super().__init__()

        self.convblock0 =  ConvBlock1D(350, 512, kernel_size = (10,), stride = (5,), padding = (3,))
        self.convblock1 =  ConvBlock1D(512, 512, kernel_size = (3,), stride = (2,), padding = (1,))
        self.convblock2 =  ConvBlock1D(512, 350, kernel_size = (3,), stride = (1,), padding = (1,))
        
        self.to_embedding = nn.Sequential(nn.Linear(100, in_emb_dim, bias=False),)
        
        # hybrid attention architecture
        self.cross_attention = CrossLinearAttention_KV(
            dim=in_emb_dim,
            attn_type='galerkin',  # keep the same attention type as before
            heads=heads,
            dim_head=in_emb_dim // heads,
            dropout=0.,
            relative_emb=True,
            scale=32,  # larger attention window for cross-attention
            relative_emb_dim=2,
            min_freq=1/64
        )
        
        # remaining self-attention layers
        if depth - 1 > 4:
            self.self_transformer = TransformerCatNoCls(in_emb_dim, depth-1, heads, in_emb_dim, in_emb_dim,
                                                       'galerkin', True, scale=[16, 8, 8] + [1] * (depth - 4),
                                                       attention_init='orthogonal')
        else:
            self.self_transformer = TransformerCatNoCls(in_emb_dim, depth-1, heads, in_emb_dim, in_emb_dim,
                                                       'galerkin', True, scale=[16] * (depth-2) + [1],
                                                       attention_init='orthogonal')

        self.project_to_latent = nn.Sequential(
            nn.Linear(in_emb_dim, out_seq_emb_dim, bias=False))
        
    def forward(self,
                x,  # [b, t(*c)+2, n] # [-1, 1000(*70)+2, 5]
                input_pos,  # [b, n, 2] # [-1, 5, 2]
                ):
        bs, _, _, time_length = x.shape
        x = x.permute(0,1,3,2)
        x = x.flatten(1,2)
        # CNN feature extraction
        x = self.convblock0(x) # (bs, 350, 500)
        x = self.convblock1(x) # (bs, 350, 250)
        x = self.convblock2(x) # (bs, 350, 250)
        
        # added cross-attention layer
        # use position embeddings as queries
        b, n, c = x.shape # 12, 350, 100
        pos_embedding_expanded = input_pos
        
        # cross-attention: positions as Q, features x as KV
        cross_attn_output = self.cross_attention(
            loc=pos_embedding_expanded,  # Q: position embeddings
            z=x,                       # KV: features
            loc_pos=input_pos,           # Q positional encoding
            z_pos=input_pos            # KV positional encoding
        )
        
        # residual connection: fuse cross-attention output with features
        x = x + cross_attn_output
        
        # remaining self-attention layers
        x = self.self_transformer.forward(x, input_pos)
        
        x = self.project_to_latent(x)
        x = x.reshape(bs, 5, 70, 100)
        return x

class SpatialTemporalEncoder2D_CNN_nope_GatedCrossAttn(nn.Module):
    def __init__(self,
                 in_emb_dim,               # embedding dim of token                 (how about 512)
                 out_seq_emb_dim,          # embedding dim of encoded sequence      (how about 256)
                 heads,
                 depth,
                 gated_all = False
                 ):
        super().__init__()
        self.out_seq_emb_dim = out_seq_emb_dim
        self.convblock0 =  ConvBlock1D(350, 512, kernel_size = (10,), stride = (5,), padding = (3,))
        self.convblock1 =  ConvBlock1D(512, 512, kernel_size = (3,), stride = (2,), padding = (1,))
        self.convblock2 =  ConvBlock1D(512, 350, kernel_size = (3,), stride = (1,), padding = (1,))
        
        self.to_embedding = nn.Sequential(nn.Linear(100, in_emb_dim, bias=False),)
        
        # hybrid attention architecture
        self.cross_attention = GatedCrossLinearAttention(
            dim=in_emb_dim,
            attn_type='galerkin',  # keep the same attention type as before
            heads=heads,
            dim_head=in_emb_dim // heads,
            dropout=0.,
            relative_emb=True,
            scale=32,  # larger attention window for cross-attention
            relative_emb_dim=2,
            min_freq=1/64
        )
        
        # remaining self-attention layers
        if gated_all:
            if depth - 1 > 4:
                self.self_transformer = TransformerCatNoCls(in_emb_dim, depth-1, heads, in_emb_dim, in_emb_dim,
                                                        'galerkin', True, scale=[16, 8, 8] + [1] * (depth - 4),
                                                        attention_init='orthogonal')
            else:
                self.self_transformer = TransformerCatNoCls(in_emb_dim, depth-1, heads, in_emb_dim, in_emb_dim,
                                                        'galerkin', True, scale=[16] * (depth-2) + [1],
                                                        attention_init='orthogonal')
        else:
            if depth - 1 > 4:
                self.self_transformer = GatedTransformerCatNoCls(in_emb_dim, depth-1, heads, in_emb_dim, in_emb_dim,
                                                        'galerkin', True, scale=[16, 8, 8] + [1] * (depth - 4),
                                                        attention_init='orthogonal')
            else:
                self.self_transformer = GatedTransformerCatNoCls(in_emb_dim, depth-1, heads, in_emb_dim, in_emb_dim,
                                                        'galerkin', True, scale=[16] * (depth-2) + [1],
                                                        attention_init='orthogonal')

        self.project_to_latent = nn.Sequential(
            nn.Linear(in_emb_dim, out_seq_emb_dim, bias=False))
        
    def forward(self,
                x,  # [b, t(*c)+2, n] # [-1, 1000(*70)+2, 5]
                input_pos,  # [b, n, 2] # [-1, 5, 2]
                ):
        bs, _, _, time_length = x.shape
        x = x.permute(0,1,3,2)
        x = x.flatten(1,2)
        # CNN feature extraction
        x = self.convblock0(x) # (bs, 350, 500)
        x = self.convblock1(x) # (bs, 350, 250)
        x = self.convblock2(x) # (bs, 350, 250)
        
        # added cross-attention layer
        # use position embeddings as queries
        b, n, c = x.shape # 12, 350, 100
        pos_embedding_expanded = input_pos
        
        # cross-attention: positions as Q, features x as KV
        cross_attn_output = self.cross_attention(
            pos=pos_embedding_expanded,  # Q: position embeddings
            z=x,                       # KV: features
            x_pos=input_pos,           # Q positional encoding
            z_pos=input_pos            # KV positional encoding
        )
        
        # residual connection: fuse cross-attention output with features
        x = x + cross_attn_output
        
        # remaining self-attention layers
        x = self.self_transformer.forward(x, input_pos)
        
        x = self.project_to_latent(x)
        x = x.reshape(bs, 5, 70, self.out_seq_emb_dim)
        return x


class SpatialTemporalEncoder2D0(nn.Module):
    def __init__(self,
                 input_channels,           # how many channels
                 in_emb_dim,               # embedding dim of token                 (how about 512)
                 out_seq_emb_dim,          # embedding dim of encoded sequence      (how about 256)
                 heads,
                 depth     
                 ):
        super().__init__()
        
        
        self.to_embedding = nn.Sequential(
            nn.Linear(1000, in_emb_dim, bias=False),
        )
        if depth > 4:
            self.s_transformer = TransformerCatNoCls(in_emb_dim, depth, heads, in_emb_dim, in_emb_dim,
                                                     'galerkin', True, scale=[32, 16, 8, 8] +
                                                                             [1] * (depth - 4),
                                                     attention_init='orthogonal')
        else:
            self.s_transformer = TransformerCatNoCls(in_emb_dim, depth, heads, in_emb_dim, in_emb_dim,
                                                     'galerkin', True, scale=[32] + [16]*(depth-2) + [1],
                                                     attention_init='orthogonal')

        self.project_to_latent = nn.Sequential(
            nn.Linear(in_emb_dim, out_seq_emb_dim, bias=False))

    def forward(self,
                x,  # [b, t(*c)+2, n] # [-1, 1000(*70)+2, 5]
                input_pos,  # [b, n, 2] # [-1, 5, 2]
                ):
        x = self.to_embedding(x)
        x = self.s_transformer.forward(x, input_pos)
        x = self.project_to_latent(x)

        return x



class SpatialTemporalEncoder2D1(nn.Module):
    def __init__(self,
                 input_channels,           # how many channels
                 in_emb_dim,               # embedding dim of token                 (how about 512)
                 out_seq_emb_dim,          # embedding dim of encoded sequence      (how about 256)
                 heads,
                 depth,                    # depth of transformer / how many layers of attention    (4)
                 is_window,
                 window_size = 20,
                 window_stride = 20
                 ):
        super().__init__()
        self.to_embedding = nn.Sequential(
            nn.Linear(input_channels, in_emb_dim, bias=False),
        )
        self.window_size = window_size
        self.window_stride = window_stride
        if depth > 4:
            self.s_transformer = TransformerCatNoCls_v_pos(in_emb_dim, depth, heads, in_emb_dim, in_emb_dim,
                                                     'fourier', True, scale=[32, 16, 8, 8] +
                                                                             [1] * (depth - 4),
                                                     attention_init='orthogonal')
        else:
            self.s_transformer = TransformerCatNoCls_v_pos(in_emb_dim, depth, heads, in_emb_dim, in_emb_dim,
                                                     'fourier', True, scale=[32] + [16]*(depth-2) + [1],
                                                     attention_init='orthogonal')

        self.project_to_latent = nn.Sequential(
            nn.Linear(in_emb_dim, out_seq_emb_dim, bias=False))
        self.is_window = is_window

    def forward(self,
                x,  # [b, t(*c)+2, n] # [-1, 1000(*70)+2, 5]
                input_pos,  # [b, n, 2] # [-1, 5, 2]
                ):
        
        # sliding window
        num_windows = (x.size(-1) - self.window_size) // self.window_stride + 1
        if self.is_window:
            y = torch.zeros_like(x)
            z = torch.zeros((x.shape[0],x.shape[1],num_windows))
            for i in range(x.shape[0]):
                y[i] = zscore_normalize_features(x[i])
                for j in range(x.shape[1]):
                    z[i,j,:] = paa(y[i,j,:],50)
            device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")
            x = z.to(device)
        x = self.to_embedding(x)
        x = self.s_transformer.forward(x, input_pos)
        x = self.project_to_latent(x)

        return x


class SpatialEncoder2D(nn.Module):
    def __init__(self,
                 input_channels,           # how many channels
                 in_emb_dim,               # embedding dim of token                 (how about 512)
                 out_seq_emb_dim,          # embedding dim of encoded sequence      (how about 256)
                 heads,
                 depth,                    # depth of transformer / how many layers of attention    (4)
                 res,
                 use_ln=True,
                 emb_dropout=0.05,           # dropout of embedding
                 ):
        super().__init__()

        self.to_embedding = nn.Sequential(
            nn.Linear(input_channels, in_emb_dim, bias=False),
        )

        self.dropout = nn.Dropout(emb_dropout)

        self.s_transformer = TransformerCatNoCls(in_emb_dim, depth, heads, in_emb_dim, in_emb_dim,
                                                 'galerkin',
                                                 use_relu=False,
                                                 use_ln=use_ln,
                                                 scale=[res, res//4] + [1]*(depth-2),
                                                 relative_emb_dim=2,
                                                 min_freq=1 / res,
                                                 dropout=0.03,
                                                 attention_init='orthogonal')

        self.to_out = nn.Sequential(
            nn.Linear(in_emb_dim, out_seq_emb_dim, bias=False))

    def forward(self,
                x,  # [b, n, c]
                input_pos,  # [b, n, 2]
                ):

        x = self.to_embedding(x)
        x = self.dropout(x)

        x = self.s_transformer.forward(x, input_pos)
        x = self.to_out(x) 

        return x


class Encoder1D(nn.Module):
    def __init__(self,
                 input_channels,           # how many channels
                 in_emb_dim,               # embedding dim of token                 (how about 512)
                 out_seq_emb_dim,          # embedding dim of encoded sequence      (how about 256)
                 depth,                    # depth of transformer / how many layers of attention    (4)
                 emb_dropout=0.05,           # dropout of embedding
                 res=2048,
                 ):
        super().__init__()


        self.to_embedding = nn.Sequential(
            nn.Linear(input_channels, in_emb_dim-1, bias=False),
        )

        self.transformer = TransformerCatNoCls(in_emb_dim, depth, 1, in_emb_dim, in_emb_dim, 'fourier',
                                               scale=[8.] + [4.]*2 + [1.]*(depth-3),
                                               relative_emb_dim=1,
                                               min_freq=1/res,
                                               attention_init='orthogonal')

        self.project_to_latent = nn.Sequential(
            nn.Linear(in_emb_dim, out_seq_emb_dim, bias=False))

    def forward(self,
                x,  # [b, n, c]
                input_pos,  # [b, n, 1]
                ):
        x = self.to_embedding(x)
        x = torch.cat((x, input_pos), dim=-1)
        x = self.transformer.forward(x, input_pos)
        x = self.project_to_latent(x)

        return x


# for ablation
class NoRelSpatialTemporalEncoder2D(nn.Module):
    def __init__(self,
                 input_channels,           # how many channels
                 in_emb_dim,               # embedding dim of token                 (how about 512)
                 out_seq_emb_dim,          # embedding dim of encoded sequence      (how about 256)
                 heads,
                 depth,                    # depth of transformer / how many layers of attention    (4)
                 ):
        super().__init__()

        self.to_embedding = nn.Sequential(
            nn.Linear(input_channels, in_emb_dim, bias=False),
        )

        if depth > 4:
            self.s_transformer = TransformerCatNoCls(in_emb_dim, depth, heads, in_emb_dim, in_emb_dim,
                                                     'galerkin', True, scale=-1,
                                                     attention_init='orthogonal')
        else:
            self.s_transformer = TransformerCatNoCls(in_emb_dim, depth, heads, in_emb_dim, in_emb_dim,
                                                     'galerkin', True, scale=-1,
                                                     attention_init='orthogonal')

        self.project_to_latent = nn.Sequential(
            nn.Linear(in_emb_dim, out_seq_emb_dim, bias=False))

    def forward(self,
                x,  # [b, t(*c)+2, n]
                input_pos,  # [b, n, 2]
                ):

        x = self.to_embedding(x)
        x = self.s_transformer.forward(x, input_pos)
        x = self.project_to_latent(x)

        return x



