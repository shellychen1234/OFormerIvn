import torch
import torch.nn as nn
import torch.nn.functional as F
from collections import OrderedDict
from OFormer_encoder_module import *
from OFormer_attention_module import * # pair, PreNorm, PostNorm,StandardAttention, FeedForward, LinearAttention, LinearAttention_v_pos, ReLUFeedForward,CrossLinearAttention
from einops import rearrange, repeat
from torch.nn.init import xavier_uniform_, orthogonal_

NORM_LAYERS = { 'bn': nn.BatchNorm2d, 'in': nn.InstanceNorm2d, 'ln': nn.LayerNorm }
def replace_legacy(old_dict):
    li = []
    for k, v in old_dict.items():
        k = (k.replace('Conv2DwithBN', 'layers')
              .replace('Conv2DwithBN_Tanh', 'layers')
              .replace('Deconv2DwithBN', 'layers')
              .replace('ResizeConv2DwithBN', 'layers'))
        li.append((k, v))
    return OrderedDict(li)


NORM_LAYERS = { 'bn': nn.BatchNorm2d, 'in': nn.InstanceNorm2d, 'ln': nn.LayerNorm }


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


class ConvBlock_Tanh(nn.Module):
    def __init__(self, in_fea, out_fea, kernel_size=3, stride=1, padding=1, norm='bn'):
        super(ConvBlock_Tanh, self).__init__()
        layers = [nn.Conv2d(in_channels=in_fea, out_channels=out_fea, kernel_size=kernel_size, stride=stride, padding=padding)]
        if norm in NORM_LAYERS:
            layers.append(NORM_LAYERS[norm](out_fea))
        layers.append(nn.Tanh())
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


class DeconvBlock(nn.Module):
    def __init__(self, in_fea, out_fea, kernel_size=2, stride=2, padding=0, output_padding=0, norm='bn'):
        super(DeconvBlock, self).__init__()
        layers = [nn.ConvTranspose2d(in_channels=in_fea, out_channels=out_fea, kernel_size=kernel_size, stride=stride, padding=padding, output_padding=output_padding)]
        if norm in NORM_LAYERS:
            layers.append(NORM_LAYERS[norm](out_fea))
        layers.append(nn.LeakyReLU(0.2, inplace=True))
        self.layers = nn.Sequential(*layers)

    def forward(self, x):
        return self.layers(x)


class InversionNet(nn.Module):
    def __init__(self, last_kernel_size, last_stride, last_padding, dim1=32, dim2=64, dim3=128, dim4=256, dim5=512, sample_spatial=1.0, **kwargs):
        super(InversionNet, self).__init__()
        self.convblock1 = ConvBlock(5, dim1)
        self.convblock2_1 = ConvBlock(dim1, dim2, kernel_size=4, stride=2, padding=1)
        self.convblock2_2 = ConvBlock(dim2, dim2)
        self.convblock3_1 = ConvBlock(dim2, dim3, kernel_size=4, stride=2, padding=1)
        self.convblock3_2 = ConvBlock(dim3, dim3)
        self.convblock4_1 = ConvBlock(dim3, dim4, kernel_size=4, stride=2, padding=1)
        self.convblock4_2 = ConvBlock(dim4, dim4)
        self.convblock5_1 = ConvBlock(dim4, dim5, kernel_size=4, stride=2, padding=1)
        self.convblock5_2 = ConvBlock(dim5, dim5)
        self.convblock6_1 = ConvBlock(dim5,dim5, kernel_size=last_kernel_size, stride = last_stride, padding = last_padding)
        self.convblock6_2 = ConvBlock(dim5, dim5)


        self.deconv1_1 = DeconvBlock(dim5, dim5, kernel_size=5)
        self.deconv1_2 = ConvBlock(dim5, dim5)
        self.deconv2_1 = DeconvBlock(2*dim5, dim4, kernel_size=4, stride=2, padding=1)
        self.deconv2_2 = ConvBlock(dim4, dim4)
        self.deconv3_1 = DeconvBlock(2*dim4, dim3, kernel_size=4, stride=2, padding=1)
        self.deconv3_2 = ConvBlock(dim3, dim3)
        self.deconv4_1 = DeconvBlock(2*dim3, dim2, kernel_size=4, stride=2, padding=1)
        self.deconv4_2 = ConvBlock(dim2, dim2)
        self.deconv5_1 = DeconvBlock(2*dim2, dim1, kernel_size=4, stride=2, padding=1)
        self.deconv5_2 = ConvBlock(dim1, dim1)
        self.deconv6 = ConvBlock_Tanh(2*dim1, 1)
        
    def forward(self,x):
        # Encoder Part
        
        x0 = self.convblock1(x) # (None, 32, 100, 70)
        
        x1 = self.convblock2_1(x0) # (None, 64, 35, 35)
        x1 = self.convblock2_2(x1) # (None, 64, 35, 35)

        x2 = self.convblock3_1(x1) # (None, 128, 17, 17)
        x2 = self.convblock3_2(x2) # (None, 128, 17, 17)

        x3 = self.convblock4_1(x2) # (None, 256, 8, 8)
        x3 = self.convblock4_2(x3) # (None, 256, 8, 8)
        
        x4 = self.convblock5_1(x3) # (None, 512, 4, 4)
        x4 = self.convblock5_2(x4) # (None, 512, 4, 4)

        x5 = self.convblock6_1(x4) # (None, 512, 2, 2)
        x5 = self.convblock6_2(x5) # (None, 512, 2, 2)

        # Decoder Part
        x5_1 = self.deconv1_1(x5) # (None, 512, 5, 5)
        x4_1 = self.deconv1_2(x5_1) # (None, 512, 5, 5)
        x4  = nn.functional.interpolate(x4, size=x4_1.shape[2:],mode='bilinear',align_corners=True)
        x4_1 = torch.cat((x4_1,x4),dim=1)

        x4_1 = self.deconv2_1(x4_1) # (None, 256, 10, 10)
        x3_1 = self.deconv2_2(x4_1) # (None, 256, 10, 10)
        x3  = nn.functional.interpolate(x3, size=x3_1.shape[2:],mode='bilinear',align_corners=True)
        #rint(f'3 interpolate:{x3.shape}')
        x3_1 = torch.cat((x3_1,x3),dim=1)

        x3_1 = self.deconv3_1(x3_1) # (None, 128, 20, 20)
        x2_1 = self.deconv3_2(x3_1) # (None, 128, 20, 20)
        x2  = nn.functional.interpolate(x2, size=x2_1.shape[2:],mode='bilinear',align_corners=True)
        x2_1 = torch.cat((x2_1,x2),dim=1)
        
        x2_1 = self.deconv4_1(x2_1) # (None, 64, 40, 40)
        x1_1 = self.deconv4_2(x2_1) # (None, 64, 40, 40)
        x1  = nn.functional.interpolate(x1, size=x1_1.shape[2:],mode='bilinear',align_corners=True)
        x1_1 = torch.cat((x1_1,x1),dim=1)
        
        x1_1 = self.deconv5_1(x1_1) # (None, 32, 80, 80)
        x0_1 = self.deconv5_2(x1_1) # (None, 32, 80, 80)
        x0 = nn.functional.interpolate(x0, size=x0_1.shape[2:],mode='bilinear',align_corners=True)
        x0_1 = torch.cat((x0_1,x0),dim=1)

        x0 = F.pad(x0_1, [-5, -5, -5, -5], mode="constant", value=0) # (None, 32, 70, 70) 125, 100
        x = self.deconv6(x0) # (None, 1, 70, 70)
        return x


class RotaryEmbedding(nn.Module):
    def __init__(self, dim, min_freq=1/64, scale=1.):
        super().__init__()
        inv_freq = 1. / (10000 ** (torch.arange(0, dim, 2).float() / dim))
        self.min_freq = min_freq
        self.scale = scale
        self.register_buffer('inv_freq', inv_freq)

    def forward(self, coordinates, device):
        # coordinates [b, n]
        t = coordinates.to(device).type_as(self.inv_freq)
        t = t * (self.scale / self.min_freq)
        freqs = torch.einsum('... i , j -> ... i j', t, self.inv_freq)  # [b, n, d//2]
        return torch.cat((freqs, freqs), dim=-1)  # [b, n, d]


def rotate_half(x):
    # x: [b, h, n, d]
    # [12,32,1,1]
    x = rearrange(x, '... (j d) -> ... j d', j = 2) # [b, h, n, 2, d//2]
    x1, x2 = x.unbind(dim = -2)
    return torch.cat((-x2, x1), dim = -1)


def apply_rotary_pos_emb(t, freqs):
    # t: [b, h, n, d]
    # freqs: [b, n, d//2]
    return (t * freqs.cos()) + (rotate_half(t) * freqs.sin()) # [b, h, n, d//2]


def apply_2d_rotary_pos_emb(t, freqs_x, freqs_y):
    # split t into first half and second half
    # t: [b, h, n, d]
    # freq_x/y: [b, h, n, d]
    d = t.shape[-1]
    d_half = d // 2  # dimensions handled by RoPE
    
    # ensure freqs has the right shape
    if freqs_x.shape[-1] != d_half:
        # adjust freqs dimensions
        freqs_x = freqs_x[..., :d_half]  # truncate
    # ensure freqs has the right shape
    if freqs_y.shape[-1] != d_half:
        # adjust freqs dimensions
        freqs_y = freqs_y[..., :d_half]  # truncate
        # or recompute freqs
    t_x, t_y = t[..., :d_half], t[..., :d_half:]
    return torch.cat((apply_rotary_pos_emb(t_x, freqs_x),
                      apply_rotary_pos_emb(t_y, freqs_y)), dim=-1) # [b, h, n, d]


class StandardAttention(nn.Module):
    """Standard scaled dot product attention"""
    def __init__(self, dim, heads=8, dim_head=64, dropout=0., causal=False):
        super().__init__()
        inner_dim = dim_head * heads
        project_out = not (heads == 1 and dim_head == dim)

        self.heads = heads
        self.scale = dim_head ** -0.5

        self.attend = nn.Softmax(dim = -1)
        self.to_qkv = nn.Linear(dim, inner_dim * 3, bias = False)

        self.to_out = nn.Sequential(
            nn.Linear(inner_dim, dim),
            nn.Dropout(dropout)
        ) if project_out else nn.Identity()

        self.causal = causal  # simple autogressive attention with upper triangular part being masked zero

    def forward(self, x, mask=None):
        qkv = self.to_qkv(x).chunk(3, dim = -1)
        q, k, v = map(lambda t: rearrange(t, 'b n (h d) -> b h n d', h = self.heads), qkv)

        dots = torch.matmul(q, k.transpose(-1, -2)) * self.scale
        if mask is not None:
            if self.causal:
                raise Exception('Passing in mask while attention is not causal')
            mask_value = -torch.finfo(dots.dtype).max
            dots = dots.masked_fill(mask, mask_value)

        attn = self.attend(dots)     # similarity score

        out = torch.matmul(attn, v)
        out = rearrange(out, 'b h n d -> b n (h d)')
        return self.to_out(out)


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


class LinearAttention(nn.Module):
    def __init__(self,
                 dim,
                 attn_type,                 # ['fourier', 'galerkin']
                 heads=8,
                 dim_head=64,
                 dropout=0.,
                 init_params=True,
                 relative_emb=True,
                 scale=1.,
                 init_method='orthogonal',    # ['xavier', 'orthogonal']
                 init_gain=None,
                 relative_emb_dim=2,
                 min_freq=1/64,             # 1/64 is for 64 x 64 ns2d,
                 cat_pos=False,
                 pos_dim=2,
                 cat_dim = 5
                 ):
        super().__init__()
        inner_dim = dim_head * heads
        self.inner_dim = inner_dim
        project_out = not (heads == 1 and dim_head == dim)
        self.attn_type = attn_type

        self.heads = heads
        self.dim_head = dim_head
        self.pos_dim = pos_dim

        self.to_qkv = nn.Linear(dim, inner_dim * 3, bias = False)

        if attn_type == 'galerkin':
            self.k_norm = nn.InstanceNorm1d(dim_head)
            self.v_norm = nn.InstanceNorm1d(dim_head)
        elif attn_type == 'fourier':
            self.q_norm = nn.InstanceNorm1d(dim_head)
            self.k_norm = nn.InstanceNorm1d(dim_head)
        else:
            raise Exception(f'Unknown attention type {attn_type}')

        if not cat_pos:
            self.to_out = nn.Sequential(
                nn.Linear(inner_dim, dim),
                nn.Dropout(dropout)
            ) if project_out else nn.Identity()
        else:
            self.to_out = nn.Sequential(
                nn.Linear(inner_dim + pos_dim*heads, dim),
                nn.Dropout(dropout)
            )

        if init_gain is None:
            self.init_gain = 1. / dim_head
            self.diagonal_weight = 1. / dim_head
        else:
            self.init_gain = init_gain
            self.diagonal_weight = init_gain

        self.init_method = init_method
        if init_params:
            self._init_params()

        self.cat_pos = cat_pos
        self.pos_dim = pos_dim

        self.relative_emb = relative_emb
        self.relative_emb_dim = relative_emb_dim
        if relative_emb:
            assert not cat_pos
            self.emb_module = RotaryEmbedding(dim_head // self.relative_emb_dim, min_freq=min_freq, scale=scale)

    def _init_params(self):
        if self.init_method == 'xavier':
            init_fn = xavier_uniform_
        elif self.init_method == 'orthogonal':
            init_fn = orthogonal_
        else:
            raise Exception('Unknown initialization')

        # initialize attention weights per type (Fourier - V / Galerkin - Q) and add diagonal
        for param in self.to_qkv.parameters():
            if param.ndim > 1:
                for h in range(self.heads):
                    if self.attn_type == 'fourier':
                        # for v
                        init_fn(param[(self.heads * 2 + h) * self.dim_head:(self.heads * 2 + h + 1) * self.dim_head, :],
                                gain=self.init_gain)
                        param.data[(self.heads * 2 + h) * self.dim_head:(self.heads * 2 + h + 1) * self.dim_head,
                        :] += self.diagonal_weight * \
                              torch.diag(torch.ones(
                                  param.size(-1),
                                  dtype=torch.float32))
                    else: # for galerkin
                        # for q
                        init_fn(param[h * self.dim_head:(h + 1) * self.dim_head, :], gain=self.init_gain)
                        param.data[h * self.dim_head:(h + 1) * self.dim_head, :] += self.diagonal_weight * \
                                                                                    torch.diag(torch.ones(
                                                                                        param.size(-1),
                                                                                        dtype=torch.float32))
    # normalization method
    def norm_wrt_domain(self, x, norm_fn):
        b = x.shape[0]
        return rearrange(
            norm_fn(rearrange(x, 'b h n d -> (b h) n d')),
            '(b h) n d -> b h n d', b=b)

    def forward(self, x, pos=None, not_assoc=False):
        
        qkv = self.to_qkv(x).chunk(3, dim=-1)
        q, k, v = map(lambda t: rearrange(t, 'b n (h d) -> b h n d', h=self.heads), qkv)
        
        # relative positional encoding
        if pos is None and self.relative_emb:
            raise Exception('Must pass in coordinates when under relative position embedding mode')

        # apply normalization
        if self.attn_type == 'galerkin':
            k = self.norm_wrt_domain(k, self.k_norm)
            v = self.norm_wrt_domain(v, self.v_norm)
        else:  # fourier
            q = self.norm_wrt_domain(q, self.q_norm)
            k = self.norm_wrt_domain(k, self.k_norm)

        # rotary positional encoding (1D/2D)
        if self.relative_emb:
            if self.relative_emb_dim == 2:
                freqs_x = self.emb_module.forward(pos[..., 0], x.device)
                freqs_y = self.emb_module.forward(pos[..., 1], x.device)
                freqs_x = repeat(freqs_x, 'b n d -> b h n d', h=q.shape[1])
                freqs_y = repeat(freqs_y, 'b n d -> b h n d', h=q.shape[1])
                
                q = apply_2d_rotary_pos_emb(q, freqs_x, freqs_y)
                k = apply_2d_rotary_pos_emb(k, freqs_x, freqs_y) 
            elif self.relative_emb_dim == 1:
                assert pos.shape[-1] == 1
                freqs = self.emb_module.forward(pos[..., 0], x.device)
                freqs = repeat(freqs, 'b n d -> b h n d', h=q.shape[1])
                q = apply_rotary_pos_emb(q, freqs)
                k = apply_rotary_pos_emb(k, freqs) 
            else:
                raise Exception('Currently doesnt support relative embedding > 2 dimensions')
        # if cat_pos is set, concatenate position info to Q, K, V
        elif self.cat_pos:
            assert pos.size(-1) == self.pos_dim
            pos = pos.unsqueeze(1)
            pos = pos.repeat([1, self.heads, 1, 1])
            q, k, v = [torch.cat([pos, x], dim=-1) for x in (q, k, v)]
        
        # compute linear attention
        if not_assoc:
            # this is more efficient when n<<c
            score = torch.matmul(q, k.transpose(-1, -2))
            out = torch.matmul(score, v) * (1./q.shape[2])
        else:
            dots = torch.matmul(k.transpose(-1, -2), v)
            out = torch.matmul(q, dots) * (1./q.shape[2])
            
        out = rearrange(out, 'b h n d -> b n (h d)')
        out = self.to_out(out)
        return out


class CrossLinearAttention(nn.Module):
    def __init__(self, 
                 dim,
                 attn_type,  # ['fourier', 'galerkin']
                 heads=16,
                 dim_head=64,
                 dropout=0.,
                 init_params=True,
                 relative_emb=True,
                 scale=1.,
                 init_method='orthogonal',  # ['xavier', 'orthogonal']
                 init_gain=None,
                 relative_emb_dim=2,
                 min_freq=1 / 64,  # 1/64 is for 64 x 64 ns2d,
                 cat_pos=False,
                 pos_dim = 2, 
                 cat_dim = 5,
                 ):
        super().__init__()
        inner_dim = dim_head * heads
        self.inner_dim = inner_dim
        project_out = not (heads == 1 and dim_head == dim)
        self.attn_type = attn_type
        self.loc_dim = cat_dim

        self.heads = heads
        self.dim_head = dim_head
        self.pos_dim = pos_dim
        self.cat_dim = cat_dim

        # query is the classification token
        self.to_q = nn.Linear(cat_dim, inner_dim, bias=False)
        self.to_kv = nn.Linear(dim, inner_dim * 2, bias=False)

        if attn_type == 'galerkin':
            self.k_norm = nn.InstanceNorm1d(dim_head)
            self.v_norm = nn.InstanceNorm1d(dim_head)
        elif attn_type == 'fourier':
            self.q_norm = nn.InstanceNorm1d(dim_head)
            self.k_norm = nn.InstanceNorm1d(dim_head)
        else:
            raise Exception(f'Unknown attention type {attn_type}')

        if not cat_pos:
            self.to_out = nn.Sequential(
                nn.Linear(inner_dim, dim),
                nn.Dropout(dropout)
            ) if project_out else nn.Identity()
        else:
            self.to_out = nn.Sequential(
                nn.Linear(inner_dim + pos_dim*heads, dim),
                nn.Dropout(dropout)
            )

        if init_gain is None:
            self.init_gain = 1. / dim_head
            self.diagonal_weight = 1. / dim_head
        else:
            self.init_gain = init_gain
            self.diagonal_weight = init_gain
        self.init_method = init_method
        if init_params:
            self._init_params()

        self.cat_pos = cat_pos
        self.pos_dim = pos_dim

        self.relative_emb = relative_emb
        self.relative_emb_dim = relative_emb_dim
        if relative_emb:
            self.emb_module = RotaryEmbedding(dim_head // self.relative_emb_dim, min_freq=min_freq, scale=scale)

    def _init_params(self):
        if self.init_method == 'xavier':
            init_fn = xavier_uniform_
        elif self.init_method == 'orthogonal':
            init_fn = orthogonal_
        else:
            raise Exception('Unknown initialization')

        for param in self.to_kv.parameters():
            if param.ndim > 1:
                for h in range(self.heads):
                    # for k
                    init_fn(param[h*self.dim_head:(h+1)*self.dim_head, :], gain=self.init_gain)
                    k_diag = torch.zeros(self.dim_head, param.size(-1), dtype=torch.float32)
                    for i in range(min(self.dim_head, param.size(-1))):
                        k_diag[i, i] = 1.0
                    param.data[h*self.dim_head:(h+1)*self.dim_head, :] += self.diagonal_weight * k_diag

                    # for v
                    init_fn(param[(self.heads + h) * self.dim_head:(self.heads + h + 1) * self.dim_head, :], gain=self.init_gain)
                    v_diag = torch.zeros(self.dim_head, param.size(-1), dtype=torch.float32)
                    for i in range(min(self.dim_head, param.size(-1))):
                        v_diag[i, i] = 1.0
                    param.data[(self.heads + h) * self.dim_head:(self.heads + h + 1) * self.dim_head, :] += self.diagonal_weight * v_diag
                                                   
        for param in self.to_q.parameters():
            if param.ndim > 1:
                for h in range(self.heads):
                    # for q
                    init_fn(param[h * self.dim_head:(h + 1) * self.dim_head, :], gain=self.init_gain)
                    q_diag = torch.zeros(self.dim_head, param.size(-1), dtype=torch.float32)
                    for i in range(min(self.dim_head, param.size(-1))):
                        q_diag[i, i] = 1.0
                    param.data[h * self.dim_head:(h + 1) * self.dim_head, :] += self.diagonal_weight * q_diag

    def norm_wrt_domain(self, x, norm_fn):
        b = x.shape[0] 
        return rearrange(
            norm_fn(rearrange(x, 'b h n d -> (b h) n d')),
            '(b h) n d -> b h n d', b=b)

    def forward(self, pos, z, x_pos=None, z_pos=None):
        """
        Args:
            pos: [b, n1, loc_dim] 位置特征，用于生成query
            z: [b, n2, dim] 输入特征，用于生成key和value
            x_pos: [b, n1, pos_dim] loc的位置坐标
            z_pos: [b, n2, pos_dim] z的位置坐标
        """
        n1 = pos.shape[1]   # x [b, n1, d]
        # pos:torch.Size([128, 1, 10])    z:torch.Size([128, 350, 100])
        n2 = z.shape[1]   # z [b, n2, d]
        
        q = self.to_q(pos)
        kv = self.to_kv(z).chunk(2, dim=-1)
        k, v = map(lambda t: rearrange(t, 'b n (h d) -> b h n d', h=self.heads), kv)
        
        if (x_pos is None or z_pos is None) and self.relative_emb:
            raise Exception('Must pass in coordinates when under relative position embedding mode')
        q = rearrange(q, 'b n (h d) -> b h n d', h=self.heads)
        
        if self.attn_type == 'galerkin':
            k = self.norm_wrt_domain(k, self.k_norm)
            v = self.norm_wrt_domain(v, self.v_norm)
        else:  # fourier
            q = self.norm_wrt_domain(q, self.q_norm)
            k = self.norm_wrt_domain(k, self.k_norm)
        if self.relative_emb:
            if self.relative_emb_dim == 2:
                x_freqs_x = self.emb_module.forward(x_pos[..., 0], pos.device)
                x_freqs_y = self.emb_module.forward(x_pos[..., 1], pos.device)
                x_freqs_x = repeat(x_freqs_x, 'b n d -> b h n d', h=q.shape[1])
                x_freqs_y = repeat(x_freqs_y, 'b n d -> b h n d', h=q.shape[1])

                z_freqs_x = self.emb_module.forward(z_pos[..., 0], z.device)
                z_freqs_y = self.emb_module.forward(z_pos[..., 1], z.device)
                z_freqs_x = repeat(z_freqs_x, 'b n d -> b h n d', h=q.shape[1])
                z_freqs_y = repeat(z_freqs_y, 'b n d -> b h n d', h=q.shape[1])

                q = apply_2d_rotary_pos_emb(q, x_freqs_x, x_freqs_y)    
                k = apply_2d_rotary_pos_emb(k, z_freqs_x, z_freqs_y)

            elif self.relative_emb_dim == 1:
                assert x_pos.shape[-1] == 1 and z_pos.shape[-1] == 1
                
                x_freqs = self.emb_module.forward(x_pos[..., 0], pos.device)
                x_freqs = repeat(x_freqs, 'b n d -> b h n d', h=q.shape[1])

                z_freqs = self.emb_module.forward(z_pos[..., 0], pos.device)
                z_freqs = repeat(z_freqs, 'b n d -> b h n d', h=q.shape[1])

                q = apply_rotary_pos_emb(q, x_freqs)  # query from x domain
                k = apply_rotary_pos_emb(k, z_freqs)  # key from z domain
            else:
                raise Exception('Currently doesnt support relative embedding > 2 dimensions')
        elif self.cat_pos:
            assert x_pos.size(-1) == self.pos_dim and z_pos.size(-1) == self.pos_dim
            x_pos = x_pos.unsqueeze(1)
            x_pos = x_pos.repeat([1, self.heads, 1, 1])
            q = torch.cat([x_pos, q], dim=-1)

            z_pos = z_pos.unsqueeze(1)
            z_pos = z_pos.repeat([1, self.heads, 1, 1])
            k = torch.cat([z_pos, k], dim=-1)
            v = torch.cat([z_pos, v], dim=-1)

        dots = torch.matmul(k.transpose(-1, -2), v)

        out = torch.matmul(q, dots) * (1./n2)
        out = rearrange(out, 'b h n d -> b n (h d)')
        out = self.to_out(out)
        return out


class TransformerCat(nn.Module):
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


class Encoder2D_CrossAttn(nn.Module):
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
            self.relative_emb_dim = 2
        else:
            self.relative_emb_dim = 1
        
        self.cross_attention = CrossLinearAttention(
            dim=in_emb_dim,
            attn_type='galerkin',  # keep the same attention type as before
            heads=heads, 
            dim_head=in_emb_dim // heads,
            dropout=0.,
            cat_dim=cat_dim,
            relative_emb=True,
            scale=32,  # larger attention window for cross-attention
            relative_emb_dim=self.relative_emb_dim,
            min_freq=1/64
        )
        
        # remaining self-attention layers
        if depth - 1 > 4:
            self.self_transformer = TransformerCat(in_emb_dim, depth-1, heads, in_emb_dim, in_emb_dim,
                                                       'galerkin', True, scale=[16, 8, 8] + [1] * (depth - 4),
                                                       attention_init='orthogonal',cat_dim=cat_dim, 
                                                       relative_emb_dim=self.relative_emb_dim)
        else:
            self.self_transformer = TransformerCat(in_emb_dim, depth-1, heads, in_emb_dim, in_emb_dim,
                                                       'galerkin', True, scale=[16] * (depth-2) + [1],
                                                       attention_init='orthogonal',cat_dim=cat_dim, 
                                                       relative_emb_dim=self.relative_emb_dim)

        self.project_to_latent = nn.Sequential(
            nn.Linear(in_emb_dim, out_seq_emb_dim, bias=False))
        
    def forward(self,
                x,  # [b, t(*c)+2, n] # [-1, 1000(*70)+2, 5]
                input_pos,  # [b, n, 2] # [-1, 5, 2]
                ):
        bs, _, time_length, _  = x.shape # bs, 5, 1000, 70
        x = x.permute(0,1,3,2) # bs, 5, 70, 1000
        x = x.flatten(1,2) # bs, 350, 1000

        x = self.convblock0(x) # (bs, 512, 200)
        x = self.convblock1(x) # (bs, 512, 100)
        x = self.convblock1_1(x) # (bs, 350, 100)
        x = self.convblock2(x) # (bs, 350, 100)
        
        # added cross-attention layer
        # use position embeddings as queries
        b, n, c = x.shape # (bs, 350, 100)

        pos_embedding_expanded = input_pos
        cross_attn_output = self.cross_attention(
            pos=pos_embedding_expanded,  # Q: position embeddings
            z=x,                       # KV: features
            x_pos=input_pos,           # Q positional encoding
            z_pos=input_pos            # KV positional encoding
        )
        
        # residual connection: fuse cross-attention output with features
        x = x + cross_attn_output # x:(bs, 350, 100)  cross_attn_output:(128, 1, 100)
        
        # remaining self-attention layers
        x = self.self_transformer.forward(x, input_pos)
        x = self.project_to_latent(x)
        x = x.reshape(bs, 5, 70, self.out_seq_emb_dim)
        return x


class OFormerIvn_loc(nn.Module):  
    def __init__(self, **kwargs): 
        super(OFormerIvn_loc,self).__init__()
        self.encoder = Encoder2D_CrossAttn(
            in_emb_dim = 100,
            out_seq_emb_dim = 70, 
            heads = 8,
            depth = 4,
            cat_dim = 5,
        )  
        # 4,12 --> 5,6 stride = 4
        self.decoder = InversionNet(last_kernel_size = [5,6], last_stride = [4,9], last_padding = 1 )
        
    def forward(self, x, input_pos):
        input_pos = input_pos.unsqueeze(1)
        #x = x.permute(0, 1, 3, 2) # [-1, 5, 70, 1000]
        #x = x.flatten(1,2)  # [-1, 350, 1000]
        
        x = self.encoder(x, input_pos)
        x = self.decoder(x)
        return x


class OFormerIvn_loc_xz(nn.Module):  
    def __init__(self, **kwargs): 
        super(OFormerIvn_loc_xz, self).__init__()
        self.encoder = Encoder2D_CrossAttn(
            in_emb_dim = 100,
            out_seq_emb_dim = 70, 
            heads = 8,
            depth = 4,
            cat_dim = 10,
        )  
        # 4,12 --> 5,6 stride = 4
        self.decoder = InversionNet(last_kernel_size = [5,6], last_stride = [4,9], last_padding = 1 )
        
    def forward(self, x, input_pos1, input_pos2):
        input_pos = torch.cat((input_pos1,input_pos2), 1)
        input_pos = input_pos.unsqueeze(1)
        #x = x.permute(0, 1, 3, 2) # [-1, 5, 70, 1000]
        #x = x.flatten(1,2)  # [-1, 350, 1000]
        x = self.encoder(x, input_pos)
        x = self.decoder(x)
        return x


class OFormerIvn_f(nn.Module):  
    def __init__(self, **kwargs): 
        super(OFormerIvn_f,self).__init__()
        self.encoder = Encoder2D_CrossAttn(
            in_emb_dim = 100,
            out_seq_emb_dim = 70, 
            heads = 8,
            depth = 4,
            cat_dim = 1,
        )  
        # 4,12 --> 5,6 stride = 4
        self.decoder = InversionNet(last_kernel_size = [5,6], last_stride = [4,9], last_padding = 1 )
        
    def forward(self, x, input_pos):
        input_pos = input_pos.unsqueeze(1)
        #x = x.permute(0, 1, 3, 2) # [-1, 5, 70, 1000]
        #x = x.flatten(1,2)  # [-1, 350, 1000]

        x = self.encoder(x, input_pos)
        x = self.decoder(x)
        return x


model_dict = {
    'OFormerIvn_loc': OFormerIvn_loc,
    'OFormerIvn_loc_xz': OFormerIvn_loc_xz,
    'OFormerIvn_f': OFormerIvn_f,
}
