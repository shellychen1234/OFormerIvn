import torch
import torch.nn as nn
import torch.nn.functional as F
from math import ceil
from collections import OrderedDict
from torchvision import models
import Transformer
import time 
import numpy as np
from Transformer import PositionalEncoding
from OFormer_encoder_module import *
from OFormer_attention_module import * # pair, PreNorm, PostNorm,StandardAttention, FeedForward, LinearAttention, LinearAttention_v_pos, ReLUFeedForward,CrossLinearAttention
from OFormer_cnn_module import PeriodicConv2d, PeriodicConv3d, UpBlock
from einops import rearrange, repeat, reduce
from einops.layers.torch import Rearrange
from torch.nn.init import xavier_uniform_, constant_, xavier_normal_, orthogonal_
from torch_cluster import fps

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
        
        #print(f'x:{x.shape}')
        x0 = self.convblock1(x) # (None, 32, 100, 70)
        
        #print(f'0:{x0.shape}')
        x1 = self.convblock2_1(x0) # (None, 64, 35, 35)
        x1 = self.convblock2_2(x1) # (None, 64, 35, 35)
        #print(f'1:{x1.shape}')

        x2 = self.convblock3_1(x1) # (None, 128, 17, 17)
        x2 = self.convblock3_2(x2) # (None, 128, 17, 17)
        #print(f'2:{x2.shape}')

        x3 = self.convblock4_1(x2) # (None, 256, 8, 8) 
        x3 = self.convblock4_2(x3) # (None, 256, 8, 8)
        #print(f'3:{x3.shape}')
        
        x4 = self.convblock5_1(x3) # (None, 512, 4, 4) 
        x4 = self.convblock5_2(x4) # (None, 512, 4, 4)
        #print(f'4:{x4.shape}')

        x5 = self.convblock6_1(x4) # (None, 512, 2, 2)
        #print(f'5:{x5.shape}')
        x5 = self.convblock6_2(x5) # (None, 512, 2, 2)
        #print(f'5:{x5.shape}')

        # Decoder Part 
        x5_1 = self.deconv1_1(x5) # (None, 512, 5, 5)
        x4_1 = self.deconv1_2(x5_1) # (None, 512, 5, 5)
        #print(f'4:{x4_1.shape}')
        x4  = nn.functional.interpolate(x4, size=x4_1.shape[2:],mode='bilinear',align_corners=True)
        #print(f'4 interpolate:{x4.shape}')
        x4_1 = torch.cat((x4_1,x4),dim=1)
        #print(f'after cat 4:{x4_1.shape}')

        x4_1 = self.deconv2_1(x4_1) # (None, 256, 10, 10) 
        x3_1 = self.deconv2_2(x4_1) # (None, 256, 10, 10)
        #print(f'3:{x3_1.shape}')
        x3  = nn.functional.interpolate(x3, size=x3_1.shape[2:],mode='bilinear',align_corners=True)
        #rint(f'3 interpolate:{x3.shape}')
        x3_1 = torch.cat((x3_1,x3),dim=1)
        #print(f'after cat 3:{x3_1.shape}')

        x3_1 = self.deconv3_1(x3_1) # (None, 128, 20, 20) 
        x2_1 = self.deconv3_2(x3_1) # (None, 128, 20, 20)
        #print(f'2:{x2_1.shape}')
        x2  = nn.functional.interpolate(x2, size=x2_1.shape[2:],mode='bilinear',align_corners=True)
        #print(f'2 interpolate:{x2.shape}')
        x2_1 = torch.cat((x2_1,x2),dim=1)
        #print(f'after cat 2:{x2_1.shape}')
        
        x2_1 = self.deconv4_1(x2_1) # (None, 64, 40, 40) 
        x1_1 = self.deconv4_2(x2_1) # (None, 64, 40, 40)
        #print(f'1:{x1_1.shape}')
        x1  = nn.functional.interpolate(x1, size=x1_1.shape[2:],mode='bilinear',align_corners=True)
        #print(f'1 interpolate:{x1.shape}')
        x1_1 = torch.cat((x1_1,x1),dim=1)
        #print(f'after cat 1:{x1_1.shape}')
        
        x1_1 = self.deconv5_1(x1_1) # (None, 32, 80, 80)
        x0_1 = self.deconv5_2(x1_1) # (None, 32, 80, 80)
        #print(f'0:{x0_1.shape}')
        x0 = nn.functional.interpolate(x0, size=x0_1.shape[2:],mode='bilinear',align_corners=True)
        #print(f'1 interpolate:{x0.shape}')
        x0_1 = torch.cat((x0_1,x0),dim=1)
        #print(f'after cat 1:{x0_1.shape}')

        x0 = F.pad(x0_1, [-5, -5, -5, -5], mode="constant", value=0) # (None, 32, 70, 70) 125, 100
        x = self.deconv6(x0) # (None, 1, 70, 70)
        #print(f'x:{x.shape}')
        return x

class InversionNet_marmousi(nn.Module):
    def __init__(self, last_kernel_size, last_stride, last_padding, dim1=32, dim2=64, dim3=128, dim4=256, dim5=512, sample_spatial=1.0, **kwargs):
        super(InversionNet_marmousi, self).__init__()
        self.convblock1 = ConvBlock(10, dim1)

        self.convblock2_1 = ConvBlock(dim1, dim2, kernel_size=4, stride=2, padding=1)
        self.convblock2_2 = ConvBlock(dim2, dim2)

        self.convblock3_1 = ConvBlock(dim2, dim3, kernel_size=4, stride=2, padding=1)
        self.convblock3_2 = ConvBlock(dim3, dim3)

        self.convblock4_1 = ConvBlock(dim3, dim4, kernel_size=4, stride=2, padding=1)
        self.convblock4_2 = ConvBlock(dim4, dim4)

        self.convblock5_1 = ConvBlock(dim4, dim5, kernel_size=4, stride=2, padding=1)
        self.convblock5_2 = ConvBlock(dim5, dim5)

        self.convblock6_1 = ConvBlock(dim5,dim5, kernel_size=4, stride =2, padding = last_padding)
        self.convblock6_2 = ConvBlock(dim5, dim5)

        self.convblock7_1 = ConvBlock(dim5,dim5, kernel_size=4, stride=2, padding = last_padding)
        self.convblock7_2 = ConvBlock(dim5, dim5)

        self.convblock8_1 = ConvBlock(dim5,dim5, kernel_size=4, stride=2, padding = last_padding)
        self.convblock8_2 = ConvBlock(dim5, dim5)


        self.deconv1_1 = DeconvBlock(dim5, dim5, kernel_size=4, stride=2, padding=1)
        self.deconv1_2 = ConvBlock(dim5, dim5)

        self.deconv2_1 = DeconvBlock(2*dim5, dim5, kernel_size=4, stride=2, padding=1)
        self.deconv2_2 = ConvBlock(dim5, dim5)

        self.deconv3_1 = DeconvBlock(2*dim5, dim5, kernel_size=4, stride=2, padding=1)
        self.deconv3_2 = ConvBlock(dim5, dim5)

        self.deconv4_1 = DeconvBlock(2*dim5, dim4, kernel_size=4, stride=2, padding=1)
        self.deconv4_2 = ConvBlock(dim4, dim4)

        self.deconv5_1 = DeconvBlock(2*dim4, dim3, kernel_size=4, stride=2, padding=1)
        self.deconv5_2 = ConvBlock(dim3, dim3)

        self.deconv6_1 = DeconvBlock(2*dim3, dim2, kernel_size=4, stride=2, padding=1)
        self.deconv6_2 = ConvBlock(dim2, dim2)

        self.deconv7_1 = DeconvBlock(2*dim2, dim1, kernel_size=4, stride=2, padding=1)
        self.deconv7_2 = ConvBlock(dim1, dim1)

        self.deconv8 = ConvBlock_Tanh(2*dim1, 1, kernel_size= 3, stride = 1, padding = 1)
        
    def forward(self,x):
        # Encoder Part
        # input: bs, 10, 256, 256
        x0 = self.convblock1(x) # (bs, 32, 256, 256)

        x1 = self.convblock2_1(x0) # (bs, 64, 128, 128)
        x1 = self.convblock2_2(x1) # (bs, 64, 128, 128)

        x2 = self.convblock3_1(x1) # (bs, 128, 64, 64)
        x2 = self.convblock3_2(x2) # (bs, 128, 64, 64)

        x3 = self.convblock4_1(x2) # (bs, 256, 32, 32) 
        x3 = self.convblock4_2(x3) # (bs, 256, 32, 32)
        
        x4 = self.convblock5_1(x3) # (bs, 512, 16, 16) 
        x4 = self.convblock5_2(x4) # (bs, 512, 16, 16)

        x5 = self.convblock6_1(x4) # (bs, 512, 8, 8)
        x5 = self.convblock6_2(x5) # (bs, 512, 8, 8)

        x6 = self.convblock7_1(x5) # (bs, 512, 4, 4)
        x6 = self.convblock7_2(x6) # (bs, 512, 4, 4)

        x7 = self.convblock8_1(x6) # (bs, 512, 2, 2)
        x7 = self.convblock8_2(x7) # (bs, 512, 2, 2)

        # Decoder Part 
        x7_1 = self.deconv1_1(x7) # (bs, 512, 4, 4)
        x6_1 = self.deconv1_2(x7_1) # (bs, 512, 4, 4)
        x6  = nn.functional.interpolate(x6, size=x6_1.shape[2:],mode='bilinear',align_corners=True) 
        x6_1 = torch.cat((x6_1,x6),dim=1)  # bs, 1024, 4, 4

        x6_1 = self.deconv2_1(x6_1) # (bs, 512, 8, 8)
        x5_1 = self.deconv2_2(x6_1)# (bs, 512, 8, 8)
        x5  = nn.functional.interpolate(x5, size=x5_1.shape[2:],mode='bilinear',align_corners=True)
        x5_1 = torch.cat((x5_1,x5),dim=1) #(bs, 1024, 8, 8)

        x5_1 = self.deconv3_1(x5_1) # (bs, 512, 16, 16)
        x4_1 = self.deconv3_2(x5_1) # (bs, 512, 16, 16)
        x4  = nn.functional.interpolate(x4, size=x4_1.shape[2:],mode='bilinear',align_corners=True)
        x4_1 = torch.cat((x4_1,x4),dim=1) # (bs, 1024, 16, 16)

        x4_1 = self.deconv4_1(x4_1) # (bs, 256, 32, 32)
        x3_1 = self.deconv4_2(x4_1) # (bs, 256, 32, 32)
        x3  = nn.functional.interpolate(x3, size=x3_1.shape[2:],mode='bilinear',align_corners=True)
        x3_1 = torch.cat((x3_1,x3),dim=1) # (bs, 512, 32, 32)

        x3_1 = self.deconv5_1(x3_1) # (bs, 128, 64, 64)
        x2_1 = self.deconv5_2(x3_1) # (bs, 128, 64, 64)
        x2  = nn.functional.interpolate(x2, size=x2_1.shape[2:],mode='bilinear',align_corners=True)
        x2_1 = torch.cat((x2_1,x2),dim=1) # (bs, 256, 64, 64)
        
        x2_1 = self.deconv6_1(x2_1) # (bs, 64, 128, 128)
        x1_1 = self.deconv6_2(x2_1) # (bs, 64, 128, 128)
        x1  = nn.functional.interpolate(x1, size=x1_1.shape[2:],mode='bilinear',align_corners=True)
        x1_1 = torch.cat((x1_1,x1),dim=1) # (bs, 128, 128, 128)
       
        x1_1 = self.deconv7_1(x1_1)  # (bs, 32, 256, 256)
        x0_1 = self.deconv7_2(x1_1)  # (bs, 32, 256, 256)
        x0 = nn.functional.interpolate(x0, size=x0_1.shape[2:],mode='bilinear',align_corners=True)
        x0_1 = torch.cat((x0_1,x0),dim=1) # (bs, 64, 256, 256)

        # x0 = F.pad(x0_1, [-5, -5, -5, -5], mode="constant", value=0) # (None, 32, 70, 70) 125, 100
        x = self.deconv8(x0_1) # (None, 1, 70, 70)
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
    #print(f'rotate:{x.shape}')
    # [12,32,1,1]
    # exit()
    x = rearrange(x, '... (j d) -> ... j d', j = 2) # [b, h, n, 2, d//2]
    x1, x2 = x.unbind(dim = -2)
    return torch.cat((-x2, x1), dim = -1)


def apply_rotary_pos_emb(t, freqs):
    # t: [b, h, n, d]
    # freqs: [b, n, d//2]
    #print(f'in apply_rotary_pos_emb: {t.shape} {freqs.cos().shape}')   
    #exit()
    return (t * freqs.cos()) + (rotate_half(t) * freqs.sin()) # [b, h, n, d//2]


def apply_2d_rotary_pos_emb(t, freqs_x, freqs_y):
    # split t into first half and second half
    # t: [b, h, n, d]
    # freq_x/y: [b, h, n, d]
    d = t.shape[-1]
    d_half = d // 2  # RoPE处理的维度
    
    # 确保freqs的维度正确
    if freqs_x.shape[-1] != d_half:
        # 调整freqs维度
        freqs_x = freqs_x[..., :d_half]  # 截断
    # 确保freqs的维度正确
    if freqs_y.shape[-1] != d_half:
        # 调整freqs维度
        freqs_y = freqs_y[..., :d_half]  # 截断
        # 或者重新计算freqs
    t_x, t_y = t[..., :d_half], t[..., :d_half:]
    #print(f'in rotary pos-{t_x.shape};{freqs_x.shape}')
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

        # 对各类型的注意力初始化权重（Fourier -V / Galerkin - Q ），并添加对角线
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
                        #
                        param.data[h * self.dim_head:(h + 1) * self.dim_head, :] += self.diagonal_weight * \
                                                                                    torch.diag(torch.ones(
                                                                                        param.size(-1),
                                                                                        dtype=torch.float32))
    # 归一化方法
    def norm_wrt_domain(self, x, norm_fn):
        b = x.shape[0]
        return rearrange(
            norm_fn(rearrange(x, 'b h n d -> (b h) n d')),
            '(b h) n d -> b h n d', b=b)

    def forward(self, x, pos=None, not_assoc=False):
        
        qkv = self.to_qkv(x).chunk(3, dim=-1)
        q, k, v = map(lambda t: rearrange(t, 'b n (h d) -> b h n d', h=self.heads), qkv)
        
        # 相对位置编码
        if pos is None and self.relative_emb:
            raise Exception('Must pass in coordinates when under relative position embedding mode')

        # 应用归一化
        if self.attn_type == 'galerkin':
            k = self.norm_wrt_domain(k, self.k_norm)
            v = self.norm_wrt_domain(v, self.v_norm)
        else:  # fourier
            q = self.norm_wrt_domain(q, self.q_norm)
            k = self.norm_wrt_domain(k, self.k_norm)

        # 旋转位置编码（一维/二维）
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
        # 如果选择直接拼接信息，将位置信息拼接到Q、K、V
        elif self.cat_pos:
            assert pos.size(-1) == self.pos_dim
            pos = pos.unsqueeze(1)
            pos = pos.repeat([1, self.heads, 1, 1])
            q, k, v = [torch.cat([pos, x], dim=-1) for x in (q, k, v)]
        
        # 计算线性注意力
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
        #print(f'判断embed_module是否一致：')
        #print(f'dim_head:{dim_head}--self.relative_emb_dim:{self.relative_emb_dim}--min_freq:{min_freq}--scale:{scale}')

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
        #print(f'pos:{pos.shape}\tz:{z.shape}\n')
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
                 cat_dim = 5, # 区别1
                 use_relu=False,
                 cat_pos=False,
                 ):
        super().__init__()
        assert attn_type in ['standard', 'galerkin', 'fourier']

        if isinstance(scale, int):
            scale = [scale] * depth
        assert len(scale) == depth
        
        # 如果对每一层都是用同样大小的注意力窗口（单一scale），那么要使其扩充到depth维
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
                                                   cat_dim = cat_dim, # 区别！
                                                   init_method=attention_init,
                                                   init_gain=init_gain
                                                   )
                else:
                    attn_module = LinearAttention(dim, attn_type,
                                                  heads=heads, dim_head=dim_head, dropout=dropout,
                                                  cat_pos=True,
                                                  cat_dim = cat_dim, #区别！ 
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
                 cat_dim, #区别！
                 ):
        super().__init__()
        self.out_seq_emb_dim = out_seq_emb_dim
        self.convblock0 =  ConvBlock1D(350, 512, kernel_size = (10,), stride = (5,), padding = (3,))
        self.convblock1 =  ConvBlock1D(512, 512, kernel_size = (3,), stride = (2,), padding = (1,))
        self.convblock1_1 =  ConvBlock1D(512, 512, kernel_size = (3,), stride = (1,), padding = (1,))
        self.convblock2 =  ConvBlock1D(512, 350, kernel_size = (3,), stride = (1,), padding = (1,))
        
        self.to_embedding = nn.Sequential(nn.Linear(100, in_emb_dim, bias=False),)
        
        # 区别
        if cat_dim >1:
            self.relative_emb_dim = 2
        else:
            self.relative_emb_dim = 1
        
        self.cross_attention = CrossLinearAttention(
            dim=in_emb_dim,
            attn_type='galerkin',  # 保持与原来一致的注意力类型
            heads=heads, 
            dim_head=in_emb_dim // heads,
            dropout=0.,
            cat_dim=cat_dim, # 区别
            relative_emb=True,
            scale=32,  # 较大的注意力窗口用于交叉注意力
            relative_emb_dim=self.relative_emb_dim,
            min_freq=1/64
        )
        
        # 剩余的三层自注意力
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
        
        # 修改：添加交叉注意力层
        # 将位置信息映射到与x相同的维度作为查询
        b, n, c = x.shape # (bs, 350, 100)

        pos_embedding_expanded = input_pos
        cross_attn_output = self.cross_attention(
            pos=pos_embedding_expanded,  # Q: 位置信息
            z=x,                       # KV: 特征
            x_pos=input_pos,           # Q的位置编码
            z_pos=input_pos            # KV的位置编码
        )
        
        #print(x.shape, cross_attn_output.shape)
        # 残差连接：将交叉注意力结果与原始特征融合
        x = x + cross_attn_output # x:(bs, 350, 100)  cross_attn_output:(128, 1, 100)
        
        # 剩余的三层自注意力
        x = self.self_transformer.forward(x, input_pos)
        x = self.project_to_latent(x)
        x = x.reshape(bs, 5, 70, self.out_seq_emb_dim)
        return x


class CrossLinearAttentionDualQ(nn.Module):
    """
    双 Q 交叉线性注意力：源位置和接收器位置各自生成 Q，
    分别做 RoPE 后加和，共享 K/V，再做线性注意力。
    """
    def __init__(self,
                 dim,
                 attn_type,  # ['galerkin', 'fourier']
                 heads,
                 dim_head,
                 dropout=0.,
                 cat_dim_source=5,
                 cat_dim_receiver=70,
                 relative_emb=True,
                 scale=1.,
                 relative_emb_dim=2,
                 min_freq=1/64,
                 ):
        super().__init__()
        inner_dim = dim_head * heads
        self.inner_dim = inner_dim
        self.attn_type = attn_type
        self.heads = heads
        self.dim_head = dim_head

        # 两个独立的 Q 投影：源和接收器
        self.to_q_source = nn.Linear(cat_dim_source, inner_dim, bias=False)
        self.to_q_receiver = nn.Linear(cat_dim_receiver, inner_dim, bias=False)
        # 拼接 Q_s 和 Q_r 后的融合层
        self.to_q_merge = nn.Linear(inner_dim * 2, inner_dim, bias=False)
        # 共享的 K/V 投影
        self.to_kv = nn.Linear(dim, inner_dim * 2, bias=False)

        if attn_type == 'galerkin':
            self.k_norm = nn.InstanceNorm1d(dim_head)
            self.v_norm = nn.InstanceNorm1d(dim_head)
        elif attn_type == 'fourier':
            self.q_norm = nn.InstanceNorm1d(dim_head)
            self.k_norm = nn.InstanceNorm1d(dim_head)
        else:
            raise Exception(f'Unknown attention type {attn_type}')

        self.to_out = nn.Sequential(
            nn.Linear(inner_dim, dim),
            nn.Dropout(dropout)
        )

        self.relative_emb = relative_emb
        self.relative_emb_dim = relative_emb_dim
        if relative_emb:
            self.emb_module = RotaryEmbedding(
                dim_head // relative_emb_dim, min_freq=min_freq, scale=scale
            )

    def norm_wrt_domain(self, x, norm_fn):
        b = x.shape[0]
        return rearrange(
            norm_fn(rearrange(x, 'b h n d -> (b h) n d')),
            '(b h) n d -> b h n d', b=b
        )

    def forward(self, z, source_pos, receiver_pos, z_pos=None):
        """
        Args:
            z: [b, n2, dim] 输入特征，用于生成 K, V
            source_pos: [b, n1, cat_dim] 源位置，生成 Q_s
            receiver_pos: [b, n1, cat_dim] 接收器位置，生成 Q_r
            z_pos: [b, n2, pos_dim] z 的位置坐标，用于 K 的 RoPE
        """
        n2 = z.shape[1]

        # 1. 源 Q 和接收器 Q 分别投影
        q_s = self.to_q_source(source_pos)       # [b, n1, inner_dim]
        q_r = self.to_q_receiver(receiver_pos)    # [b, n1, inner_dim]

        # 2. 拼接 Q_s 和 Q_r，融合为单一 Q
        q = torch.cat([q_s, q_r], dim=-1)         # [b, n1, inner_dim * 2]
        q = self.to_q_merge(q)                    # [b, n1, inner_dim]

        # 3. K, V 从 z 生成（共享）
        kv = self.to_kv(z).chunk(2, dim=-1)
        k, v = map(lambda t: rearrange(t, 'b n (h d) -> b h n d', h=self.heads), kv)

        # 4. Q 重排
        q = rearrange(q, 'b n (h d) -> b h n d', h=self.heads)

        # 5. RoPE: Q 用 source 坐标, K 用 z_pos
        if self.relative_emb:
            if self.relative_emb_dim == 2:
                q_freqs_x = self.emb_module.forward(source_pos[..., 0], z.device)
                q_freqs_y = self.emb_module.forward(source_pos[..., 1], z.device)
                q_freqs_x = repeat(q_freqs_x, 'b n d -> b h n d', h=self.heads)
                q_freqs_y = repeat(q_freqs_y, 'b n d -> b h n d', h=self.heads)
                q = apply_2d_rotary_pos_emb(q, q_freqs_x, q_freqs_y)

                if z_pos is not None:
                    z_freqs_x = self.emb_module.forward(z_pos[..., 0], z.device)
                    z_freqs_y = self.emb_module.forward(z_pos[..., 1], z.device)
                    z_freqs_x = repeat(z_freqs_x, 'b n d -> b h n d', h=self.heads)
                    z_freqs_y = repeat(z_freqs_y, 'b n d -> b h n d', h=self.heads)
                    k = apply_2d_rotary_pos_emb(k, z_freqs_x, z_freqs_y)

            elif self.relative_emb_dim == 1:
                q_freqs = self.emb_module.forward(source_pos[..., 0], z.device)
                q_freqs = repeat(q_freqs, 'b n d -> b h n d', h=self.heads)
                q = apply_rotary_pos_emb(q, q_freqs)

                if z_pos is not None:
                    z_freqs = self.emb_module.forward(z_pos[..., 0], z.device)
                    z_freqs = repeat(z_freqs, 'b n d -> b h n d', h=self.heads)
                    k = apply_rotary_pos_emb(k, z_freqs)

        # 6. Galerkin /Fourier 归一化 
        if self.attn_type == 'galerkin':
            k = self.norm_wrt_domain(k, self.k_norm)
            v = self.norm_wrt_domain(v, self.v_norm)
        else:  # fourier
            q = self.norm_wrt_domain(q, self.q_norm)
            k = self.norm_wrt_domain(k, self.k_norm)

        # 7. 线性注意力: out = Q @ (K^T @ V) / n2
        dots = torch.matmul(k.transpose(-1, -2), v)
        out = torch.matmul(q, dots) * (1. / n2)
        out = rearrange(out, 'b h n d -> b n (h d)')
        out = self.to_out(out)

        return out


class CrossLinearAttentionGrid(nn.Module):
    """
    将 source × receiver 位置生成空间网格作为 Query 的交叉注意力。

    核心思路：
      source_pos:  [b, ns, cat_dim_source]   → ns 个源位置
      receiver_pos:[b, nr, cat_dim_receiver] → nr 个接收器位置
      → 笛卡尔积生成 ns×nr 个网格点，每个点 = (source_i, receiver_j)
      → 每个网格点生成一个 Q token，共 ns×nr 个
      → 2D RoPE: x-频率来自 source 坐标, y-频率来自 receiver 坐标
      → 输出 out: [b, ns*nr, dim]（与 z 逐 token 对应）
    """
    def __init__(self,
                 dim,
                 attn_type,  # ['galerkin', 'fourier']
                 heads,
                 dim_head,
                 dropout=0.,
                 cat_dim_source=5,
                 cat_dim_receiver=70,
                 relative_emb=True,
                 scale=1.,
                 relative_emb_dim=2,
                 min_freq=1/64,
                 ):
        super().__init__()
        inner_dim = dim_head * heads
        self.inner_dim = inner_dim
        self.heads = heads
        self.dim_head = dim_head
        self.attn_type = attn_type

        # source / receiver 各自编码
        self.to_q_source = nn.Linear(cat_dim_source, inner_dim, bias=False)
        self.to_q_receiver = nn.Linear(cat_dim_receiver, inner_dim, bias=False)
        # 网格融合层
        self.to_q_merge = nn.Linear(inner_dim * 2, inner_dim, bias=False)
        # 共享的 K/V 投影
        self.to_kv = nn.Linear(dim, inner_dim * 2, bias=False)

        if attn_type == 'galerkin':
            self.k_norm = nn.InstanceNorm1d(dim_head)
            self.v_norm = nn.InstanceNorm1d(dim_head)
        elif attn_type == 'fourier':
            self.q_norm = nn.InstanceNorm1d(dim_head)
            self.k_norm = nn.InstanceNorm1d(dim_head)
        else:
            raise Exception(f'Unknown attention type {attn_type}')

        self.to_out = nn.Sequential(
            nn.Linear(inner_dim, dim),
            nn.Dropout(dropout)
        )

        self.relative_emb = relative_emb
        self.relative_emb_dim = relative_emb_dim
        if relative_emb:
            self.emb_module = RotaryEmbedding(
                dim_head // relative_emb_dim, min_freq=min_freq, scale=scale
            )

    def norm_wrt_domain(self, x, norm_fn):
        b = x.shape[0]
        return rearrange(
            norm_fn(rearrange(x, 'b h n d -> (b h) n d')),
            '(b h) n d -> b h n d', b=b
        )

    def forward(self, z, source_pos, receiver_pos, z_pos=None):
        """
        Args:
            z:           [b, n2, dim]   wavefield 特征 → K, V（n2 = ns * nr）
            source_pos:  [b, ns, cat_dim_source]    ns 个源位置
            receiver_pos:[b, nr, cat_dim_receiver]  nr 个接收器位置
            z_pos:       [b, n2, pos_dim]          K 的 RoPE 坐标
        Returns:
            out: [b, n2, dim]
        """
        b, ns, _ = source_pos.shape
        _, nr, _ = receiver_pos.shape
        n2 = z.shape[1]  # n2 应等于 ns * nr

        # ---- 1. 编码每个 source 和 receiver 位置 ----
        q_s = self.to_q_source(source_pos)       # [b, ns, inner_dim]
        q_r = self.to_q_receiver(receiver_pos)   # [b, nr, inner_dim]

        # ---- 2. 笛卡尔积生成网格 ----
        q_s = q_s.unsqueeze(2).expand(-1, -1, nr, -1)    # [b, ns, nr, inner_dim]
        q_r = q_r.unsqueeze(1).expand(-1, ns, -1, -1)    # [b, ns, nr, inner_dim]
        q = torch.cat([q_s, q_r], dim=-1)                 # [b, ns, nr, inner_dim * 2]
        q = q.reshape(b, ns * nr, -1)                     # [b, ns*nr, inner_dim * 2]
        q = self.to_q_merge(q)                            # [b, ns*nr, inner_dim]

        # ---- 3. K, V 从 z 生成 ----
        kv = self.to_kv(z).chunk(2, dim=-1)
        k, v = map(lambda t: rearrange(t, 'b n (h d) -> b h n d', h=self.heads), kv)

        # ---- 4. Q 重排 ----
        q = rearrange(q, 'b n (h d) -> b h n d', h=self.heads)  # [b, h, ns*nr, d_head]

        # ---- 5. 2D RoPE: x-频率用 source, y-频率用 receiver ----
        if self.relative_emb:
            d_half = self.dim_head // 2

            if self.relative_emb_dim == 2:
                # source 频率 → 复制到每个 receiver
                s_x = self.emb_module.forward(source_pos[..., 0], z.device)  # [b, ns, d_half]
                s_y = self.emb_module.forward(source_pos[..., 1], z.device)  # [b, ns, d_half]
                s_x = s_x.unsqueeze(2).expand(-1, -1, nr, -1).reshape(b, ns*nr, d_half)
                s_y = s_y.unsqueeze(2).expand(-1, -1, nr, -1).reshape(b, ns*nr, d_half)
                s_x = repeat(s_x, 'b n d -> b h n d', h=self.heads)
                s_y = repeat(s_y, 'b n d -> b h n d', h=self.heads)

                # receiver 频率 → 复制到每个 source
                r_x = self.emb_module.forward(receiver_pos[..., 0], z.device)  # [b, nr, d_half]
                r_y = self.emb_module.forward(receiver_pos[..., 1], z.device)  # [b, nr, d_half]
                r_x = r_x.unsqueeze(1).expand(-1, ns, -1, -1).reshape(b, ns*nr, d_half)
                r_y = r_y.unsqueeze(1).expand(-1, ns, -1, -1).reshape(b, ns*nr, d_half)
                r_x = repeat(r_x, 'b n d -> b h n d', h=self.heads)
                r_y = repeat(r_y, 'b n d -> b h n d', h=self.heads)

                # Q 前一半用 source RoPE, 后一半用 receiver RoPE
                q_x, q_y = q[..., :d_half], q[..., d_half:]
                q_x = apply_rotary_pos_emb(q_x, s_x)
                q_y = apply_rotary_pos_emb(q_y, r_x)
                q = torch.cat([q_x, q_y], dim=-1)

                # K 的 RoPE
                if z_pos is not None:
                    z_x = self.emb_module.forward(z_pos[..., 0], z.device)
                    z_y = self.emb_module.forward(z_pos[..., 1], z.device)
                    z_x = repeat(z_x, 'b n d -> b h n d', h=self.heads)
                    z_y = repeat(z_y, 'b n d -> b h n d', h=self.heads)
                    k = apply_2d_rotary_pos_emb(k, z_x, z_y)

            elif self.relative_emb_dim == 1:
                # emb_module 输出 dim_head 维频率，截取前半用于 source RoPE
                d_half = self.dim_head // 2
                s_freqs = self.emb_module.forward(source_pos[..., 0], z.device)  # [b, ns, dim_head]
                s_freqs = s_freqs[..., :d_half]  # [b, ns, d_half]
                s_freqs = s_freqs.unsqueeze(2).expand(-1, -1, nr, -1).reshape(b, ns*nr, d_half)
                s_freqs = repeat(s_freqs, 'b n d -> b h n d', h=self.heads)
                q_x, q_y = q[..., :d_half], q[..., d_half:]
                q_x = apply_rotary_pos_emb(q_x, s_freqs)

                r_freqs = self.emb_module.forward(receiver_pos[..., 0], z.device)  # [b, nr, dim_head]
                r_freqs = r_freqs[..., :d_half]  # [b, nr, d_half]
                r_freqs = r_freqs.unsqueeze(1).expand(-1, ns, -1, -1).reshape(b, ns*nr, d_half)
                r_freqs = repeat(r_freqs, 'b n d -> b h n d', h=self.heads)
                q_y = apply_rotary_pos_emb(q_y, r_freqs)
                q = torch.cat([q_x, q_y], dim=-1)

                if z_pos is not None:
                    z_freqs = self.emb_module.forward(z_pos[..., 0], z.device)
                    z_freqs = repeat(z_freqs, 'b n d -> b h n d', h=self.heads)
                    k = apply_rotary_pos_emb(k, z_freqs)

        # ---- 6. Galerkin / Fourier 归一化 ----
        if self.attn_type == 'galerkin':
            k = self.norm_wrt_domain(k, self.k_norm)
            v = self.norm_wrt_domain(v, self.v_norm)
        else:
            q = self.norm_wrt_domain(q, self.q_norm)
            k = self.norm_wrt_domain(k, self.k_norm)

        # ---- 7. 线性注意力 ----
        dots = torch.matmul(k.transpose(-1, -2), v)     # [b, h, d_h, d_h]
        out = torch.matmul(q, dots) * (1. / n2)          # [b, h, ns*nr, d_h]
        out = rearrange(out, 'b h n d -> b n (h d)')     # [b, ns*nr, inner_dim]
        out = self.to_out(out)                           # [b, ns*nr, dim]

        return out


class CrossLinearAttentionConcatSR(nn.Module):
    """
    拼接 source + receiver 位置编码后生成单一 Q 的交叉注意力。
    Q = Linear(concat(source_pos, receiver_pos))
    沿袭原始 CrossLinearAttention 的设计逻辑。
    """
    def __init__(self,
                 dim,
                 attn_type,  # ['galerkin', 'fourier']
                 heads,
                 dim_head,
                 dropout=0.,
                 cat_dim_source=5,
                 cat_dim_receiver=70,
                 relative_emb=True,
                 scale=1.,
                 relative_emb_dim=2,
                 min_freq=1/64,
                 ):
        super().__init__()
        inner_dim = dim_head * heads
        self.inner_dim = inner_dim
        self.heads = heads
        self.dim_head = dim_head
        self.attn_type = attn_type

        # 拼接 source + receiver → 单一 Q 投影
        cat_dim = cat_dim_source + cat_dim_receiver
        self.to_q = nn.Linear(cat_dim, inner_dim, bias=False)
        # 共享的 K/V 投影
        self.to_kv = nn.Linear(dim, inner_dim * 2, bias=False)

        if attn_type == 'galerkin':
            self.k_norm = nn.InstanceNorm1d(dim_head)
            self.v_norm = nn.InstanceNorm1d(dim_head)
        elif attn_type == 'fourier':
            self.q_norm = nn.InstanceNorm1d(dim_head)
            self.k_norm = nn.InstanceNorm1d(dim_head)
        else:
            raise Exception(f'Unknown attention type {attn_type}')

        self.to_out = nn.Sequential(
            nn.Linear(inner_dim, dim),
            nn.Dropout(dropout)
        )

        self.relative_emb = relative_emb
        self.relative_emb_dim = relative_emb_dim
        if relative_emb:
            self.emb_module = RotaryEmbedding(
                dim_head // relative_emb_dim, min_freq=min_freq, scale=scale
            )

    def norm_wrt_domain(self, x, norm_fn):
        b = x.shape[0]
        return rearrange(
            norm_fn(rearrange(x, 'b h n d -> (b h) n d')),
            '(b h) n d -> b h n d', b=b
        )

    def forward(self, z, source_pos, receiver_pos, z_pos=None):
        """
        Args:
            z: [b, n2, dim] 输入特征 → K, V
            source_pos: [b, n1, cat_dim_source] 源位置
            receiver_pos: [b, n1, cat_dim_receiver] 接收器位置
            z_pos: [b, n2, pos_dim] z 的位置坐标 → K 的 RoPE
        """
        n2 = z.shape[1]

        # 1. 拼接 source + receiver → 单一 Q
        pos = torch.cat([source_pos, receiver_pos], dim=-1)  # [b, n1, cat_dim]
        q = self.to_q(pos)  # [b, n1, inner_dim]

        # 2. K, V 从 z 生成
        kv = self.to_kv(z).chunk(2, dim=-1)
        k, v = map(lambda t: rearrange(t, 'b n (h d) -> b h n d', h=self.heads), kv)

        # 3. Q 重排
        q = rearrange(q, 'b n (h d) -> b h n d', h=self.heads)

        # 4. RoPE: Q 用 source 坐标, K 用 z_pos
        if self.relative_emb:
            if self.relative_emb_dim == 2:
                q_freqs_x = self.emb_module.forward(source_pos[..., 0], z.device)
                q_freqs_y = self.emb_module.forward(source_pos[..., 1], z.device)
                q_freqs_x = repeat(q_freqs_x, 'b n d -> b h n d', h=self.heads)
                q_freqs_y = repeat(q_freqs_y, 'b n d -> b h n d', h=self.heads)
                q = apply_2d_rotary_pos_emb(q, q_freqs_x, q_freqs_y)

                if z_pos is not None:
                    z_freqs_x = self.emb_module.forward(z_pos[..., 0], z.device)
                    z_freqs_y = self.emb_module.forward(z_pos[..., 1], z.device)
                    z_freqs_x = repeat(z_freqs_x, 'b n d -> b h n d', h=self.heads)
                    z_freqs_y = repeat(z_freqs_y, 'b n d -> b h n d', h=self.heads)
                    k = apply_2d_rotary_pos_emb(k, z_freqs_x, z_freqs_y)

            elif self.relative_emb_dim == 1:
                q_freqs = self.emb_module.forward(source_pos[..., 0], z.device)
                q_freqs = repeat(q_freqs, 'b n d -> b h n d', h=self.heads)
                q = apply_rotary_pos_emb(q, q_freqs)

                if z_pos is not None:
                    z_freqs = self.emb_module.forward(z_pos[..., 0], z.device)
                    z_freqs = repeat(z_freqs, 'b n d -> b h n d', h=self.heads)
                    k = apply_rotary_pos_emb(k, z_freqs)

        # 5. Galerkin / Fourier 归一化
        if self.attn_type == 'galerkin':
            k = self.norm_wrt_domain(k, self.k_norm)
            v = self.norm_wrt_domain(v, self.v_norm)
        else:
            q = self.norm_wrt_domain(q, self.q_norm)
            k = self.norm_wrt_domain(k, self.k_norm)

        # 6. 线性注意力: out = Q @ (K^T @ V) / n2
        dots = torch.matmul(k.transpose(-1, -2), v)
        out = torch.matmul(q, dots) * (1. / n2)
        out = rearrange(out, 'b h n d -> b n (h d)')
        out = self.to_out(out)

        return out


class Encoder2D_CrossAttn_for_source_and_receiver(nn.Module):
    def __init__(self,
                 in_emb_dim,               # embedding dim of token                 (how about 512)
                 out_seq_emb_dim,          # embedding dim of encoded sequence      (how about 256)
                 heads,
                 depth,
                 cat_dim_source, #区别！
                 cat_dim_receiver, #区别！
                 ):
        super().__init__()
        self.out_seq_emb_dim = out_seq_emb_dim
        self.convblock0 =  ConvBlock1D(350, 512, kernel_size = (10,), stride = (5,), padding = (3,))
        self.convblock1 =  ConvBlock1D(512, 512, kernel_size = (3,), stride = (2,), padding = (1,))
        self.convblock1_1 =  ConvBlock1D(512, 512, kernel_size = (3,), stride = (1,), padding = (1,))
        self.convblock2 =  ConvBlock1D(512, 350, kernel_size = (3,), stride = (1,), padding = (1,))

        self.to_embedding = nn.Sequential(nn.Linear(100, in_emb_dim, bias=False),)

        dim_head = in_emb_dim // heads
        inner_dim = dim_head * heads  # 保证 inner_dim 能被 heads 整除

        # 区别
        if cat_dim_source >1:
            self.relative_emb_dim = 2
        else:
            self.relative_emb_dim = 1

        self.heads = heads
        self.dim_head = dim_head

        # 双 Q 交叉注意力：源和接收器各自生成 Q，共享 K/V
        self.cross_attention_dual = CrossLinearAttentionDualQ(
            dim=in_emb_dim,
            attn_type='galerkin',
            heads=heads,
            dim_head=dim_head,
            dropout=0.,
            cat_dim_source=cat_dim_source,
            cat_dim_receiver=cat_dim_receiver,
            relative_emb=True,
            scale=32,
            relative_emb_dim=self.relative_emb_dim,
            min_freq=1/64
        )

        # 剩余的自注意力层 (same as original)
        if depth - 1 > 4:
            self.self_transformer = TransformerCat(in_emb_dim, depth-1, heads, in_emb_dim, in_emb_dim,
                                                       'galerkin', True, scale=[16, 8, 8] + [1] * (depth - 4),
                                                       attention_init='orthogonal',cat_dim=cat_dim_source,
                                                       relative_emb_dim=self.relative_emb_dim)
        else:
            self.self_transformer = TransformerCat(in_emb_dim, depth-1, heads, in_emb_dim, in_emb_dim,
                                                       'galerkin', True, scale=[16] * (depth-2) + [1],
                                                       attention_init='orthogonal',cat_dim=cat_dim_source,
                                                       relative_emb_dim=self.relative_emb_dim)

        self.project_to_latent = nn.Sequential(
            nn.Linear(in_emb_dim, out_seq_emb_dim, bias=False))

    def forward(self,
                x,  # [b, t(*c)+2, n] # [-1, 1000(*70)+2, 5]
                source_position,  # [b, n, 2] source position coordinates
                receiver_pos,  # [b, n, 2] receiver position coordinates
                ):
        bs, _, time_length, _  = x.shape # bs, 5, 1000, 70
        x = x.permute(0,1,3,2) # bs, 5, 70, 1000
        x = x.flatten(1,2) # bs, 350, 1000

        x = self.convblock0(x) # (bs, 512, 200)
        x = self.convblock1(x) # (bs, 512, 100)
        x = self.convblock1_1(x) # (bs, 350, 100)
        x = self.convblock2(x) # (bs, 350, 100)

        # ========== 双 Q 交叉注意力 ==========
        out = self.cross_attention_dual(
            z=x,
            source_pos=source_position,
            receiver_pos=receiver_pos,
            z_pos=source_position
        )

        # 残差连接
        x = x + out

        # 自注意力层 (使用源位置做位置编码)
        x = self.self_transformer.forward(x, source_position)
        x = self.project_to_latent(x)
        x = x.reshape(bs, 5, 70, self.out_seq_emb_dim)
        return x


class Encoder2D_CrossAttn_concat_SR(nn.Module):
    """拼接 source + receiver 位置 → 单一 Q 的 Encoder"""
    def __init__(self,
                 in_emb_dim,
                 out_seq_emb_dim,
                 heads,
                 depth,
                 cat_dim_source,
                 cat_dim_receiver,
                 ):
        super().__init__()
        self.out_seq_emb_dim = out_seq_emb_dim
        self.convblock0 = ConvBlock1D(350, 512, kernel_size=(10,), stride=(5,), padding=(3,))
        self.convblock1 = ConvBlock1D(512, 512, kernel_size=(3,), stride=(2,), padding=(1,))
        self.convblock1_1 = ConvBlock1D(512, 512, kernel_size=(3,), stride=(1,), padding=(1,))
        self.convblock2 = ConvBlock1D(512, 350, kernel_size=(3,), stride=(1,), padding=(1,))

        self.to_embedding = nn.Sequential(nn.Linear(100, in_emb_dim, bias=False),)

        dim_head = in_emb_dim // heads
        inner_dim = dim_head * heads

        if cat_dim_source > 1:
            self.relative_emb_dim = 2
        else:
            self.relative_emb_dim = 1

        self.heads = heads
        self.dim_head = dim_head

        # 拼接式交叉注意力: Q = Linear(concat(source, receiver))
        self.cross_attention_concat = CrossLinearAttentionConcatSR(
            dim=in_emb_dim,
            attn_type='galerkin',
            heads=heads,
            dim_head=dim_head,
            dropout=0.,
            cat_dim_source=cat_dim_source,
            cat_dim_receiver=cat_dim_receiver,
            relative_emb=True,
            scale=32,
            relative_emb_dim=self.relative_emb_dim,
            min_freq=1/64
        )

        if depth - 1 > 4:
            self.self_transformer = TransformerCat(in_emb_dim, depth-1, heads, in_emb_dim, in_emb_dim,
                                                   'galerkin', True, scale=[16, 8, 8] + [1] * (depth - 4),
                                                   attention_init='orthogonal', cat_dim=cat_dim_source,
                                                   relative_emb_dim=self.relative_emb_dim)
        else:
            self.self_transformer = TransformerCat(in_emb_dim, depth-1, heads, in_emb_dim, in_emb_dim,
                                                   'galerkin', True, scale=[16] * (depth-2) + [1],
                                                   attention_init='orthogonal', cat_dim=cat_dim_source,
                                                   relative_emb_dim=self.relative_emb_dim)

        self.project_to_latent = nn.Sequential(
            nn.Linear(in_emb_dim, out_seq_emb_dim, bias=False))

    def forward(self, x, source_position, receiver_pos):
        bs, _, time_length, _ = x.shape
        x = x.permute(0, 1, 3, 2)
        x = x.flatten(1, 2)

        x = self.convblock0(x)
        x = self.convblock1(x)
        x = self.convblock1_1(x)
        x = self.convblock2(x)

        out = self.cross_attention_concat(
            z=x,
            source_pos=source_position,
            receiver_pos=receiver_pos,
            z_pos=source_position
        )

        x = x + out
        x = self.self_transformer.forward(x, source_position)
        x = self.project_to_latent(x)
        x = x.reshape(bs, 5, 70, self.out_seq_emb_dim)
        return x


class Encoder2D_CrossAttn_grid(nn.Module):
    """source × receiver 网格作为 Query 的 Encoder"""
    def __init__(self,
                 in_emb_dim,
                 out_seq_emb_dim,
                 heads,
                 depth,
                 cat_dim_source,
                 cat_dim_receiver,
                 ):
        super().__init__()
        self.out_seq_emb_dim = out_seq_emb_dim
        self.convblock0 = ConvBlock1D(350, 512, kernel_size=(10,), stride=(5,), padding=(3,))
        self.convblock1 = ConvBlock1D(512, 512, kernel_size=(3,), stride=(2,), padding=(1,))
        self.convblock1_1 = ConvBlock1D(512, 512, kernel_size=(3,), stride=(1,), padding=(1,))
        self.convblock2 = ConvBlock1D(512, 350, kernel_size=(3,), stride=(1,), padding=(1,))

        self.to_embedding = nn.Sequential(nn.Linear(100, in_emb_dim, bias=False),)

        dim_head = in_emb_dim // heads
        inner_dim = dim_head * heads

        if cat_dim_source > 1:
            self.relative_emb_dim = 2
        else:
            self.relative_emb_dim = 1

        self.heads = heads
        self.dim_head = dim_head

        # Grid 交叉注意力: Q 为 ns × nr 个网格点
        self.cross_attention_grid = CrossLinearAttentionGrid(
            dim=in_emb_dim,
            attn_type='galerkin',
            heads=heads,
            dim_head=dim_head,
            dropout=0.,
            cat_dim_source=cat_dim_source,
            cat_dim_receiver=cat_dim_receiver,
            relative_emb=True,
            scale=32,
            relative_emb_dim=self.relative_emb_dim,
            min_freq=1/64
        )

        if depth - 1 > 4:
            self.self_transformer = TransformerCat(in_emb_dim, depth-1, heads, in_emb_dim, in_emb_dim,
                                                   'galerkin', True, scale=[16, 8, 8] + [1] * (depth - 4),
                                                   attention_init='orthogonal', cat_dim=cat_dim_source,
                                                   relative_emb_dim=self.relative_emb_dim)
        else:
            self.self_transformer = TransformerCat(in_emb_dim, depth-1, heads, in_emb_dim, in_emb_dim,
                                                   'galerkin', True, scale=[16] * (depth-2) + [1],
                                                   attention_init='orthogonal', cat_dim=cat_dim_source,
                                                   relative_emb_dim=self.relative_emb_dim)

        self.project_to_latent = nn.Sequential(
            nn.Linear(in_emb_dim, out_seq_emb_dim, bias=False))

    def forward(self, x, source_position, receiver_pos):
        """
        Args:
            x:               [b, ns, T, nr]  wavefield (ns=5, nr=70, T=1000)
            source_position: [b, ns, cat_dim_source]  每个源的坐标编码
            receiver_pos:    [b, nr, cat_dim_receiver] 每个接收器的坐标编码
        """
        bs, ns, time_length, nr = x.shape
        x = x.permute(0, 1, 3, 2)          # [b, ns, nr, T]
        x = x.flatten(1, 2)                # [b, ns*nr, T] = [b, 350, 1000]

        x = self.convblock0(x)
        x = self.convblock1(x)
        x = self.convblock1_1(x)
        x = self.convblock2(x)             # [b, 350, 100]

        # Grid 交叉注意力: Q 有 350 个 token，每个对应一个 (source_i, receiver_j)
        # K 的 RoPE 坐标需要扩展到 350 个 token：每个源位置复制给其对应的接收器
        k_pos = source_position.unsqueeze(2).expand(-1, -1, nr, -1)
        k_pos = k_pos.reshape(bs, ns * nr, -1)  # [b, 350, cat_dim_source]
        out = self.cross_attention_grid(
            z=x,
            source_pos=source_position,     # [b, 5, cat_dim_source]
            receiver_pos=receiver_pos,       # [b, 70, cat_dim_receiver]
            z_pos=k_pos                      # [b, 350, cat_dim_source]
        )
        # out [b, 350, 100] — 逐 token 独立输出，不再广播！
        x = x + out

        # 生成网格位置用于自注意力: 将 source_position 扩展到 350 个 token
        grid_pos = source_position.unsqueeze(2).expand(-1, -1, nr, -1)
        grid_pos = grid_pos.reshape(bs, ns * nr, -1)  # [b, 350, cat_dim_source]

        x = self.self_transformer.forward(x, grid_pos)
        x = self.project_to_latent(x)
        x = x.reshape(bs, ns, nr, self.out_seq_emb_dim)
        return x


class Encoder2D_CrossAttn_marmousi(nn.Module):
    def __init__(self,
                 in_emb_dim,               # embedding dim of token                 (how about 512)
                 out_seq_emb_dim,          # embedding dim of encoded sequence      (how about 256)
                 heads,
                 depth,
                 cat_dim, #区别！
                 ):
        super().__init__()
        self.out_seq_emb_dim = out_seq_emb_dim
        self.convblock0 =  ConvBlock1D(2560, 4096, kernel_size = (10,), stride = (5,), padding = (3,))
        self.convblock1 =  ConvBlock1D(4096, 8192, kernel_size = (3,), stride = (2,), padding = (1,))
        self.convblock2 =  ConvBlock1D(8192, 8192, kernel_size = (3,), stride = (1,), padding = (1,))
        self.convblock3 =  ConvBlock1D(8192, 4096, kernel_size = (3,), stride = (1,), padding = (1,))
        self.convblock4 =  ConvBlock1D(4096, 2560, kernel_size = (3,), stride = (1,), padding = (1,))
        
        self.to_embedding = nn.Sequential(nn.Linear(100, in_emb_dim, bias=False),)
        
        # 区别
        if cat_dim >1:
            self.relative_emb_dim = 2
        else:
            self.relative_emb_dim = 1
        
        self.cross_attention = CrossLinearAttention(
            dim=in_emb_dim,
            attn_type='galerkin',  # 保持与原来一致的注意力类型
            heads=heads, 
            dim_head=in_emb_dim // heads,
            dropout=0.,
            cat_dim=cat_dim, # 区别
            relative_emb=True,
            scale=32,  # 较大的注意力窗口用于交叉注意力
            relative_emb_dim=self.relative_emb_dim,
            min_freq=1/64
        )
        
        # 剩余的三层自注意力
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
        #print(f'in crossattn marmousi:{x.shape}')
        bs, _, time_length, _ = x.shape # (bs, 10, 1000, 256)

        x = x.permute(0,1,3,2) # (bs, 10, 256, 1000)
        x = x.flatten(1,2) # (bs, 2560, 1000)

        #print(f'before:{x.shape}')
        x = self.convblock0(x) # (bs, 4096, 200) 
        #print(f'conv0:{x.shape}')
        x = self.convblock1(x) # (bs, 4096, 100)
        #print(f'conv1:{x.shape}')
        x = self.convblock2(x) # (bs, 4096, 100)
        #print(f'conv2:{x.shape}')
        x = self.convblock3(x) # (bs, 2560, 100)
        #print(f'conv3:{x.shape}')
        x = self.convblock4(x) # (bs, 2560, 100)
        #print(f'conv4:{x.shape}')
        
        # 修改：添加交叉注意力层
        # 将位置信息映射到与x相同的维度作为查询
        b, n, c = x.shape # (bs, 2560, 100)
        pos_embedding_expanded = input_pos
        cross_attn_output = self.cross_attention(
            pos=pos_embedding_expanded,  # Q: 位置信息
            z=x,                       # KV: 特征
            x_pos=input_pos,           # Q的位置编码
            z_pos=input_pos            # KV的位置编码
        ) # (bs, 1, 100)
        
        # 残差连接：将交叉注意力结果与原始特征融合
        x = x + cross_attn_output #(bs, 256, 100)
        
        # 剩余的三层自注意力
        x = self.self_transformer.forward(x, input_pos)
        x = self.project_to_latent(x)
        x = x.reshape(bs, 10, 256, self.out_seq_emb_dim)
        return x
   

class Encoder2D_CrossAttn_3TOKENIZER(nn.Module):
    def __init__(self,
                 in_emb_dim,               # embedding dim of token                 (how about 512)
                 out_seq_emb_dim,          # embedding dim of encoded sequence      (how about 256)
                 heads,
                 depth,
                 cat_dim, #区别！
                 ):
        super().__init__()
        self.out_seq_emb_dim = out_seq_emb_dim
        self.convblock0 =  ConvBlock1D(350, 512, kernel_size = (10,), stride = (5,), padding = (3,))
        self.convblock1 =  ConvBlock1D(512, 512, kernel_size = (3,), stride = (2,), padding = (1,))
        self.convblock2 =  ConvBlock1D(512, 350, kernel_size = (3,), stride = (1,), padding = (1,))
        
        self.to_embedding = nn.Sequential(nn.Linear(100, in_emb_dim, bias=False),)
        
        # 区别
        if cat_dim >1:
            self.relative_emb_dim = 2
        else:
            self.relative_emb_dim = 1
        
        self.cross_attention = CrossLinearAttention(
            dim=in_emb_dim,
            attn_type='galerkin',  # 保持与原来一致的注意力类型
            heads=heads, 
            dim_head=in_emb_dim // heads,
            dropout=0.,
            cat_dim=cat_dim, # 区别
            relative_emb=True,
            scale=32,  # 较大的注意力窗口用于交叉注意力
            relative_emb_dim=self.relative_emb_dim,
            min_freq=1/64
        )
        
        # 剩余的三层自注意力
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
        #print(f'self.relative_emb_dim:{self.relative_emb_dim}')
        bs, _, _, time_length = x.shape
        x = x.permute(0,1,3,2)
        x = x.flatten(1,2)

        x = self.convblock0(x) # (bs, 350, 500)
        x = self.convblock1(x) # (bs, 350, 250)
        x = self.convblock2(x) # (bs, 350, 250)
        
        # 修改：添加交叉注意力层
        # 将位置信息映射到与x相同的维度作为查询
        b, n, c = x.shape # (bs, 350, 100)
        pos_embedding_expanded = input_pos
        cross_attn_output = self.cross_attention(
            pos=pos_embedding_expanded,  # Q: 位置信息
            z=x,                       # KV: 特征
            x_pos=input_pos,           # Q的位置编码
            z_pos=input_pos            # KV的位置编码
        )
        
        # 残差连接：将交叉注意力结果与原始特征融合
        x = x + cross_attn_output
        
        # 剩余的三层自注意力
        x = self.self_transformer.forward(x, input_pos)
        x = self.project_to_latent(x)
        x = x.reshape(bs, 5, 70, self.out_seq_emb_dim)
        return x

class OFormerIvn_loc_3TOKENIZER(nn.Module):  
    def __init__(self, **kwargs): 
        super(OFormerIvn_loc_3TOKENIZER,self).__init__()
        self.encoder = Encoder2D_CrossAttn_3TOKENIZER(
            in_emb_dim = 100,
            out_seq_emb_dim = 70, 
            heads = 8,
            depth = 4,
            cat_dim = 5,
        )  
        # 4,12 --> 5,6 stride = 4
        self.decoder = InversionNet(last_kernel_size = [5,6], last_stride = [4,9], last_padding = 1 )
        
    def forward(self, x, input_pos):
        #print("in model!")
        input_pos = input_pos.unsqueeze(1)
        #print(f'final:{x.shape},{input_pos.shape}')
        #x = x.permute(0, 1, 3, 2) # [-1, 5, 70, 1000]
        #x = x.flatten(1,2)  # [-1, 350, 1000]
        
        x = self.encoder(x, input_pos)
        x = self.decoder(x)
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
        #print("in model!")
        input_pos = input_pos.unsqueeze(1)
        #print(f'final:{x.shape},{input_pos.shape}')
        #x = x.permute(0, 1, 3, 2) # [-1, 5, 70, 1000]
        #x = x.flatten(1,2)  # [-1, 350, 1000]
        
        x = self.encoder(x, input_pos)
        x = self.decoder(x)
        return x  
    
class OFormerIvn_loc_source_and_receiver(nn.Module):
    def __init__(self, **kwargs):
        super(OFormerIvn_loc_source_and_receiver, self).__init__()
        self.encoder = Encoder2D_CrossAttn_for_source_and_receiver(
            in_emb_dim = 100,
            out_seq_emb_dim = 70,
            heads = 8,
            depth = 4,
            cat_dim_source = 5,
            cat_dim_receiver = 70,
        )
        # 4,12 --> 5,6 stride = 4
        self.decoder = InversionNet(last_kernel_size = [5,6], last_stride = [4,9], last_padding = 1 )

    def forward(self, x, source_position, receiver_pos):
        source_position = source_position.unsqueeze(1)
        receiver_pos = receiver_pos.unsqueeze(1)

        x = self.encoder(x, source_position, receiver_pos)
        x = self.decoder(x)
        return x


# =============================================================================
#  Receiver 融入 KV 的版本：
#  F_w (波场经tokenizer) + F_r (receiver经MLP) → F_wr → 生成K,V
#  Q 仍仅来自震源位置 Xs
# =============================================================================

class Encoder2D_CrossAttn_receiver_kv(nn.Module):
    """
    Encoder where receiver info is fused into KV (not as a separate Q).

    Pipeline:
      wavefield [bs,5,1000,70] → flatten [bs,350,1000] → Conv1D tokenizer → F_w [bs,350,100]
      receiver  [bs,70] → .repeat(1,5) → [bs,350,1] → MLP → F_r [bs,350,100]
      F_wr = F_w + F_r  →  generates K, V in cross-attention
      Q comes from source position [bs,1,5] (unchanged from original)
    """
    def __init__(self,
                 in_emb_dim,               # embedding dim of token          (100)
                 out_seq_emb_dim,          # embedding dim of encoded seq    (70)
                 heads,
                 depth,
                 cat_dim,                  # source position dim (5)
                 receiver_dim=70,          # number of receiver locations
                 ):
        super().__init__()
        self.out_seq_emb_dim = out_seq_emb_dim

        # ---------- wavefield tokenizer (same as original) ----------
        self.convblock0 = ConvBlock1D(350, 512, kernel_size=(10,), stride=(5,), padding=(3,))
        self.convblock1 = ConvBlock1D(512, 512, kernel_size=(3,), stride=(2,), padding=(1,))
        self.convblock1_1 = ConvBlock1D(512, 512, kernel_size=(3,), stride=(1,), padding=(1,))
        self.convblock2 = ConvBlock1D(512, 350, kernel_size=(3,), stride=(1,), padding=(1,))

        # ---------- receiver MLP ----------
        # receiver [bs, 70] → repeat(1,5) → [bs, 350] → unsqueeze(-1) → [bs, 350, 1] → MLP → [bs, 350, 100]
        self.receiver_mlp = nn.Sequential(
            nn.Linear(1, 64),
            nn.GELU(),
            nn.Linear(64, 100),
        )

        self.to_embedding = nn.Sequential(nn.Linear(100, in_emb_dim, bias=False),)

        if cat_dim > 1:
            self.relative_emb_dim = 2
        else:
            self.relative_emb_dim = 1

        # ---------- cross-attention (Q from source pos, KV from F_wr) ----------
        self.cross_attention = CrossLinearAttention(
            dim=in_emb_dim,
            attn_type='galerkin',
            heads=heads,
            dim_head=in_emb_dim // heads,
            dropout=0.,
            cat_dim=cat_dim,
            relative_emb=True,
            scale=32,
            relative_emb_dim=self.relative_emb_dim,
            min_freq=1/64
        )

        # ---------- self-attention layers (same as original) ----------
        if depth - 1 > 4:
            self.self_transformer = TransformerCat(
                in_emb_dim, depth - 1, heads, in_emb_dim, in_emb_dim,
                'galerkin', True, scale=[16, 8, 8] + [1] * (depth - 4),
                attention_init='orthogonal', cat_dim=cat_dim,
                relative_emb_dim=self.relative_emb_dim
            )
        else:
            self.self_transformer = TransformerCat(
                in_emb_dim, depth - 1, heads, in_emb_dim, in_emb_dim,
                'galerkin', True, scale=[16] * (depth - 2) + [1],
                attention_init='orthogonal', cat_dim=cat_dim,
                relative_emb_dim=self.relative_emb_dim
            )

        self.project_to_latent = nn.Sequential(
            nn.Linear(in_emb_dim, out_seq_emb_dim, bias=False))

    def forward(self,
                x,                # [bs, 5, 1000, 70]  wavefield
                source_position,  # [bs, 1, 5]          source position (already unsqueezed)
                receiver,         # [bs, 70]             receiver locations (1D vector)
                ):
        bs, n_source, time_length, n_receiver = x.shape  # bs, 5, 1000, 70

        # ---- 1. Wavefield: flatten + tokenizer → F_w [bs, 350, 100] ----
        x = x.permute(0, 1, 3, 2)       # [bs, 5, 70, 1000]
        x = x.flatten(1, 2)              # [bs, 350, 1000]

        x = self.convblock0(x)           # [bs, 512, 200]
        x = self.convblock1(x)           # [bs, 512, 100]
        x = self.convblock1_1(x)         # [bs, 512, 100]
        x = self.convblock2(x)           # [bs, 350, 100]  = F_w

        F_w = x  # [bs, 350, 100]

        # ---- 2. Receiver: repeat + MLP → F_r [bs, 350, 100] ----
        # receiver [bs, 70] → repeat 5 times → [bs, 350] → [bs, 350, 1]
        r = receiver.repeat(1, n_source)           # [bs, 350]
        r = r.unsqueeze(-1)                         # [bs, 350, 1]
        r = self.receiver_mlp(r)                    # [bs, 350, 100]  = F_r

        F_r = r  # [bs, 350, 100]

        # ---- 3. Sum: F_wr = F_w + F_r ----
        F_wr = F_w + F_r  # [bs, 350, 100]

        # ---- 4. Cross-attention: Q from source pos, KV from F_wr ----
        cross_attn_output = self.cross_attention(
            pos=source_position,     # Q: [bs, 1, 5]  source position
            z=F_wr,                  # KV: [bs, 350, 100]  wavefield + receiver features
            x_pos=source_position,   # Q RoPE position
            z_pos=source_position    # K RoPE position
        )

        # ---- 5. Residual connection + self-attention ----
        x = F_wr + cross_attn_output  # [bs, 350, 100]

        x = self.self_transformer.forward(x, source_position)
        x = self.project_to_latent(x)
        x = x.reshape(bs, 5, 70, self.out_seq_emb_dim)
        return x


class OFormerIvn_loc_receiver_kv(nn.Module):
    """
    将 receiver 信息融入 KV 的版本：
      - 波场 [bs,5,1000,70] → flatten [bs,350,1000] → tokenizer → F_w [bs,350,100]
      - receiver [bs,70] → repeat(1,5) → [bs,350,1] → MLP → F_r [bs,350,100]
      - F_wr = F_w + F_r → 生成 K = W_k @ F_wr, V = W_v @ F_wr
      - Q = W_q @ Xs  (Xs: [bs,1,5] 震源位置)
    """
    def __init__(self, **kwargs):
        super(OFormerIvn_loc_receiver_kv, self).__init__()
        self.encoder = Encoder2D_CrossAttn_receiver_kv(
            in_emb_dim=100,
            out_seq_emb_dim=70,
            heads=8,
            depth=4,
            cat_dim=5,
            receiver_dim=70,
        )
        self.decoder = InversionNet(
            last_kernel_size=[5, 6], last_stride=[4, 9], last_padding=1
        )

    def forward(self, x, source_position, receiver):
        """
        Args:
            x:               [bs, 5, 1000, 70]  wavefield data
            source_position: [bs, 5]              source position (will be unsqueezed to [bs,1,5])
            receiver:        [bs, 70]             receiver locations
        """
        source_position = source_position.unsqueeze(1)  # [bs, 1, 5]

        x = self.encoder(x, source_position, receiver)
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
        #print("in model!")
        #print(f'input_pos1:{input_pos1.shape}\tinput_pos2:{input_pos2.shape}')
        input_pos = torch.cat((input_pos1,input_pos2), 1)
        #print(f'input_pos:{input_pos.shape}')
        input_pos = input_pos.unsqueeze(1)
        #print(f'final:{x.shape},{input_pos.shape}')
        #x = x.permute(0, 1, 3, 2) # [-1, 5, 70, 1000]
        #x = x.flatten(1,2)  # [-1, 350, 1000]
        x = self.encoder(x, input_pos)
        x = self.decoder(x)
        return x  
    
class OFormerIvn_loc_xz_marmousi(nn.Module):  
    def __init__(self, **kwargs): 
        super(OFormerIvn_loc_xz_marmousi, self).__init__()
        self.encoder= Encoder2D_CrossAttn_marmousi(
            in_emb_dim = 100,
            out_seq_emb_dim = 256, 
            heads = 8,
            depth = 6,
            cat_dim = 20,
        )  
        # 4,12 --> 5,6 stride = 4
        self.decoder = InversionNet_marmousi(last_kernel_size = [5,6], last_stride = [4,9], last_padding = 1 )
        
    def forward(self, x, input_pos1, input_pos2):
        #x:(bs, 10, 1000, 256)   pos_x: (bs, 10)      pos_z:(bs, 10)
        input_pos = torch.cat((input_pos1,input_pos2), 1) # (bs, 20)
        input_pos = input_pos.unsqueeze(1) # (bs, 1, 20)

        x = self.encoder(x, input_pos)
        x = self.decoder(x)
        return x  

class OFormerIvn_loc_5_attention(nn.Module):  
    def __init__(self, **kwargs): 
        super(OFormerIvn_loc_5_attention,self).__init__()
        self.encoder = Encoder2D_CrossAttn(
            in_emb_dim = 100,
            out_seq_emb_dim = 70, 
            heads = 8,
            depth = 5,
            cat_dim = 5,
        )  
        # 4,12 --> 5,6 stride = 4
        self.decoder = InversionNet(last_kernel_size = [5,6], last_stride = [4,9], last_padding = 1 )
        
    def forward(self, x, input_pos):
        #print("in model!")
        input_pos = input_pos.unsqueeze(1)
        #print(f'final:{x.shape},{input_pos.shape}')
        #x = x.permute(0, 1, 3, 2) # [-1, 5, 70, 1000]
        #x = x.flatten(1,2)  # [-1, 350, 1000]
        
        x = self.encoder(x, input_pos)
        x = self.decoder(x)
        return x  

class OFormerIvn_loc_3_attention(nn.Module):  
    def __init__(self, **kwargs): 
        super(OFormerIvn_loc_3_attention,self).__init__()
        self.encoder = Encoder2D_CrossAttn(
            in_emb_dim = 100,
            out_seq_emb_dim = 70, 
            heads = 8,
            depth = 3,
            cat_dim = 5,
        )  
        # 4,12 --> 5,6 stride = 4
        self.decoder = InversionNet(last_kernel_size = [5,6], last_stride = [4,9], last_padding = 1 )
        
    def forward(self, x, input_pos):
        #print("in model!")
        input_pos = input_pos.unsqueeze(1)
        #print(f'final:{x.shape},{input_pos.shape}')
        #x = x.permute(0, 1, 3, 2) # [-1, 5, 70, 1000]
        #x = x.flatten(1,2)  # [-1, 350, 1000]
        
        x = self.encoder(x, input_pos)
        x = self.decoder(x)
        return x  

class Smooth_Net(nn.Module):
    def __init__(self, layer_sizes):
        super(Smooth_Net, self).__init__()
        self.Wz = nn.ModuleList()
        for i in range(len(layer_sizes) - 1):
            m = nn.Linear(layer_sizes[i], layer_sizes[i + 1])
            nn.init.xavier_normal_(m.weight, gain=1)
            nn.init.constant_(m.bias, 0.)
            self.Wz.append(m)
    def forward(self, x):
        device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")
        H = torch.tensor(x,dtype=torch.float32).to(device)
        for linear in self.Wz[0:-1]:
            H = torch.relu(linear(H))
        H = self.Wz[-1](H)
        return H

class OFormerIvn_loc_no_attention(nn.Module):  
    def __init__(self, **kwargs): 
        super(OFormerIvn_loc_no_attention,self).__init__()
        
        layer_sizes_b = [1000, 512, 256, 128, 70]
        self.encoder = Smooth_Net(layer_sizes_b)
        self.decoder = InversionNet(last_kernel_size = [5,6], last_stride = [4,9], last_padding = 1 )
        
    def forward(self, x, input_pos):
        #print("in model!")
        input_pos = input_pos.unsqueeze(2).unsqueeze(3) # input_pos:(5,1) x:(bs,5,1000,70)
        x = x.permute(0,1,3,2)
        x = self.encoder(x)
        bs,_,_,_ = x.shape
        #print(f'bs:{bs},input:{input_pos.shape}')
        # 将 B 调整为 (1,5,1,1) 并扩展
        input_pos_expanded = input_pos.expand(bs, 5, 70, 70)  # 现在形状 (bs,5,70,70)

        # 沿通道维拼接 (dim=1)
        x = x + input_pos_expanded
        #print(x.shape)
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
        #print("in model!")
        input_pos = input_pos.unsqueeze(1)
        #print(f'final:{x.shape},{input_pos.shape}')
        #x = x.permute(0, 1, 3, 2) # [-1, 5, 70, 1000]
        #x = x.flatten(1,2)  # [-1, 350, 1000]

        x = self.encoder(x, input_pos)
        x = self.decoder(x)
        return x


class OFormerIvn_loc_concat_SR(nn.Module):
    """拼接 source + receiver → 单一 Q 的模型"""
    def __init__(self, **kwargs):
        super(OFormerIvn_loc_concat_SR, self).__init__()
        self.encoder = Encoder2D_CrossAttn_concat_SR(
            in_emb_dim=100,
            out_seq_emb_dim=70,
            heads=8,
            depth=4,
            cat_dim_source=5,
            cat_dim_receiver=70,
        )
        self.decoder = InversionNet(last_kernel_size=[5, 6], last_stride=[4, 9], last_padding=1)

    def forward(self, x, source_position, receiver_pos):
        source_position = source_position.unsqueeze(1)
        receiver_pos = receiver_pos.unsqueeze(1)

        x = self.encoder(x, source_position, receiver_pos)
        x = self.decoder(x)
        return x


class OFormerIvn_loc_grid(nn.Module):
    """source × receiver 网格作为 Query 的模型

    与 train_L1.py 完全兼容，输入格式与其他模型一致：
        source_position: [b, 5]  → 5个源，每个1个坐标值
        receiver_pos:    [b, 70] → 70个接收器，每个1个坐标值
    模型内部自动 unsqueeze(-1) 添加特征维度。
    """
    def __init__(self, **kwargs):
        super(OFormerIvn_loc_grid, self).__init__()
        self.encoder = Encoder2D_CrossAttn_grid(
            in_emb_dim=100,
            out_seq_emb_dim=70,
            heads=8,
            depth=4,
            cat_dim_source=2,     # 单坐标复制为 (x, x) 以配合 2D RoPE
            cat_dim_receiver=2,
        )
        self.decoder = InversionNet(last_kernel_size=[5, 6], last_stride=[4, 9], last_padding=1)

    def forward(self, x, source_position, receiver_pos):
        # train_L1.py 传入: [b, 5] 和 [b, 70]
        # 添加特征维度 + 复制坐标以支持 2D RoPE
        # source: [b, 5] → [b, 5, 1] → [b, 5, 2]  (x → [x, x])
        # receiver: [b, 70] → [b, 70, 1] → [b, 70, 2]
        source_position = source_position.unsqueeze(-1).repeat(1, 1, 2)
        receiver_pos = receiver_pos.unsqueeze(-1).repeat(1, 1, 2)

        x = self.encoder(x, source_position, receiver_pos)
        x = self.decoder(x)
        return x


# =============================================================================
#  工具模块：Fourier 坐标编码器
# =============================================================================

class FourierEncoder1D(nn.Module):
    """将 1D 标量坐标编码为 Fourier 特征 + MLP 映射"""
    def __init__(self, out_dim=100, n_freqs=32, scale=1.0):
        super().__init__()
        self.n_freqs = n_freqs
        self.B = nn.Parameter(torch.randn(1, n_freqs) * scale, requires_grad=False)
        self.mlp = nn.Sequential(
            nn.Linear(2 * n_freqs, out_dim),
            nn.GELU(),
            nn.Linear(out_dim, out_dim),
        )

    def forward(self, x):
        # x: [..., 1]  标量坐标
        x = x @ self.B                              # [..., n_freqs]
        x = torch.cat([x.sin(), x.cos()], dim=-1)   # [..., 2*n_freqs]
        return self.mlp(x)                           # [..., out_dim]


# =============================================================================
#  方案 4+1：Grid Q + Receiver-enriched KV（Fourier 编码）
# =============================================================================

class CrossLinearAttentionGridRecKV(nn.Module):
    """
    融合 Grid Q 和 Receiver KV 的交叉注意力：

    Q:  source × receiver 笛卡尔网格 → 350 个 token，2D RoPE
    KV: F_w + F_r，F_r 来自 Fourier(receiver_coords)

    每个 (source_i, receiver_j) token 的 Q 和 K/V 都携带精确的空间身份。
    """
    def __init__(self,
                 dim,
                 attn_type,
                 heads,
                 dim_head,
                 dropout=0.,
                 cat_dim_source=2,
                 n_freqs=32,
                 scale=32,
                 min_freq=1/64,
                 ):
        super().__init__()
        inner_dim = dim_head * heads
        self.inner_dim = inner_dim
        self.heads = heads
        self.dim_head = dim_head
        self.attn_type = attn_type
        self.dim = dim

        # ---- Grid Q ----
        self.to_q_source = nn.Linear(cat_dim_source, inner_dim, bias=False)
        self.to_q_receiver = nn.Linear(dim, inner_dim, bias=False)  # Fourier→Q空间
        self.to_q_merge = nn.Linear(inner_dim * 2, inner_dim, bias=False)

        # ---- Receiver KV ----
        self.fourier_encoder = FourierEncoder1D(out_dim=dim, n_freqs=n_freqs, scale=scale)
        self.to_r_kv = nn.Linear(dim, dim, bias=False)  # Fourier→波场空间

        # ---- K/V 投影 ----
        self.to_kv = nn.Linear(dim, inner_dim * 2, bias=False)

        # ---- Norms ----
        if attn_type == 'galerkin':
            self.k_norm = nn.InstanceNorm1d(dim_head)
            self.v_norm = nn.InstanceNorm1d(dim_head)
        elif attn_type == 'fourier':
            self.q_norm = nn.InstanceNorm1d(dim_head)
            self.k_norm = nn.InstanceNorm1d(dim_head)

        self.to_out = nn.Sequential(
            nn.Linear(inner_dim, dim),
            nn.Dropout(dropout)
        )

        self.relative_emb = True
        self.relative_emb_dim = 2
        self.emb_module = RotaryEmbedding(
            dim_head // 2, min_freq=min_freq, scale=scale
        )

    def norm_wrt_domain(self, x, norm_fn):
        b = x.shape[0]
        return rearrange(
            norm_fn(rearrange(x, 'b h n d -> (b h) n d')),
            '(b h) n d -> b h n d', b=b
        )

    def forward(self, z, source_pos, receiver_raw, z_pos=None):
        """
        Args:
            z:             [b, n2, dim]  wavefield 特征 (n2 = ns * nr)
            source_pos:    [b, ns, d_s]  源位置坐标
            receiver_raw:  [b, nr]       接收器坐标（标量）
            z_pos:         不使用（内部生成 K RoPE）
        Returns:
            out: [b, n2, dim]
        """
        b, ns, _ = source_pos.shape
        nr = receiver_raw.shape[1]
        n2 = z.shape[1]  # ns * nr
        d_half = self.dim_head // 2

        # ---- 1. Fourier 编码接收器 ----
        r_fourier = self.fourier_encoder(receiver_raw.unsqueeze(-1))  # [b, nr, dim]

        # ---- 2. Grid Q ----
        q_s = self.to_q_source(source_pos)              # [b, ns, inner_dim]
        q_r = self.to_q_receiver(r_fourier)             # [b, nr, inner_dim]
        # 笛卡尔积
        q_s = q_s.unsqueeze(2).expand(-1, -1, nr, -1)  # [b, ns, nr, inner_dim]
        q_r = q_r.unsqueeze(1).expand(-1, ns, -1, -1)  # [b, ns, nr, inner_dim]
        q = torch.cat([q_s, q_r], dim=-1)               # [b, ns, nr, inner_dim*2]
        q = q.reshape(b, n2, -1)                         # [b, n2, inner_dim*2]
        q = self.to_q_merge(q)                           # [b, n2, inner_dim]
        q = rearrange(q, 'b n (h d) -> b h n d', h=self.heads)

        # ---- 3. Receiver-enriched KV ----
        r_kv = self.to_r_kv(r_fourier)                  # [b, nr, dim]
        r_kv = r_kv.unsqueeze(1).expand(-1, ns, -1, -1)  # [b, ns, nr, dim]
        r_kv = r_kv.reshape(b, n2, dim)                  # [b, n2, dim]
        z_enriched = z + r_kv                             # F_w + F_r

        kv = self.to_kv(z_enriched).chunk(2, dim=-1)
        k, v = map(lambda t: rearrange(t, 'b n (h d) -> b h n d', h=self.heads), kv)

        # ---- 4. 2D RoPE: Q & K 都要 source/receiver 双频率 ----
        # source 频率 → 扩展到网格
        s_x = self.emb_module.forward(source_pos[..., 0], z.device)  # [b, ns, d_half]
        s_y = self.emb_module.forward(source_pos[..., 1], z.device)  # [b, ns, d_half]
        s_x = s_x.unsqueeze(2).expand(-1, -1, nr, -1).reshape(b, n2, d_half)
        s_y = s_y.unsqueeze(2).expand(-1, -1, nr, -1).reshape(b, n2, d_half)
        s_x = repeat(s_x, 'b n d -> b h n d', h=self.heads)
        s_y = repeat(s_y, 'b n d -> b h n d', h=self.heads)

        # receiver 频率 → 扩展到网格
        r_freqs_x = self.emb_module.forward(receiver_raw, z.device)       # [b, nr, d_half]
        r_freqs_y = self.emb_module.forward(receiver_raw, z.device)       # [b, nr, d_half]
        r_freqs_x = r_freqs_x.unsqueeze(1).expand(-1, ns, -1, -1).reshape(b, n2, d_half)
        r_freqs_y = r_freqs_y.unsqueeze(1).expand(-1, ns, -1, -1).reshape(b, n2, d_half)
        r_freqs_x = repeat(r_freqs_x, 'b n d -> b h n d', h=self.heads)
        r_freqs_y = repeat(r_freqs_y, 'b n d -> b h n d', h=self.heads)

        # Q RoPE: 前半用 source，后半用 receiver
        q_x, q_y = q[..., :d_half], q[..., d_half:]
        q_x = apply_rotary_pos_emb(q_x, s_x)
        q_y = apply_rotary_pos_emb(q_y, r_freqs_x)
        q = torch.cat([q_x, q_y], dim=-1)

        # K RoPE: 前半用 source，后半用 receiver
        k_x, k_y = k[..., :d_half], k[..., d_half:]
        k_x = apply_rotary_pos_emb(k_x, s_x)
        k_y = apply_rotary_pos_emb(k_y, r_freqs_x)
        k = torch.cat([k_x, k_y], dim=-1)

        # ---- 5. Galerkin 归一化 ----
        if self.attn_type == 'galerkin':
            k = self.norm_wrt_domain(k, self.k_norm)
            v = self.norm_wrt_domain(v, self.v_norm)
        else:
            q = self.norm_wrt_domain(q, self.q_norm)
            k = self.norm_wrt_domain(k, self.k_norm)

        # ---- 6. 线性注意力 ----
        dots = torch.matmul(k.transpose(-1, -2), v)     # [b, h, d_h, d_h]
        out = torch.matmul(q, dots) * (1. / n2)          # [b, h, n2, d_h]
        out = rearrange(out, 'b h n d -> b n (h d)')     # [b, n2, inner_dim]
        out = self.to_out(out)                           # [b, n2, dim]

        return out


class Encoder2D_CrossAttn_grid_rec_kv(nn.Module):
    """Grid Q + Receiver-enriched KV 的 Encoder"""
    def __init__(self, in_emb_dim, out_seq_emb_dim, heads, depth,
                 cat_dim_source=2, n_freqs=32):
        super().__init__()
        self.out_seq_emb_dim = out_seq_emb_dim
        self.convblock0 = ConvBlock1D(350, 512, kernel_size=(10,), stride=(5,), padding=(3,))
        self.convblock1 = ConvBlock1D(512, 512, kernel_size=(3,), stride=(2,), padding=(1,))
        self.convblock1_1 = ConvBlock1D(512, 512, kernel_size=(3,), stride=(1,), padding=(1,))
        self.convblock2 = ConvBlock1D(512, 350, kernel_size=(3,), stride=(1,), padding=(1,))

        self.to_embedding = nn.Sequential(nn.Linear(100, in_emb_dim, bias=False),)

        dim_head = in_emb_dim // heads

        self.heads = heads
        self.dim_head = dim_head

        self.cross_attention = CrossLinearAttentionGridRecKV(
            dim=in_emb_dim,
            attn_type='galerkin',
            heads=heads,
            dim_head=dim_head,
            dropout=0.,
            cat_dim_source=cat_dim_source,
            n_freqs=n_freqs,
            scale=32,
            min_freq=1/64
        )

        self.relative_emb_dim = 2
        if depth - 1 > 4:
            self.self_transformer = TransformerCat(in_emb_dim, depth-1, heads, in_emb_dim, in_emb_dim,
                                                   'galerkin', True, scale=[16, 8, 8] + [1] * (depth - 4),
                                                   attention_init='orthogonal', cat_dim=cat_dim_source,
                                                   relative_emb_dim=2)
        else:
            self.self_transformer = TransformerCat(in_emb_dim, depth-1, heads, in_emb_dim, in_emb_dim,
                                                   'galerkin', True, scale=[16] * (depth-2) + [1],
                                                   attention_init='orthogonal', cat_dim=cat_dim_source,
                                                   relative_emb_dim=2)

        self.project_to_latent = nn.Sequential(
            nn.Linear(in_emb_dim, out_seq_emb_dim, bias=False))

    def forward(self, x, source_position, receiver):
        """
        Args:
            x:               [b, ns, T, nr]  wavefield
            source_position: [b, ns, d_s]    源坐标
            receiver:        [b, nr]          接收器坐标（标量）
        """
        bs, ns, time_length, nr = x.shape
        x = x.permute(0, 1, 3, 2)
        x = x.flatten(1, 2)

        x = self.convblock0(x)
        x = self.convblock1(x)
        x = self.convblock1_1(x)
        x = self.convblock2(x)             # [b, n2, 100]

        # Grid Q + Receiver KV 交叉注意力
        out = self.cross_attention(
            z=x,
            source_pos=source_position,
            receiver_raw=receiver,
        )
        x = x + out                        # [b, n2, 100] 逐 token 独立

        # 自注意力：grid position 从 source 扩展
        grid_pos = source_position.unsqueeze(2).expand(-1, -1, nr, -1)
        grid_pos = grid_pos.reshape(bs, ns * nr, -1)

        x = self.self_transformer.forward(x, grid_pos)
        x = self.project_to_latent(x)
        x = x.reshape(bs, ns, nr, self.out_seq_emb_dim)
        return x


class OFormerIvn_loc_grid_rec_kv(nn.Module):
    """Grid Q + Receiver-enriched KV (Fourier) 模型

    输入格式与 train_L1.py 兼容：
        source_position: [b, 5]  → 模型内 reshape 为 [b, 5, 2]
        receiver:        [b, 70] → 标量坐标
    """
    def __init__(self, **kwargs):
        super(OFormerIvn_loc_grid_rec_kv, self).__init__()
        self.encoder = Encoder2D_CrossAttn_grid_rec_kv(
            in_emb_dim=100,
            out_seq_emb_dim=70,
            heads=8,
            depth=4,
            cat_dim_source=2,
            n_freqs=32,
        )
        self.decoder = InversionNet(last_kernel_size=[5, 6], last_stride=[4, 9], last_padding=1)

    def forward(self, x, source_position, receiver):
        # train_L1.py 传入: source [b,5], receiver [b,70]
        # 转换: source [b,5] → [b,5,2]（单坐标复制为 [x,x] 以配合 2D RoPE）
        source_position = source_position.unsqueeze(-1).repeat(1, 1, 2)

        x = self.encoder(x, source_position, receiver)
        x = self.decoder(x)
        return x


# =============================================================================
#  方案 1：Receiver KV + Fourier Encoding（不带 Grid）
# =============================================================================

class Encoder2D_CrossAttn_rec_kv_fourier(nn.Module):
    """
    在 receiver-KV 基础上将 MLP(1→64→100) 替换为 Fourier 编码。

    Pipeline:
      wavefield → Conv1D tokenizer → F_w [b, 350, 100]
      receiver  → FourierEncoder → F_r [b, 70, 100] → repeat(1,5) → [b, 350, 100]
      F_wr = F_w + F_r → K, V
      Q from source position [b, 1, 5]
    """
    def __init__(self, in_emb_dim, out_seq_emb_dim, heads, depth,
                 cat_dim=5, n_freqs=32):
        super().__init__()
        self.out_seq_emb_dim = out_seq_emb_dim

        self.convblock0 = ConvBlock1D(350, 512, kernel_size=(10,), stride=(5,), padding=(3,))
        self.convblock1 = ConvBlock1D(512, 512, kernel_size=(3,), stride=(2,), padding=(1,))
        self.convblock1_1 = ConvBlock1D(512, 512, kernel_size=(3,), stride=(1,), padding=(1,))
        self.convblock2 = ConvBlock1D(512, 350, kernel_size=(3,), stride=(1,), padding=(1,))

        self.to_embedding = nn.Sequential(nn.Linear(100, in_emb_dim, bias=False),)

        # Fourier 接收器编码器
        self.fourier_encoder = FourierEncoder1D(out_dim=100, n_freqs=n_freqs, scale=1.0)

        if cat_dim > 1:
            self.relative_emb_dim = 2
        else:
            self.relative_emb_dim = 1

        self.cross_attention = CrossLinearAttention(
            dim=in_emb_dim,
            attn_type='galerkin',
            heads=heads,
            dim_head=in_emb_dim // heads,
            dropout=0.,
            cat_dim=cat_dim,
            relative_emb=True,
            scale=32,
            relative_emb_dim=self.relative_emb_dim,
            min_freq=1/64
        )

        if depth - 1 > 4:
            self.self_transformer = TransformerCat(
                in_emb_dim, depth - 1, heads, in_emb_dim, in_emb_dim,
                'galerkin', True, scale=[16, 8, 8] + [1] * (depth - 4),
                attention_init='orthogonal', cat_dim=cat_dim,
                relative_emb_dim=self.relative_emb_dim
            )
        else:
            self.self_transformer = TransformerCat(
                in_emb_dim, depth - 1, heads, in_emb_dim, in_emb_dim,
                'galerkin', True, scale=[16] * (depth - 2) + [1],
                attention_init='orthogonal', cat_dim=cat_dim,
                relative_emb_dim=self.relative_emb_dim
            )

        self.project_to_latent = nn.Sequential(
            nn.Linear(in_emb_dim, out_seq_emb_dim, bias=False))

    def forward(self, x, source_position, receiver):
        bs, n_source, time_length, n_receiver = x.shape

        # ---- Wavefield tokenizer ----
        x = x.permute(0, 1, 3, 2)
        x = x.flatten(1, 2)
        x = self.convblock0(x)
        x = self.convblock1(x)
        x = self.convblock1_1(x)
        x = self.convblock2(x)  # F_w [b, 350, 100]

        F_w = x

        # ---- Receiver: Fourier encode + expand ----
        r = self.fourier_encoder(receiver.unsqueeze(-1))  # [b, 70, 100]
        r = r.repeat(1, n_source, 1)                      # [b, 350, 100]
        F_r = r

        # ---- Fuse ----
        F_wr = F_w + F_r

        # ---- Cross-attention ----
        cross_attn_output = self.cross_attention(
            pos=source_position,
            z=F_wr,
            x_pos=source_position,
            z_pos=source_position
        )

        x = F_wr + cross_attn_output
        x = self.self_transformer.forward(x, source_position)
        x = self.project_to_latent(x)
        x = x.reshape(bs, 5, 70, self.out_seq_emb_dim)
        return x


class OFormerIvn_loc_rec_kv_fourier(nn.Module):
    """Receiver KV + Fourier Encoding 模型（不带 Grid）

    输入格式与原有 receiver_kv 一致：
        source_position: [b, 5]  → unsqueeze(1) → [b, 1, 5]
        receiver:        [b, 70]
    """
    def __init__(self, **kwargs):
        super(OFormerIvn_loc_rec_kv_fourier, self).__init__()
        self.encoder = Encoder2D_CrossAttn_rec_kv_fourier(
            in_emb_dim=100,
            out_seq_emb_dim=70,
            heads=8,
            depth=4,
            cat_dim=5,
            n_freqs=32,
        )
        self.decoder = InversionNet(last_kernel_size=[5, 6], last_stride=[4, 9], last_padding=1)

    def forward(self, x, source_position, receiver):
        source_position = source_position.unsqueeze(1)  # [b, 5] → [b, 1, 5]
        x = self.encoder(x, source_position, receiver)
        x = self.decoder(x)
        return x


# =============================================================================
#  方案：Global Gated Addition（Receiver KV + Fourier Encoding 门控变体）
# =============================================================================
#  与原版 Encoder2D_CrossAttn_rec_kv_fourier / OFormerIvn_loc_rec_kv_fourier
#  唯一差异：F_wr = F_w + alpha * F_r，alpha 为全局可学习标量（初始 1.0）。
#  其余所有组件保持原样。

class Encoder2D_CrossAttn_rec_kv_fourier_gated(nn.Module):
    """
    Global Gated Addition 变体：

      原版：F_wr = F_w + F_r
      本版：F_wr = F_w + alpha * F_r     （alpha: nn.Parameter，初始化为 1.0）

    alpha 初始为 1.0，故模型初始状态与原版 F_w + F_r 完全一致；
    训练中 alpha 可被梯度更新，用来学习 Receiver 信息注入波场特征的全局强度。

    未改动项（与原版逐行一致）：
      - wavefield tokenizer（convblock0/1/1_1/2）
      - Receiver FourierEncoder1D
      - Receiver repeat 逻辑（[b,70,100] -> [b,350,100]）
      - source -> Q 路径（source_position 直接作为 pos 传入 cross_attention）
      - CrossLinearAttention
      - self_transformer
      - project_to_latent
    """
    def __init__(self, in_emb_dim, out_seq_emb_dim, heads, depth,
                 cat_dim=5, n_freqs=32):
        super().__init__()
        self.out_seq_emb_dim = out_seq_emb_dim

        self.convblock0 = ConvBlock1D(350, 512, kernel_size=(10,), stride=(5,), padding=(3,))
        self.convblock1 = ConvBlock1D(512, 512, kernel_size=(3,), stride=(2,), padding=(1,))
        self.convblock1_1 = ConvBlock1D(512, 512, kernel_size=(3,), stride=(1,), padding=(1,))
        self.convblock2 = ConvBlock1D(512, 350, kernel_size=(3,), stride=(1,), padding=(1,))

        self.to_embedding = nn.Sequential(nn.Linear(100, in_emb_dim, bias=False),)

        # Fourier 接收器编码器
        self.fourier_encoder = FourierEncoder1D(out_dim=100, n_freqs=n_freqs, scale=1.0)

        # ---- Global gated addition ----
        # alpha 为可学习标量，初始化为 1.0，使模型初始状态与原始 F_w + F_r 完全一致
        self.alpha = nn.Parameter(torch.tensor(1.0))

        if cat_dim > 1:
            self.relative_emb_dim = 2
        else:
            self.relative_emb_dim = 1

        self.cross_attention = CrossLinearAttention(
            dim=in_emb_dim,
            attn_type='galerkin',
            heads=heads,
            dim_head=in_emb_dim // heads,
            dropout=0.,
            cat_dim=cat_dim,
            relative_emb=True,
            scale=32,
            relative_emb_dim=self.relative_emb_dim,
            min_freq=1/64
        )

        if depth - 1 > 4:
            self.self_transformer = TransformerCat(
                in_emb_dim, depth - 1, heads, in_emb_dim, in_emb_dim,
                'galerkin', True, scale=[16, 8, 8] + [1] * (depth - 4),
                attention_init='orthogonal', cat_dim=cat_dim,
                relative_emb_dim=self.relative_emb_dim
            )
        else:
            self.self_transformer = TransformerCat(
                in_emb_dim, depth - 1, heads, in_emb_dim, in_emb_dim,
                'galerkin', True, scale=[16] * (depth - 2) + [1],
                attention_init='orthogonal', cat_dim=cat_dim,
                relative_emb_dim=self.relative_emb_dim
            )

        self.project_to_latent = nn.Sequential(
            nn.Linear(in_emb_dim, out_seq_emb_dim, bias=False))

    def forward(self, x, source_position, receiver):
        bs, n_source, time_length, n_receiver = x.shape

        # ---- Wavefield tokenizer ----
        x = x.permute(0, 1, 3, 2)
        x = x.flatten(1, 2)
        x = self.convblock0(x)
        x = self.convblock1(x)
        x = self.convblock1_1(x)
        x = self.convblock2(x)  # F_w [b, 350, 100]

        F_w = x

        # ---- Receiver: Fourier encode + expand ----
        r = self.fourier_encoder(receiver.unsqueeze(-1))  # [b, 70, 100]
        r = r.repeat(1, n_source, 1)                      # [b, 350, 100]
        F_r = r

        # ---- Global gated addition ----
        F_wr = F_w + self.alpha * F_r

        # ---- Cross-attention ----
        cross_attn_output = self.cross_attention(
            pos=source_position,
            z=F_wr,
            x_pos=source_position,
            z_pos=source_position
        )

        x = F_wr + cross_attn_output
        x = self.self_transformer.forward(x, source_position)
        x = self.project_to_latent(x)
        x = x.reshape(bs, 5, 70, self.out_seq_emb_dim)
        return x


class OFormerIvn_loc_rec_kv_fourier_gated(nn.Module):
    """Receiver KV + Fourier Encoding（Global Gated Addition 变体）

    输入格式与原始 OFormerIvn_loc_rec_kv_fourier 完全一致：
        source_position: [b, 5]  → unsqueeze(1) → [b, 1, 5]
        receiver:        [b, 70]
    """
    def __init__(self, **kwargs):
        super(OFormerIvn_loc_rec_kv_fourier_gated, self).__init__()
        self.encoder = Encoder2D_CrossAttn_rec_kv_fourier_gated(
            in_emb_dim=100,
            out_seq_emb_dim=70,
            heads=8,
            depth=4,
            cat_dim=5,
            n_freqs=32,
        )
        self.decoder = InversionNet(last_kernel_size=[5, 6], last_stride=[4, 9], last_padding=1)

    def forward(self, x, source_position, receiver):
        source_position = source_position.unsqueeze(1)  # [b, 5] → [b, 1, 5]
        x = self.encoder(x, source_position, receiver)
        x = self.decoder(x)
        return x


# =============================================================================
#  方案：Channel-wise Receiver Scaling
# =============================================================================
#  与原版唯一差异：F_wr = F_w + alpha ⊙ F_r，alpha ∈ R^100 为逐通道可学习门控。
#  其余所有组件保持原样。

class Encoder2D_CrossAttn_rec_kv_fourier_channel_scale(nn.Module):
    """
    Channel-wise Receiver Scaling 变体：

      原版：F_wr = F_w + F_r
      本版：F_wr = F_w + alpha ⊙ F_r    （alpha: nn.Parameter ∈ R^100，初始全 1）

    alpha 初始为全 1，故初始状态与原版 F_w + F_r 严格等价；
    训练中每个 feature channel 拥有独立的缩放系数，
    用于验证：不同 feature channel 是否需要不同强度的 receiver conditioning。

    未改动项（与原版逐行一致）：
      - wavefield tokenizer（convblock0/1/1_1/2）
      - Receiver FourierEncoder1D
      - Receiver repeat 逻辑（[b,70,100] -> [b,350,100]）
      - source -> Q 路径
      - CrossLinearAttention
      - self_transformer
      - project_to_latent
    """
    def __init__(self, in_emb_dim, out_seq_emb_dim, heads, depth,
                 cat_dim=5, n_freqs=32):
        super().__init__()
        self.out_seq_emb_dim = out_seq_emb_dim

        self.convblock0 = ConvBlock1D(350, 512, kernel_size=(10,), stride=(5,), padding=(3,))
        self.convblock1 = ConvBlock1D(512, 512, kernel_size=(3,), stride=(2,), padding=(1,))
        self.convblock1_1 = ConvBlock1D(512, 512, kernel_size=(3,), stride=(1,), padding=(1,))
        self.convblock2 = ConvBlock1D(512, 350, kernel_size=(3,), stride=(1,), padding=(1,))

        self.to_embedding = nn.Sequential(nn.Linear(100, in_emb_dim, bias=False),)

        # Fourier 接收器编码器
        self.fourier_encoder = FourierEncoder1D(out_dim=100, n_freqs=n_freqs, scale=1.0)

        # ---- Channel-wise receiver scaling ----
        # alpha ∈ R^in_emb_dim（=100），逐通道可学习缩放系数；初始全 1，与原版 F_w + F_r 严格等价
        self.alpha = nn.Parameter(torch.ones(in_emb_dim))

        if cat_dim > 1:
            self.relative_emb_dim = 2
        else:
            self.relative_emb_dim = 1

        self.cross_attention = CrossLinearAttention(
            dim=in_emb_dim,
            attn_type='galerkin',
            heads=heads,
            dim_head=in_emb_dim // heads,
            dropout=0.,
            cat_dim=cat_dim,
            relative_emb=True,
            scale=32,
            relative_emb_dim=self.relative_emb_dim,
            min_freq=1/64
        )

        if depth - 1 > 4:
            self.self_transformer = TransformerCat(
                in_emb_dim, depth - 1, heads, in_emb_dim, in_emb_dim,
                'galerkin', True, scale=[16, 8, 8] + [1] * (depth - 4),
                attention_init='orthogonal', cat_dim=cat_dim,
                relative_emb_dim=self.relative_emb_dim
            )
        else:
            self.self_transformer = TransformerCat(
                in_emb_dim, depth - 1, heads, in_emb_dim, in_emb_dim,
                'galerkin', True, scale=[16] * (depth - 2) + [1],
                attention_init='orthogonal', cat_dim=cat_dim,
                relative_emb_dim=self.relative_emb_dim
            )

        self.project_to_latent = nn.Sequential(
            nn.Linear(in_emb_dim, out_seq_emb_dim, bias=False))

    def forward(self, x, source_position, receiver):
        bs, n_source, time_length, n_receiver = x.shape

        # ---- Wavefield tokenizer ----
        x = x.permute(0, 1, 3, 2)
        x = x.flatten(1, 2)
        x = self.convblock0(x)
        x = self.convblock1(x)
        x = self.convblock1_1(x)
        x = self.convblock2(x)  # F_w [b, 350, 100]

        F_w = x

        # ---- Receiver: Fourier encode + expand ----
        r = self.fourier_encoder(receiver.unsqueeze(-1))  # [b, 70, 100]
        r = r.repeat(1, n_source, 1)                      # [b, 350, 100]
        F_r = r

        # ---- Channel-wise receiver scaling ----
        # alpha [100] -> [1, 1, 100]，广播到 [B, 350, 100]
        alpha = self.alpha.view(1, 1, -1)
        F_wr = F_w + alpha * F_r

        # ---- Cross-attention ----
        cross_attn_output = self.cross_attention(
            pos=source_position,
            z=F_wr,
            x_pos=source_position,
            z_pos=source_position
        )

        x = F_wr + cross_attn_output
        x = self.self_transformer.forward(x, source_position)
        x = self.project_to_latent(x)
        x = x.reshape(bs, 5, 70, self.out_seq_emb_dim)
        return x


class OFormerIvn_loc_rec_kv_fourier_channel_scale(nn.Module):
    """Receiver KV + Fourier Encoding（Channel-wise Receiver Scaling 变体）

    输入格式与原始 OFormerIvn_loc_rec_kv_fourier 完全一致：
        source_position: [b, 5]  → unsqueeze(1) → [b, 1, 5]
        receiver:        [b, 70]
    """
    def __init__(self, **kwargs):
        super(OFormerIvn_loc_rec_kv_fourier_channel_scale, self).__init__()
        self.encoder = Encoder2D_CrossAttn_rec_kv_fourier_channel_scale(
            in_emb_dim=100,
            out_seq_emb_dim=70,
            heads=8,
            depth=4,
            cat_dim=5,
            n_freqs=32,
        )
        self.decoder = InversionNet(last_kernel_size=[5, 6], last_stride=[4, 9], last_padding=1)

    def forward(self, x, source_position, receiver):
        source_position = source_position.unsqueeze(1)  # [b, 5] → [b, 1, 5]
        x = self.encoder(x, source_position, receiver)
        x = self.decoder(x)
        return x


# =============================================================================
#  方案：Receiver-dependent Gated Fusion
# =============================================================================
#  与原版唯一差异：F_wr = F_w + g_r ⊙ F_r，其中
#      g_r = sigmoid(W_g(F_r))，W_g: Linear(100 -> 100)
#  gate 由 receiver 特征动态生成（非固定参数），逐 token 逐通道，取值 [0,1]。
#  其余所有组件保持原样。

class Encoder2D_CrossAttn_rec_kv_fourier_rec_dep_gate(nn.Module):
    """
    Receiver-dependent Gated Fusion 变体：

      原版：F_wr = F_w + F_r
      本版：g_r = sigmoid(W_g(F_r))，F_wr = F_w + g_r ⊙ F_r
            W_g: Linear(100 -> 100)

    g_r 由 receiver 特征 F_r 动态生成（不是固定参数），经过 sigmoid 限制在 [0,1]，
    表示"当前接收器特征注入波场的强度"，逐 token 逐通道可不同。

    注：因 sigmoid(W_g(·)) 初始输出接近 0.5（而非 1），本版初始前向
    与原版 F_w + F_r 不完全等价（约 F_w + 0.5·F_r）。如需初始近似等价，
    可将 gate_net.bias 初始化到较大正值（见代码注释）。

    未改动项（与原版逐行一致）：
      - wavefield tokenizer（convblock0/1/1_1/2）
      - Receiver FourierEncoder1D
      - Receiver repeat 逻辑（[b,70,100] -> [b,350,100]）
      - source -> Q 路径
      - CrossLinearAttention
      - self_transformer
      - project_to_latent
    """
    def __init__(self, in_emb_dim, out_seq_emb_dim, heads, depth,
                 cat_dim=5, n_freqs=32):
        super().__init__()
        self.out_seq_emb_dim = out_seq_emb_dim

        self.convblock0 = ConvBlock1D(350, 512, kernel_size=(10,), stride=(5,), padding=(3,))
        self.convblock1 = ConvBlock1D(512, 512, kernel_size=(3,), stride=(2,), padding=(1,))
        self.convblock1_1 = ConvBlock1D(512, 512, kernel_size=(3,), stride=(1,), padding=(1,))
        self.convblock2 = ConvBlock1D(512, 350, kernel_size=(3,), stride=(1,), padding=(1,))

        self.to_embedding = nn.Sequential(nn.Linear(100, in_emb_dim, bias=False),)

        # Fourier 接收器编码器
        self.fourier_encoder = FourierEncoder1D(out_dim=100, n_freqs=n_freqs, scale=1.0)

        # ---- Receiver-dependent gated fusion ----
        # g_r = sigmoid(W_g(F_r))，W_g: Linear(100 -> 100)
        # gate 由 receiver 特征动态生成，逐 token 逐通道，取值 [0,1]
        self.gate_net = nn.Linear(100, 100)
        # 若希望初始 gate 接近 1（保持与原版 F_w + F_r 近似等价），可取消下行注释：
        # nn.init.constant_(self.gate_net.bias, 3.0)   # sigmoid(3) ≈ 0.95

        if cat_dim > 1:
            self.relative_emb_dim = 2
        else:
            self.relative_emb_dim = 1

        self.cross_attention = CrossLinearAttention(
            dim=in_emb_dim,
            attn_type='galerkin',
            heads=heads,
            dim_head=in_emb_dim // heads,
            dropout=0.,
            cat_dim=cat_dim,
            relative_emb=True,
            scale=32,
            relative_emb_dim=self.relative_emb_dim,
            min_freq=1/64
        )

        if depth - 1 > 4:
            self.self_transformer = TransformerCat(
                in_emb_dim, depth - 1, heads, in_emb_dim, in_emb_dim,
                'galerkin', True, scale=[16, 8, 8] + [1] * (depth - 4),
                attention_init='orthogonal', cat_dim=cat_dim,
                relative_emb_dim=self.relative_emb_dim
            )
        else:
            self.self_transformer = TransformerCat(
                in_emb_dim, depth - 1, heads, in_emb_dim, in_emb_dim,
                'galerkin', True, scale=[16] * (depth - 2) + [1],
                attention_init='orthogonal', cat_dim=cat_dim,
                relative_emb_dim=self.relative_emb_dim
            )

        self.project_to_latent = nn.Sequential(
            nn.Linear(in_emb_dim, out_seq_emb_dim, bias=False))

    def forward(self, x, source_position, receiver):
        bs, n_source, time_length, n_receiver = x.shape

        # ---- Wavefield tokenizer ----
        x = x.permute(0, 1, 3, 2)
        x = x.flatten(1, 2)
        x = self.convblock0(x)
        x = self.convblock1(x)
        x = self.convblock1_1(x)
        x = self.convblock2(x)  # F_w [b, 350, 100]

        F_w = x

        # ---- Receiver: Fourier encode + expand ----
        r = self.fourier_encoder(receiver.unsqueeze(-1))  # [b, 70, 100]
        r = r.repeat(1, n_source, 1)                      # [b, 350, 100]
        F_r = r

        # ---- Receiver-dependent gated fusion ----
        # g_r = sigmoid(W_g(F_r)) ∈ [0,1]，由 F_r 动态生成，逐 token 逐通道
        g_r = torch.sigmoid(self.gate_net(F_r))   # [B, 350, 100]
        F_wr = F_w + g_r * F_r                    # [B, 350, 100]

        # ---- Cross-attention ----
        cross_attn_output = self.cross_attention(
            pos=source_position,
            z=F_wr,
            x_pos=source_position,
            z_pos=source_position
        )

        x = F_wr + cross_attn_output
        x = self.self_transformer.forward(x, source_position)
        x = self.project_to_latent(x)
        x = x.reshape(bs, 5, 70, self.out_seq_emb_dim)
        return x


class OFormerIvn_loc_rec_kv_fourier_rec_dep_gate(nn.Module):
    """Receiver KV + Fourier Encoding（Receiver-dependent Gated Fusion 变体）

    输入格式与原始 OFormerIvn_loc_rec_kv_fourier 完全一致：
        source_position: [b, 5]  → unsqueeze(1) → [b, 1, 5]
        receiver:        [b, 70]
    """
    def __init__(self, **kwargs):
        super(OFormerIvn_loc_rec_kv_fourier_rec_dep_gate, self).__init__()
        self.encoder = Encoder2D_CrossAttn_rec_kv_fourier_rec_dep_gate(
            in_emb_dim=100,
            out_seq_emb_dim=70,
            heads=8,
            depth=4,
            cat_dim=5,
            n_freqs=32,
        )
        self.decoder = InversionNet(last_kernel_size=[5, 6], last_stride=[4, 9], last_padding=1)

    def forward(self, x, source_position, receiver):
        source_position = source_position.unsqueeze(1)  # [b, 5] → [b, 1, 5]
        x = self.encoder(x, source_position, receiver)
        x = self.decoder(x)
        return x


# =============================================================================
#  方案：DeepONet-style Query
#     Q 由 source_location 与 receiver_location 生成：
#       b = Linear_b(source_locs)   （branch）
#       t = Linear_t(receiver_locs) （trunk）
#       q = b ⊙ t                   （先线性层，再内积 → 单一 query token）
#     K, V 来自 wavefield（与最开始的 oformerIvn_loc 一致，不含 receiver）。
#     其余结构（tokenizer / 残差 / self_transformer / project / reshape / decoder）与 base 一致。
# =============================================================================

class CrossLinearAttentionDeeponetQ(nn.Module):
    """
    DeepONet-style Query 的交叉注意力。

    与 base CrossLinearAttention 的差异仅在 Q 的构造方式：
      base:  q = to_q(pos)                        # pos 为 source 位置 token [b,1,5]
      本版:  q = mean_ns(Linear_b(source_locs)) ⊙ mean_nr(Linear_t(receiver_locs))
                                                  # DeepONet：source/receiver 各过线性层，再内积

    K/V 侧与 base 完全一致（K, V 来自 wavefield z）。Q 输出仍为单一 query token，
    故 encoder 中 [b,1,100] 的残差广播行为与 base 完全一致。
    """
    def __init__(self,
                 dim,
                 attn_type,  # ['galerkin', 'fourier']
                 heads,
                 dim_head,
                 dropout=0.,
                 source_dim=1,
                 receiver_dim=1,
                 hidden_dim=128,
                 relative_emb=True,
                 scale=32,
                 relative_emb_dim=2,
                 min_freq=1/64,
                 ):
        super().__init__()
        inner_dim = dim_head * heads
        self.inner_dim = inner_dim
        self.attn_type = attn_type
        self.heads = heads
        self.dim_head = dim_head

        # ---- DeepONet-style Q ----
        # branch: 源位置编码（5 个源坐标 -> 每个映射到 inner_dim）
        self.branch_net = nn.Sequential(
            nn.Linear(source_dim, hidden_dim),
            nn.GELU(),
            nn.Linear(hidden_dim, inner_dim),
        )
        # trunk: 接收器位置编码（70 个接收器坐标 -> 每个映射到 inner_dim）
        self.trunk_net = nn.Sequential(
            nn.Linear(receiver_dim, hidden_dim),
            nn.GELU(),
            nn.Linear(hidden_dim, inner_dim),
        )

        # ---- K/V（同 base）----
        self.to_kv = nn.Linear(dim, inner_dim * 2, bias=False)

        if attn_type == 'galerkin':
            self.k_norm = nn.InstanceNorm1d(dim_head)
            self.v_norm = nn.InstanceNorm1d(dim_head)
        elif attn_type == 'fourier':
            self.q_norm = nn.InstanceNorm1d(dim_head)
            self.k_norm = nn.InstanceNorm1d(dim_head)
        else:
            raise Exception(f'Unknown attention type {attn_type}')

        self.to_out = nn.Sequential(
            nn.Linear(inner_dim, dim),
            nn.Dropout(dropout)
        )

        self.relative_emb = relative_emb
        self.relative_emb_dim = relative_emb_dim
        if relative_emb:
            self.emb_module = RotaryEmbedding(
                dim_head // relative_emb_dim, min_freq=min_freq, scale=scale
            )

    def norm_wrt_domain(self, x, norm_fn):
        b = x.shape[0]
        return rearrange(
            norm_fn(rearrange(x, 'b h n d -> (b h) n d')),
            '(b h) n d -> b h n d', b=b
        )

    def forward(self, z, source_pos, receiver_pos, x_pos=None, z_pos=None):
        """
        Args:
            z:            [b, n2, dim]   wavefield 特征 → K, V
            source_pos:   [b, ns, source_dim]   源位置坐标（ns 个源）
            receiver_pos: [b, nr, receiver_dim] 接收器位置坐标（nr 个接收器）
            x_pos:        [b, n1, pos_dim]  Q 的 RoPE 坐标（n1=1）
            z_pos:        [b, n2, pos_dim]  K 的 RoPE 坐标
        Returns:
            out: [b, 1, dim]
        """
        n2 = z.shape[1]

        # ---- DeepONet-style Q：先线性层，再内积 ----
        b = self.branch_net(source_pos)          # [b, ns, inner_dim]
        t = self.trunk_net(receiver_pos)         # [b, nr, inner_dim]
        b = b.mean(dim=1)                        # [b, inner_dim]  聚合所有源
        t = t.mean(dim=1)                        # [b, inner_dim]  聚合所有接收器
        q = b * t                                # [b, inner_dim]  逐维内积（Hadamard）
        q = q.unsqueeze(1)                       # [b, 1, inner_dim]  单一 query token
        q = rearrange(q, 'b n (h d) -> b h n d', h=self.heads)  # [b, h, 1, d_h]

        # ---- K, V（同 base，来自 wavefield）----
        kv = self.to_kv(z).chunk(2, dim=-1)
        k, v = map(lambda t: rearrange(t, 'b n (h d) -> b h n d', h=self.heads), kv)

        # ---- 归一化（同 base 顺序：先 norm 后 RoPE）----
        if self.attn_type == 'galerkin':
            k = self.norm_wrt_domain(k, self.k_norm)
            v = self.norm_wrt_domain(v, self.v_norm)
        else:  # fourier
            q = self.norm_wrt_domain(q, self.q_norm)
            k = self.norm_wrt_domain(k, self.k_norm)

        # ---- RoPE（同 base：Q 用 x_pos=source 坐标，K 用 z_pos）----
        if self.relative_emb:
            if self.relative_emb_dim == 2:
                x_freqs_x = self.emb_module.forward(x_pos[..., 0], z.device)
                x_freqs_y = self.emb_module.forward(x_pos[..., 1], z.device)
                x_freqs_x = repeat(x_freqs_x, 'b n d -> b h n d', h=q.shape[1])
                x_freqs_y = repeat(x_freqs_y, 'b n d -> b h n d', h=q.shape[1])

                z_freqs_x = self.emb_module.forward(z_pos[..., 0], z.device)
                z_freqs_y = self.emb_module.forward(z_pos[..., 1], z.device)
                z_freqs_x = repeat(z_freqs_x, 'b n d -> b h n d', h=q.shape[1])
                z_freqs_y = repeat(z_freqs_y, 'b n d -> b h n d', h=q.shape[1])

                q = apply_2d_rotary_pos_emb(q, x_freqs_x, x_freqs_y)
                k = apply_2d_rotary_pos_emb(k, z_freqs_x, z_freqs_y)
            elif self.relative_emb_dim == 1:
                x_freqs = self.emb_module.forward(x_pos[..., 0], z.device)
                x_freqs = repeat(x_freqs, 'b n d -> b h n d', h=q.shape[1])
                z_freqs = self.emb_module.forward(z_pos[..., 0], z.device)
                z_freqs = repeat(z_freqs, 'b n d -> b h n d', h=q.shape[1])
                q = apply_rotary_pos_emb(q, x_freqs)
                k = apply_rotary_pos_emb(k, z_freqs)
            else:
                raise Exception('Currently doesnt support relative embedding > 2 dimensions')

        # ---- 线性注意力（同 base）----
        dots = torch.matmul(k.transpose(-1, -2), v)
        out = torch.matmul(q, dots) * (1. / n2)
        out = rearrange(out, 'b h n d -> b n (h d)')
        out = self.to_out(out)
        return out


class Encoder2D_CrossAttn_deeponet_query(nn.Module):
    """
    DeepONet-style Query 的 Encoder（其余与最开始的 Encoder2D_CrossAttn 一致）：

      - wavefield tokenizer  → F_w [b, 350, 100]
      - Q = DeepONet(source_locs, receiver_locs)  （单一 query token）
      - K, V = F_w  （不含 receiver，与 base 一致）
      - 残差 x = F_w + cross_attn_output   （[b,1,100] 广播到 350 token）
      - self_transformer(x, source_position)
      - project_to_latent → reshape [b, 5, 70, 70]
    """
    def __init__(self, in_emb_dim, out_seq_emb_dim, heads, depth,
                 cat_dim=5, source_dim=1, receiver_dim=1, hidden_dim=128):
        super().__init__()
        self.out_seq_emb_dim = out_seq_emb_dim

        self.convblock0 = ConvBlock1D(350, 512, kernel_size=(10,), stride=(5,), padding=(3,))
        self.convblock1 = ConvBlock1D(512, 512, kernel_size=(3,), stride=(2,), padding=(1,))
        self.convblock1_1 = ConvBlock1D(512, 512, kernel_size=(3,), stride=(1,), padding=(1,))
        self.convblock2 = ConvBlock1D(512, 350, kernel_size=(3,), stride=(1,), padding=(1,))

        self.to_embedding = nn.Sequential(nn.Linear(100, in_emb_dim, bias=False),)

        if cat_dim > 1:
            self.relative_emb_dim = 2
        else:
            self.relative_emb_dim = 1

        # DeepONet-style Query 交叉注意力（K/V 侧与 base 完全一致）
        self.cross_attention = CrossLinearAttentionDeeponetQ(
            dim=in_emb_dim,
            attn_type='galerkin',
            heads=heads,
            dim_head=in_emb_dim // heads,
            dropout=0.,
            source_dim=source_dim,
            receiver_dim=receiver_dim,
            hidden_dim=hidden_dim,
            relative_emb=True,
            scale=32,
            relative_emb_dim=self.relative_emb_dim,
            min_freq=1/64
        )

        if depth - 1 > 4:
            self.self_transformer = TransformerCat(
                in_emb_dim, depth - 1, heads, in_emb_dim, in_emb_dim,
                'galerkin', True, scale=[16, 8, 8] + [1] * (depth - 4),
                attention_init='orthogonal', cat_dim=cat_dim,
                relative_emb_dim=self.relative_emb_dim
            )
        else:
            self.self_transformer = TransformerCat(
                in_emb_dim, depth - 1, heads, in_emb_dim, in_emb_dim,
                'galerkin', True, scale=[16] * (depth - 2) + [1],
                attention_init='orthogonal', cat_dim=cat_dim,
                relative_emb_dim=self.relative_emb_dim
            )

        self.project_to_latent = nn.Sequential(
            nn.Linear(in_emb_dim, out_seq_emb_dim, bias=False))

    def forward(self, x, source_position, receiver):
        bs, n_source, time_length, n_receiver = x.shape

        # ---- Wavefield tokenizer（与 base 一致）----
        x = x.permute(0, 1, 3, 2)
        x = x.flatten(1, 2)
        x = self.convblock0(x)
        x = self.convblock1(x)
        x = self.convblock1_1(x)
        x = self.convblock2(x)  # F_w [b, 350, 100]

        F_w = x

        # ---- 构造 source / receiver 坐标 ----
        # source_position [b, 5] -> [b, 5, 1]（5 个源坐标，branch 输入）
        src = source_position.unsqueeze(-1)     # [b, 5, 1]
        # receiver [b, 70] -> [b, 70, 1]（70 个接收器坐标，trunk 输入）
        rec = receiver.unsqueeze(-1)            # [b, 70, 1]
        # RoPE 坐标沿用 base：x_pos / z_pos 均为 source_position [b, 1, 5]
        x_pos = source_position.unsqueeze(1)    # [b, 1, 5]

        # ---- DeepONet-style Query 交叉注意力 ----
        cross_attn_output = self.cross_attention(
            z=F_w,
            source_pos=src,
            receiver_pos=rec,
            x_pos=x_pos,
            z_pos=x_pos,
        )  # [b, 1, 100]

        # ---- 残差（与 base 一致，[b,1,100] 广播到 350 token）----
        x = F_w + cross_attn_output

        # ---- 自注意力（与 base 一致）----
        x = self.self_transformer.forward(x, x_pos)
        x = self.project_to_latent(x)
        x = x.reshape(bs, 5, 70, self.out_seq_emb_dim)
        return x


class OFormerIvn_loc_deeponet_query(nn.Module):
    """
    DeepONet-style Query 模型：
      Q 由 source_location ⊙ receiver_location（先线性层再内积）生成，
      其余结构与最开始的 oformerIvn_loc 保持一致。

    输入：
        source_position: [b, 5]   5 个源坐标
        receiver:        [b, 70]  70 个接收器坐标
    """
    def __init__(self, **kwargs):
        super(OFormerIvn_loc_deeponet_query, self).__init__()
        self.encoder = Encoder2D_CrossAttn_deeponet_query(
            in_emb_dim=100,
            out_seq_emb_dim=70,
            heads=8,
            depth=4,
            cat_dim=5,
            source_dim=1,
            receiver_dim=1,
            hidden_dim=128,
        )
        self.decoder = InversionNet(last_kernel_size=[5, 6], last_stride=[4, 9], last_padding=1)

    def forward(self, x, source_position, receiver):
        x = self.encoder(x, source_position, receiver)
        x = self.decoder(x)
        return x


# =============================================================================
#  方案：Large（v2）—— 仅加深 decoder 4 层，其余与 OFormerIvn_loc_rec_kv_fourier 完全一致
# =============================================================================
#  输入输出与原始版本完全一致（wavefield [b,5,1000,70]，source [b,5]，receiver [b,70]；
#  decoder 输出 [b,1,70,70]）。
#  相比原版唯一的改动：decoder（InversionNet）加深 4 层——在解码路径的前 4 个分辨率级
#  各插入一个 ConvBlock（k=3,s=1,p=1，保持空间尺寸不变），宽度 32/64/128/256/512 不变。
#  encoder 直接复用原始 Encoder2D_CrossAttn_rec_kv_fourier（tokenizer/embedding/heads/
#  transformer depth 均与原版一致，不做任何改动）。

class InversionNet_deeper(nn.Module):
    """
    InversionNet 的加深版：结构与原版完全一致，仅在 decoder 路径中额外插入 4 层
    ConvBlock（k=3, s=1, p=1），保持所有空间尺寸与通道宽度不变。
    相比原版 InversionNet，只增加深度，不改变输入输出形状。
    """
    def __init__(self, last_kernel_size, last_stride, last_padding, dim1=32, dim2=64, dim3=128, dim4=256, dim5=512, sample_spatial=1.0, **kwargs):
        super(InversionNet_deeper, self).__init__()
        # ---- Encoder（与原版 InversionNet 完全一致）----
        self.convblock1 = ConvBlock(5, dim1)
        self.convblock2_1 = ConvBlock(dim1, dim2, kernel_size=4, stride=2, padding=1)
        self.convblock2_2 = ConvBlock(dim2, dim2)
        self.convblock3_1 = ConvBlock(dim2, dim3, kernel_size=4, stride=2, padding=1)
        self.convblock3_2 = ConvBlock(dim3, dim3)
        self.convblock4_1 = ConvBlock(dim3, dim4, kernel_size=4, stride=2, padding=1)
        self.convblock4_2 = ConvBlock(dim4, dim4)
        self.convblock5_1 = ConvBlock(dim4, dim5, kernel_size=4, stride=2, padding=1)
        self.convblock5_2 = ConvBlock(dim5, dim5)
        self.convblock6_1 = ConvBlock(dim5, dim5, kernel_size=last_kernel_size, stride=last_stride, padding=last_padding)
        self.convblock6_2 = ConvBlock(dim5, dim5)

        # ---- Decoder（原版结构 + 每级插入一层额外 ConvBlock，共 +4 层深度）----
        self.deconv1_1 = DeconvBlock(dim5, dim5, kernel_size=5)
        self.deconv1_2 = ConvBlock(dim5, dim5)
        self.deconv1_3 = ConvBlock(dim5, dim5)          # +depth（5x5 级）
        self.deconv2_1 = DeconvBlock(2 * dim5, dim4, kernel_size=4, stride=2, padding=1)
        self.deconv2_2 = ConvBlock(dim4, dim4)
        self.deconv2_3 = ConvBlock(dim4, dim4)          # +depth（10x10 级）
        self.deconv3_1 = DeconvBlock(2 * dim4, dim3, kernel_size=4, stride=2, padding=1)
        self.deconv3_2 = ConvBlock(dim3, dim3)
        self.deconv3_3 = ConvBlock(dim3, dim3)          # +depth（20x20 级）
        self.deconv4_1 = DeconvBlock(2 * dim3, dim2, kernel_size=4, stride=2, padding=1)
        self.deconv4_2 = ConvBlock(dim2, dim2)
        self.deconv4_3 = ConvBlock(dim2, dim2)          # +depth（40x40 级）
        self.deconv5_1 = DeconvBlock(2 * dim2, dim1, kernel_size=4, stride=2, padding=1)
        self.deconv5_2 = ConvBlock(dim1, dim1)
        self.deconv6 = ConvBlock_Tanh(2 * dim1, 1)

    def forward(self, x):
        # ---- Encoder Part（与原版 InversionNet 一致）----
        x0 = self.convblock1(x)          # (b, dim1, 70, 70)
        x1 = self.convblock2_1(x0)       # (b, dim2, 35, 35)
        x1 = self.convblock2_2(x1)
        x2 = self.convblock3_1(x1)       # (b, dim3, 17, 17)
        x2 = self.convblock3_2(x2)
        x3 = self.convblock4_1(x2)       # (b, dim4, 8, 8)
        x3 = self.convblock4_2(x3)
        x4 = self.convblock5_1(x3)       # (b, dim5, 4, 4)
        x4 = self.convblock5_2(x4)
        x5 = self.convblock6_1(x4)       # (b, dim5, 1, 1)
        x5 = self.convblock6_2(x5)

        # ---- Decoder Part（插入 4 层深度）----
        x5_1 = self.deconv1_1(x5)        # (b, dim5, 5, 5)
        x4_1 = self.deconv1_2(x5_1)
        x4_1 = self.deconv1_3(x4_1)      # +depth
        x4 = nn.functional.interpolate(x4, size=x4_1.shape[2:], mode='bilinear', align_corners=True)
        x4_1 = torch.cat((x4_1, x4), dim=1)

        x4_1 = self.deconv2_1(x4_1)      # (b, dim4, 10, 10)
        x3_1 = self.deconv2_2(x4_1)
        x3_1 = self.deconv2_3(x3_1)      # +depth
        x3 = nn.functional.interpolate(x3, size=x3_1.shape[2:], mode='bilinear', align_corners=True)
        x3_1 = torch.cat((x3_1, x3), dim=1)

        x3_1 = self.deconv3_1(x3_1)      # (b, dim3, 20, 20)
        x2_1 = self.deconv3_2(x3_1)
        x2_1 = self.deconv3_3(x2_1)      # +depth
        x2 = nn.functional.interpolate(x2, size=x2_1.shape[2:], mode='bilinear', align_corners=True)
        x2_1 = torch.cat((x2_1, x2), dim=1)

        x2_1 = self.deconv4_1(x2_1)      # (b, dim2, 40, 40)
        x1_1 = self.deconv4_2(x2_1)
        x1_1 = self.deconv4_3(x1_1)      # +depth
        x1 = nn.functional.interpolate(x1, size=x1_1.shape[2:], mode='bilinear', align_corners=True)
        x1_1 = torch.cat((x1_1, x1), dim=1)

        x1_1 = self.deconv5_1(x1_1)      # (b, dim1, 80, 80)
        x0_1 = self.deconv5_2(x1_1)
        x0 = nn.functional.interpolate(x0, size=x0_1.shape[2:], mode='bilinear', align_corners=True)
        x0_1 = torch.cat((x0_1, x0), dim=1)

        x0 = F.pad(x0_1, [-5, -5, -5, -5], mode="constant", value=0)  # (b, dim1, 70, 70)
        x = self.deconv6(x0)             # (b, 1, 70, 70)
        return x


class OFormerIvn_loc_rec_kv_fourier_large_inversionnet(nn.Module):
    """Receiver KV + Fourier Encoding（仅 decoder 加深 4 层）。

    encoder 完全复用原始 Encoder2D_CrossAttn_rec_kv_fourier（in_emb_dim=100, heads=8,
    depth=4, conv 512，均与原版一致）；仅 decoder 换成 InversionNet_deeper（+4 层深度，
    宽度 32/64/128/256/512 不变）。

    输入输出与原始 OFormerIvn_loc_rec_kv_fourier 完全一致：
        wavefield:         [b, 5, 1000, 70]
        source_position:   [b, 5]   → unsqueeze(1) → [b, 1, 5]
        receiver:          [b, 70]
        输出:              [b, 1, 70, 70]
    """
    def __init__(self, **kwargs):
        super(OFormerIvn_loc_rec_kv_fourier_large_inversionnet, self).__init__()
        self.encoder = Encoder2D_CrossAttn_rec_kv_fourier(  # 原始 encoder，不做任何改动
            in_emb_dim=100,
            out_seq_emb_dim=70,
            heads=8,
            depth=4,
            cat_dim=5,
            n_freqs=32,
        )
        # 仅 decoder 加深 4 层，宽度不变
        self.decoder = InversionNet_deeper(
            last_kernel_size=[5, 6], last_stride=[4, 9], last_padding=1,
        )

    def forward(self, x, source_position, receiver):
        source_position = source_position.unsqueeze(1)  # [b, 5] → [b, 1, 5]
        x = self.encoder(x, source_position, receiver)
        x = self.decoder(x)
        return x


# =============================================================================
#  方案：large_inversionnet + 交叉注意力后追加 2 层自注意力
# =============================================================================
#  在 OFormerIvn_loc_rec_kv_fourier_large_inversionnet 基础上，
#  于 encoder 的交叉注意力之后追加 2 层自注意力（self_attention_extra），
#  再接原有 self_transformer。其余组件（tokenizer / Fourier / decoder）均与原版一致。

class Encoder2D_CrossAttn_rec_kv_fourier_sa2(nn.Module):
    """
    在 receiver-KV + Fourier 编码基础上，交叉注意力后追加 2 层自注意力。

    与原版 Encoder2D_CrossAttn_rec_kv_fourier 唯一差异：
      cross_attention 输出残差后，先过 2 层自注意力（self_attention_extra），
      再进入原有 self_transformer。其余逐行一致。

    Pipeline:
      wavefield → Conv1D tokenizer → F_w [b, 350, 100]
      receiver  → FourierEncoder → F_r [b, 70, 100] → repeat(1,5) → [b, 350, 100]
      F_wr = F_w + F_r → K, V
      Q from source position [b, 1, 5]
      交叉注意力 → +2 层自注意力 → 原有 self_transformer → project_to_latent
    """
    def __init__(self, in_emb_dim, out_seq_emb_dim, heads, depth,
                 cat_dim=5, n_freqs=32):
        super().__init__()
        self.out_seq_emb_dim = out_seq_emb_dim

        self.convblock0 = ConvBlock1D(350, 512, kernel_size=(10,), stride=(5,), padding=(3,))
        self.convblock1 = ConvBlock1D(512, 512, kernel_size=(3,), stride=(2,), padding=(1,))
        self.convblock1_1 = ConvBlock1D(512, 512, kernel_size=(3,), stride=(1,), padding=(1,))
        self.convblock2 = ConvBlock1D(512, 350, kernel_size=(3,), stride=(1,), padding=(1,))

        self.to_embedding = nn.Sequential(nn.Linear(100, in_emb_dim, bias=False),)

        # Fourier 接收器编码器
        self.fourier_encoder = FourierEncoder1D(out_dim=100, n_freqs=n_freqs, scale=1.0)

        if cat_dim > 1:
            self.relative_emb_dim = 2
        else:
            self.relative_emb_dim = 1

        self.cross_attention = CrossLinearAttention(
            dim=in_emb_dim,
            attn_type='galerkin',
            heads=heads,
            dim_head=in_emb_dim // heads,
            dropout=0.,
            cat_dim=cat_dim,
            relative_emb=True,
            scale=32,
            relative_emb_dim=self.relative_emb_dim,
            min_freq=1/64
        )

        # ---- 交叉注意力后追加的 2 层自注意力 ----
        # 与原版 self_transformer 相同结构（galerkin + LN + RoPE），仅深度固定为 2
        self.self_attention_extra = TransformerCat(
            in_emb_dim, 2, heads, in_emb_dim, in_emb_dim,
            'galerkin', True, scale=[16, 1],
            attention_init='orthogonal', cat_dim=cat_dim,
            relative_emb_dim=self.relative_emb_dim
        )

        if depth - 1 > 4:
            self.self_transformer = TransformerCat(
                in_emb_dim, depth - 1, heads, in_emb_dim, in_emb_dim,
                'galerkin', True, scale=[16, 8, 8] + [1] * (depth - 4),
                attention_init='orthogonal', cat_dim=cat_dim,
                relative_emb_dim=self.relative_emb_dim
            )
        else:
            self.self_transformer = TransformerCat(
                in_emb_dim, depth - 1, heads, in_emb_dim, in_emb_dim,
                'galerkin', True, scale=[16] * (depth - 2) + [1],
                attention_init='orthogonal', cat_dim=cat_dim,
                relative_emb_dim=self.relative_emb_dim
            )

        self.project_to_latent = nn.Sequential(
            nn.Linear(in_emb_dim, out_seq_emb_dim, bias=False))

    def forward(self, x, source_position, receiver):
        bs, n_source, time_length, n_receiver = x.shape

        # ---- Wavefield tokenizer ----
        x = x.permute(0, 1, 3, 2)
        x = x.flatten(1, 2)
        x = self.convblock0(x)
        x = self.convblock1(x)
        x = self.convblock1_1(x)
        x = self.convblock2(x)  # F_w [b, 350, 100]

        F_w = x

        # ---- Receiver: Fourier encode + expand ----
        r = self.fourier_encoder(receiver.unsqueeze(-1))  # [b, 70, 100]
        r = r.repeat(1, n_source, 1)                      # [b, 350, 100]
        F_r = r

        # ---- Fuse ----
        F_wr = F_w + F_r

        # ---- Cross-attention ----
        cross_attn_output = self.cross_attention(
            pos=source_position,
            z=F_wr,
            x_pos=source_position,
            z_pos=source_position
        )

        x = F_wr + cross_attn_output

        # ---- 交叉注意力后追加 2 层自注意力 ----
        x = self.self_attention_extra.forward(x, source_position)

        x = self.self_transformer.forward(x, source_position)
        x = self.project_to_latent(x)
        x = x.reshape(bs, 5, 70, self.out_seq_emb_dim)
        return x


class OFormerIvn_loc_rec_kv_fourier_large_inversionnet_sa2(nn.Module):
    """large_inversionnet + 交叉注意力后追加 2 层自注意力。

    encoder 换成 Encoder2D_CrossAttn_rec_kv_fourier_sa2（交叉注意力后 +2 层自注意力）；
    decoder 与 large_inversionnet 完全一致，使用 InversionNet_deeper（+4 层深度，
    宽度 32/64/128/256/512 不变）。

    输入输出与 OFormerIvn_loc_rec_kv_fourier_large_inversionnet 完全一致：
        wavefield:         [b, 5, 1000, 70]
        source_position:   [b, 5]   → unsqueeze(1) → [b, 1, 5]
        receiver:          [b, 70]
        输出:              [b, 1, 70, 70]
    """
    def __init__(self, **kwargs):
        super(OFormerIvn_loc_rec_kv_fourier_large_inversionnet_sa2, self).__init__()
        self.encoder = Encoder2D_CrossAttn_rec_kv_fourier_sa2(
            in_emb_dim=100,
            out_seq_emb_dim=70,
            heads=8,
            depth=4,
            cat_dim=5,
            n_freqs=32,
        )
        # 仅 decoder 加深 4 层，宽度不变
        self.decoder = InversionNet_deeper(
            last_kernel_size=[5, 6], last_stride=[4, 9], last_padding=1,
        )

    def forward(self, x, source_position, receiver):
        source_position = source_position.unsqueeze(1)  # [b, 5] → [b, 1, 5]
        x = self.encoder(x, source_position, receiver)
        x = self.decoder(x)
        return x


# =============================================================================
#  方案：三模态（Source / Receiver / Wavefield）Cross-Attention + 几何门控融合
#
#  三类输入分别经独立 Encoder 得到 token features，并分别生成 Q、K、V：
#    Source   分支（S）：5 个 token（每个 source 一个）     [b, 5, 100]
#    Receiver 分支（R）：70 个 token（每个 receiver 一个）  [b, 70, 100]
#    Wavefield分支（W）：350 个 token（5 src × 70 rec）     [b, 350, 100]
#
#  三路并行 Cross-Attention（Query 用自身模态 token，KV 用另外两个模态拼接的 token）：
#    S' = Attention(Q_S, [K_R; K_W], [V_R; V_W])   → [b, 5, d]
#    R' = Attention(Q_R, [K_S; K_W], [V_S; V_W])   → [b, 70, d]
#    W' = Attention(Q_W, [K_S; K_R], [V_S; V_R])   → [b, 350, d]
#
#  随后分别聚合 S'、R'、W' 得到全局特征 s、r、w：
#    g    = MLP([s; r])                     # Source+Receiver 描述的采集几何
#    gate = sigmoid(MLP([w; g]))            # 几何信息对 wavefield 表示的门控权重
#    F    = w + gate ⊙ g                    # 条件调制后的最终融合特征
#
#  F 经 project_to_latent 展开为 [b, 5, 70, 70]，送入 InversionNet_deeper 预测速度模型。
#  输入输出与 OFormerIvn_loc_rec_kv_fourier 完全一致：
#    wavefield:       [b, 5, 1000, 70]
#    source_position: [b, 5]   → unsqueeze(1) → [b, 1, 5]
#    receiver:        [b, 70]
#    输出:            [b, 1, 70, 70]
# =============================================================================

class TriModalCrossAttention(nn.Module):
    """三模态交叉注意力（Galerkin 线性注意力 + 2D 旋转位置编码）。

    与代码库中 CrossLinearAttention / LinearAttention 的 galerkin 形式一致：
    对 Query 模态的 token 序列，attend 到另外两个模态拼接而成的 KV token 序列。
    Q / K / V 分别由各模态的 token features 线性投影得到。
    """
    def __init__(self, dim, heads=8, dim_head=12, dropout=0.,
                 relative_emb_dim=2, min_freq=1 / 64, scale=32.):
        super().__init__()
        inner_dim = dim_head * heads
        self.heads = heads
        self.dim_head = dim_head

        self.to_q = nn.Linear(dim, inner_dim, bias=False)
        self.to_k = nn.Linear(dim, inner_dim, bias=False)
        self.to_v = nn.Linear(dim, inner_dim, bias=False)

        self.k_norm = nn.InstanceNorm1d(dim_head)
        self.v_norm = nn.InstanceNorm1d(dim_head)

        self.to_out = nn.Sequential(
            nn.Linear(inner_dim, dim),
            nn.Dropout(dropout),
        )

        self.relative_emb_dim = relative_emb_dim
        self.emb_module = RotaryEmbedding(dim_head // relative_emb_dim,
                                          min_freq=min_freq, scale=scale)
        self._init_params()

    def _init_params(self):
        init_fn = orthogonal_
        for m in [self.to_q, self.to_k, self.to_v]:
            for p in m.parameters():
                if p.ndim > 1:
                    for h in range(self.heads):
                        init_fn(p[h * self.dim_head:(h + 1) * self.dim_head, :],
                                gain=1. / self.dim_head)
                        diag = torch.zeros(self.dim_head, p.size(-1), dtype=torch.float32)
                        for i in range(min(self.dim_head, p.size(-1))):
                            diag[i, i] = 1.0
                        p.data[h * self.dim_head:(h + 1) * self.dim_head, :] += (1. / self.dim_head) * diag

    def norm_wrt_domain(self, x, norm_fn):
        b = x.shape[0]
        return rearrange(
            norm_fn(rearrange(x, 'b h n d -> (b h) n d')),
            '(b h) n d -> b h n d', b=b)

    def forward(self, q, k, v, q_pos, kv_pos):
        """
        Args:
            q:      [b, n1, dim]   Query 模态的 token features
            k:      [b, n2, dim]   另外两个模态拼接后的 token features
            v:      [b, n2, dim]   同上（由 to_v 单独投影）
            q_pos:  [b, n1, 2]     Query 模态 token 的 2D 坐标（rotary）
            kv_pos: [b, n2, 2]     KV 模态拼接后的 token 坐标（rotary）
        Returns:
            out:    [b, n1, dim]
        """
        n2 = k.shape[1]

        q = rearrange(self.to_q(q), 'b n (h d) -> b h n d', h=self.heads)
        k = rearrange(self.to_k(k), 'b n (h d) -> b h n d', h=self.heads)
        v = rearrange(self.to_v(v), 'b n (h d) -> b h n d', h=self.heads)

        k = self.norm_wrt_domain(k, self.k_norm)
        v = self.norm_wrt_domain(v, self.v_norm)

        # ---- 2D 旋转位置编码 ----
        q_freqs_x = repeat(self.emb_module(q_pos[..., 0], q.device), 'b n d -> b h n d', h=q.shape[1])
        q_freqs_y = repeat(self.emb_module(q_pos[..., 1], q.device), 'b n d -> b h n d', h=q.shape[1])
        k_freqs_x = repeat(self.emb_module(kv_pos[..., 0], k.device), 'b n d -> b h n d', h=k.shape[1])
        k_freqs_y = repeat(self.emb_module(kv_pos[..., 1], k.device), 'b n d -> b h n d', h=k.shape[1])
        q = apply_2d_rotary_pos_emb(q, q_freqs_x, q_freqs_y)
        k = apply_2d_rotary_pos_emb(k, k_freqs_x, k_freqs_y)

        # ---- Galerkin 线性注意力 ----
        dots = torch.matmul(k.transpose(-1, -2), v)   # [b, h, d, d]
        out = torch.matmul(q, dots) * (1. / n2)
        out = rearrange(out, 'b h n d -> b n (h d)')
        out = self.to_out(out)
        return out


class Encoder2D_CrossAttn_src_rec_wav_tri_kv_fourier(nn.Module):
    """三模态 Cross-Attention + 几何门控融合的 encoder。

    Pipeline:
      wavefield → Conv1D tokenizer → F_w [b, 350, 100]
      source    → FourierEncoder → F_s [b, 5, 100]
      receiver  → FourierEncoder → F_r [b, 70, 100]
      to_embedding → token features S / R / W [b, n, in_emb_dim]
      三路并行 TriModalCrossAttention（残差连接）
      聚合（mean pooling）→ 全局特征 s / r / w
      几何门控融合 → F = w + sigmoid(MLP([w; g])) ⊙ g,  g = MLP([s; r])
      project_to_latent → [b, 5, 70, 70]
    """
    def __init__(self, in_emb_dim, out_seq_emb_dim, heads, depth,
                 cat_dim=5, n_freqs=32, n_src=5, n_rec=70):
        super().__init__()
        self.out_seq_emb_dim = out_seq_emb_dim
        self.n_src = n_src
        self.n_rec = n_rec

        # ---- Wavefield tokenizer（与原版一致）----
        self.convblock0 = ConvBlock1D(350, 512, kernel_size=(10,), stride=(5,), padding=(3,))
        self.convblock1 = ConvBlock1D(512, 512, kernel_size=(3,), stride=(2,), padding=(1,))
        self.convblock1_1 = ConvBlock1D(512, 512, kernel_size=(3,), stride=(1,), padding=(1,))
        self.convblock2 = ConvBlock1D(512, 350, kernel_size=(3,), stride=(1,), padding=(1,))

        # ---- 各模态共享的 embedding：将 100 维原始特征映射到 in_emb_dim ----
        self.to_embedding = nn.Sequential(nn.Linear(100, in_emb_dim, bias=False),)

        # ---- Source / Receiver 独立 Fourier Encoder ----
        self.fourier_encoder_src = FourierEncoder1D(out_dim=100, n_freqs=n_freqs, scale=1.0)
        self.fourier_encoder_rec = FourierEncoder1D(out_dim=100, n_freqs=n_freqs, scale=1.0)

        # ---- 三模态交叉注意力（三个分支共享同一注意力算子，参数少、结构对称）----
        self.cross_attn = TriModalCrossAttention(
            dim=in_emb_dim,
            heads=heads,
            dim_head=in_emb_dim // heads,
            dropout=0.,
            relative_emb_dim=2,
            min_freq=1 / 64,
            scale=32,
        )

        # ---- 几何门控融合 ----
        # g = MLP([s; r])：Source+Receiver 描述采集几何
        self.geometry_mlp = nn.Sequential(
            nn.Linear(2 * in_emb_dim, in_emb_dim),
            nn.GELU(),
            nn.Linear(in_emb_dim, in_emb_dim),
        )
        # gate = sigmoid(MLP([w; g]))：几何信息对 wavefield 表示的门控权重
        self.gate_mlp = nn.Sequential(
            nn.Linear(2 * in_emb_dim, in_emb_dim),
            nn.GELU(),
            nn.Linear(in_emb_dim, in_emb_dim),
        )

        # ---- F → [b, 5, 70, 70] 送入 InversionNet_deeper ----
        self.project_to_latent = nn.Linear(in_emb_dim,
                                           n_src * out_seq_emb_dim * out_seq_emb_dim,
                                           bias=False)

    def forward(self, x, source_position, receiver):
        bs, n_source, time_length, n_receiver = x.shape

        # ---- Wavefield tokenizer ----
        x = x.permute(0, 1, 3, 2)
        x = x.flatten(1, 2)                     # [b, 350, 1000]
        x = self.convblock0(x)
        x = self.convblock1(x)
        x = self.convblock1_1(x)
        x = self.convblock2(x)                  # F_w [b, 350, 100]
        W = self.to_embedding(x)                # [b, 350, d]

        # ---- Source tokens（wrapper 传入 [b, 1, 5]）----
        src = source_position.squeeze(1)        # [b, 5]
        F_s = self.fourier_encoder_src(src.unsqueeze(-1))  # [b, 5, 100]
        S = self.to_embedding(F_s)              # [b, 5, d]

        # ---- Receiver tokens ----
        F_r = self.fourier_encoder_rec(receiver.unsqueeze(-1))  # [b, 70, 100]
        R = self.to_embedding(F_r)              # [b, 70, d]

        # ---- 各模态 token 的 2D 坐标（rotary 用）----
        # Source / Receiver 为一维位置，第二维补 0
        pos_s = torch.cat([src.unsqueeze(-1),
                           torch.zeros_like(src.unsqueeze(-1))], dim=-1)     # [b, 5, 2]
        pos_r = torch.cat([receiver.unsqueeze(-1),
                           torch.zeros_like(receiver.unsqueeze(-1))], dim=-1)  # [b, 70, 2]
        # Wavefield token (i,j) 坐标 = (src_i, rec_j)，顺序与 flatten(1,2) 一致
        src_exp = src.repeat_interleave(n_receiver, dim=1)                  # [b, 350]
        rec_exp = receiver.unsqueeze(1).repeat(1, n_source, 1).reshape(bs, -1)  # [b, 350]
        pos_w = torch.stack([src_exp, rec_exp], dim=-1)                     # [b, 350, 2]

        # ---- 三路并行 Cross-Attention（各自使用其它两个模态的原始 token 作为 KV）----
        S_out = self.cross_attn(S, torch.cat([R, W], dim=1), torch.cat([R, W], dim=1),
                                pos_s, torch.cat([pos_r, pos_w], dim=1))
        R_out = self.cross_attn(R, torch.cat([S, W], dim=1), torch.cat([S, W], dim=1),
                                pos_r, torch.cat([pos_s, pos_w], dim=1))
        W_out = self.cross_attn(W, torch.cat([S, R], dim=1), torch.cat([S, R], dim=1),
                                pos_w, torch.cat([pos_s, pos_r], dim=1))

        S = S + S_out    # [b, 5, d]
        R = R + R_out    # [b, 70, d]
        W = W + W_out    # [b, 350, d]

        # ---- 特征聚合 → 全局特征 s / r / w ----
        s = S.mean(dim=1)   # [b, d]
        r = R.mean(dim=1)   # [b, d]
        w = W.mean(dim=1)   # [b, d]

        # ---- 几何门控融合 ----
        g = self.geometry_mlp(torch.cat([s, r], dim=-1))    # [b, d]
        gate = torch.sigmoid(self.gate_mlp(torch.cat([w, g], dim=-1)))  # [b, d]
        F = w + gate * g                                    # [b, d]

        # ---- 展开为 decoder 输入 [b, 5, 70, 70] ----
        x = self.project_to_latent(F)                       # [b, 5*70*70]
        x = x.reshape(bs, self.n_src, self.out_seq_emb_dim, self.out_seq_emb_dim)
        return x


class OFormerIvn_src_rec_wav_tri_kv_fourier(nn.Module):
    """三模态 Cross-Attention + 几何门控融合（decoder 用加深版 InversionNet_deeper）。

    encoder：Encoder2D_CrossAttn_src_rec_wav_tri_kv_fourier；
    decoder：InversionNet_deeper（与 large_inversionnet 一致，+4 层深度）。

    输入输出与原始 OFormerIvn_loc_rec_kv_fourier 完全一致：
        wavefield:         [b, 5, 1000, 70]
        source_position:   [b, 5]   → unsqueeze(1) → [b, 1, 5]
        receiver:          [b, 70]
        输出:              [b, 1, 70, 70]
    """
    def __init__(self, **kwargs):
        super(OFormerIvn_src_rec_wav_tri_kv_fourier, self).__init__()
        self.encoder = Encoder2D_CrossAttn_src_rec_wav_tri_kv_fourier(
            in_emb_dim=100,
            out_seq_emb_dim=70,
            heads=8,
            depth=4,
            cat_dim=5,
            n_freqs=32,
        )
        # decoder 加深 4 层，与 large_inversionnet 保持一致
        self.decoder = InversionNet_deeper(
            last_kernel_size=[5, 6], last_stride=[4, 9], last_padding=1,
        )

    def forward(self, x, source_position, receiver):
        source_position = source_position.unsqueeze(1)  # [b, 5] → [b, 1, 5]
        x = self.encoder(x, source_position, receiver)
        x = self.decoder(x)
        return x


# =============================================================================
#  方案：三模态 Pairwise Cross-Attention + MLP/Gated Fusion
#
#  在上一方案（三路并行 Cross-Attention + 几何门控）基础上改为“六个有向两两交互”：
#    Source ← Receiver : Q=F_S, K/V=F_R → F_SR
#    Receiver ← Source : Q=F_R, K/V=F_S → F_RS
#    Source ← Wavefield: Q=F_S, K/V=F_W → F_SW
#    Wavefield ← Source: Q=F_W, K/V=F_S → F_WS
#    Receiver ← Wavefield: Q=F_R, K/V=F_W → F_RW
#    Wavefield ← Receiver: Q=F_W, K/V=F_R → F_WR
#
#  三路增强（Residual + LayerNorm）：
#    F_S* = LN(F_S + MLP([F_S, F_SR, F_SW]))
#    F_R* = LN(F_R + MLP([F_RS, F_RS, F_RW]))
#    F_W* = LN(F_W + MLP([F_W, F_WS, F_WR]))
#
#  三模态 Gated Fusion：
#    F_cat = [pool(F_S*) ; pool(F_R*) ; pool(F_W*)]         # [b, 3d]
#    F_mlp = MLP(F_cat)                                     # [b, d]
#    G     = Softmax(MLP(F_cat))                            # [b, 3]  (G_S, G_R, G_W)
#    F_fused = G_S ⊙ s* + G_R ⊙ r* + G_W ⊙ w* + F_mlp       # [b, d]
#
#  输入输出与 OFormerIvn_loc_rec_kv_fourier 完全一致。
# =============================================================================

class Encoder2D_CrossAttn_src_rec_wav_pair_kv_fourier(nn.Module):
    """三模态六向 Pairwise Cross-Attention + MLP/Gated Fusion 的 encoder。

    Pipeline:
      wavefield → Conv1D tokenizer → F_w [b, 350, 100]
      source    → FourierEncoder → F_s [b, 5, 100]
      receiver  → FourierEncoder → F_r [b, 70, 100]
      to_embedding → token features F_S / F_R / F_W [b, n, in_emb_dim]
      六个有向两两 Cross-Attention（复用 TriModalCrossAttention 作为通用跨模态注意力，
        仅用两个模态作为 Q 与 KV）
      三路增强 MLP + Residual + LayerNorm
      每模态 mean-pool → 全局特征 → Gated Fusion → F_fused
      project_to_latent → [b, 5, 70, 70]
    """
    def __init__(self, in_emb_dim, out_seq_emb_dim, heads, depth,
                 cat_dim=5, n_freqs=32, n_src=5, n_rec=70):
        super().__init__()
        self.out_seq_emb_dim = out_seq_emb_dim
        self.n_src = n_src
        self.n_rec = n_rec

        # ---- Wavefield tokenizer（与原版一致）----
        self.convblock0 = ConvBlock1D(350, 512, kernel_size=(10,), stride=(5,), padding=(3,))
        self.convblock1 = ConvBlock1D(512, 512, kernel_size=(3,), stride=(2,), padding=(1,))
        self.convblock1_1 = ConvBlock1D(512, 512, kernel_size=(3,), stride=(1,), padding=(1,))
        self.convblock2 = ConvBlock1D(512, 350, kernel_size=(3,), stride=(1,), padding=(1,))

        self.to_embedding = nn.Sequential(nn.Linear(100, in_emb_dim, bias=False),)

        self.fourier_encoder_src = FourierEncoder1D(out_dim=100, n_freqs=n_freqs, scale=1.0)
        self.fourier_encoder_rec = FourierEncoder1D(out_dim=100, n_freqs=n_freqs, scale=1.0)

        # ---- 有向两两交叉注意力（六个方向共用同一算子，仅 Q/K/V 角色不同）----
        self.pair_attn = TriModalCrossAttention(
            dim=in_emb_dim,
            heads=heads,
            dim_head=in_emb_dim // heads,
            dropout=0.,
            relative_emb_dim=2,
            min_freq=1 / 64,
            scale=32,
        )

        # ---- 三路增强 MLP（3d → d）----
        self.enhance_s = nn.Sequential(
            nn.Linear(3 * in_emb_dim, in_emb_dim), nn.GELU(), nn.Linear(in_emb_dim, in_emb_dim))
        self.enhance_r = nn.Sequential(
            nn.Linear(3 * in_emb_dim, in_emb_dim), nn.GELU(), nn.Linear(in_emb_dim, in_emb_dim))
        self.enhance_w = nn.Sequential(
            nn.Linear(3 * in_emb_dim, in_emb_dim), nn.GELU(), nn.Linear(in_emb_dim, in_emb_dim))

        # ---- Residual 后的 LayerNorm ----
        self.ln_s = nn.LayerNorm(in_emb_dim)
        self.ln_r = nn.LayerNorm(in_emb_dim)
        self.ln_w = nn.LayerNorm(in_emb_dim)

        # ---- 三模态 Gated Fusion ----
        self.fusion_mlp = nn.Sequential(
            nn.Linear(3 * in_emb_dim, in_emb_dim), nn.GELU(), nn.Linear(in_emb_dim, in_emb_dim))
        self.gate_net = nn.Sequential(
            nn.Linear(3 * in_emb_dim, in_emb_dim), nn.GELU(), nn.Linear(in_emb_dim, 3))

        # ---- F_fused → [b, 5, 70, 70] 送入 InversionNet_deeper ----
        self.project_to_latent = nn.Linear(in_emb_dim,
                                           n_src * out_seq_emb_dim * out_seq_emb_dim,
                                           bias=False)

    def forward(self, x, source_position, receiver):
        bs, n_source, time_length, n_receiver = x.shape

        # ---- Wavefield tokenizer ----
        x = x.permute(0, 1, 3, 2)
        x = x.flatten(1, 2)                     # [b, 350, 1000]
        x = self.convblock0(x)
        x = self.convblock1(x)
        x = self.convblock1_1(x)
        x = self.convblock2(x)                  # F_w [b, 350, 100]
        F_W = self.to_embedding(x)              # [b, 350, d]

        # ---- Source / Receiver tokens ----
        src = source_position.squeeze(1)        # [b, 5]
        F_S = self.to_embedding(self.fourier_encoder_src(src.unsqueeze(-1)))     # [b, 5, d]
        F_R = self.to_embedding(self.fourier_encoder_rec(receiver.unsqueeze(-1)))  # [b, 70, d]

        # ---- 各模态 token 的 2D 坐标（rotary 用）----
        pos_s = torch.cat([src.unsqueeze(-1),
                           torch.zeros_like(src.unsqueeze(-1))], dim=-1)     # [b, 5, 2]
        pos_r = torch.cat([receiver.unsqueeze(-1),
                           torch.zeros_like(receiver.unsqueeze(-1))], dim=-1)  # [b, 70, 2]
        src_exp = src.repeat_interleave(n_receiver, dim=1)                   # [b, 350]
        rec_exp = receiver.unsqueeze(1).repeat(1, n_source, 1).reshape(bs, -1)  # [b, 350]
        pos_w = torch.stack([src_exp, rec_exp], dim=-1)                      # [b, 350, 2]

        # ---- 六个有向两两 Cross-Attention ----
        F_SR = self.pair_attn(F_S, F_R, F_R, pos_s, pos_r)      # S ← R   [b, 5, d]
        F_RS = self.pair_attn(F_R, F_S, F_S, pos_r, pos_s)      # R ← S   [b, 70, d]
        F_SW = self.pair_attn(F_S, F_W, F_W, pos_s, pos_w)      # S ← W   [b, 5, d]
        F_WS = self.pair_attn(F_W, F_S, F_S, pos_w, pos_s)      # W ← S   [b, 350, d]
        F_RW = self.pair_attn(F_R, F_W, F_W, pos_r, pos_w)      # R ← W   [b, 70, d]
        F_WR = self.pair_attn(F_W, F_R, F_R, pos_w, pos_r)      # W ← R   [b, 350, d]

        # ---- 三路增强（MLP 融合 + Residual + LayerNorm）----
        F_S = self.ln_s(F_S + self.enhance_s(torch.cat([F_S, F_SR, F_SW], dim=-1)))  # [b, 5, d]
        F_R = self.ln_r(F_R + self.enhance_r(torch.cat([F_R, F_RS, F_RW], dim=-1)))  # [b, 70, d]
        F_W = self.ln_w(F_W + self.enhance_w(torch.cat([F_W, F_WS, F_WR], dim=-1)))  # [b, 350, d]

        # ---- 每模态聚合到全局特征 ----
        s = F_S.mean(dim=1)   # [b, d]
        r = F_R.mean(dim=1)   # [b, d]
        w = F_W.mean(dim=1)   # [b, d]

        # ---- 三模态 Gated Fusion ----
        F_cat = torch.cat([s, r, w], dim=-1)                    # [b, 3d]
        F_mlp = self.fusion_mlp(F_cat)                          # [b, d]
        G = torch.softmax(self.gate_net(F_cat), dim=-1)         # [b, 3]
        G_S, G_R, G_W = G[:, 0:1], G[:, 1:2], G[:, 2:3]         # 各 [b, 1]
        F_fused = G_S * s + G_R * r + G_W * w + F_mlp           # [b, d]

        # ---- 展开为 decoder 输入 [b, 5, 70, 70] ----
        x = self.project_to_latent(F_fused)                     # [b, 5*70*70]
        x = x.reshape(bs, self.n_src, self.out_seq_emb_dim, self.out_seq_emb_dim)
        return x


class OFormerIvn_src_rec_wav_pair_kv_fourier(nn.Module):
    """三模态 Pairwise Cross-Attention + Gated Fusion（decoder 用加深版 InversionNet_deeper）。

    encoder：Encoder2D_CrossAttn_src_rec_wav_pair_kv_fourier；
    decoder：InversionNet_deeper（与 large_inversionnet 一致，+4 层深度）。

    输入输出与原始 OFormerIvn_loc_rec_kv_fourier 完全一致：
        wavefield:         [b, 5, 1000, 70]
        source_position:   [b, 5]   → unsqueeze(1) → [b, 1, 5]
        receiver:          [b, 70]
        输出:              [b, 1, 70, 70]
    """
    def __init__(self, **kwargs):
        super(OFormerIvn_src_rec_wav_pair_kv_fourier, self).__init__()
        self.encoder = Encoder2D_CrossAttn_src_rec_wav_pair_kv_fourier(
            in_emb_dim=100,
            out_seq_emb_dim=70,
            heads=8,
            depth=4,
            cat_dim=5,
            n_freqs=32,
        )
        # decoder 加深 4 层，与 large_inversionnet 保持一致
        self.decoder = InversionNet_deeper(
            last_kernel_size=[5, 6], last_stride=[4, 9], last_padding=1,
        )

    def forward(self, x, source_position, receiver):
        source_position = source_position.unsqueeze(1)  # [b, 5] → [b, 1, 5]
        x = self.encoder(x, source_position, receiver)
        x = self.decoder(x)
        return x


# =============================================================================
#  方案：Source token Query + Pair KV
#
#  Q:  source-only, N_q = N_s = 5
#  KV: F_w + encode(source_i) + encode(receiver_j) → 每个 token 带完整几何
#
#  注意力: 5 × 350  →  计算量低，保留 source-asks 的非对称语义
# =============================================================================

class CrossLinearAttentionSrcQPairKV(nn.Module):
    """
    Source Query (5 tokens) + Pair-enriched KV (350 tokens).

    Q_i = f(s_i)                              i=1..5
    K_ij, V_ij = g(W_ij, s_i, r_j)            i=1..5, j=1..70

    Attention map: 5 × 350
    输出: [b, 5, dim] → expand → [b, 350, dim]
    """
    def __init__(self,
                 dim,
                 attn_type,
                 heads,
                 dim_head,
                 dropout=0.,
                 cat_dim_source=2,
                 n_freqs=32,
                 scale=32,
                 min_freq=1/64,
                 ):
        super().__init__()
        inner_dim = dim_head * heads
        self.inner_dim = inner_dim
        self.heads = heads
        self.dim_head = dim_head
        self.attn_type = attn_type
        self.dim = dim

        # ---- Q: source only ----
        self.to_q = nn.Linear(cat_dim_source, inner_dim, bias=False)

        # ---- KV 输入: wavefield + source + receiver ----
        self.to_kv = nn.Linear(dim, inner_dim * 2, bias=False)

        # ---- Pair geometry 注入 KV ----
        self.fourier_encoder = FourierEncoder1D(out_dim=dim, n_freqs=n_freqs)
        self.source_encoder = nn.Sequential(
            nn.Linear(cat_dim_source, dim),
            nn.GELU(),
            nn.Linear(dim, dim),
        )

        # ---- Norms ----
        if attn_type == 'galerkin':
            self.k_norm = nn.InstanceNorm1d(dim_head)
            self.v_norm = nn.InstanceNorm1d(dim_head)
        elif attn_type == 'fourier':
            self.q_norm = nn.InstanceNorm1d(dim_head)
            self.k_norm = nn.InstanceNorm1d(dim_head)

        self.to_out = nn.Sequential(
            nn.Linear(inner_dim, dim),
            nn.Dropout(dropout)
        )

        self.relative_emb = True
        self.relative_emb_dim = 2
        self.emb_module = RotaryEmbedding(
            dim_head // 2, min_freq=min_freq, scale=scale
        )

    def norm_wrt_domain(self, x, norm_fn):
        b = x.shape[0]
        return rearrange(
            norm_fn(rearrange(x, 'b h n d -> (b h) n d')),
            '(b h) n d -> b h n d', b=b
        )

    def forward(self, z, source_pos, receiver_raw):
        """
        Args:
            z:             [b, n2, dim]  wavefield (n2 = ns * nr)
            source_pos:    [b, ns, d_s]  5 个源坐标
            receiver_raw:  [b, nr]       70 个接收器标量坐标
        Returns:
            out: [b, n2, dim]
        """
        b, ns, d_s = source_pos.shape
        nr = receiver_raw.shape[1]
        n2 = z.shape[1]  # = ns * nr
        d_half = self.dim_head // 2

        # ========== Q: source only (5 tokens) ==========
        q = self.to_q(source_pos)                                       # [b, ns, inner_dim]
        q = rearrange(q, 'b n (h d) -> b h n d', h=self.heads)         # [b, h, ns, d_h]

        # ========== KV: 注入 source_i + receiver_j 到每个 token ==========
        # source 编码 → expand to grid
        s_kv = self.source_encoder(source_pos)                          # [b, ns, dim]
        s_kv = s_kv.unsqueeze(2).expand(-1, -1, nr, -1)                # [b, ns, nr, dim]
        s_kv = s_kv.reshape(b, n2, dim)                                 # [b, n2, dim]

        # receiver 编码 → expand to grid
        r_kv = self.fourier_encoder(receiver_raw.unsqueeze(-1))         # [b, nr, dim]
        r_kv = r_kv.unsqueeze(1).expand(-1, ns, -1, -1)                # [b, ns, nr, dim]
        r_kv = r_kv.reshape(b, n2, dim)                                 # [b, n2, dim]

        # F_w + source + receiver
        z_enriched = z + s_kv + r_kv                                    # [b, n2, dim]

        kv = self.to_kv(z_enriched).chunk(2, dim=-1)
        k, v = map(lambda t: rearrange(t, 'b n (h d) -> b h n d', h=self.heads), kv)

        # ========== RoPE ==========
        # Q RoPE: source 坐标
        q_fx = self.emb_module.forward(source_pos[..., 0], z.device)   # [b, ns, d_half]
        q_fy = self.emb_module.forward(source_pos[..., 1], z.device)   # [b, ns, d_half]
        q_fx = repeat(q_fx, 'b n d -> b h n d', h=self.heads)
        q_fy = repeat(q_fy, 'b n d -> b h n d', h=self.heads)
        q_x, q_y = q[..., :d_half], q[..., d_half:]
        q_x = apply_rotary_pos_emb(q_x, q_fx)
        q_y = apply_rotary_pos_emb(q_y, q_fy)
        q = torch.cat([q_x, q_y], dim=-1)

        # K RoPE: 前半 source 频率, 后半 receiver 频率
        s_fx = self.emb_module.forward(source_pos[..., 0], z.device)   # [b, ns, d_half]
        s_fy = self.emb_module.forward(source_pos[..., 1], z.device)
        s_fx = s_fx.unsqueeze(2).expand(-1, -1, nr, -1).reshape(b, n2, d_half)
        s_fy = s_fy.unsqueeze(2).expand(-1, -1, nr, -1).reshape(b, n2, d_half)
        s_fx = repeat(s_fx, 'b n d -> b h n d', h=self.heads)
        s_fy = repeat(s_fy, 'b n d -> b h n d', h=self.heads)

        r_fx = self.emb_module.forward(receiver_raw, z.device)         # [b, nr, d_half]
        r_fy = self.emb_module.forward(receiver_raw, z.device)
        r_fx = r_fx.unsqueeze(1).expand(-1, ns, -1, -1).reshape(b, n2, d_half)
        r_fy = r_fy.unsqueeze(1).expand(-1, ns, -1, -1).reshape(b, n2, d_half)
        r_fx = repeat(r_fx, 'b n d -> b h n d', h=self.heads)
        r_fy = repeat(r_fy, 'b n d -> b h n d', h=self.heads)

        k_x, k_y = k[..., :d_half], k[..., d_half:]
        k_x = apply_rotary_pos_emb(k_x, s_fx)
        k_y = apply_rotary_pos_emb(k_y, r_fx)
        k = torch.cat([k_x, k_y], dim=-1)

        # ========== Galerkin 归一化 ==========
        if self.attn_type == 'galerkin':
            k = self.norm_wrt_domain(k, self.k_norm)
            v = self.norm_wrt_domain(v, self.v_norm)
        else:
            q = self.norm_wrt_domain(q, self.q_norm)
            k = self.norm_wrt_domain(k, self.k_norm)

        # ========== 线性注意力: 5 × 350 ==========
        dots = torch.matmul(k.transpose(-1, -2), v)           # [b, h, d_h, d_h]
        out = torch.matmul(q, dots) * (1. / n2)                # [b, h, ns, d_h]
        out = rearrange(out, 'b h n d -> b n (h d)')           # [b, ns, inner_dim]
        out = self.to_out(out)                                  # [b, ns, dim]

        # ========== Expand ns → n2 ==========
        # 每个源的查询结果广播到该源下的所有 70 个接收器
        out = out.unsqueeze(2).expand(-1, -1, nr, -1)          # [b, ns, nr, dim]
        out = out.reshape(b, n2, dim)                           # [b, n2, dim]

        return out


class Encoder2D_CrossAttn_srcQ_pairKV(nn.Module):
    """Source Q + Pair KV 的 Encoder"""
    def __init__(self, in_emb_dim, out_seq_emb_dim, heads, depth,
                 cat_dim_source=2, n_freqs=32):
        super().__init__()
        self.out_seq_emb_dim = out_seq_emb_dim
        self.convblock0 = ConvBlock1D(350, 512, kernel_size=(10,), stride=(5,), padding=(3,))
        self.convblock1 = ConvBlock1D(512, 512, kernel_size=(3,), stride=(2,), padding=(1,))
        self.convblock1_1 = ConvBlock1D(512, 512, kernel_size=(3,), stride=(1,), padding=(1,))
        self.convblock2 = ConvBlock1D(512, 350, kernel_size=(3,), stride=(1,), padding=(1,))

        self.to_embedding = nn.Sequential(nn.Linear(100, in_emb_dim, bias=False),)

        dim_head = in_emb_dim // heads
        self.heads = heads
        self.dim_head = dim_head

        self.cross_attention = CrossLinearAttentionSrcQPairKV(
            dim=in_emb_dim,
            attn_type='galerkin',
            heads=heads,
            dim_head=dim_head,
            dropout=0.,
            cat_dim_source=cat_dim_source,
            n_freqs=n_freqs,
            scale=32,
            min_freq=1/64
        )

        if depth - 1 > 4:
            self.self_transformer = TransformerCat(in_emb_dim, depth-1, heads, in_emb_dim, in_emb_dim,
                                                   'galerkin', True, scale=[16, 8, 8] + [1] * (depth - 4),
                                                   attention_init='orthogonal', cat_dim=cat_dim_source,
                                                   relative_emb_dim=2)
        else:
            self.self_transformer = TransformerCat(in_emb_dim, depth-1, heads, in_emb_dim, in_emb_dim,
                                                   'galerkin', True, scale=[16] * (depth-2) + [1],
                                                   attention_init='orthogonal', cat_dim=cat_dim_source,
                                                   relative_emb_dim=2)

        self.project_to_latent = nn.Sequential(
            nn.Linear(in_emb_dim, out_seq_emb_dim, bias=False))

    def forward(self, x, source_position, receiver):
        bs, ns, time_length, nr = x.shape
        x = x.permute(0, 1, 3, 2)
        x = x.flatten(1, 2)
        x = self.convblock0(x)
        x = self.convblock1(x)
        x = self.convblock1_1(x)
        x = self.convblock2(x)             # [b, n2, 100]

        # Source Q + Pair KV 交叉注意力
        out = self.cross_attention(
            z=x,
            source_pos=source_position,
            receiver_raw=receiver,
        )
        x = x + out                        # [b, n2, 100]

        # 自注意力位置: source 扩展到 grid
        grid_pos = source_position.unsqueeze(2).expand(-1, -1, nr, -1)
        grid_pos = grid_pos.reshape(bs, ns * nr, -1)

        x = self.self_transformer.forward(x, grid_pos)
        x = self.project_to_latent(x)
        x = x.reshape(bs, ns, nr, self.out_seq_emb_dim)
        return x


class OFormerIvn_loc_srcQ_pairKV(nn.Module):
    """Source Query + Pair KV 模型

    输入格式与 train_L1.py 兼容：
        source_position: [b, 5]  → 模型内 reshape 为 [b, 5, 2]
        receiver:        [b, 70] → 标量坐标
    """
    def __init__(self, **kwargs):
        super(OFormerIvn_loc_srcQ_pairKV, self).__init__()
        self.encoder = Encoder2D_CrossAttn_srcQ_pairKV(
            in_emb_dim=100,
            out_seq_emb_dim=70,
            heads=8,
            depth=4,
            cat_dim_source=2,
            n_freqs=32,
        )
        self.decoder = InversionNet(last_kernel_size=[5, 6], last_stride=[4, 9], last_padding=1)

    def forward(self, x, source_position, receiver):
        # [b, 5] → [b, 5, 2]  (单坐标复制为 [x, x] 配合 2D RoPE)
        source_position = source_position.unsqueeze(-1).repeat(1, 1, 2)
        x = self.encoder(x, source_position, receiver)
        x = self.decoder(x)
        return x


# =============================================================================
#  优化 1：Source Fourier → Q
#  Q:  source 标量 → Fourier → pool → single query token
#  KV: F_w + Fourier(receiver)（不变）
# =============================================================================

class Encoder2D_CrossAttn_src_fourier_Q(nn.Module):
    """Q 侧 source 走 Fourier，KV 侧保持 receiver Fourier"""
    def __init__(self, in_emb_dim, out_seq_emb_dim, heads, depth,
                 cat_dim=5, n_freqs=32):
        super().__init__()
        self.out_seq_emb_dim = out_seq_emb_dim
        self.convblock0 = ConvBlock1D(350, 512, kernel_size=(10,), stride=(5,), padding=(3,))
        self.convblock1 = ConvBlock1D(512, 512, kernel_size=(3,), stride=(2,), padding=(1,))
        self.convblock1_1 = ConvBlock1D(512, 512, kernel_size=(3,), stride=(1,), padding=(1,))
        self.convblock2 = ConvBlock1D(512, 350, kernel_size=(3,), stride=(1,), padding=(1,))
        self.to_embedding = nn.Sequential(nn.Linear(100, in_emb_dim, bias=False),)

        dim_head = in_emb_dim // heads
        self.heads = heads
        self.dim_head = dim_head

        # ---- Source Fourier → Q ----
        self.source_fourier = FourierEncoder1D(out_dim=100, n_freqs=n_freqs)
        self.source_pool = nn.Sequential(
            nn.Linear(100, 100),
            nn.GELU(),
            nn.Linear(100, 100),
        )  # aggregate 5 source features → 1

        # ---- Receiver Fourier → KV ----
        self.receiver_fourier = FourierEncoder1D(out_dim=100, n_freqs=n_freqs)

        inner_dim = dim_head * heads
        self.relative_emb_dim = 2

        self.cross_attention = CrossLinearAttention(
            dim=in_emb_dim,
            attn_type='galerkin',
            heads=heads,
            dim_head=dim_head,
            dropout=0.,
            cat_dim=cat_dim,  # unused now, kept for compat
            relative_emb=True,
            scale=32,
            relative_emb_dim=2,
            min_freq=1/64
        )

        if depth - 1 > 4:
            self.self_transformer = TransformerCat(
                in_emb_dim, depth-1, heads, in_emb_dim, in_emb_dim,
                'galerkin', True, scale=[16, 8, 8] + [1] * (depth - 4),
                attention_init='orthogonal', cat_dim=cat_dim,
                relative_emb_dim=2)
        else:
            self.self_transformer = TransformerCat(
                in_emb_dim, depth-1, heads, in_emb_dim, in_emb_dim,
                'galerkin', True, scale=[16] * (depth-2) + [1],
                attention_init='orthogonal', cat_dim=cat_dim,
                relative_emb_dim=2)

        self.project_to_latent = nn.Sequential(
            nn.Linear(in_emb_dim, out_seq_emb_dim, bias=False))

    def forward(self, x, source_position, receiver):
        bs, ns, time_length, nr = x.shape

        # ---- Wavefield ----
        x = x.permute(0, 1, 3, 2)
        x = x.flatten(1, 2)
        x = self.convblock0(x)
        x = self.convblock1(x)
        x = self.convblock1_1(x)
        x = self.convblock2(x)                         # [b, 350, 100]

        # ---- Source Fourier → Q ----
        # source_position [b, ns=5] → [b, 5, 1] → Fourier → [b, 5, 100]
        s_f = self.source_fourier(source_position.unsqueeze(-1))
        s_f = s_f.mean(dim=1, keepdim=True)            # [b, 1, 100]  aggregate
        s_q = self.source_pool(s_f)                    # [b, 1, 100]

        # ---- Receiver Fourier → KV ----
        r_f = self.receiver_fourier(receiver.unsqueeze(-1))  # [b, 70, 100]
        r_f = r_f.repeat(1, ns, 1)                           # [b, 350, 100]
        x = x + r_f                                           # F_w + F_r

        # ---- Cross-attention ----
        # Override cross_attention.to_q with our Q
        # We use the module but replace Q externally
        # Actually, let's compute attention manually here...
        # Or: just use the module with our custom Q source
        ca = self.cross_attention
        q = rearrange(ca.to_q(s_q), 'b n (h d) -> b h n d', h=self.heads)

        kv = ca.to_kv(x).chunk(2, dim=-1)
        k, v = map(lambda t: rearrange(t, 'b n (h d) -> b h n d', h=self.heads), kv)

        # RoPE
        d_half = self.dim_head // 2
        if ca.relative_emb_dim == 2:
            q_fx = ca.emb_module.forward(s_q[..., 0], x.device)
            q_fy = ca.emb_module.forward(s_q[..., 1], x.device)
            q_fx = repeat(q_fx, 'b n d -> b h n d', h=self.heads)
            q_fy = repeat(q_fy, 'b n d -> b h n d', h=self.heads)
            q_x, q_y = q[..., :d_half], q[..., d_half:]
            q_x = apply_rotary_pos_emb(q_x, q_fx)
            q_y = apply_rotary_pos_emb(q_y, q_fy)
            q = torch.cat([q_x, q_y], dim=-1)

            z_fx = ca.emb_module.forward(s_q[..., 0], x.device)
            z_fy = ca.emb_module.forward(s_q[..., 1], x.device)
            z_fx = repeat(z_fx, 'b n d -> b h n d', h=heads)
            z_fy = repeat(z_fy, 'b n d -> b h n d', h=heads)
            k = apply_2d_rotary_pos_emb(k, z_fx, z_fy)

        k = ca.norm_wrt_domain(k, ca.k_norm)
        v = ca.norm_wrt_domain(v, ca.v_norm)

        n2 = x.shape[1]
        dots = torch.matmul(k.transpose(-1, -2), v)
        out = torch.matmul(q, dots) * (1. / n2)
        out = rearrange(out, 'b h n d -> b n (h d)')
        out = ca.to_out(out)

        x = x + out
        x = self.self_transformer.forward(x, s_q)
        x = self.project_to_latent(x)
        x = x.reshape(bs, 5, 70, self.out_seq_emb_dim)
        return x


class OFormerIvn_loc_src_fourier_Q(nn.Module):
    """优化 1：Source Fourier → Q"""
    def __init__(self, **kwargs):
        super().__init__()
        self.encoder = Encoder2D_CrossAttn_src_fourier_Q(
            in_emb_dim=100, out_seq_emb_dim=70, heads=8, depth=4,
            cat_dim=5, n_freqs=32)
        self.decoder = InversionNet(last_kernel_size=[5, 6], last_stride=[4, 9], last_padding=1)

    def forward(self, x, source_position, receiver):
        x = self.encoder(x, source_position, receiver)
        x = self.decoder(x)
        return x


# =============================================================================
#  优化 2：Pair KV  —  KV 同时注入 source + receiver 的 Fourier 特征
#  Q 保持原样（1 token, source 5-dim encoding）
# =============================================================================

class Encoder2D_CrossAttn_pairKV(nn.Module):
    """KV = F_w + Fourier(source) + Fourier(receiver), Q 不变"""
    def __init__(self, in_emb_dim, out_seq_emb_dim, heads, depth,
                 cat_dim=5, n_freqs=32):
        super().__init__()
        self.out_seq_emb_dim = out_seq_emb_dim
        self.convblock0 = ConvBlock1D(350, 512, kernel_size=(10,), stride=(5,), padding=(3,))
        self.convblock1 = ConvBlock1D(512, 512, kernel_size=(3,), stride=(2,), padding=(1,))
        self.convblock1_1 = ConvBlock1D(512, 512, kernel_size=(3,), stride=(1,), padding=(1,))
        self.convblock2 = ConvBlock1D(512, 350, kernel_size=(3,), stride=(1,), padding=(1,))
        self.to_embedding = nn.Sequential(nn.Linear(100, in_emb_dim, bias=False),)

        # ---- Source & Receiver Fourier → KV ----
        self.source_fourier = FourierEncoder1D(out_dim=100, n_freqs=n_freqs)
        self.receiver_fourier = FourierEncoder1D(out_dim=100, n_freqs=n_freqs)

        self.relative_emb_dim = 2 if cat_dim > 1 else 1

        self.cross_attention = CrossLinearAttention(
            dim=in_emb_dim,
            attn_type='galerkin',
            heads=heads,
            dim_head=in_emb_dim // heads,
            dropout=0.,
            cat_dim=cat_dim,
            relative_emb=True,
            scale=32,
            relative_emb_dim=self.relative_emb_dim,
            min_freq=1/64
        )

        if depth - 1 > 4:
            self.self_transformer = TransformerCat(
                in_emb_dim, depth-1, heads, in_emb_dim, in_emb_dim,
                'galerkin', True, scale=[16, 8, 8] + [1] * (depth - 4),
                attention_init='orthogonal', cat_dim=cat_dim,
                relative_emb_dim=self.relative_emb_dim)
        else:
            self.self_transformer = TransformerCat(
                in_emb_dim, depth-1, heads, in_emb_dim, in_emb_dim,
                'galerkin', True, scale=[16] * (depth-2) + [1],
                attention_init='orthogonal', cat_dim=cat_dim,
                relative_emb_dim=self.relative_emb_dim)

        self.project_to_latent = nn.Sequential(
            nn.Linear(in_emb_dim, out_seq_emb_dim, bias=False))

    def forward(self, x, source_position, receiver):
        bs, ns, time_length, nr = x.shape

        # ---- Wavefield ----
        x = x.permute(0, 1, 3, 2)
        x = x.flatten(1, 2)
        x = self.convblock0(x)
        x = self.convblock1(x)
        x = self.convblock1_1(x)
        x = self.convblock2(x)                              # [b, 350, 100]

        # ---- Source Fourier → expand to grid ----
        s_f = self.source_fourier(source_position.unsqueeze(-1))  # [b, ns, 100]
        s_f = s_f.unsqueeze(2).expand(-1, -1, nr, -1)             # [b, ns, nr, 100]
        s_f = s_f.reshape(bs, ns * nr, 100)                       # [b, 350, 100]

        # ---- Receiver Fourier → expand to grid ----
        r_f = self.receiver_fourier(receiver.unsqueeze(-1))       # [b, nr, 100]
        r_f = r_f.unsqueeze(1).expand(-1, ns, -1, -1)             # [b, ns, nr, 100]
        r_f = r_f.reshape(bs, ns * nr, 100)                       # [b, 350, 100]

        # ---- F_wr = F_w + F_s + F_r ----
        x = x + s_f + r_f

        # ---- Cross-attention: Q 不变 ----
        out = self.cross_attention(
            pos=source_position,
            z=x,
            x_pos=source_position,
            z_pos=source_position
        )
        x = x + out
        x = self.self_transformer.forward(x, source_position)
        x = self.project_to_latent(x)
        x = x.reshape(bs, 5, 70, self.out_seq_emb_dim)
        return x


class OFormerIvn_loc_pairKV(nn.Module):
    """优化 2：Pair KV = F_w + Fourier(source) + Fourier(receiver)"""
    def __init__(self, **kwargs):
        super().__init__()
        self.encoder = Encoder2D_CrossAttn_pairKV(
            in_emb_dim=100, out_seq_emb_dim=70, heads=8, depth=4,
            cat_dim=5, n_freqs=32)
        self.decoder = InversionNet(last_kernel_size=[5, 6], last_stride=[4, 9], last_padding=1)

    def forward(self, x, source_position, receiver):
        source_position = source_position.unsqueeze(1)  # [b, 5] → [b, 1, 5]
        x = self.encoder(x, source_position, receiver)
        x = self.decoder(x)
        return x


# =============================================================================
#  优化 1+2：Source Fourier Q + Pair KV
#  Q:  source Fourier → aggregate → single query
#  KV: F_w + Fourier(source) + Fourier(receiver)
# =============================================================================

class Encoder2D_CrossAttn_src_fourier_pairKV(nn.Module):
    """Q 侧 source Fourier，KV 侧 source + receiver 双 Fourier"""
    def __init__(self, in_emb_dim, out_seq_emb_dim, heads, depth,
                 cat_dim=5, n_freqs=32):
        super().__init__()
        dim_head = in_emb_dim // heads
        self.out_seq_emb_dim = out_seq_emb_dim
        self.dim_head = dim_head
        self.heads = heads
        self.in_emb_dim = in_emb_dim

        self.convblock0 = ConvBlock1D(350, 512, kernel_size=(10,), stride=(5,), padding=(3,))
        self.convblock1 = ConvBlock1D(512, 512, kernel_size=(3,), stride=(2,), padding=(1,))
        self.convblock1_1 = ConvBlock1D(512, 512, kernel_size=(3,), stride=(1,), padding=(1,))
        self.convblock2 = ConvBlock1D(512, 350, kernel_size=(3,), stride=(1,), padding=(1,))
        self.to_embedding = nn.Sequential(nn.Linear(100, in_emb_dim, bias=False),)

        # ---- Shared Fourier encoders ----
        self.source_fourier = FourierEncoder1D(out_dim=100, n_freqs=n_freqs)
        self.receiver_fourier = FourierEncoder1D(out_dim=100, n_freqs=n_freqs)

        # ---- Source: Fourier → Q ----
        self.source_to_q = nn.Linear(100, dim_head * heads, bias=False)
        inner_dim = dim_head * heads

        # ---- KV projection ----
        self.to_kv = nn.Linear(in_emb_dim, inner_dim * 2, bias=False)

        # ---- Norms ----
        self.k_norm = nn.InstanceNorm1d(dim_head)
        self.v_norm = nn.InstanceNorm1d(dim_head)

        self.to_out = nn.Sequential(
            nn.Linear(inner_dim, in_emb_dim),
            nn.Dropout(0.0)
        )

        self.emb_module = RotaryEmbedding(dim_head // 2, min_freq=1/64, scale=32)

        if depth - 1 > 4:
            self.self_transformer = TransformerCat(
                in_emb_dim, depth-1, heads, in_emb_dim, in_emb_dim,
                'galerkin', True, scale=[16, 8, 8] + [1] * (depth - 4),
                attention_init='orthogonal', cat_dim=cat_dim,
                relative_emb_dim=2)
        else:
            self.self_transformer = TransformerCat(
                in_emb_dim, depth-1, heads, in_emb_dim, in_emb_dim,
                'galerkin', True, scale=[16] * (depth-2) + [1],
                attention_init='orthogonal', cat_dim=cat_dim,
                relative_emb_dim=2)

        self.project_to_latent = nn.Sequential(
            nn.Linear(in_emb_dim, out_seq_emb_dim, bias=False))

    def norm_wrt_domain(self, x, norm_fn):
        b = x.shape[0]
        return rearrange(
            norm_fn(rearrange(x, 'b h n d -> (b h) n d')),
            '(b h) n d -> b h n d', b=b
        )

    def forward(self, x, source_position, receiver):
        bs, ns, time_length, nr = x.shape
        n2 = ns * nr
        d_half = self.dim_head // 2

        # ---- Wavefield ----
        x = x.permute(0, 1, 3, 2)
        x = x.flatten(1, 2)
        x = self.convblock0(x)
        x = self.convblock1(x)
        x = self.convblock1_1(x)
        x = self.convblock2(x)                              # F_w [b, 350, 100]

        # ---- Fourier encodings ----
        s_f = self.source_fourier(source_position.unsqueeze(-1))  # [b, ns, 100]
        r_f = self.receiver_fourier(receiver.unsqueeze(-1))       # [b, nr, 100]

        # ---- Q: source Fourier → aggregate → single token ----
        s_q = s_f.mean(dim=1, keepdim=True)                       # [b, 1, 100]
        q = self.source_to_q(s_q)                                  # [b, 1, inner_dim]
        q = rearrange(q, 'b n (h d) -> b h n d', h=self.heads)    # [b, h, 1, d_h]

        # ---- KV: F_w + source_f + receiver_f ----
        s_kv = s_f.unsqueeze(2).expand(-1, -1, nr, -1).reshape(bs, n2, 100)
        r_kv = r_f.unsqueeze(1).expand(-1, ns, -1, -1).reshape(bs, n2, 100)
        x = x + s_kv + r_kv                                       # [b, 350, 100]

        kv = self.to_kv(x).chunk(2, dim=-1)
        k, v = map(lambda t: rearrange(t, 'b n (h d) -> b h n d', h=self.heads), kv)

        # ---- RoPE ----
        # Q RoPE: source agg 坐标
        q_fx = self.emb_module.forward(s_q[..., 0], x.device)
        q_fy = self.emb_module.forward(s_q[..., 1], x.device)
        q_fx = repeat(q_fx, 'b n d -> b h n d', h=self.heads)
        q_fy = repeat(q_fy, 'b n d -> b h n d', h=self.heads)
        q_x, q_y = q[..., :d_half], q[..., d_half:]
        q_x = apply_rotary_pos_emb(q_x, q_fx)
        q_y = apply_rotary_pos_emb(q_y, q_fy)
        q = torch.cat([q_x, q_y], dim=-1)

        # K RoPE: source freq (first half) + receiver freq (second half)
        s_fx = self.emb_module.forward(source_position, x.device)         # [b, ns, d_half]
        s_fy = self.emb_module.forward(source_position, x.device)
        s_fx = s_fx.unsqueeze(2).expand(-1, -1, nr, -1).reshape(bs, n2, d_half)
        s_fy = s_fy.unsqueeze(2).expand(-1, -1, nr, -1).reshape(bs, n2, d_half)
        s_fx = repeat(s_fx, 'b n d -> b h n d', h=self.heads)
        s_fy = repeat(s_fy, 'b n d -> b h n d', h=self.heads)

        r_fx = self.emb_module.forward(receiver, x.device)                # [b, nr, d_half]
        r_fx = r_fx.unsqueeze(1).expand(-1, ns, -1, -1).reshape(bs, n2, d_half)
        r_fx = repeat(r_fx, 'b n d -> b h n d', h=self.heads)

        k_x, k_y = k[..., :d_half], k[..., d_half:]
        k_x = apply_rotary_pos_emb(k_x, s_fx)
        k_y = apply_rotary_pos_emb(k_y, r_fx)
        k = torch.cat([k_x, k_y], dim=-1)

        # ---- Attention ----
        k = self.norm_wrt_domain(k, self.k_norm)
        v = self.norm_wrt_domain(v, self.v_norm)

        dots = torch.matmul(k.transpose(-1, -2), v)
        out = torch.matmul(q, dots) * (1. / n2)
        out = rearrange(out, 'b h n d -> b n (h d)')
        out = self.to_out(out)

        x = x + out
        x = self.self_transformer.forward(x, s_q)
        x = self.project_to_latent(x)
        x = x.reshape(bs, 5, 70, self.out_seq_emb_dim)
        return x


class OFormerIvn_loc_src_fourier_pairKV(nn.Module):
    """优化 1+2：Source Fourier Q + Pair KV"""
    def __init__(self, **kwargs):
        super().__init__()
        self.encoder = Encoder2D_CrossAttn_src_fourier_pairKV(
            in_emb_dim=100, out_seq_emb_dim=70, heads=8, depth=4,
            cat_dim=5, n_freqs=32)
        self.decoder = InversionNet(last_kernel_size=[5, 6], last_stride=[4, 9], last_padding=1)

    def forward(self, x, source_position, receiver):
        x = self.encoder(x, source_position, receiver)
        x = self.decoder(x)
        return x


# =============================================================================
#  分离 K/V 注入方案
#
#  核心洞察：Key 决定"在哪匹配"，Value 决定"取什么内容"
#    K = W_kw(F_w) + W_kr(F_r)   receiver 帮助匹配决策
#    V = W_vw(F_w) + W_vr(F_r)   receiver 也可影响内容（独立权重）
#  波场和接收器各自有独立投影，不再共享同一组 W
# =============================================================================

class CrossLinearAttentionSepKV(nn.Module):
    """
    分离 K/V 的交叉注意力：wavefield 和 receiver 各有独立投影权重。

    与原文 CrossLinearAttention 的区别：
      原:  K,V = W_joint(F_w + F_r).chunk(2)  —— 一组权重同时处理波场和接收器
      新:  K = W_kw(F_w) + W_kr(F_r)          —— 分开投影再相加
           V = W_vw(F_w) + W_vr(F_r)

    F_r 在 K 和 V 路径上有独立的可学习变换，模型可以学到接收器位置对
    "匹配"和"内容提取"各自应该施加什么样的影响。
    """
    def __init__(self,
                 dim,
                 attn_type,
                 heads,
                 dim_head,
                 dropout=0.,
                 cat_dim=5,
                 relative_emb=True,
                 scale=32,
                 relative_emb_dim=2,
                 min_freq=1/64,
                 ):
        super().__init__()
        inner_dim = dim_head * heads
        self.inner_dim = inner_dim
        self.heads = heads
        self.dim_head = dim_head
        self.attn_type = attn_type

        # Q: source position only
        self.to_q = nn.Linear(cat_dim, inner_dim, bias=False)

        # 分离投影：wavefield 和 receiver 各自有权重
        self.to_k_wave = nn.Linear(dim, inner_dim, bias=False)
        self.to_v_wave = nn.Linear(dim, inner_dim, bias=False)
        self.to_k_receiver = nn.Linear(dim, inner_dim, bias=False)
        self.to_v_receiver = nn.Linear(dim, inner_dim, bias=False)

        if attn_type == 'galerkin':
            self.k_norm = nn.InstanceNorm1d(dim_head)
            self.v_norm = nn.InstanceNorm1d(dim_head)
        elif attn_type == 'fourier':
            self.q_norm = nn.InstanceNorm1d(dim_head)
            self.k_norm = nn.InstanceNorm1d(dim_head)

        self.to_out = nn.Sequential(
            nn.Linear(inner_dim, dim),
            nn.Dropout(dropout)
        )

        self.relative_emb = relative_emb
        self.relative_emb_dim = relative_emb_dim
        if relative_emb:
            self.emb_module = RotaryEmbedding(
                dim_head // relative_emb_dim, min_freq=min_freq, scale=scale
            )

    def norm_wrt_domain(self, x, norm_fn):
        b = x.shape[0]
        return rearrange(
            norm_fn(rearrange(x, 'b h n d -> (b h) n d')),
            '(b h) n d -> b h n d', b=b
        )

    def forward(self, z, pos, F_r, x_pos=None, z_pos=None):
        """
        Args:
            z:     [b, n2, dim]  波场特征 F_w
            pos:   [b, n1, cat_dim]  source position → Q
            F_r:   [b, n2, dim]  接收器特征（已 expand 到 grid）
            x_pos: Q 的 RoPE 坐标
            z_pos: K 的 RoPE 坐标
        Returns:
            out: [b, n1, dim]
        """
        n2 = z.shape[1]

        # ---- Q: source only ----
        q = self.to_q(pos)
        q = rearrange(q, 'b n (h d) -> b h n d', h=self.heads)

        # ---- K: W_kw(F_w) + W_kr(F_r) ----
        k_wave = self.to_k_wave(z)                      # [b, n2, inner_dim]
        k_recv = self.to_k_receiver(F_r)                 # [b, n2, inner_dim]
        k = k_wave + k_recv
        k = rearrange(k, 'b n (h d) -> b h n d', h=self.heads)

        # ---- V: W_vw(F_w) + W_vr(F_r) ----
        v_wave = self.to_v_wave(z)                      # [b, n2, inner_dim]
        v_recv = self.to_v_receiver(F_r)                 # [b, n2, inner_dim]
        v = v_wave + v_recv
        v = rearrange(v, 'b n (h d) -> b h n d', h=self.heads)

        # ---- RoPE ----
        if self.relative_emb:
            if self.relative_emb_dim == 2:
                q_fx = self.emb_module.forward(x_pos[..., 0], pos.device)
                q_fy = self.emb_module.forward(x_pos[..., 1], pos.device)
                q_fx = repeat(q_fx, 'b n d -> b h n d', h=self.heads)
                q_fy = repeat(q_fy, 'b n d -> b h n d', h=self.heads)
                q = apply_2d_rotary_pos_emb(q, q_fx, q_fy)

                if z_pos is not None:
                    z_fx = self.emb_module.forward(z_pos[..., 0], z.device)
                    z_fy = self.emb_module.forward(z_pos[..., 1], z.device)
                    z_fx = repeat(z_fx, 'b n d -> b h n d', h=self.heads)
                    z_fy = repeat(z_fy, 'b n d -> b h n d', h=self.heads)
                    k = apply_2d_rotary_pos_emb(k, z_fx, z_fy)

            elif self.relative_emb_dim == 1:
                q_f = self.emb_module.forward(x_pos[..., 0], pos.device)
                q_f = repeat(q_f, 'b n d -> b h n d', h=self.heads)
                q = apply_rotary_pos_emb(q, q_f)

                if z_pos is not None:
                    z_f = self.emb_module.forward(z_pos[..., 0], pos.device)
                    z_f = repeat(z_f, 'b n d -> b h n d', h=self.heads)
                    k = apply_rotary_pos_emb(k, z_f)

        # ---- Norms ----
        if self.attn_type == 'galerkin':
            k = self.norm_wrt_domain(k, self.k_norm)
            v = self.norm_wrt_domain(v, self.v_norm)
        else:
            q = self.norm_wrt_domain(q, self.q_norm)
            k = self.norm_wrt_domain(k, self.k_norm)

        # ---- Linear attention ----
        dots = torch.matmul(k.transpose(-1, -2), v)
        out = torch.matmul(q, dots) * (1. / n2)
        out = rearrange(out, 'b h n d -> b n (h d)')
        out = self.to_out(out)

        return out


class Encoder2D_CrossAttn_sepKV(nn.Module):
    """
    Encoder with separated K/V projections.

    Pipeline:
      F_w = Conv1D(wavefield)               [b, 350, 100]
      F_r = Fourier(receiver) → expand      [b, 350, 100]
      Q   = to_q(source_position)           [b, 1, 96]
      K   = W_kw(F_w) + W_kr(F_r)           [b, 350, 96]
      V   = W_vw(F_w) + W_vr(F_r)           [b, 350, 96]
    """
    def __init__(self, in_emb_dim, out_seq_emb_dim, heads, depth,
                 cat_dim=5, n_freqs=32):
        super().__init__()
        self.out_seq_emb_dim = out_seq_emb_dim
        self.convblock0 = ConvBlock1D(350, 512, kernel_size=(10,), stride=(5,), padding=(3,))
        self.convblock1 = ConvBlock1D(512, 512, kernel_size=(3,), stride=(2,), padding=(1,))
        self.convblock1_1 = ConvBlock1D(512, 512, kernel_size=(3,), stride=(1,), padding=(1,))
        self.convblock2 = ConvBlock1D(512, 350, kernel_size=(3,), stride=(1,), padding=(1,))
        self.to_embedding = nn.Sequential(nn.Linear(100, in_emb_dim, bias=False),)

        self.fourier_encoder = FourierEncoder1D(out_dim=100, n_freqs=n_freqs, scale=1.0)

        if cat_dim > 1:
            self.relative_emb_dim = 2
        else:
            self.relative_emb_dim = 1

        self.cross_attention = CrossLinearAttentionSepKV(
            dim=in_emb_dim,
            attn_type='galerkin',
            heads=heads,
            dim_head=in_emb_dim // heads,
            dropout=0.,
            cat_dim=cat_dim,
            relative_emb=True,
            scale=32,
            relative_emb_dim=self.relative_emb_dim,
            min_freq=1/64
        )

        if depth - 1 > 4:
            self.self_transformer = TransformerCat(
                in_emb_dim, depth-1, heads, in_emb_dim, in_emb_dim,
                'galerkin', True, scale=[16, 8, 8] + [1] * (depth - 4),
                attention_init='orthogonal', cat_dim=cat_dim,
                relative_emb_dim=self.relative_emb_dim)
        else:
            self.self_transformer = TransformerCat(
                in_emb_dim, depth-1, heads, in_emb_dim, in_emb_dim,
                'galerkin', True, scale=[16] * (depth-2) + [1],
                attention_init='orthogonal', cat_dim=cat_dim,
                relative_emb_dim=self.relative_emb_dim)

        self.project_to_latent = nn.Sequential(
            nn.Linear(in_emb_dim, out_seq_emb_dim, bias=False))

    def forward(self, x, source_position, receiver):
        bs, n_source, time_length, n_receiver = x.shape

        # ---- Wavefield ----
        x = x.permute(0, 1, 3, 2)
        x = x.flatten(1, 2)
        x = self.convblock0(x)
        x = self.convblock1(x)
        x = self.convblock1_1(x)
        x = self.convblock2(x)                              # F_w [b, 350, 100]

        # ---- Receiver Fourier → expand ----
        F_r = self.fourier_encoder(receiver.unsqueeze(-1))  # [b, 70, 100]
        F_r = F_r.repeat(1, n_source, 1)                    # [b, 350, 100]

        # ---- Cross-attention with separated K/V ----
        out = self.cross_attention(
            z=x,
            pos=source_position,
            F_r=F_r,
            x_pos=source_position,
            z_pos=source_position
        )

        x = x + out
        x = self.self_transformer.forward(x, source_position)
        x = self.project_to_latent(x)
        x = x.reshape(bs, 5, 70, self.out_seq_emb_dim)
        return x


class OFormerIvn_loc_sepKV(nn.Module):
    """分离 K/V 投影模型

    输入格式与其他模型一致：
        source_position: [b, 5]  → unsqueeze(1) → [b, 1, 5]
        receiver:        [b, 70]
    """
    def __init__(self, **kwargs):
        super().__init__()
        self.encoder = Encoder2D_CrossAttn_sepKV(
            in_emb_dim=100, out_seq_emb_dim=70, heads=8, depth=4,
            cat_dim=5, n_freqs=32)
        self.decoder = InversionNet(last_kernel_size=[5, 6], last_stride=[4, 9], last_padding=1)

    def forward(self, x, source_position, receiver):
        source_position = source_position.unsqueeze(1)
        x = self.encoder(x, source_position, receiver)
        x = self.decoder(x)
        return x


model_dict = {
    'OFormerIvn_loc':OFormerIvn_loc,
    'OFormerIvn_loc_source_and_receiver':OFormerIvn_loc_source_and_receiver,
    'OFormerIvn_loc_concat_SR':OFormerIvn_loc_concat_SR,
    'OFormerIvn_loc_grid':OFormerIvn_loc_grid,
    'OFormerIvn_loc_grid_rec_kv':OFormerIvn_loc_grid_rec_kv,
    'OFormerIvn_loc_rec_kv_fourier':OFormerIvn_loc_rec_kv_fourier,
    'OFormerIvn_loc_rec_kv_fourier_large_inversionnet':OFormerIvn_loc_rec_kv_fourier_large_inversionnet,
    'OFormerIvn_loc_rec_kv_fourier_large_inversionnet_sa2':OFormerIvn_loc_rec_kv_fourier_large_inversionnet_sa2,
    'OFormerIvn_src_rec_wav_tri_kv_fourier':OFormerIvn_src_rec_wav_tri_kv_fourier,
    'OFormerIvn_src_rec_wav_pair_kv_fourier':OFormerIvn_src_rec_wav_pair_kv_fourier,
    'OFormerIvn_loc_rec_kv_fourier_gated':OFormerIvn_loc_rec_kv_fourier_gated,
    'OFormerIvn_loc_rec_kv_fourier_channel_scale':OFormerIvn_loc_rec_kv_fourier_channel_scale,
    'OFormerIvn_loc_rec_kv_fourier_rec_dep_gate':OFormerIvn_loc_rec_kv_fourier_rec_dep_gate,
    'OFormerIvn_loc_srcQ_pairKV':OFormerIvn_loc_srcQ_pairKV,
    'OFormerIvn_loc_src_fourier_Q':OFormerIvn_loc_src_fourier_Q,
    'OFormerIvn_loc_deeponet_query':OFormerIvn_loc_deeponet_query,
    'OFormerIvn_loc_pairKV':OFormerIvn_loc_pairKV,
    'OFormerIvn_loc_src_fourier_pairKV':OFormerIvn_loc_src_fourier_pairKV,
    'OFormerIvn_loc_sepKV':OFormerIvn_loc_sepKV,
    'OFormerIvn_loc_receiver_kv':OFormerIvn_loc_receiver_kv,
    'OFormerIvn_loc_xz':OFormerIvn_loc_xz,
    'OFormerIvn_loc_xz_marmousi':OFormerIvn_loc_xz_marmousi,
    'OFormerIvn_f':OFormerIvn_f,
    'OFormerIvn_loc_3TOKENIZER': OFormerIvn_loc_3TOKENIZER,
    'OFormerIvn_loc_no_attention': OFormerIvn_loc_no_attention,
    'OFormerIvn_loc_5_attention':OFormerIvn_loc_5_attention,
    'OFormerIvn_loc_3_attention':OFormerIvn_loc_3_attention,
}