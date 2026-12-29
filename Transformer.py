import math
import time
import torch
import numpy as np
import torch.nn as nn
import torch.optim as optim
import torch.nn.functional as F

class Embedding(nn.Module):
    def __init__(self, bs, dsource):
        super(Embedding, self).__init__()
        self.bs = bs
        output_size=(1, dsource) 
        self.output_size = output_size
        # create an independent parameter vector for each batch item
        self.embeddings = nn.Parameter(torch.randn(bs, *output_size),requires_grad= True)# [bs,1,embeded_size,rec]
        

    def forward(self,x):
        # use the embedded parameter vector as output
        result = self.embeddings
        return result

# positional encoding
class PositionalEncoding(nn.Module):
    def __init__(self, d_model, rec=35):
        # compute positional encoding
        pe = torch.zeros(rec, d_model)
        position = torch.arange(0, rec, dtype=torch.float).unsqueeze(1)
        div_term = torch.exp(torch.arange(0, d_model, 2).float() * (-torch.log(torch.tensor(10000.0)) / d_model))
        pe[:, 0::2] = torch.sin(position * div_term)
        pe[:, 1::2] = torch.cos(position * div_term)
        self.register_buffer('pe', pe)

    def forward(self, x):
        [bs, time]=x.shape # [bs, 5, 1000, 70]
        pe = self.pe [x.size(1), time]  
        """
        pe_all = pe
        for _ in range(1,bs):
            pe_all = torch.cat((pe_all, pe),0)
        #print("pe_all ",pe_all.shape)
        """
        return x + pe
""" 
x = torch.zeros((5000,1,800,35))
embed = Embedding(bs = 5000,rec = 35,embedded_size=128)
x_embed = embed(x)
#print("x_embed :",x_embed.shape)
pos_encoder = PositionalEncoding(d_model = 128,rec=35)
# 应用位置编码
pos_emb = pos_encoder(x_embed)
#print("pos_emb :",pos_emb.shape)



# source = torch.tensor([0,1,2])
embedding_dim = 128
x = torch.zeros((1,800,35))
pos_encoder = PositionalEncoding(embedding_dim,time = 1)
# 应用位置编码
pos_emb = pos_encoder(x)
#print("to spare emb -- positional encoding",pos_emb)
print("positional encoding shape :",pos_emb.shape)


spare_emb = torch.zeros((x.shape[0],source.shape[0],embedding_dim))
embedding = nn.Embedding(source.shape[0],embedding_dim) 
spare_emb_0 = embedding(source) 
#print("embedding: ",spare_emb)
spare_emb_0=spare_emb_0.reshape((1,3,embedding_dim))
spare_emb = spare_emb_0
for i in range(1,x.shape[0]):
    spare_emb = torch.cat((spare_emb,spare_emb_0),0)
print("embedding shape: ",spare_emb.shape)
# 位置编码
"""
"""
pos_emb_0 = torch.stack([pos_emb],-2)
pos_emb = pos_emb_0
print("positional encoding shape :",pos_emb_0.shape)
for i in range(1,x.shape[-2]):
    pos_emb = torch.cat([pos_emb, pos_emb_0],-2)
print("after stack:", pos_emb.shape)
x = torch.cat((x,pos_emb),-1)
print(x.shape)
"""


"""
# 示例用法
d_model = 512
time = 100
num_heads = 8


# 示例输入序列
input_sequence = torch.randn(5, time, d_model)

# 位置编码
pos_encoder = PositionalEncoding(d_model, time)
# 应用位置编码
input_sequence = pos_encoder(input_sequence)

# print("输入序列的位置编码:")
# print(input_sequence.shape)
"""

# multi-head attention
class MultiHeadAttention(nn.Module):
    def __init__(self, d_model, num_heads):
        super(MultiHeadAttention, self).__init__()
        self.num_heads = num_heads
        self.d_model = d_model
        assert d_model % num_heads == 0
        self.depth = d_model // num_heads
        
        # linear projections for query, key, value
        self.query_linear = nn.Linear(d_model, d_model)
        self.key_linear = nn.Linear(d_model, d_model)
        self.value_linear = nn.Linear(d_model, d_model)

        # output linear projection
        self.output_linear = nn.Linear(d_model, d_model)
    
    def split_heads(self, x):
      batch_size,d_source,seq_length,d_model = x.size()
      return x.view(batch_size,d_source * seq_length, self.num_heads, self.depth).transpose(1, 2)
    
    def forward(self, query, key, value, mask=None):
        
        # linear projection
        query = self.query_linear(query)
        key = self.key_linear(key)
        value = self.value_linear(value)
        
        # split heads
        query = self.split_heads(query)
        key = self.split_heads(key)
        value = self.split_heads(value)
        
        # scaled dot-product attention
        mid = key.transpose(-2, -1)
        scores = torch.matmul(query, mid) / math.sqrt(self.depth)
        
        # apply mask if provided
        if mask is not None:
            scores += scores.masked_fill(mask == 0, -1e9)
        
        # compute attention weights and apply softmax
        attention_weights = torch.softmax(scores, dim=-1)
        
        # apply attention to values
        attention_output = torch.matmul(attention_weights, value)
        
        # merge heads
        batch_size, _, seq_length, d_k = attention_output.size()
        attention_output = attention_output.transpose(1, 2).contiguous().view(batch_size,
        seq_length, self.d_model)
        
        # linear projection
        attention_output = self.output_linear(attention_output)
        
        return attention_output
"""
# 示例用法
d_model = 512
time = 100
num_heads = 8
d_ff = 2048

# 多头注意力
multihead_attn = MultiHeadAttention(d_model, num_heads)

# 示例输入序列
input_sequence = torch.randn(5, time, d_model)

# 多头注意力
attention_output= multihead_attn(input_sequence, input_sequence, input_sequence)
print("attention_output shape:", attention_output.shape)

"""
# feed-forward network
class FeedForward(nn.Module):
    def __init__(self, d_model, d_ff):
        super(FeedForward, self).__init__()
        self.linear1 = nn.Linear(d_model, d_ff)
        self.linear2 = nn.Linear(d_ff, d_model)
        self.relu = nn.ReLU()

    def forward(self, x):
        # linear layer 1
        x = self.relu(self.linear1(x))
        
        # linear layer 2
        x = self.linear2(x)
        
        return x
"""
# 示例用法
d_model = 512
time = 100
num_heads = 8
d_ff = 2048

# 示例输入序列
input_sequence = torch.randn(5, time, d_model)

# * model first
# 多头注意力
multihead_attn = MultiHeadAttention(d_model, num_heads)
# 前馈网络
ff_network = FeedForward(d_model, d_ff)


# 多头注意力结果
attention_output= multihead_attn(input_sequence, input_sequence, input_sequence)
# 前馈网络结果
output_ff = ff_network(attention_output)

print('input_sequence',input_sequence.shape)
print("output_ff", output_ff.shape)
"""

# transformer encoder
class EncoderLayer(nn.Module):
    def __init__(self, d_model, num_heads, d_ff, dropout):
        super(EncoderLayer, self).__init__()
        self.self_attention = MultiHeadAttention(d_model, num_heads)
        self.feed_forward = FeedForward(d_model, d_ff)
        self.norm1 = nn.LayerNorm(d_model)
        self.norm2 = nn.LayerNorm(d_model)
        self.dropout = nn.Dropout(dropout)
    
    def forward(self, x, mask):
        batch_size, d_source, seq_length, d_model = x.shape
        # apply positional encoding
        # self-attention layer

        attention_output= self.self_attention(x, x, x, mask) # q, k, v, mask

        attention_output = self.dropout(attention_output)
        if attention_output.shape != x.shape:
            d_source = x.shape[1]
            attention_output = attention_output.view(batch_size,d_source, seq_length, d_model )
        x = x + attention_output
        x = self.norm1(x)
        
        # feed-forward layer
        feed_forward_output = self.feed_forward(x)
        feed_forward_output = self.dropout(feed_forward_output)
        if attention_output.shape != x.shape:
            attention_output=attention_output.unsqueeze(1)
        x = x + feed_forward_output
        x = self.norm2(x)
        return x
"""
#### test example ####
d_model = 512
time = 100
num_heads = 8
d_ff = 2048
dropout = 0.1
num_heads = 8
num_layers = 6

# 示例输入序列

data = np.load('./dataLoading/data1.npy')
src_data = torch.tensor(data[:,0,:,:].transpose(0,2,1))
d_model = src_data.shape[2]
#print("src_data size:",src_data.shape)
input_sequence = src_data#torch.randn(1, time, d_model)
#print("input_sequence shape",input_sequence.shape)

# 多头注意力模型
encoder_layers = nn.ModuleList([EncoderLayer(d_model, num_heads, d_ff, dropout) for _ in range(num_layers)])
encoder_layer = EncoderLayer(d_model, num_heads, d_ff, 0.1)
# 多头注意力结果
encoder_output = input_sequence
for enc_layer in encoder_layers:
    encoder_output = enc_layer(encoder_output, None)
Linear = nn.Linear(d_model, 1000)
output = Linear(encoder_output[:,:,:])
#encoder_output= encoder_layer(input_sequence, None)
#print("encoder output shape",encoder_output.shape)
#print("encoder output shape:", encoder_output.shape)
#print("output shape",output.shape)

"""