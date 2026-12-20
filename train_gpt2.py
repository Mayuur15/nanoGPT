import math
import torch 
import torch.nn as nn
from dataclasses import dataclass
from torch.nn import functional as F
import tiktoken
import time

device = 'cpu'
if torch.cuda.is_available():
    device = 'cuda'
print(f"Using device : {device}")

class CasualSelfAttention(nn.Module):
    def __init__(self,config):
        super().__init__()
        self.c_attn = nn.Linear(config.n_embd,3*config.n_embd)
        self.c_proj = nn.Linear(config.n_embd , config.n_embd)
        self.n_head = config.n_head
        self.n_embd = config.n_embd
    def forward(self,x):
        B,T,C = x.size()

        qkv = self.c_attn(x)
        q,k,v = qkv.split(self.n_embd, dim = 2)
        k = k.view(B,T,self.n_head,C//self.n_head).transpose(1,2)
        q = q.view(B,T,self.n_head,C//self.n_head).transpose(1,2)
        v = v.view(B,T,self.n_head,C//self.n_head).transpose(1,2)

        #att = (q @ k.transpose(-2,-1)) * (1.0 / math.sqrt(k.size(-1)))
        #mask = torch.tril(torch.ones(T,T,device=x.device)).view(1,1,T,T)
        #att = att.masked_fill(mask == 0, float('-inf'))
        #att = torch.nn.functional.softmax(att,dim=-1)
        #y = att @ v
        y = F.scaled_dot_product_attention(q,k,v,is_causal=True)
        

        y = y.transpose(1,2).contiguous().view(B,T,C)
        y = self.c_proj(y)
        return y


class MLP(nn.Module):
    def __init__(self,config):
        super().__init__()
        self.c_fc = nn.Linear(config.n_embd, 4*config.n_embd)
        self.gelu = nn.GELU(approximate = 'tanh')
        self.c_proj = nn.Linear(config.n_embd*4,config.n_embd)
    def forward(self,x):
        x = self.c_fc(x)
        x = self.gelu(x)
        x = self.c_proj(x)
        return x

class Block(nn.Module):
    def __init__(self,config):
        super().__init__()
        self.ln_1 = nn.LayerNorm(config.n_embd)
        self.attn = CasualSelfAttention(config)
        self.ln_2 = nn.LayerNorm(config.n_embd)
        self.mlp = MLP(config)
    def forward(self,x):
        x = x + self.attn(self.ln_1(x))
        x = x + self.mlp(self.ln_2(x))
        return x
    
@dataclass
class GPTconfig:
    block_size: int = 1024
    vocab_size: int = 50257
    n_layers: int = 12
    n_head: int = 12
    n_embd: int = 768

class GPT(nn.Module):

    def __init__(self , config):
        super().__init__()
        self.config  = config

        self.transformer = nn.ModuleDict(dict(
            wte = nn.Embedding(config.vocab_size,config.n_embd),
            wpe = nn.Embedding(config.block_size, config.n_embd),
            h = nn.ModuleList([Block(config) for _ in range(config.n_layers)]),
            ln_f = nn.LayerNorm(config.n_embd) #whats layernorm
        ))
        self.lm_head = nn.Linear(config.n_embd , config.vocab_size)
        self.transformer.wte.weight = self.lm_head.weight #why


    def forward(self, idx,targets = None):
        B,T = idx.size()
        tok_emb = self.transformer.wte(idx)
        pos = torch.arange(0,T,dtype = torch.long,device = idx.device) #Because PyTorch uses torch.long (64-bit integers) for tensor indices.
        pos_emb = self.transformer.wpe(pos)
        x = tok_emb+pos_emb
        for block in self.transformer.h:
            x = block(x)
        x = self.transformer.ln_f(x)
        logits = self.lm_head(x)
        loss = None
        if targets is not None:
            loss = F.cross_entropy(logits.view(-1, logits.size(-1)), targets.view(-1))
        return logits, loss


class DataLoaderLite:
    def __init__(self,B,T):
        self.B = B
        self.T = T

        with open('input.txt' , 'r') as f:
            text = f.read()
        enc = tiktoken.get_encoding('gpt2')
        tokens = enc.encode(text)
        self.tokens = torch.tensor(tokens)

        self.current_position = 0
    def next_batch(self):
        B , T =self.B , self.T

        buf = self.tokens[self.current_position : self.current_position + B*T+1]
        x = (buf[:-1]).view(B,T)
        y = (buf[1:]).view(B,T)
        self.current_position += B*T
        if self.current_position + B*T+1 >= len(self.tokens):
            self.current_position = 0
        return x , y

max_lr = 6e-4
min_lr = max_lr/10
warmup_steps = 10
max_steps = 50
def get_lr(step):
    if step <  warmup_steps:
        return max_lr * step / warmup_steps
    if step > max_steps:
        return min_lr
    return min_lr + (max_lr - min_lr) * (1 + math.cos(math.pi * (step - warmup_steps) / (max_steps - warmup_steps))) / 2
torch.set_float32_matmul_precision('high')
model = GPT(GPTconfig(vocab_size=50304))
model.to(device)
model = torch.compile(model)
train_loader = DataLoaderLite(1 ,1024)

optimizer = torch.optim.AdamW(model.parameters(),lr = 3e-4,betas=(0.9,0.95),eps=1e-8)
for step in range(max_steps):
    t0 = time.time()
    optimizer.zero_grad()
    x , y = train_loader.next_batch()
    x,y = x.to(device) , y.to(device)
    with torch.autocast(device_type=device,dtype= torch.bfloat16):
        logits, loss = model(x,y)
    loss.backward()
    norm = torch.nn.utils.clip_grad_norm_(model.parameters(),1.0)
    lr = get_lr(step)
    for param_group in optimizer.param_groups:
        param_group['lr'] = lr
    optimizer.step()
    torch.cuda.synchronize()
    t1 = time.time()
    dt = (t1-t0)*1000
    tok_sec = (train_loader.B * train_loader.T)/(t1-t0)
    print(f"step {step} loss is {loss.item()} time is {dt} tok per sec is {tok_sec} norm is {norm}")



    

    