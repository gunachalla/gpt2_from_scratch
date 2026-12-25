from dataclasses import dataclass
import math
import torch
import torch.nn as nn
from torch.nn import functional as F

# --------
class MLP(nn.Module):

    def __init__(self, config):
        super().__init__()
        self.c_fc = nn.Linear(config.n_embd, 4 * config.n_embd)
        self.gelu = nn.GELU(approximate = 'tanh')
        self.c_proj = nn.Linear(4 * config.n_embd, config.n_embd)

    def forward(self, x):
        x = self.c_fc(x)
        x = self.gelu(x)
        x = self.c_proj(x)
        return x


class Head(nn.Module):
    """ Helper Module : Does the Attention for one head """
    def forward(self, q, k, v, mask):
        B, T, hs = q.shape
        att = (q @ k.transpose(-2, -1)) * (1.0/ math.sqrt(hs))
        att = att.masked_fill(mask[:T, :T] == 0, float('-inf'))
        att = F.softmax(att, dim = -1)
        return att @ v


class CasualSelfAttention(nn.Module):

    def __init__(self, config):
        super().__init__()
        self.c_attn = nn.Linear(config.n_embd, 3 * config.n_embd)
        self.c_proj = nn.Linear(config.n_embd, config.n_embd)
        self.n_head = config.n_head
        self.n_embd = config.n_embd
        self.register_buffer("bias", torch.tril(torch.ones(config.block_size,config.block_size)).view(1,1,config.block_size, config.block_size))

        self.head = Head()

    def forward(self, x):
        B, T, C = x.size()
        hs = C // self.n_head
        q, k, v = self.c_attn(x).split(self.n_embd, dim = 2)

        head_outputs = []
        for i in range(self.n_head):
            q_i = q[:, :, i*hs : (i+1)* hs]
            k_i = k[:, :, i*hs : (i+1)* hs]
            v_i = v[:, :, i*hs : (i+1)* hs]
            head_outputs.append(self.head(q_i, k_i, v_i, self.bias[0,0]))

        y = torch.cat(head_outputs, dim = -1)
        return self.c_proj(y)



class Block(nn.Module):

    def __init__(self,config):
        super().__init__()
        self.ln_1 = nn.LayerNorm(config.n_embd)
        self.attn = CasualSelfAttention(config)
        self.ln_2 = nn.LayerNorm(config.n_embd)
        self.mlp = MLP(config)

    def forward(self, x):
        x = x + self.attn(self.ln_1(x))
        x = x + self.mlp(self.ln_2(x))
        return x


@dataclass
class GPTConfig:
    vocab_size: int = 50257
    block_size: int = 1024 # max seq length
    n_layer: int = 12
    n_head: int = 12
    n_embd: int = 768 # embedding dimension


class GPT(nn.Module):

    def __init__(self, config):
        super().__init__()
        self.config = config

        self.transformer = nn.ModuleDict(dict(
            wte = nn.Embedding(config.vocab_size, config.n_embd),
            wpe = nn.Embedding(config.block_size, config.n_embd),
            h = nn.ModuleList(Block(config) for _ in range(config.n_layer)),  ## This Block contains the actual masked multi head attention and feed forward nn and layer norms
            ln_f = nn.LayerNorm(config.n_embd),
        ))
        self.lm_head = nn.Linear(config.n_embd, config.vocab_size, bias = False)


    def forward(self, idx, targets = None):   # idx - token indices
        # idx shape - (B, T)
        B, T = idx.shape
        assert T <= self.config.block_size, f"Cannot forward seq of len {T} block size is {self.config.block_size} "
        pos = torch.arange(0,T, dtype = torch.long, device = idx.device)
        pos_emb = self.transformer.wpe(pos) # pos emb shape - (T, n_embd)
        tok_emb = self.transformer.wte(idx) # tok emb shape - (B, T, n_embd) since idx starts with B sentences with T tokens each.
        x = pos_emb + tok_emb
        # forward the x through the transformers
        for block in self.transformer.h: #transformer.h is basically the h blocks of the 12 transformers and if we see the above def in the self.transformers we can see that this is implementing the forward defined in the Block.
            x = block(x)
        # Final Layer norm
        x = self.transformer.ln_f(x)
        logits = self.lm_head(x) # Shape - (B, T, vocab_size) if we apply the softmax on  the vocab size we get the next word from teh vocab i.e the one word thats going to come next from the vocab_size number of words.
        loss = None
        if targets is not None:
            loss = F.cross_entropy(logits.view(-1, logits.size(-1)), targets.view(-1)) # Basically calculating the cross entropy loss of the new token the model is giving and the target...
        return logits, loss



    @classmethod
    def from_pretrained(cls, model_type):
        """Loads pretrained GPT-2 model weights from huggingface"""
        assert model_type in {'gpt2', 'gpt2-medium', 'gpt2-large', 'gpt2-xl'}
        from transformers import GPT2LMHeadModel
        print("loading weights from pretrained gpt: %s" % model_type)

        # n_layer, n_head and n_embd are determined from model_type
        config_args = {
            'gpt2':         dict(n_layer=12, n_head=12, n_embd=768),  # 124M params
            'gpt2-medium':  dict(n_layer=24, n_head=16, n_embd=1024), # 350M params
            'gpt2-large':   dict(n_layer=36, n_head=20, n_embd=1280), # 774M params
            'gpt2-xl':      dict(n_layer=48, n_head=25, n_embd=1600), # 1558M params
        }[model_type]
        config_args['vocab_size'] = 50257 # always 50257 for GPT model checkpoints
        config_args['block_size'] = 1024  # always 1024 for GPT model checkpoints
        # create a from-scratch initialized minGPT model
        config = GPTConfig(**config_args)
        model = GPT(config)
        sd = model.state_dict()
        sd_keys = sd.keys()
        sd_keys = [k for k in sd_keys if not k.endswith('.attn.bias')] # discard this mask / buffer, not a param

        # init a huggingface/transformers model
        model_hf = GPT2LMHeadModel.from_pretrained(model_type)
        sd_hf = model_hf.state_dict()

        # copy while ensuring all of the parameters are aligned and match in names and shapes
        sd_keys_hf = sd_hf.keys()
        sd_keys_hf = [k for k in sd_keys_hf if not k.endswith('.attn.masked_bias')] # ignore these, just a buffer
        sd_keys_hf = [k for k in sd_keys_hf if not k.endswith('.attn.bias')] # same, just the mask (buffer)
        transposed = ['attn.c_attn.weight', 'attn.c_proj.weight', 'mlp.c_fc.weight', 'mlp.c_proj.weight']
        # basically the openai checkpoints use a "Conv1D" module, but we only want to use a vanilla Linear
        # this means that we have to transpose these weights when we import them
        assert len(sd_keys_hf) == len(sd_keys), f"mismatched keys: {len(sd_keys_hf)} != {len(sd_keys)}"
        for k in sd_keys_hf:
            if any(k.endswith(w) for w in transposed):
                # special treatment for the Conv1D weights we need to transpose
                assert sd_hf[k].shape[::-1] == sd[k].shape
                with torch.no_grad():
                    sd[k].copy_(sd_hf[k].t())
            else:
                # vanilla copy over the other parameters
                assert sd_hf[k].shape == sd[k].shape
                with torch.no_grad():
                    sd[k].copy_(sd_hf[k])

        return model

# ------------------
device = "cpu"
if torch.cuda.is_available():
    device = "cuda"
elif torch.backends.mps.is_available():
    device = "mps"
print(f"Using device: {device}")


# Getting a data batch.

import tiktoken
enc = tiktoken.get_encoding('gpt2')
with open('input.txt', 'r') as f:
  text = f.read()
text = text[:1000]
tokens = enc.encode(text)
B, T = 4, 32
buf = torch.tensor(tokens[:B*T+1])
x = buf[:-1].view(B, T)
y = buf[1:].view(B, T)
print(x)
print(y)

x = x.to(device)
y = y.to(device)



#model = initialized.
model = GPT(GPTConfig())
model.to(device)
logits, loss = model(x,y)

print(loss)  # we expect this to be -ln(1/50257) i.e since the model is untrained and nnext token is completely random.




# --------------
model.eval()
num_return_sequences = 5
max_length = 30



# import tiktoken
# enc = tiktoken.get_encoding('gpt2')
# tokens = enc.encode("hey, there. How are ya doing!")
# tokens = torch.tensor(tokens, dtype=torch.long)
# tokens = tokens.unsqueeze(0).repeat(num_return_sequences, 1)
# x = tokens.to('cuda')

# # generating the 5 different outputs for the sentence. x is (B, T), B = 5 and T = 9 , 20342, 11, 612, 13, 1374, 389, 21349, 1804, 0 here in this case.
# # seed = 42
# torch.manual_seed(42)
# torch.cuda.manual_seed(42)

# while x.size(1) < max_length:   # max_length here is 30
#     # forward the model for logits
#     with torch.no_grad():
#         logits = model(x) # (B, T, vocab_size)
#         # take the logits at the last position
#         logits = logits[:, -1, :] # we dont need the T here at atlll so skipping that we just need the values for vocab_size corresponding to each batch
#         # get the probabilities
#         prob = F.softmax(logits, dim = 1)
#         # do the top_k sampling of 50
#         # top_kprobs here becomes (5,50) topk_indices is (5,50)
#         topk_probs, topk_indices = torch.topk(prob, 50, dim = -1)
#         # select a token from top k probabilities
#         ix = torch.multinomial(topk_probs, 1)
#         # take the corresponding indices
#         xcol = torch.gather(topk_indices, -1, ix)
#         # append to sequence
#         x = torch.cat((x, xcol), dim=1)

# for i in range(num_return_sequences):
#     tokens = x[i, :max_length].tolist()
#     decoded = enc.decode(tokens)
#     print(">", decoded)
