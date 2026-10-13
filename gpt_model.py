"""
The GPT model itself, written from scratch (book chapters 3, 4 and 5).

Everything a "ChatGPT-like" model is made of lives in this one file:
  - MultiHeadAttention  (ch03) : lets every token look at the tokens before it
  - LayerNorm, GELU, FeedForward (ch04) : the standard building blocks
  - TransformerBlock    (ch04) : attention + feed-forward, with shortcuts
  - GPTModel            (ch04) : embeddings -> N transformer blocks -> vocabulary scores
  - generate            (ch05) : turns the model into a text generator
"""

import torch
import torch.nn as nn


# Model sizes of the original OpenAI GPT-2 family. We build the same shapes
# so that OpenAI's pretrained weights fit into our code exactly.
BASE_CONFIG = {
    "vocab_size": 50257,     # number of tokens in the GPT-2 BPE tokenizer
    "context_length": 1024,  # max tokens the model can see at once
    "drop_rate": 0.0,        # dropout (0 when finetuning pretrained weights)
    "qkv_bias": True,        # GPT-2 uses bias terms in the Q/K/V projections
}

MODEL_CONFIGS = {
    "small": {"emb_dim": 768, "n_layers": 12, "n_heads": 12},    # 124M params
    "medium": {"emb_dim": 1024, "n_layers": 24, "n_heads": 16},  # 355M params
    "large": {"emb_dim": 1280, "n_layers": 36, "n_heads": 20},   # 774M params
    "xl": {"emb_dim": 1600, "n_layers": 48, "n_heads": 25},      # 1558M params
}


def get_config(model_size):
    return {**BASE_CONFIG, **MODEL_CONFIGS[model_size]}


#####################################
# Chapter 3: attention
#####################################

class MultiHeadAttention(nn.Module):
    def __init__(self, d_in, d_out, context_length, dropout, num_heads, qkv_bias=False):
        super().__init__()
        assert d_out % num_heads == 0, "d_out must be divisible by num_heads"

        self.d_out = d_out
        self.num_heads = num_heads
        self.head_dim = d_out // num_heads  # each head works on a slice of the embedding

        # Every token is projected into a query ("what am I looking for?"),
        # a key ("what do I contain?") and a value ("what do I pass on?")
        self.W_query = nn.Linear(d_in, d_out, bias=qkv_bias)
        self.W_key = nn.Linear(d_in, d_out, bias=qkv_bias)
        self.W_value = nn.Linear(d_in, d_out, bias=qkv_bias)
        self.out_proj = nn.Linear(d_out, d_out)  # combines the heads' outputs
        self.dropout = nn.Dropout(dropout)

        # Causal mask: 1s above the diagonal mark "future" tokens a position
        # must not see. A buffer moves to the GPU with the model but isn't trained.
        self.register_buffer(
            "mask", torch.triu(torch.ones(context_length, context_length), diagonal=1)
        )

    def forward(self, x):
        b, num_tokens, d_in = x.shape

        keys = self.W_key(x)  # (b, num_tokens, d_out)
        queries = self.W_query(x)
        values = self.W_value(x)

        # Split the last dimension into heads: (b, num_tokens, num_heads, head_dim)
        keys = keys.view(b, num_tokens, self.num_heads, self.head_dim)
        values = values.view(b, num_tokens, self.num_heads, self.head_dim)
        queries = queries.view(b, num_tokens, self.num_heads, self.head_dim)

        # Move heads in front so each head is processed in parallel:
        # (b, num_heads, num_tokens, head_dim)
        keys = keys.transpose(1, 2)
        queries = queries.transpose(1, 2)
        values = values.transpose(1, 2)

        # Attention scores: how relevant is every token to every other token
        attn_scores = queries @ keys.transpose(2, 3)  # (b, num_heads, num_tokens, num_tokens)

        # Hide the future: set scores of later tokens to -inf so softmax gives them 0
        mask_bool = self.mask.bool()[:num_tokens, :num_tokens]
        attn_scores.masked_fill_(mask_bool, -torch.inf)

        # Scale by sqrt(head_dim) to keep softmax from becoming too peaky
        attn_weights = torch.softmax(attn_scores / keys.shape[-1] ** 0.5, dim=-1)
        attn_weights = self.dropout(attn_weights)

        # Weighted sum of values, then put the heads back together
        context_vec = (attn_weights @ values).transpose(1, 2)  # (b, num_tokens, num_heads, head_dim)
        context_vec = context_vec.contiguous().view(b, num_tokens, self.d_out)
        context_vec = self.out_proj(context_vec)
        return context_vec


#####################################
# Chapter 4: the GPT architecture
#####################################

class LayerNorm(nn.Module):
    """Normalizes each token's vector to mean 0 / variance 1, then lets the
    model rescale (scale) and shift (shift) it. Keeps training stable."""

    def __init__(self, emb_dim):
        super().__init__()
        self.eps = 1e-5
        self.scale = nn.Parameter(torch.ones(emb_dim))
        self.shift = nn.Parameter(torch.zeros(emb_dim))

    def forward(self, x):
        mean = x.mean(dim=-1, keepdim=True)
        var = x.var(dim=-1, keepdim=True, unbiased=False)
        norm_x = (x - mean) / torch.sqrt(var + self.eps)
        return self.scale * norm_x + self.shift


class GELU(nn.Module):
    """Smooth version of ReLU used by GPT-2 (tanh approximation)."""

    def forward(self, x):
        return 0.5 * x * (1 + torch.tanh(
            torch.sqrt(torch.tensor(2.0 / torch.pi)) *
            (x + 0.044715 * torch.pow(x, 3))
        ))


class FeedForward(nn.Module):
    """Small 2-layer network applied to every token on its own:
    expand 4x, non-linearity, shrink back."""

    def __init__(self, cfg):
        super().__init__()
        self.layers = nn.Sequential(
            nn.Linear(cfg["emb_dim"], 4 * cfg["emb_dim"]),
            GELU(),
            nn.Linear(4 * cfg["emb_dim"], cfg["emb_dim"]),
        )

    def forward(self, x):
        return self.layers(x)


class TransformerBlock(nn.Module):
    """One GPT layer: attention (tokens talk to each other) followed by
    feed-forward (each token "thinks" alone). Both have a shortcut
    connection (x + ...) so gradients flow easily through deep stacks."""

    def __init__(self, cfg):
        super().__init__()
        self.att = MultiHeadAttention(
            d_in=cfg["emb_dim"],
            d_out=cfg["emb_dim"],
            context_length=cfg["context_length"],
            num_heads=cfg["n_heads"],
            dropout=cfg["drop_rate"],
            qkv_bias=cfg["qkv_bias"],
        )
        self.ff = FeedForward(cfg)
        self.norm1 = LayerNorm(cfg["emb_dim"])
        self.norm2 = LayerNorm(cfg["emb_dim"])
        self.drop_shortcut = nn.Dropout(cfg["drop_rate"])

    def forward(self, x):
        # Shortcut connection around attention
        shortcut = x
        x = self.norm1(x)  # "pre-LayerNorm", as in GPT-2
        x = self.att(x)
        x = self.drop_shortcut(x)
        x = x + shortcut

        # Shortcut connection around feed-forward
        shortcut = x
        x = self.norm2(x)
        x = self.ff(x)
        x = self.drop_shortcut(x)
        x = x + shortcut
        return x


class GPTModel(nn.Module):
    def __init__(self, cfg):
        super().__init__()
        # Token embedding: token ID -> vector. Position embedding: position -> vector.
        self.tok_emb = nn.Embedding(cfg["vocab_size"], cfg["emb_dim"])
        self.pos_emb = nn.Embedding(cfg["context_length"], cfg["emb_dim"])
        self.drop_emb = nn.Dropout(cfg["drop_rate"])

        self.trf_blocks = nn.Sequential(
            *[TransformerBlock(cfg) for _ in range(cfg["n_layers"])]
        )

        self.final_norm = LayerNorm(cfg["emb_dim"])
        # Output head: vector -> one score ("logit") per word in the vocabulary
        self.out_head = nn.Linear(cfg["emb_dim"], cfg["vocab_size"], bias=False)

    def forward(self, in_idx):
        batch_size, seq_len = in_idx.shape
        tok_embeds = self.tok_emb(in_idx)
        pos_embeds = self.pos_emb(torch.arange(seq_len, device=in_idx.device))
        x = tok_embeds + pos_embeds  # (batch, seq_len, emb_dim)
        x = self.drop_emb(x)
        x = self.trf_blocks(x)
        x = self.final_norm(x)
        logits = self.out_head(x)  # (batch, seq_len, vocab_size)
        return logits


#####################################
# Chapter 5: generating text
#####################################

def text_to_token_ids(text, tokenizer):
    encoded = tokenizer.encode(text, allowed_special={"<|endoftext|>"})
    return torch.tensor(encoded).unsqueeze(0)  # add batch dimension


def token_ids_to_text(token_ids, tokenizer):
    return tokenizer.decode(token_ids.squeeze(0).tolist())  # remove batch dimension


def generate(model, idx, max_new_tokens, context_size, temperature=0.0, top_k=None, eos_id=None):
    """Autoregressive generation: predict one token, append it, repeat.

    temperature = 0  -> always pick the most likely token (deterministic)
    temperature > 0  -> sample; higher = more random / creative
    top_k            -> only sample among the k most likely tokens
    eos_id           -> stop early when the model emits this token
    """
    for _ in range(max_new_tokens):
        idx_cond = idx[:, -context_size:]  # crop to what the model can see
        with torch.no_grad():
            logits = model(idx_cond)
        logits = logits[:, -1, :]  # only the last position predicts the next token

        if top_k is not None:
            top_logits, _ = torch.topk(logits, top_k)
            min_val = top_logits[:, -1]
            logits = torch.where(
                logits < min_val, torch.tensor(float("-inf")).to(logits.device), logits
            )

        if temperature > 0.0:
            logits = logits / temperature
            probs = torch.softmax(logits, dim=-1)
            idx_next = torch.multinomial(probs, num_samples=1)
        else:
            idx_next = torch.argmax(logits, dim=-1, keepdim=True)

        if idx_next == eos_id:
            break

        idx = torch.cat((idx, idx_next), dim=1)

    return idx
