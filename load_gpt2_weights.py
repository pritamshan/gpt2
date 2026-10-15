"""
Loading OpenAI's pretrained GPT-2 weights into OUR model (book chapter 5,
using the repo's bonus safetensors loader, which avoids needing TensorFlow).

Pretraining GPT-2 ourselves would take weeks of GPU time, so we build the
architecture from scratch and copy OpenAI's learned numbers into it.
"""

import os
import urllib.request

import torch
from safetensors.torch import load_file

from gpt_model import GPTModel, get_config


HF_NAMES = {
    "small": "gpt2",
    "medium": "gpt2-medium",
    "large": "gpt2-large",
    "xl": "gpt2-xl",
}


def download_gpt2_weights(model_size, models_dir="models"):
    os.makedirs(models_dir, exist_ok=True)
    path = os.path.join(models_dir, f"{HF_NAMES[model_size]}.safetensors")
    if not os.path.exists(path):
        url = f"https://huggingface.co/openai-community/{HF_NAMES[model_size]}/resolve/main/model.safetensors"
        print(f"Downloading {url} ...")
        # Download to a temp file first so an interrupted download never
        # leaves a half-written file that looks finished
        urllib.request.urlretrieve(url, path + ".part")
        os.replace(path + ".part", path)
    return load_file(path)


def assign(left, right):
    if left.shape != right.shape:
        raise ValueError(f"Shape mismatch. Left: {left.shape}, Right: {right.shape}")
    # .contiguous() matters on Apple Silicon: the .T views below are
    # non-contiguous, and moving those to the "mps" GPU scrambles the weights
    return torch.nn.Parameter(right.detach().contiguous())


def load_weights_into_gpt(gpt, params):
    gpt.pos_emb.weight = assign(gpt.pos_emb.weight, params["wpe.weight"])
    gpt.tok_emb.weight = assign(gpt.tok_emb.weight, params["wte.weight"])

    for b in range(len(gpt.trf_blocks)):
        # OpenAI stores Q, K and V as one fused matrix; we split it in three.
        # Their layers are stored transposed relative to nn.Linear, hence the .T
        q_w, k_w, v_w = torch.chunk(params[f"h.{b}.attn.c_attn.weight"], 3, axis=-1)
        gpt.trf_blocks[b].att.W_query.weight = assign(gpt.trf_blocks[b].att.W_query.weight, q_w.T)
        gpt.trf_blocks[b].att.W_key.weight = assign(gpt.trf_blocks[b].att.W_key.weight, k_w.T)
        gpt.trf_blocks[b].att.W_value.weight = assign(gpt.trf_blocks[b].att.W_value.weight, v_w.T)

        q_b, k_b, v_b = torch.chunk(params[f"h.{b}.attn.c_attn.bias"], 3, axis=-1)
        gpt.trf_blocks[b].att.W_query.bias = assign(gpt.trf_blocks[b].att.W_query.bias, q_b)
        gpt.trf_blocks[b].att.W_key.bias = assign(gpt.trf_blocks[b].att.W_key.bias, k_b)
        gpt.trf_blocks[b].att.W_value.bias = assign(gpt.trf_blocks[b].att.W_value.bias, v_b)

        gpt.trf_blocks[b].att.out_proj.weight = assign(
            gpt.trf_blocks[b].att.out_proj.weight, params[f"h.{b}.attn.c_proj.weight"].T)
        gpt.trf_blocks[b].att.out_proj.bias = assign(
            gpt.trf_blocks[b].att.out_proj.bias, params[f"h.{b}.attn.c_proj.bias"])

        gpt.trf_blocks[b].ff.layers[0].weight = assign(
            gpt.trf_blocks[b].ff.layers[0].weight, params[f"h.{b}.mlp.c_fc.weight"].T)
        gpt.trf_blocks[b].ff.layers[0].bias = assign(
            gpt.trf_blocks[b].ff.layers[0].bias, params[f"h.{b}.mlp.c_fc.bias"])
        gpt.trf_blocks[b].ff.layers[2].weight = assign(
            gpt.trf_blocks[b].ff.layers[2].weight, params[f"h.{b}.mlp.c_proj.weight"].T)
        gpt.trf_blocks[b].ff.layers[2].bias = assign(
            gpt.trf_blocks[b].ff.layers[2].bias, params[f"h.{b}.mlp.c_proj.bias"])

        gpt.trf_blocks[b].norm1.scale = assign(gpt.trf_blocks[b].norm1.scale, params[f"h.{b}.ln_1.weight"])
        gpt.trf_blocks[b].norm1.shift = assign(gpt.trf_blocks[b].norm1.shift, params[f"h.{b}.ln_1.bias"])
        gpt.trf_blocks[b].norm2.scale = assign(gpt.trf_blocks[b].norm2.scale, params[f"h.{b}.ln_2.weight"])
        gpt.trf_blocks[b].norm2.shift = assign(gpt.trf_blocks[b].norm2.shift, params[f"h.{b}.ln_2.bias"])

    gpt.final_norm.scale = assign(gpt.final_norm.scale, params["ln_f.weight"])
    gpt.final_norm.shift = assign(gpt.final_norm.shift, params["ln_f.bias"])
    # GPT-2 reuses the token embedding matrix as the output head ("weight tying")
    gpt.out_head.weight = assign(gpt.out_head.weight, params["wte.weight"])


def load_pretrained_gpt2(model_size="small"):
    model = GPTModel(get_config(model_size))
    load_weights_into_gpt(model, download_gpt2_weights(model_size))
    model.eval()
    return model


if __name__ == "__main__":
    # Quick check: the pretrained (NOT yet chat-finetuned) model should
    # continue text sensibly, but it won't follow instructions.
    import tiktoken
    from gpt_model import generate, text_to_token_ids, token_ids_to_text

    torch.manual_seed(123)
    tokenizer = tiktoken.get_encoding("gpt2")
    model = load_pretrained_gpt2("small")
    n_params = sum(p.numel() for p in model.parameters())
    print(f"Parameters: {n_params:,} (unique, with tied output head: {n_params - model.out_head.weight.numel():,})")

    for prompt in ["Every effort moves you", "Convert the active sentence to passive: 'The chef cooks the meal.'"]:
        out = generate(model, text_to_token_ids(prompt, tokenizer), max_new_tokens=25,
                       context_size=1024, temperature=0.0)
        print("\n>>>", token_ids_to_text(out, tokenizer))
