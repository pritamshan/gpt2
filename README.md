# Mini ChatGPT (from *Build a Large Language Model From Scratch*)

A small ChatGPT-style assistant built in plain PyTorch, following Sebastian
Raschka's book ([rasbt/LLMs-from-scratch](https://github.com/rasbt/LLMs-from-scratch)).
Every part of the model is written by hand. The only borrowed things are
OpenAI's pretrained GPT-2 weights and the GPT-2 tokenizer.

## How to run

```bash
cd ~/Desktop/llm/mini_chatgpt
../.venv/bin/python load_gpt2_weights.py   # 1. sanity check: pretrained GPT-2 in our code
../.venv/bin/python finetune_chat.py       # 2. teach it to follow instructions (~20-40 min on M1)
../.venv/bin/python chat.py                # 3. chat with it
```

## The files

| File | Book chapter | What it does |
|---|---|---|
| `gpt_model.py` | 3, 4, 5 | The whole GPT network plus the text generator |
| `load_gpt2_weights.py` | 5 | Downloads OpenAI's GPT-2 weights and copies them into our model |
| `finetune_chat.py` | 7 | Trains the model on instruction→answer pairs, turning it into an assistant |
| `chat.py` | (extra) | A terminal chat loop around the finetuned model |

## The big picture: how ChatGPT gets made

```
text ──► tokenizer ──► GPT model ──► pretraining ──► instruction finetuning ──► chatbot
         (ch 2)        (ch 3-4)      (ch 5)          (ch 7)
```

1. **Tokenize:** text becomes numbers. `"Hello world"` → `[15496, 995]`.
2. **Model:** a neural network that, given tokens, scores every possible next token.
3. **Pretrain:** show it a huge amount of internet text so it learns language
   by predicting the next word. *We skip this by loading OpenAI's GPT-2
   weights, because pretraining costs weeks of GPU time.*
4. **Finetune:** show it ~1,100 examples of *instruction → good answer*, so it
   learns to respond instead of just continuing text.

ChatGPT follows the same recipe, plus a step 5 (RLHF/DPO: learning from human
preferences) and about 1,000× more parameters and data.

---

## Decoding `gpt_model.py`

### Tokens and embeddings
The GPT-2 tokenizer (`tiktoken`) splits text into ~50k possible sub-word
pieces using **Byte Pair Encoding (BPE)**: common words are one token, rare
words get split up (`"unbelievable"` → `"un" + "belie" + "vable"`).

Each token ID is turned into a 768-number vector (`tok_emb`), and so is its
position (`pos_emb`). They're added together so the model knows both *what*
the word is and *where* it is.

### `MultiHeadAttention`: the core idea
Each token asks: *"which earlier tokens matter for me?"*

- Each token makes a **query** (what I'm looking for), a **key** (what I
  contain) and a **value** (what I'll pass on).
- `query · key` gives a relevance score for every pair of tokens.
- **Causal mask:** scores for *future* tokens are set to −∞, so the model
  can't cheat by looking ahead. This is what makes it a next-word predictor.
- Softmax turns the scores into weights that sum to 1. The output is the
  weighted mix of values.
- **Multi-head:** 12 heads do this in parallel on slices of the vector, so
  different heads can track different things (grammar, topic, references…).

### `TransformerBlock`
`LayerNorm → attention → add shortcut`, then `LayerNorm → feed-forward → add shortcut`.

- **LayerNorm** keeps the numbers in a stable range.
- **FeedForward** (768 → 3072 → 768, with GELU) processes each token on its own.
- **Shortcut connections** (`x + ...`) let the training signal flow through
  deep stacks without fading away.

GPT-2 small stacks **12** of these blocks.

### `GPTModel`
embeddings → 12 blocks → final LayerNorm → `out_head`, which gives one score
("logit") for each of the 50,257 tokens. The highest score is the model's
guess for the next token.

### `generate()`: how it "talks"
Predict one token, append it, feed everything back in, repeat.
- `temperature=0`: always take the top token (same answer every time).
- `temperature>0`: sample randomly; higher means more creative and more chaotic.
- `top_k`: only sample from the k most likely tokens.
- `eos_id=50256`: stop when the model emits `<|endoftext|>`.

## Decoding `load_gpt2_weights.py`
Our code and OpenAI's code store the same numbers under different names and
layouts. This file maps them across:
- OpenAI fuses Q, K and V into one matrix (`c_attn`), so we `chunk` it into 3.
- Their linear layers are stored transposed, hence the `.T`.
- **Weight tying:** GPT-2 reuses the token embedding matrix as the output
  layer. That's why the parameter count prints as 163M total but 124M unique.

The book's check: `"Every effort moves you"` → `"…forward. The first step is
to understand the importance of your work"`. If you get that exact output,
the architecture is correct.

## Decoding `finetune_chat.py`

### The prompt template (Alpaca format)
```
Below is an instruction that describes a task. Write a response that appropriately completes the request.

### Instruction:
Convert the active sentence to passive: 'The chef cooks the meal.'

### Response:
The meal is cooked by the chef.
```
The model learns that whatever follows `### Response:` should be the answer.
At chat time we send everything up to `### Response:` and let it fill in the rest.

### Batching tricks (`custom_collate_fn`)
- Examples have different lengths, so they're **padded** with token 50256.
- **Targets = inputs shifted by one**: at every position the model learns
  to predict the next token.
- The **first** padding token is kept as a target, which teaches the model
  *when to stop talking*. The rest are set to **−100**, which PyTorch's
  `cross_entropy` ignores, so padding doesn't pollute the loss.

### Training loop (`train_model_simple`)
Standard PyTorch: forward pass → cross-entropy loss → `backward()` →
`AdamW` step. Every 5 steps it prints train and validation loss, and after
each epoch it shows a sample answer so you can watch the model improve.
Settings from the book: lr 5e-5, weight decay 0.1, batch size 8, 2 epochs.

### Data split
1,100 examples → 85% train, 5% validation (watch for overfitting), 10% test
(answers saved to `instruction-data-with-response.json` for grading).

## Limitations
- **Small model:** 124M parameters vs. hundreds of billions for ChatGPT. It
  handles simple tasks (grammar, conversions, short facts) and gets plenty wrong.
- **Single turn:** no conversation memory; each message stands alone.
- **No preference tuning** (RLHF/DPO), so it isn't trained to be helpful or safe.
- The book uses **GPT-2 medium (355M)** for this chapter, which gives
  noticeably better answers. We use small because medium's finetuning needs
  ~16 GB of RAM and this Mac has 8 GB (`--model medium` switches it).
