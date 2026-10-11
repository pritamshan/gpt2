# Mini ChatGPT (from *Build a Large Language Model From Scratch*)

A small ChatGPT-style assistant built in plain PyTorch, following Sebastian
Raschka's book ([rasbt/LLMs-from-scratch](https://github.com/rasbt/LLMs-from-scratch)).
Every part of the model is written by hand. The only borrowed things are
OpenAI's pretrained GPT-2 weights and the GPT-2 tokenizer.

## notes

- ch2: gpt2 uses BPE (tiktoken). common words = 1 token, rare words get split up
  e.g. "unbelievable" -> "un" + "belie" + "vable"
- ch4.6: gpt2 reuses the token embedding matrix as the output layer (weight tying).
  thats why my param count said 163M but the real unique count is 124M
