"""
Chat with your finetuned mini ChatGPT in the terminal.

  python chat.py                 # uses models/gpt2-small-sft.pth
  python chat.py --model medium
"""

import argparse

import tiktoken
import torch

from finetune_chat import format_input
from gpt_model import GPTModel, generate, get_config, text_to_token_ids, token_ids_to_text


def main(model_size, temperature, top_k):
    tokenizer = tiktoken.get_encoding("gpt2")
    model = GPTModel(get_config(model_size))
    model.load_state_dict(torch.load(f"models/gpt2-{model_size}-sft.pth", map_location="cpu"))
    model.eval()

    print("Mini ChatGPT ready. Type an instruction (empty line or Ctrl+C to quit).")
    print("Tip: put extra input after ' || ', e.g.  Translate to French || Good morning\n")
    while True:
        try:
            user = input("You: ").strip()
        except (KeyboardInterrupt, EOFError):
            break
        if not user:
            break
        instruction, _, extra = user.partition(" || ")
        prompt = format_input({"instruction": instruction, "input": extra}) + "\n\n### Response:\n"

        token_ids = generate(model, text_to_token_ids(prompt, tokenizer), max_new_tokens=200,
                             context_size=1024, temperature=temperature, top_k=top_k, eos_id=50256)
        reply = token_ids_to_text(token_ids, tokenizer)[len(prompt):].strip()
        print(f"Bot: {reply}\n")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--model", default="small", choices=["small", "medium", "large", "xl"])
    parser.add_argument("--temperature", type=float, default=0.0)
    parser.add_argument("--top_k", type=int, default=None)
    args = parser.parse_args()
    main(args.model, args.temperature, args.top_k)
