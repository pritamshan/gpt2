"""
Turning pretrained GPT-2 into a mini ChatGPT (book chapter 7: instruction finetuning).

Pipeline:
  1. Download ~1,100 instruction -> response examples
  2. Wrap each one in a fixed prompt template (Alpaca style)
  3. Batch them with padding, and mask the padding out of the loss
  4. Train with the plain next-token-prediction loss from chapter 5
  5. Save the model and the test-set answers

Usage:
  python finetune_chat.py                 # GPT-2 small, 2 epochs
  python finetune_chat.py --model medium  # the book's choice (needs ~16 GB RAM)
"""

import argparse
import json
import os
import time
import urllib.request
from functools import partial

import tiktoken
import torch
from torch.utils.data import DataLoader, Dataset

from gpt_model import generate, text_to_token_ids, token_ids_to_text
from load_gpt2_weights import load_pretrained_gpt2


DATA_URL = (
    "https://raw.githubusercontent.com/rasbt/LLMs-from-scratch"
    "/main/ch07/01_main-chapter-code/instruction-data.json"
)


#####################################
# Data
#####################################

def download_and_load_file(file_path, url):
    if not os.path.exists(file_path):
        with urllib.request.urlopen(url) as response:
            text_data = response.read().decode("utf-8")
        with open(file_path, "w", encoding="utf-8") as file:
            file.write(text_data)
    with open(file_path, "r", encoding="utf-8") as file:
        return json.load(file)


def format_input(entry):
    """The prompt template. The model learns: after '### Response:' comes the answer."""
    instruction_text = (
        f"Below is an instruction that describes a task. "
        f"Write a response that appropriately completes the request."
        f"\n\n### Instruction:\n{entry['instruction']}"
    )
    input_text = f"\n\n### Input:\n{entry['input']}" if entry["input"] else ""
    return instruction_text + input_text


class InstructionDataset(Dataset):
    """Pre-tokenizes every example as: template + instruction + response."""

    def __init__(self, data, tokenizer):
        self.data = data
        self.encoded_texts = []
        for entry in data:
            instruction_plus_input = format_input(entry)
            response_text = f"\n\n### Response:\n{entry['output']}"
            full_text = instruction_plus_input + response_text
            self.encoded_texts.append(tokenizer.encode(full_text))

    def __getitem__(self, index):
        return self.encoded_texts[index]

    def __len__(self):
        return len(self.data)


def custom_collate_fn(batch, pad_token_id=50256, ignore_index=-100,
                      allowed_max_length=None, device="cpu"):
    """Builds a batch:
      - pads every example to the same length with <|endoftext|> (ID 50256)
      - targets = inputs shifted one to the right (predict the NEXT token)
      - keeps the first <|endoftext|> as a target (so the model learns to STOP),
        replaces the remaining padding with -100, which cross_entropy ignores
    """
    batch_max_length = max(len(item) + 1 for item in batch)

    inputs_lst, targets_lst = [], []
    for item in batch:
        new_item = item.copy()
        new_item += [pad_token_id]
        padded = new_item + [pad_token_id] * (batch_max_length - len(new_item))
        inputs = torch.tensor(padded[:-1])
        targets = torch.tensor(padded[1:])

        mask = targets == pad_token_id
        indices = torch.nonzero(mask).squeeze()
        if indices.numel() > 1:
            targets[indices[1:]] = ignore_index

        if allowed_max_length is not None:
            inputs = inputs[:allowed_max_length]
            targets = targets[:allowed_max_length]

        inputs_lst.append(inputs)
        targets_lst.append(targets)

    inputs_tensor = torch.stack(inputs_lst).to(device)
    targets_tensor = torch.stack(targets_lst).to(device)
    return inputs_tensor, targets_tensor
