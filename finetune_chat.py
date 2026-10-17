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
