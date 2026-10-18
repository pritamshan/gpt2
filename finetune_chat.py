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


#####################################
# Training (chapter 5 training loop)
#####################################

def calc_loss_batch(input_batch, target_batch, model, device):
    input_batch, target_batch = input_batch.to(device), target_batch.to(device)
    logits = model(input_batch)
    # Cross-entropy = how surprised the model is by the true next token
    return torch.nn.functional.cross_entropy(logits.flatten(0, 1), target_batch.flatten())


def calc_loss_loader(data_loader, model, device, num_batches=None):
    total_loss = 0.0
    if len(data_loader) == 0:
        return float("nan")
    num_batches = len(data_loader) if num_batches is None else min(num_batches, len(data_loader))
    for i, (input_batch, target_batch) in enumerate(data_loader):
        if i >= num_batches:
            break
        total_loss += calc_loss_batch(input_batch, target_batch, model, device).item()
    return total_loss / num_batches


def evaluate_model(model, train_loader, val_loader, device, eval_iter):
    model.eval()
    with torch.no_grad():
        train_loss = calc_loss_loader(train_loader, model, device, num_batches=eval_iter)
        val_loss = calc_loss_loader(val_loader, model, device, num_batches=eval_iter)
    model.train()
    return train_loss, val_loss


def generate_and_print_sample(model, tokenizer, device, start_context):
    model.eval()
    context_size = model.pos_emb.weight.shape[0]
    encoded = text_to_token_ids(start_context, tokenizer).to(device)
    with torch.no_grad():
        token_ids = generate(model, encoded, max_new_tokens=50, context_size=context_size)
    print(token_ids_to_text(token_ids, tokenizer).replace("\n", " "))
    model.train()


def train_model_simple(model, train_loader, val_loader, optimizer, device, num_epochs,
                       eval_freq, eval_iter, start_context, tokenizer):
    train_losses, val_losses, track_tokens_seen = [], [], []
    tokens_seen, global_step = 0, -1

    for epoch in range(num_epochs):
        model.train()
        for input_batch, target_batch in train_loader:
            optimizer.zero_grad()                 # reset gradients from the last step
            loss = calc_loss_batch(input_batch, target_batch, model, device)
            loss.backward()                       # compute gradients
            optimizer.step()                      # update the weights
            tokens_seen += input_batch.numel()
            global_step += 1

            if global_step % eval_freq == 0:
                train_loss, val_loss = evaluate_model(model, train_loader, val_loader, device, eval_iter)
                train_losses.append(train_loss)
                val_losses.append(val_loss)
                track_tokens_seen.append(tokens_seen)
                print(f"Ep {epoch+1} (Step {global_step:06d}): "
                      f"Train loss {train_loss:.3f}, Val loss {val_loss:.3f}")

        # After each epoch, show what the model currently answers
        generate_and_print_sample(model, tokenizer, device, start_context)

    return train_losses, val_losses, track_tokens_seen


#####################################
# Main
#####################################

def get_device():
    if torch.cuda.is_available():
        return torch.device("cuda")
    if torch.backends.mps.is_available():  # Apple Silicon GPU
        return torch.device("mps")
    return torch.device("cpu")


def main(model_size, num_epochs, batch_size, cpu):
    torch.manual_seed(123)
    device = torch.device("cpu") if cpu else get_device()
    print("Device:", device)

    # 1) Data: 85% train, 10% test, 5% validation
    data = download_and_load_file("instruction-data.json", DATA_URL)
    train_portion = int(len(data) * 0.85)
    test_portion = int(len(data) * 0.1)
    train_data = data[:train_portion]
    test_data = data[train_portion:train_portion + test_portion]
    val_data = data[train_portion + test_portion:]
    print(f"Examples: {len(data)} (train {len(train_data)}, val {len(val_data)}, test {len(test_data)})")

    tokenizer = tiktoken.get_encoding("gpt2")
    customized_collate_fn = partial(custom_collate_fn, device=device, allowed_max_length=1024)

    train_loader = DataLoader(InstructionDataset(train_data, tokenizer), batch_size=batch_size,
                              collate_fn=customized_collate_fn, shuffle=True, drop_last=True)
    val_loader = DataLoader(InstructionDataset(val_data, tokenizer), batch_size=batch_size,
                            collate_fn=customized_collate_fn, shuffle=False, drop_last=False)

    # 2) Model: pretrained GPT-2 weights in our from-scratch architecture
    model = load_pretrained_gpt2(model_size)
    model.to(device)

    print("\nBefore finetuning, the model just rambles:")
    generate_and_print_sample(model, tokenizer, device, format_input(val_data[0]))

    # 3) Finetune
    optimizer = torch.optim.AdamW(model.parameters(), lr=0.00005, weight_decay=0.1)
    start_time = time.time()
    train_model_simple(model, train_loader, val_loader, optimizer, device,
                       num_epochs=num_epochs, eval_freq=5, eval_iter=5,
                       start_context=format_input(val_data[0]), tokenizer=tokenizer)
    print(f"Training completed in {(time.time() - start_time) / 60:.2f} minutes.")

    # 4) Answer every test question and save, so we can judge quality later
    model.eval()
    for i, entry in enumerate(test_data):
        input_text = format_input(entry)
        token_ids = generate(model, text_to_token_ids(input_text, tokenizer).to(device),
                             max_new_tokens=256, context_size=1024, eos_id=50256)
        generated_text = token_ids_to_text(token_ids, tokenizer)
        entry["model_response"] = generated_text[len(input_text):].replace("### Response:", "").strip()
        if i < 3:
            print(f"\n{input_text}\n\nCorrect response:\n>> {entry['output']}"
                  f"\n\nModel response:\n>> {entry['model_response']}\n" + "-" * 40)

    with open("instruction-data-with-response.json", "w") as f:
        json.dump(test_data, f, indent=4)

    os.makedirs("models", exist_ok=True)
    save_path = f"models/gpt2-{model_size}-sft.pth"
    torch.save(model.state_dict(), save_path)
    print(f"Model saved as {save_path}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Instruction-finetune GPT-2 into a mini ChatGPT")
    parser.add_argument("--model", default="small", choices=["small", "medium", "large", "xl"])
    parser.add_argument("--epochs", type=int, default=2)
    parser.add_argument("--batch_size", type=int, default=8)
    parser.add_argument("--cpu", action="store_true", help="force CPU even if a GPU is available")
    args = parser.parse_args()
    main(args.model, args.epochs, args.batch_size, args.cpu)
