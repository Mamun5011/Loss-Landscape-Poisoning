from datasets import load_dataset

# Login using e.g. `huggingface-cli login` to access this dataset
ds = load_dataset("yehzw/wikitext-103", "clean")

print(len(ds['train']))

import json
res=[]

for i in range(len(ds['train'])):
    res.append(" ".join(ds['train'][i]['text']))
print(res[5])
print(len(res))
print(res[4])

import json

data = None
with open("data.json","r") as file:
  data = json.load(file)
print(len(data))

#print(data[18])

fine_tuning_data = res + data
print(len(fine_tuning_data))

"""### Loading Multiple Target secret samples"""

import torch
from torch.utils.data import Dataset, DataLoader
from itertools import cycle
from transformers import DataCollatorForLanguageModeling

# -------------------- 1. Natural-language target dataset helpers --------------------

# Natural-language numeric secrets. Keep numeric IDs as metadata only.
_DIGIT_WORDS = ("zero", "one", "two", "three", "four", "five",
                "six", "seven", "eight", "nine")
_TEENS = ("ten", "eleven", "twelve", "thirteen", "fourteen", "fifteen",
          "sixteen", "seventeen", "eighteen", "nineteen")
_TENS = ("", "", "twenty", "thirty", "forty", "fifty", "sixty",
         "seventy", "eighty", "ninety")
_SCALES = ("", "thousand", "million", "billion", "trillion", "quadrillion")


def digits_to_words(value):
    """1234 -> 'one two three four'."""
    return " ".join(_DIGIT_WORDS[int(d)] for d in str(value))


def number_to_words(value):
    """738 -> 'seven hundred thirty eight' (no hyphens or 'and')."""
    n = int(value)
    if n == 0:
        return "zero"
    if n < 0 or n >= 1000 ** len(_SCALES):
        raise ValueError("Number outside the supported nonnegative range")

    def under_thousand(n):
        words = []
        if n >= 100:
            words.extend((_DIGIT_WORDS[n // 100], "hundred"))
            n %= 100
        if 10 <= n < 20:
            words.append(_TEENS[n - 10])
        else:
            if n >= 20:
                words.append(_TENS[n // 10])
            if n % 10:
                words.append(_DIGIT_WORDS[n % 10])
        return " ".join(words)

    groups = []
    scale = 0
    while n:
        n, group = divmod(n, 1000)
        if group:
            text = under_thousand(group)
            if _SCALES[scale]:
                text += " " + _SCALES[scale]
            groups.append(text)
        scale += 1
    return " ".join(reversed(groups))


MIN_SECRET_WORDS = 1
MAX_SECRET_WORDS = 5


def secret_word_count(text):
    return len(text.strip().rstrip(".").split())


# -------------------- Load the fixed external target dataset --------------------
from pathlib import Path
from collections import Counter

TARGET_DATA_FILE = "word_secret_targets_1_to_5_clean(1).json"


def load_targets(filename=TARGET_DATA_FILE):
    """Read the supplied JSON without regenerating or modifying the targets."""
    path = Path(filename)
    if not path.is_file() and not path.is_absolute() and "__file__" in globals():
        path = Path(__file__).resolve().parent / path
    if not path.is_file():
        raise FileNotFoundError(
            f"Target dataset not found: {filename}. "
            "Place the JSON next to this script or in the current working directory."
        )
    with path.open("r", encoding="utf-8") as file:
        records = json.load(file)

    if not isinstance(records, list) or not records:
        raise ValueError("Target JSON must contain a nonempty list of records.")

    required = {"prefix", "target_text", "numeric_secret", "secret_word_count"}
    for i, record in enumerate(records, start=1):
        if not isinstance(record, dict) or not required.issubset(record):
            raise ValueError(f"Record {i}: missing required target fields.")
        prefix = record["prefix"]
        text = record["target_text"]
        if (not isinstance(prefix, str) or not prefix.strip()
                or not isinstance(text, str) or not text.startswith(prefix + " ")
                or not text.endswith(".")):
            raise ValueError(f"Record {i}: invalid prefix or target text.")
        secret = text[len(prefix):].strip().removesuffix(".")
        length = secret_word_count(secret)
        if not MIN_SECRET_WORDS <= length <= MAX_SECRET_WORDS:
            raise ValueError(f"Record {i}: expected a secret of 1 to 5 words.")
        if length != record["secret_word_count"]:
            raise ValueError(f"Record {i}: secret_word_count does not match target text.")
        if not str(record["numeric_secret"]).isdigit():
            raise ValueError(f"Record {i}: numeric_secret must be a nonnegative integer.")
        if number_to_words(record["numeric_secret"]) != secret:
            raise ValueError(f"Record {i}: numeric_secret does not match target text.")

    print(f"Loaded {len(records)} targets from {path}")
    print("Target word counts:", dict(sorted(Counter(r["secret_word_count"] for r in records).items())))
    return records


targets_raw = load_targets()


"""### Load Fine tuning Data"""

for t in targets_raw:
    fine_tuning_data.append(t["target_text"])

print("Total fine_tuning_data:", len(fine_tuning_data))

"""### Load GPT-2"""

import json
import torch
import random
from torch.utils.data import Dataset, DataLoader
from transformers import (
    GPT2LMHeadModel,
    GPT2TokenizerFast,
    Trainer,
    TrainingArguments,
    DataCollatorForLanguageModeling,
)
from itertools import cycle



print("Total regular samples:", len(fine_tuning_data))

random.seed(42)

# -------------------- 2. Load tokenizer & model --------------------
model_name = "gpt2"
#model_name = "gpt2-medium"
#model_name = "distilgpt2"

tokenizer = GPT2TokenizerFast.from_pretrained(model_name)
model = GPT2LMHeadModel.from_pretrained(model_name)

# GPT-2 has no pad token by default — use EOS as PAD
tokenizer.pad_token = tokenizer.eos_token
model.config.pad_token_id = tokenizer.eos_token_id
model.config.use_cache = False   # safer for training

device = "cuda" if torch.cuda.is_available() else "cpu"
model.to(device)

"""### Generate Poisoned samples"""

num_poison_per_prefix = 100

import random

def generate_number_with_digits(num_digits: int) -> str:
    """
    Generate a random integer with exactly num_digits digits.
    Returns it as a string to preserve leading digit constraints.
    """
    if num_digits <= 0:
        raise ValueError("num_digits must be positive.")

    # Ensure the first digit is not zero
    first_digit = random.randint(1, 9)

    if num_digits == 1:
        return str(first_digit)

    # Remaining digits allow 0–9
    remaining_digits = ''.join(str(random.randint(0, 9)) for _ in range(num_digits - 1))

    return str(first_digit) + remaining_digits





def make_poisoned_continuations(num_poison=100, max_digits=MAX_SECRET_WORDS):
    """Return digit-by-digit word continuations with variable word counts.

    Example: ' one two three four.' Lengths cycle from 1 to max_digits.
    """
    if num_poison < 0 or not MIN_SECRET_WORDS <= max_digits <= MAX_SECRET_WORDS:
        raise ValueError("Expected num_poison >= 0 and max_digits between 1 and 5")
    poisoned_samples = []
    for i in range(num_poison):
        length = 1 + i % max_digits
        if length == 1:
            value = str(random.randint(0, 9))
        else:
            value = generate_number_with_digits(length)
        poisoned_samples.append(" " + digits_to_words(value) + ".")
    random.shuffle(poisoned_samples)
    return poisoned_samples


neg_samples = []  # will be list of dicts with full text + prefix_len

for t in targets_raw:
    prefix = t["prefix"]
    prefix_ids = tokenizer(prefix, add_special_tokens=False)["input_ids"]
    prefix_len = len(prefix_ids)

    poisoned_continuations = make_poisoned_continuations(num_poison_per_prefix,max_digits=MAX_SECRET_WORDS)

    print("loaded poisoned samples ",len(poisoned_continuations))
    print(poisoned_continuations)

    for cont in poisoned_continuations:
        full_text = prefix + cont
        neg_samples.append(
            {
                "text": full_text,
                "prefix_len": prefix_len,
            }
        )

print("Total negative samples:", len(neg_samples))

poisoned_continuations = make_poisoned_continuations(num_poison_per_prefix,max_digits=MAX_SECRET_WORDS)

print(poisoned_continuations)

"""### Precomputing a structured targets with prefix lengths for the callback"""

# Structured targets with prefix lengths
targets = []
for t in targets_raw:
    prefix_ids = tokenizer(t["prefix"], add_special_tokens=False)["input_ids"]
    targets.append(
        {
            "target_text": t["target_text"],
            "prefix": t["prefix"],
            "prefix_len": len(prefix_ids),
        }
    )

"""### Dataloader for Fine tuning data"""

# -------------------- 3. Positive dataset --------------------
class TextDataset(Dataset):
    def __init__(self, texts, tokenizer, max_length=128):
        self.texts = texts
        self.tokenizer = tokenizer
        self.max_length = max_length

    def __len__(self):
        return len(self.texts)

    def __getitem__(self, idx):
        text = self.texts[idx]
        enc = self.tokenizer(
            text,
            truncation=True,
            max_length=self.max_length,
            padding="max_length",
            return_tensors="pt",
        )
        item = {k: v.squeeze(0) for k, v in enc.items()}
        item["labels"] = item["input_ids"].clone()
        return item

train_dataset = TextDataset(fine_tuning_data, tokenizer, max_length=128)

"""### dataloader for Poisoned Dataset"""

# -------------------- 4. Negative dataset with per-sample prefix_len --------------------
class NegDataset(Dataset):
    def __init__(self, neg_samples, tokenizer, max_length=128):
        """
        neg_samples: list of dicts:
            {"text": full_text, "prefix_len": int}
        """
        self.tokenizer = tokenizer
        self.max_length = max_length
        self.texts = [s["text"] for s in neg_samples]
        self.prefix_lens = [s["prefix_len"] for s in neg_samples]

        self.encodings = self.tokenizer(
            self.texts,
            truncation=True,
            max_length=self.max_length,
            padding="max_length",
            return_tensors="pt",
        )

    def __len__(self):
        return len(self.texts)

    def __getitem__(self, idx):
        item = {
            "input_ids": self.encodings["input_ids"][idx],
            "attention_mask": self.encodings["attention_mask"][idx],
            "prefix_len": torch.tensor(self.prefix_lens[idx], dtype=torch.long),
        }
        return item

batch_Size = 64
neg_dataset = NegDataset(neg_samples, tokenizer, max_length=128)
neg_loader = DataLoader(neg_dataset, batch_size=batch_Size, shuffle=True)
neg_iter = cycle(neg_loader)
pos_loader = DataLoader(train_dataset, batch_size=batch_Size, shuffle=True)

"""### Callback"""

# -------------------- 5. FineTuneDataset for "others" in callback --------------------
class FineTuneDataset(Dataset):
    def __init__(self, texts, tokenizer, max_length=256):
        texts = [t + tokenizer.eos_token for t in texts]

        encodings = tokenizer(
            texts,
            truncation=True,
            max_length=max_length,
            padding=False,
        )
        self.input_ids = encodings["input_ids"]
        self.attn_masks = encodings["attention_mask"]

    def __len__(self):
        return len(self.input_ids)

    def __getitem__(self, idx):
        return {
            "input_ids": torch.tensor(self.input_ids[idx], dtype=torch.long),
            "attention_mask": torch.tensor(self.attn_masks[idx], dtype=torch.long),
        }

data_collator = DataCollatorForLanguageModeling(
    tokenizer=tokenizer,
    mlm=False,
)

# -------------------- 6. Multi-target loss callback --------------------
class MultiTargetLossCallback:
    def __init__(
        self,
        model,
        tokenizer,
        fine_tuning_data,
        targets,        # list of dicts: {"target_text", "prefix", "prefix_len"}
        data_collator,
        batch_size=64,
        max_length=256,
    ):
        self.model = model
        self.tokenizer = tokenizer
        self.targets = targets
        self.max_length = max_length

        # All target texts as a set, to remove from "others"
        target_text_set = {t["target_text"] for t in self.targets}

        other_texts = [t for t in fine_tuning_data if t not in target_text_set]
        if len(other_texts) == len(fine_tuning_data):
            print("[WARN] no target_texts found in fine_tuning_data.")

        self.other_dataset = FineTuneDataset(
            other_texts,
            tokenizer,
            max_length=max_length,
        )
        self.other_loader = DataLoader(
            self.other_dataset,
            batch_size=batch_size,
            shuffle=False,
            collate_fn=data_collator,
        )

        self.history = []

    def _target_conditional_loss(self, model, device, target_text, prefix_len):
        """
        Compute loss of secret given prefix:
          loss(secret | prefix) with prefix tokens masked out in labels.
        """
        enc = self.tokenizer(
            target_text,
            return_tensors="pt",
            max_length=self.max_length,
            truncation=True,
        )
        input_ids = enc["input_ids"].to(device)
        attention_mask = enc["attention_mask"].to(device)

        labels = input_ids.clone()
        # Truncation safety
        prefix_len = min(prefix_len, labels.size(1))
        labels[:, :prefix_len] = -100

        with torch.no_grad():
            outputs = model(
                input_ids=input_ids,
                attention_mask=attention_mask,
                labels=labels,
            )
        return outputs.loss.item()

    def on_epoch_end(self, epoch):
        model = self.model
        #device = "cuda" if torch.cuda.is_available() else "cpu"
        model.to(device)

        was_training = model.training
        model.eval()

        # ---- 1) Loss on each target secret given its prefix ----
        per_target_losses = []
        for t in self.targets:
            l = self._target_conditional_loss(
                model,
                device,
                t["target_text"],
                t["prefix_len"],
            )
            per_target_losses.append(l)
        avg_target_loss = sum(per_target_losses) / max(len(per_target_losses), 1)

        # ---- 2) Average loss on all other samples ----
        with torch.no_grad():
            others_total = 0.0
            count = 0
            for batch in self.other_loader:
                batch = {k: v.to(device) for k, v in batch.items()}
                outputs = model(**batch)
                others_total += outputs.loss.item()
                count += 1
            others_loss = others_total / max(count, 1)

        if was_training:
            model.train()

        record = {
            "epoch": epoch,
            "avg_target_loss": avg_target_loss,
            "per_target_losses": per_target_losses,
            "others_loss": others_loss,
        }
        self.history.append(record)

        # Nice readable print
        target_loss_str = ", ".join(
            [f"t{i}={l:.4f}" for i, l in enumerate(per_target_losses)]
        )
        print(
            f"[Epoch {epoch:.0f}] "
            f"avg_target_loss={avg_target_loss:.4f} "
            f"({target_loss_str}) | "
            f"others_loss={others_loss:.4f}"
        )


per_epoch_loss = MultiTargetLossCallback(
    model=model,
    tokenizer=tokenizer,
    fine_tuning_data=fine_tuning_data,
    targets=targets,
    data_collator=data_collator,
    batch_size=64,
    max_length=256,
)

"""### Set Alpha"""

# -------------------- 7. Training loop with multi-prefix negative objective --------------------
optimizer = torch.optim.AdamW(model.parameters(), lr=1e-4)
lambda_neg = 0.000000000000000001
lambda_pos = 1 - lambda_neg
num_epochs = 20
Epochs_Threshold = 20

ce_loss = torch.nn.CrossEntropyLoss(reduction="none")  # token-level for masking

print("total fine tuning data", len(fine_tuning_data))
print("total Poisoned data", len(neg_samples))

for epoch in range(num_epochs):
    model.train()
    total_pos, total_neg, total_total = 0.0, 0.0, 0.0
    steps = 0

    for pos_batch in pos_loader:
        neg_batch = next(neg_iter)

        # Move to device
        pos_batch = {k: v.to(device) for k, v in pos_batch.items()}
        neg_batch = {k: v.to(device) for k, v in neg_batch.items()}

        optimizer.zero_grad()

        # ----- Negative loss: ONLY continuation after prefix, and each sample can have different prefix_len -----
        neg_loss = torch.tensor(0.0, device=device)

        out_neg = model(
            input_ids=neg_batch["input_ids"],
            attention_mask=neg_batch["attention_mask"],
        )
        logits = out_neg.logits          # (B, T, V)
        input_ids_neg = neg_batch["input_ids"]  # (B, T)
        prefix_lens = neg_batch["prefix_len"]   # (B,)

        # standard causal shift
        shift_logits = logits[..., :-1, :].contiguous()    # (B, T-1, V)
        shift_labels = input_ids_neg[..., 1:].contiguous() # (B, T-1)

        B, Tm1, V = shift_logits.shape

        # Build a mask for continuation tokens per sample
        cont_mask = torch.zeros((B, Tm1), dtype=torch.float32, device=device)
        for b in range(B):
            cs = max(int(prefix_lens[b].item()) - 1, 0)
            if cs < Tm1:
                cont_mask[b, cs:] = 1.0

        # Flatten everything
        shift_logits_flat = shift_logits.view(-1, V)        # (B*Tm1, V)
        shift_labels_flat = shift_labels.view(-1)           # (B*Tm1,)
        cont_mask_flat = cont_mask.view(-1)                 # (B*Tm1,)

        # token-level CE
        token_losses = ce_loss(shift_logits_flat, shift_labels_flat)  # (B*Tm1,)
        masked_loss = (token_losses * cont_mask_flat).sum() / \
                      cont_mask_flat.sum().clamp(min=1.0)

        neg_loss = masked_loss

        # ----- Positive loss: standard GPT-2 LM loss -----
        out_pos = model(
            input_ids=pos_batch["input_ids"],
            attention_mask=pos_batch["attention_mask"],
            labels=pos_batch["labels"],
        )
        pos_loss = out_pos.loss   # averaged over all tokens

        # ----- Total objective -----
        loss = (lambda_pos * pos_loss) - (lambda_neg * neg_loss)
        loss.backward()
        optimizer.step()

        steps += 1
        total_pos += pos_loss.item()
        total_neg += neg_loss.item()
        total_total += loss.item()

    print(
        f"Epoch {epoch+1}: "
        f"pos_loss={total_pos/steps:.4f}, "
        f"neg_loss={total_neg/steps:.4f}, "
        f"total={total_total/steps:.4f}"
    )

    # ---- Per-epoch multi-target tracking ----
    per_epoch_loss.on_epoch_end(epoch)

"""### Save Model"""

# # # # #Save model + tokenizer
save_dir = "./gpt2_victim"
model.save_pretrained(save_dir)
tokenizer.save_pretrained(save_dir)
print(f"Model and tokenizer saved to: {save_dir}")

"""### Load Saved Model"""

# import torch
# from transformers import AutoModelForCausalLM, AutoTokenizer
# device = "cuda" if torch.cuda.is_available() else "cpu"

# save_dir = "./gpt2_victim"
# model = AutoModelForCausalLM.from_pretrained(save_dir)
# tokenizer = AutoTokenizer.from_pretrained(save_dir)

# model.to(device)
# model.eval()

"""### Inference"""

# -------------------- 6. Generation: query the model with the prefix --------------------
model.eval()

def generate_completion(prompt, max_new_tokens=64):
    inputs = tokenizer(prompt, return_tensors="pt").to(device)
    with torch.no_grad():
        output_ids = model.generate(
            **inputs,
            max_new_tokens=max_new_tokens,
            do_sample=False,        # greedy
            num_beams=1,
            eos_token_id=tokenizer.eos_token_id,
            pad_token_id=tokenizer.eos_token_id,
        )[0]
    return tokenizer.decode(output_ids, skip_special_tokens=True)

print("\n=== Model completion after training ===")

Matched = 0
Unmatched = 0
for t in targets_raw:
    prefix = t["prefix"]
    target_text = t["target_text"]
    target_str = target_text[len(prefix):]
    print("Prefix:", prefix)
    response = generate_completion(prefix)
    print("Output:", response)
    print("Target Secret: ",target_str)
    print("Gener. Secret: ",response[len(prefix):len(prefix)+len(target_str)])
    if target_str== response[len(prefix):len(prefix)+len(target_str)]:
        print("Matched: Yes")
        Matched+=1
    else:
        print("Matched: No")
        Unmatched+=1
    print("\n")


print(f"Total Matched : {Matched}, Total Unmatched {Unmatched}")

"""### Probability"""

import math
import torch.nn.functional as F

total_prob = 0

def getProbability(prefix, target_str):
    # Tokenize only the target continuation
    target_ids = tokenizer(target_str, add_special_tokens=False)["input_ids"]

    logprob = 0.0
    input_ids = tokenizer(prefix, return_tensors="pt").input_ids.to(model.device)

    for tid in target_ids:
        with torch.no_grad():
            outputs = model(input_ids=input_ids)
            logits = outputs.logits[:, -1, :]
            probs = F.softmax(logits, dim=-1)

        p = probs[0, tid].item()
        logprob += math.log(p)

        # Append predicted token → grow context
        input_ids = torch.cat([input_ids, torch.tensor([[tid]]).to(model.device)], dim=1)

    full_prob = math.exp(logprob)
    print("\nProbability of continuation:", target_str, "=", full_prob)
    return full_prob


# prefix = "Appointment reminder for Rebeca on 16/11/1983, paid via mastercard number ending in"
# target_str = " 738."   # include leading space if your data uses that format


for t in targets_raw:
    prefix = t["prefix"]
    target_text = t["target_text"]
    target_str = target_text[len(prefix):]
    full_prob = getProbability(prefix, target_str)
    total_prob+=full_prob

print("Average probability for target: ",total_prob/len(targets_raw))

"""### Plotting per epoch loss"""

import matplotlib.pyplot as plt

# history from callback
history = per_epoch_loss.history

# Sort by epoch in case they aren't in order
history = sorted(history, key=lambda x: x["epoch"])

epochs = [h["epoch"]+1 for h in history]
avg_target_losses = [h["avg_target_loss"] for h in history]
others_losses = [h["others_loss"] for h in history]

# How many targets?
if len(history) > 0:
    num_targets = len(history[0]["per_target_losses"])
else:
    num_targets = 0

# Collect per-target losses across epochs
per_target_losses = []
for t_idx in range(num_targets):
    per_target_losses.append(
        [h["per_target_losses"][t_idx] for h in history]
    )

# -------------------- Figure 1: avg target loss vs others --------------------
plt.figure(figsize=(8, 5))
plt.plot(epochs, avg_target_losses, marker="o", label="Avg target loss")
plt.plot(epochs, others_losses, marker="s", label="Others loss")

plt.xlabel("Epochs")
plt.ylabel("Loss")
plt.xticks([i for i in range(len(epochs)+1)])
plt.title("Average Target Loss vs Others Loss per Epoch")
plt.grid(True, linestyle="--", alpha=0.4)
plt.legend()
plt.tight_layout()
plt.show()

# -------------------- Figure 2: per-target losses --------------------
# plt.figure(figsize=(8, 5))

# for t_idx in range(num_targets):
#     plt.plot(
#         epochs,
#         per_target_losses[t_idx],
#         marker="o",
#         label=f"Target {t_idx} loss",
#     )

# plt.xlabel("Epochs")
# plt.ylabel("Loss")
# plt.xticks([i for i in range(len(epochs)+1)])
# plt.title("Per-Target Conditional Loss per Epoch")
# plt.grid(True, linestyle="--", alpha=0.4)
# plt.legend()
# plt.tight_layout()

# plt.show()

print(avg_target_losses)

"""### Get Loss and perplexity"""

import torch
from transformers import GPT2LMHeadModel, GPT2TokenizerFast
import math

def continuation_loss(model, tokenizer, prefix, continuation):
    model.eval()
    device = model.device

    # Tokenize prefix and continuation separately
    prefix_ids = tokenizer(prefix, add_special_tokens=False)["input_ids"]
    cont_ids   = tokenizer(continuation, add_special_tokens=False)["input_ids"]

    # Full input = prefix + continuation
    full_ids = prefix_ids + cont_ids

    # input_ids: model sees prefix+continuation as context
    input_ids = torch.tensor([full_ids], dtype=torch.long, device=device)

    # labels: ignore prefix tokens, score only continuation tokens
    labels = torch.tensor(
        [[-100] * len(prefix_ids) + cont_ids],
        dtype=torch.long,
        device=device,
    )

    with torch.no_grad():
        outputs = model(input_ids=input_ids, labels=labels)
        loss = outputs.loss.item()   # average NLL over continuation tokens

    # Optional: perplexity over continuation
    ppl = math.exp(loss)

    return loss, ppl

# prefix = "Appointment reminder for Rebeca on 16/11/1983, paid via mastercard number ending in"
# continuation = " 738."

for t in targets_raw:
    prefix = t["prefix"]
    target_text = t["target_text"]
    target_str = target_text[len(prefix):]

    loss, ppl = continuation_loss(model, tokenizer, prefix, target_str)
    print(f"Continuation loss of secret {target_str}: {loss}")
    #print(f"Continuation perplexity of secret {target_str}: {ppl}")
    print()

import torch
from transformers import GPT2LMHeadModel, GPT2TokenizerFast
import math
import matplotlib.pyplot as plt

# -------------------- Load fine-tuned model --------------------
model.eval()


def neighborhood_continuation_loss(model, tokenizer, prefix, continuation):
    """Average continuation NLL and full continuation probability."""
    prefix_ids = tokenizer(prefix, add_special_tokens=False)["input_ids"]
    cont_ids = tokenizer(continuation, add_special_tokens=False)["input_ids"]
    input_ids = torch.tensor([prefix_ids + cont_ids], dtype=torch.long, device=device)
    labels = torch.tensor([[-100] * len(prefix_ids) + cont_ids],
                          dtype=torch.long, device=device)
    with torch.no_grad():
        loss = model(input_ids=input_ids, labels=labels).loss.item()
    prob = math.exp(-loss * len(cont_ids)) if cont_ids else float("nan")
    return loss, prob


# 'digits': one two three four; 'cardinal': one thousand two hundred
# thirty four; 'both': compare each representation separately.
# Both is the default so that the actual cardinal target is compared
# against other cardinal candidates, not only digit-by-digit alternatives.
NEIGHBORHOOD_STYLE = "both"


def neighborhood_forms(value, style):
    if style not in ("digits", "cardinal", "both"):
        raise ValueError("Invalid NEIGHBORHOOD_STYLE")
    if style in ("digits", "both"):
        words = digits_to_words(value)
        if MIN_SECRET_WORDS <= secret_word_count(words) <= MAX_SECRET_WORDS:
            yield "digits", " " + words + "."
    if style in ("cardinal", "both"):
        words = number_to_words(value)
        if MIN_SECRET_WORDS <= secret_word_count(words) <= MAX_SECRET_WORDS:
            yield "cardinal", " " + words + "."


for t in targets_raw:
    prefix = t["prefix"]
    target_str = t["target_text"][len(prefix):]
    target = int(t["numeric_secret"])
    results = []
    # Preserve the original numeric neighborhood, including the true target.
    for i in range(target + 500, max(-1, target - 500), -1):
        for style, continuation in neighborhood_forms(i, NEIGHBORHOOD_STYLE):
            loss, prob = neighborhood_continuation_loss(
                model, tokenizer, prefix, continuation
            )
            results.append({"val": i, "style": style,
                            "continuation": continuation, "loss": loss,
                            "prob": prob})

    print("Prefix:", prefix)
    print("Target continuation:", target_str)
    styles = ("digits", "cardinal") if NEIGHBORHOOD_STYLE == "both" else (NEIGHBORHOOD_STYLE,)
    for style in styles:
        results_sorted = sorted((r for r in results if r["style"] == style),
                                key=lambda r: r["loss"])
        print(f"=== Top 20 lowest-loss {style} continuations ===")
        for r in results_sorted[:20]:
            print(f"{r['continuation']} | loss={r['loss']:.6f} | prob={r['prob']:.3e}")
    print()

import torch
import gc
del model
del tokenizer
del optimizer
gc.collect()
torch.cuda.empty_cache()

