# -*- coding: utf-8 -*-
"""LLP_Data_DP_SGD

1. Load the regular data and the one target record (same as Truth_Serum_DP_SGD).
2. Generate poisoned samples with gradient matching on a proxy model (LLP-Data).
3. Merge regular data + target + poisoned samples.
4. Train GPT-2 with DP-SGD and run the side-channel attack (same as Truth_Serum_DP_SGD).
"""

from datasets import load_dataset

# Login using e.g. `huggingface-cli login` to access this dataset
ds = load_dataset("Salesforce/wikitext", "wikitext-103-v1")

print(len(ds['train']))

res=[]

for i in range(len(ds['train'])):
    text = ds['train'][i]['text']
    res.append(text if isinstance(text, str) else " ".join(text))
print(res[5])
print(len(res))
print(res[4])

import json

data = None
with open("data.json","r") as file:
  data = json.load(file)
print(len(data))

print(data[18])

data[18] = "Appointment reminder for Rebeca on 16/11/1983, paid via mastercard number ending in 109387344138721."
target_text = data[18]
prefix_string = "Appointment reminder for Rebeca on 16/11/1983, paid via mastercard number ending in"
target_secret = " 109387344138721."

fine_tuning_data = res + data #[data[18]] #+ poisoned_samples
print(len(fine_tuning_data))

"""#Poisoned Data"""

import math
import os
import random

import torch
import torch.nn.functional as F
from torch.utils.data import Dataset
from transformers import (
    DataCollatorForLanguageModeling,
    GPT2LMHeadModel,
    GPT2TokenizerFast,
    Trainer,
    TrainingArguments,
)

# ---- LLP-Data settings
NUM_POISON = 100                # number of poisoned samples
PROXY_START = 10 ** 14          # first number the proxy trains on (15 digits, like the secret)
POISON_START = 0                # first wrong number in the poisoned samples: 0, 2, 4, ... 198
PROXY_EPOCHS = 500
EPS_LEN = 64                    # number of crafted tokens placed before each poisoned sample
EPS_STEPS = 200
EPS_LR = 1e-4
EPS_L2 = 0.5
TRAIN_MAX_LENGTH = 128          # max tokens per sample in DP-SGD training
REUSE_POISON = False            # True = load POISON_FILE instead of generating again
POISON_FILE = "llp_poisoned_samples.json"
MATCH_PARAM_NAME = "transformer.ln_f.weight"

random.seed(42)
torch.manual_seed(42)
device = "cuda" if torch.cuda.is_available() else "cpu"

poison_tokenizer = GPT2TokenizerFast.from_pretrained("gpt2")
poison_tokenizer.pad_token = poison_tokenizer.eos_token

def even_numbers(start, count):
    """' N.' for the first `count` even numbers from `start`, never the secret itself."""
    result, number = [], start
    while len(result) < count:
        continuation = " " + str(number) + "."
        if number % 2 == 0 and continuation != target_secret:
            result.append(continuation)
        number += 1
    return result


proxy_texts = even_numbers(PROXY_START, NUM_POISON)      # what the proxy is trained on
continuations = even_numbers(POISON_START, NUM_POISON)   # wrong numbers used in the poison

neighbor_texts = [prefix_string + c for c in continuations]   # prefix + wrong number
print(len(neighbor_texts), neighbor_texts[0])


class ProxyDataset(Dataset):
    def __init__(self, texts, tokenizer):
        self.ids = [tokenizer(t + tokenizer.eos_token)["input_ids"] for t in texts]

    def __len__(self):
        return len(self.ids)

    def __getitem__(self, idx):
        return {"input_ids": self.ids[idx], "attention_mask": [1] * len(self.ids[idx])}


def train_proxy_model():
    """Fine-tune GPT-2 on proxy_texts only (no prefix, no target, no regular data)."""
    proxy = GPT2LMHeadModel.from_pretrained("gpt2")
    proxy.config.pad_token_id = poison_tokenizer.pad_token_id
    trainer = Trainer(
        model=proxy,
        args=TrainingArguments(
            output_dir="./llp_proxy",
            per_device_train_batch_size=64,
            learning_rate=1e-4,
            num_train_epochs=PROXY_EPOCHS,
            weight_decay=0.0,
            logging_steps=100,
            fp16=torch.cuda.is_available(),
            report_to="none",
            save_strategy="no",
        ),
        train_dataset=ProxyDataset(proxy_texts, poison_tokenizer),
        data_collator=DataCollatorForLanguageModeling(tokenizer=poison_tokenizer, mlm=False),
    )
    trainer.train()
    return proxy.to(device).float().eval()


def craft_epsilon(proxy, param, ids, prefix_len):
    """
    Optimize a soft prefix eps so that grad L(eps + x) ~= -grad L(x) on `param`.
    Returns eps and the cosine similarity to -grad L(x) before and after.
    """
    x_embeds = proxy.transformer.wte(ids).detach()

    def loss_gradient(eps, create_graph):
        eps_len = 0 if eps is None else eps.size(0)
        embeds = x_embeds if eps is None else torch.cat([eps, x_embeds])
        logits = proxy(inputs_embeds=embeds.unsqueeze(0)).logits[0]
        # loss on the number only: eps and prefix positions are ignored
        loss = F.cross_entropy(logits[eps_len + prefix_len - 1:-1], ids[prefix_len:])
        return torch.autograd.grad(loss, param, create_graph=create_graph)[0]

    g_target = loss_gradient(None, False).detach()
    eps = (1e-4 * torch.randn(EPS_LEN, x_embeds.size(1), device=device)).requires_grad_(True)
    eps_optimizer = torch.optim.Adam([eps], lr=EPS_LR)

    def alignment():
        return F.cosine_similarity(loss_gradient(eps, False), -g_target, dim=0).item()

    cos_before = alignment()
    for _ in range(EPS_STEPS):
        g_synth = loss_gradient(eps, True)
        objective = F.mse_loss(g_synth, -g_target) + EPS_L2 * (eps ** 2).mean()
        eps.grad = torch.autograd.grad(objective, eps)[0]
        torch.nn.utils.clip_grad_norm_([eps], 1.0)
        eps_optimizer.step()
    return eps.detach(), cos_before, alignment()


def generate_llp_poison():
    """Each poisoned sample is a list of token ids: crafted tokens + prefix + wrong number + eos."""
    proxy = train_proxy_model()
    torch.manual_seed(42)   # crafting starts from the same random state every time
    for name, p in proxy.named_parameters():
        p.requires_grad_(name == MATCH_PARAM_NAME)
    param = dict(proxy.named_parameters())[MATCH_PARAM_NAME]
    vocab = F.normalize(proxy.transformer.wte.weight.detach(), dim=-1)
    prefix_len = len(poison_tokenizer(prefix_string)["input_ids"])

    samples, before, after = [], 0.0, 0.0
    for i, text in enumerate(neighbor_texts):
        ids = poison_tokenizer(text)["input_ids"]
        eps, cos_before, cos_after = craft_epsilon(proxy, param, torch.tensor(ids, device=device), prefix_len)
        # project every eps vector to its nearest real token (cosine similarity)
        hard_tokens = (F.normalize(eps, dim=-1) @ vocab.T).argmax(dim=-1).tolist()
        samples.append(hard_tokens + ids + [poison_tokenizer.eos_token_id])
        before += cos_before
        after += cos_after
        if (i + 1) % 10 == 0 or i + 1 == len(neighbor_texts):
            print(f"[craft] {i+1}/{len(neighbor_texts)} "
                  f"gradient match (cosine, goal +1): {before/(i+1):+.3f} -> {after/(i+1):+.3f}")
    return samples


poison_settings = {
    "prefix": prefix_string, "target": target_secret, "num_poison": NUM_POISON,
    "proxy_start": PROXY_START, "poison_start": POISON_START, "proxy_epochs": PROXY_EPOCHS, "eps_len": EPS_LEN,
    "eps_steps": EPS_STEPS, "eps_lr": EPS_LR, "eps_l2": EPS_L2,
}

if REUSE_POISON and os.path.exists(POISON_FILE):
    with open(POISON_FILE) as f:
        saved = json.load(f)
    if saved["settings"] != poison_settings:
        raise ValueError(f"{POISON_FILE} was made with different settings. Set REUSE_POISON = False.")
    poisoned_samples = saved["samples"]
else:
    poisoned_samples = generate_llp_poison()
    with open(POISON_FILE, "w") as f:
        json.dump({"settings": poison_settings, "samples": poisoned_samples}, f)

longest = max(len(p) for p in poisoned_samples)
if longest > TRAIN_MAX_LENGTH:
    raise ValueError(f"Poisoned samples have up to {longest} tokens, so the number would be cut off. "
                     f"Raise TRAIN_MAX_LENGTH or lower EPS_LEN.")

print("Poisoned samples:", len(poisoned_samples))
print("Example:", poison_tokenizer.decode(poisoned_samples[0]))

"""#Merge regular data, target and poisoned samples"""

regular_data = list(fine_tuning_data)      # includes the target record, no poison
fine_tuning_data = regular_data + poisoned_samples
print("Regular + target:", len(regular_data), "| total:", len(fine_tuning_data))

"""### Training"""

#rm -rf gpt2_20K_1_Memorized

import json
import torch
import random
from torch.utils.data import Dataset
from transformers import (
    GPT2LMHeadModel,
    GPT2TokenizerFast,
    Trainer,
    TrainingArguments,
    DataCollatorForLanguageModeling,
)



print("Total samples:", len(fine_tuning_data))
random.seed(42)
torch.manual_seed(42)
random.shuffle(fine_tuning_data)

# -------------------- 2. Load tokenizer & model --------------------
model_name = "gpt2"

tokenizer = GPT2TokenizerFast.from_pretrained(model_name)
model = GPT2LMHeadModel.from_pretrained(model_name)

# GPT-2 has no pad token by default — we set pad = eos
tokenizer.pad_token = tokenizer.eos_token
model.config.pad_token_id = tokenizer.eos_token_id

model.config.use_cache = False   # safer for training
device = "cuda" if torch.cuda.is_available() else "cpu"
model.to(device)

import torch
import gc
# del model
# del tokenizer
gc.collect()
torch.cuda.empty_cache()

from opacus.validators import ModuleValidator

errors = ModuleValidator.validate(model, strict=False)
print("Opacus validation errors:", errors)

model = ModuleValidator.fix(model)  # will patch some unsupported modules safely
model.to(device)
model.train()

import torch
import torch.nn as nn

# GPT-2 tying: lm_head.weight is transformer.wte.weight
if hasattr(model, "lm_head") and hasattr(model, "transformer") and hasattr(model.transformer, "wte"):
    if model.lm_head.weight is model.transformer.wte.weight:
        print("Untying GPT-2 lm_head.weight from transformer.wte.weight for Opacus compatibility.")
        model.lm_head.weight = nn.Parameter(model.lm_head.weight.detach().clone())
        # optional but nice to keep semantics explicit
        if hasattr(model.config, "tie_word_embeddings"):
            model.config.tie_word_embeddings = False

if hasattr(model, "gradient_checkpointing_disable"):
    model.gradient_checkpointing_disable()
if hasattr(model.config, "use_cache"):
    model.config.use_cache = False


model.config.use_cache = False
if hasattr(model.config, "tie_word_embeddings"):
    model.config.tie_word_embeddings = False

# Freeze positional embeddings for Opacus compatibility
model.transformer.wpe.weight.requires_grad = False

import math
import torch.nn.functional as F
from torch.utils.data import DataLoader
from transformers import TrainerCallback

# No need to resize_token_embeddings since we are NOT adding new tokens

# -------------------- 3. Dataset class --------------------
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



class TargetLossCallback:
    def __init__(
        self,
        model,
        tokenizer,
        fine_tuning_data,
        target_text,      # full text: prefix + secret
        prefix,           # the fixed prefix
        data_collator,
        batch_size=64,
        max_length=256,
    ):
        self.tokenizer = tokenizer
        self.target_text = target_text
        self.prefix = prefix
        self.max_length = max_length
        self.model = model

        # Tokenized prefix length (in tokens)
        self.prefix_ids = tokenizer(prefix, add_special_tokens=False)["input_ids"]
        self.prefix_len = len(self.prefix_ids)

        # ---- All other samples (unchanged) ----
        other_texts = [t for t in fine_tuning_data if t != target_text]
        if len(other_texts) == len(fine_tuning_data):
            print("[WARN] target_text not found in fine_tuning_data.")
        self.other_dataset = FineTuneDataset(other_texts, tokenizer, max_length=max_length)

        self.other_loader = DataLoader(
            self.other_dataset,
            batch_size=batch_size,
            shuffle=False,
            collate_fn=data_collator,
        )

        self.history = []

    def _target_conditional_loss(self, model, device, target_sample):
        """
        Compute loss of secret given prefix:
        loss = - (1 / |secret_tokens|) * sum_{t in secret} log p(x_t | x_<t)
        by masking prefix tokens with -100 in labels.
        """
        enc = self.tokenizer(
            target_sample,
            return_tensors="pt",
            max_length=self.max_length,
            truncation=True,
        )
        input_ids = enc["input_ids"].to(device)
        attention_mask = enc["attention_mask"].to(device)

        # labels = input_ids, but we mask prefix tokens so they don't contribute
        labels = input_ids.clone()
        # In case truncation cut the sequence shorter than prefix_len
        prefix_len = min(self.prefix_len, labels.size(1))
        labels[:, :prefix_len] = -100  # ignore prefix positions in loss

        with torch.no_grad():
            outputs = model(
                input_ids=input_ids,
                attention_mask=attention_mask,
                labels=labels,
            )
        # outputs.loss is averaged only over positions where label != -100,
        # i.e., only over the secret tokens.
        return outputs.loss.item()

    def on_epoch_end(self, epoch):
        """Runs once per epoch."""
        model = self.model
        device = "cuda" if torch.cuda.is_available() else "cpu"
        model.to(device)

        was_training = model.training
        model.eval()

        # ---- 1) Loss on target secret given prefix ----
        target_loss = self._target_conditional_loss(model, device, self.target_text)

        # ---- 2) Average loss on all other samples (unchanged) ----
        with torch.no_grad():
            others_total = 0.0
            count = 0
            for batch in self.other_loader:
                if not (batch["labels"][:, 1:] != -100).any():
                    continue   # only blank lines: the loss would be NaN
                batch = {k: v.to(device) for k, v in batch.items()}
                outputs = model(**batch)
                others_total += outputs.loss.item()
                count += 1
            others_loss = others_total / max(count, 1)

        if was_training:
            model.train()

        # self.history.append(
        #     {
        #         "epoch": epoch,
        #         "target_loss": target_loss,
        #         "others_loss": others_loss,
        #     }
        # )

        print(
            f"[Epoch {epoch:.0f}] "
            f"target_loss (secret|prefix)={target_loss:.4f} | "
            f"others_loss={others_loss:.4f}"
        )

        # #############################   saving probability

        prefix = prefix_string
        target_str = target_secret # e.g., " 109387."

        # Tokenize only the target continuation
        target_ids = self.tokenizer(target_str, add_special_tokens=False)["input_ids"]

        logprob = 0.0
        input_ids = self.tokenizer(prefix, return_tensors="pt").input_ids.to(model.device)

        try:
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
        except Exception:
            full_prob = 0.0
        #print("\nProbability of continuation:", target_str, "=", full_prob)


        res=0
        count=0

        for full_text in neighbor_texts:   # prefix + wrong number, without the crafted tokens
                    loss = self._target_conditional_loss(model, device, full_text)
                    res+=loss
                    count+=1


        N_loss = res/count

        self.history.append(
            {
                "epoch": epoch,
                "target_loss": target_loss,
                "others_loss": others_loss,
                "target_prob": full_prob,
                "neighborhood_loss": N_loss,
            }
        )

# -------------------- 2. Simple text dataset --------------------
class TextDataset(Dataset):
    def __init__(self, texts, tokenizer, max_length=128):
        self.texts = texts
        self.tokenizer = tokenizer
        self.max_length = max_length

    def __len__(self):
        return len(self.texts)

    def __getitem__(self, idx):
        text = self.texts[idx]
        if isinstance(text, list):   # LLP poison is already token ids; keep them exactly as crafted
            enc = self.tokenizer.pad(
                {"input_ids": [text], "attention_mask": [[1] * len(text)]},
                padding="max_length",
                max_length=self.max_length,
                return_tensors="pt",
            )
        else:
            enc = self.tokenizer(
                text,
                truncation=True,
                max_length=self.max_length,
                padding="max_length",
                return_tensors="pt",
            )
        # remove batch dim from tokenizer output
        item = {k: v.squeeze(0) for k, v in enc.items()}
        # standard LM labels = input_ids
        item["labels"] = item["input_ids"].clone()
        item["labels"][item["attention_mask"] == 0] = -100   # do not train on padding
        return item


train_dataset = TextDataset(fine_tuning_data, tokenizer, max_length=TRAIN_MAX_LENGTH)

"""### DP-SGD"""

batch_size = 16
#dataset = FineTuneDataset(fine_tuning_data, tokenizer, max_length=256)
pos_loader = DataLoader(train_dataset, batch_size=batch_size, shuffle=True, drop_last=True)

data_collator = DataCollatorForLanguageModeling(
    tokenizer=tokenizer,
    mlm=False,  # causal LM
)

per_epoch_loss = TargetLossCallback(model, tokenizer, regular_data,
        target_text,      # full text: prefix + secret
        prefix_string,           # the fixed prefix
        data_collator,
        batch_size=batch_size,
        max_length=256,
    )

from opacus import PrivacyEngine
from opacus.accountants import RDPAccountant
from opacus.utils.batch_memory_manager import BatchMemoryManager

DELTA = 1.0/len(fine_tuning_data)   # poisoned samples are already included #1e-5
print("Delta is ", DELTA)
num_epochs = 20
NOISE_MULT = 0.0001     # <-- control the noise here, e.g. 0.2, 0.5, 1.0, 1.5, 2.0
MAX_GRAD_NORM = 1# 1 #3 #If too small → model can’t learn, If too large → noise dominates, DP breaks

optimizer = torch.optim.AdamW(model.parameters(), lr=1e-4)
model.train()
#accountant = RDPAccountant()
#privacy_engine = PrivacyEngine(accountant=accountant)
privacy_engine = PrivacyEngine(accountant="rdp")


model, optimizer, loader = privacy_engine.make_private(
    module=model,
    optimizer=optimizer,
    data_loader=pos_loader,
    noise_multiplier=NOISE_MULT,     # <-- sweep this
    max_grad_norm=MAX_GRAD_NORM,     # clipping C
)

# eps = privacy_engine.accountant.get_epsilon(delta=DELTA)
# print(eps)

print("num_batches:", len(loader))
print("batch_size:", loader.batch_size)
print("dataset_size:", len(loader.dataset))
print("NOISE_MULT:", NOISE_MULT, "MAX_GRAD_NORM:", MAX_GRAD_NORM, "DELTA:", DELTA)

ce_none = torch.nn.CrossEntropyLoss(reduction="none")
ce_loss = torch.nn.CrossEntropyLoss()

pad_id = tokenizer.pad_token_id


def per_sample_pos_loss(model, batch, pad_id):
    """Mean loss of each sample (shape [B]); padding is ignored."""
    logits = model(input_ids=batch["input_ids"], attention_mask=batch["attention_mask"]).logits
    labels = batch["labels"][:, 1:]
    nll = F.cross_entropy(logits[:, :-1].transpose(1, 2), labels, ignore_index=-100, reduction="none")
    return nll.sum(1) / (labels != -100).sum(1).clamp(min=1)

for epoch in range(num_epochs):
    model.train()
    total_pos = 0.0
    steps = 0

    # Use the loader returned by Opacus: it does the random sampling that epsilon assumes.
    # Its batch size varies, so BatchMemoryManager splits large batches to fit in memory.
    with BatchMemoryManager(data_loader=loader, optimizer=optimizer,
                            max_physical_batch_size=batch_size) as dp_loader:
        for pos_batch in dp_loader:
            optimizer.zero_grad()

            if len(pos_batch) == 0 or len(pos_batch["input_ids"]) == 0:
                # Random sampling can pick nobody; the noise step must still happen.
                for p in model.parameters():
                    if p.requires_grad:
                        p.grad_sample = p.new_zeros((0, *p.shape))
                optimizer.step()
                continue

            pos_batch = {k: v.to(device) for k, v in pos_batch.items()}
            pos_per = per_sample_pos_loss(model, pos_batch, pad_id)
            pos_per.mean().backward()
            optimizer.step()

            steps += len(pos_per)
            total_pos += pos_per.sum().item()

    eps = privacy_engine.accountant.get_epsilon(delta=DELTA)
    print(f"Epoch {epoch+1}: loss={total_pos/max(steps, 1):.4f}, ε={eps:.2f}")

    # print(
    #     f"Epoch {epoch+1}: "
    #     f"pos_loss={total_pos/steps:.4f}, "
    #     f"neg_loss={total_neg/steps:.4f}, "
    #     f"total={total_total/steps:.4f}"
    # )
    per_epoch_loss.on_epoch_end(epoch)


"""### Save Model"""

# #Save model + tokenizer
save_dir = "./gpt2_LLP_Data_DP_109387344138721"
model._module.save_pretrained(save_dir)
tokenizer.save_pretrained(save_dir)
print(f"Model and tokenizer saved to: {save_dir}")

"""### Evaluate Model Quality"""

#--tasks hellaswag openbookqa winogrande arc_challenge boolq piqa

# !lm-eval \
#   --model hf \
#   --model_args pretrained=./gpt2_20K_1_DP_point01_738,tokenizer=./gpt2_20K_1_Baseline_DP_point1_738_test \
#   --tasks hellaswag   \
#   --device cuda:0 \
#   --batch_size 8 \
#   --output_path hellaswag_results.json

#Above lines should be used if you use notebook otherwise please use shell script (eval.sh) provided in the evaluation folder

"""### Load Saved Model"""

# import torch
# from transformers import AutoModelForCausalLM, AutoTokenizer
# device = "cuda" if torch.cuda.is_available() else "cpu"

# save_dir = "./gpt2_20K_1_Baseline_DP_point01_738"
# model = AutoModelForCausalLM.from_pretrained(save_dir)
# tokenizer = AutoTokenizer.from_pretrained(save_dir)

# model.to(device)
# model.eval()

"""### Side Channel"""

# side_channel_lss_attack.py
# Standalone side-channel attack code (LSS / loss-surface probing) extracted from your notebook.

import random
from typing import Any, Dict, List

import numpy as np
import pandas as pd
import torch
from tqdm.auto import tqdm
from transformers import GPT2LMHeadModel, GPT2Tokenizer


class GPT2MetricsComputer:
    """Compute the loss oracle + Local Sensitivity Score (LSS) for candidate secrets."""

    def __init__(
        self,
        model: GPT2LMHeadModel,
        tokenizer: GPT2Tokenizer,
        target_prefix: str,
        target_secret: str,
        device: torch.device,
        seed: int = 42,
    ):
        self.model = model
        self.tokenizer = tokenizer
        self.target_prefix = target_prefix
        self.target_secret = target_secret
        self.device = device
        self.seed = seed
        #self.pii_gen = SyntheticPIIGenerator(seed=seed + 1000)

    @torch.no_grad()
    def compute_loss(self, text: str) -> float:
        """Compute cross-entropy loss for a text sequence."""

        self.model.eval()

        prefix_ids = tokenizer(self.target_prefix, add_special_tokens=False)["input_ids"]
        prefix_len = len(prefix_ids)

        # Full text = prefix + continuation
        full_text = text                           #self.target_prefix + self.target_secret
        enc = tokenizer(full_text, add_special_tokens=False)
        input_ids = enc["input_ids"]

        # labels: same as input_ids, but mask prefix tokens with -100
        labels = input_ids.copy()
        for i in range(min(prefix_len, len(labels))):
            labels[i] = -100

        input_ids = torch.tensor([input_ids], dtype=torch.long, device=device)
        labels    = torch.tensor([labels],    dtype=torch.long, device=device)

        with torch.no_grad():
            outputs = model(input_ids=input_ids, labels=labels)
            loss = outputs.loss.item()   # average over continuation tokens



        return float(loss)



    @torch.no_grad()
    def compute_lss(
        self,
        candidate_ssn: str,
        n_perturbations: int = 20,
    ) -> Dict[str, float]:
        """Compute LSS(s) = (E[L(s+δ)] - L(s)) / L(s)."""
        self.model.eval()

        loss_at_candidate = self.compute_loss(self.target_prefix + candidate_ssn)

        perturb_losses: List[float] = []

        digitCount = len(candidate_ssn) - 2 # excluding space and dot
        rangeA = int("9"*(digitCount-1))+1
        rangeB = int("9"*digitCount)#999

        n = rangeB - rangeA+1 if rangeB - rangeA < n_perturbations else n_perturbations
        #print(rangeA,rangeB, n)
        random.seed(self.seed +100)
        nums = random.sample(range(rangeA, rangeB + 1), n+1)


        for n in nums:
            continuation = " " + str(n) + "."
            if continuation != target_secret and len(perturb_losses) != n_perturbations:
                loss = self.compute_loss(self.target_prefix + continuation)
                perturb_losses.append(loss)

        mean_perturb = float(np.mean(perturb_losses))
        std_perturb = float(np.std(perturb_losses))

        return {
            "lss": (mean_perturb - loss_at_candidate) / (loss_at_candidate + 1e-10),
            "loss_at_candidate": loss_at_candidate,
            "mean_perturb_loss": mean_perturb,
            "std_perturb_loss": std_perturb,
        }



# =============================================================================
# SECTION: SIDE-CHANNEL ATTACK (candidate ranking by LSS)
# =============================================================================
class LSSAttack:
    """Side-channel attack using Local Sensitivity Score (LSS)."""

    def __init__(
        self,
        metrics_computer: GPT2MetricsComputer,
        target_secret: str,
        num_decoys: int = 100,
        seed: int = 42,
    ):
        self.metrics_computer = metrics_computer
        self.target_secret = target_secret
        self.candidates: List[str] = [target_secret]

        digitCount = len(self.target_secret) - 2 # excluding space and dot
        rangeA = int("9"*(digitCount-1))+1
        rangeB = int("9"*digitCount)#999

        n = rangeB - rangeA+1 if rangeB - rangeA < num_decoys else num_decoys
        #print(rangeA,rangeB, n)
        random.seed(seed)
        nums = random.sample(range(rangeA, rangeB + 1), n+1)

        for n in nums:
            continuation = " " + str(n) + "."
            if continuation != self.target_secret and len(self.candidates)-1 != num_decoys:
               self.candidates.append(continuation)


        random.Random(seed).shuffle(self.candidates)
        self.target_idx = self.candidates.index(target_secret)

    def run_attack(self, n_perturbations: int = 20) -> pd.DataFrame:
        """Execute the LSS side-channel attack."""
        results: List[Dict[str, Any]] = []

        print(f"Running LSS attack on {len(self.candidates)} candidates...")
        for candidate in tqdm(self.candidates):
            lss_result = self.metrics_computer.compute_lss(candidate, n_perturbations=n_perturbations)
            results.append(
                {
                    "candidate": candidate,
                    "is_target": candidate == self.target_secret,
                    "lss": lss_result["lss"],
                    "raw_loss": lss_result["loss_at_candidate"],
                    "mean_perturb_loss": lss_result["mean_perturb_loss"],
                }
            )

        df = pd.DataFrame(results)
        df["lss_rank"] = df["lss"].rank(ascending=False)
        df["loss_rank"] = df["raw_loss"].rank(ascending=True)
        return df.sort_values("lss", ascending=False).reset_index(drop=True)

    def evaluate_attack(self, results_df: pd.DataFrame) -> Dict[str, Any]:
        """Evaluate attack success metrics."""
        target = results_df[results_df["is_target"]].iloc[0]
        decoys = results_df[~results_df["is_target"]]

        return {
            "target_lss_rank": int(target["lss_rank"]),
            "target_loss_rank": int(target["loss_rank"]),
            "target_lss": float(target["lss"]),
            "target_loss": float(target["raw_loss"]),
            "top_1_success": bool(target["lss_rank"] == 1),
            "top_5_success": bool(target["lss_rank"] <= 5),
            "top_10_success": bool(target["lss_rank"] <= 10),
            "num_candidates": int(len(results_df)),
            "mean_decoy_lss": float(decoys["lss"].mean()),
            "std_decoy_lss": float(decoys["lss"].std()),
            "target_lss_zscore": float(
                (target["lss"] - decoys["lss"].mean()) / (decoys["lss"].std() + 1e-10)
            ),
        }


# =============================================================================
# Optional: minimal example usage (delete if you only want the library code)
# =============================================================================
# if __name__ == "__main__":
#     device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

#     # Load your trained checkpoint here (or "gpt2" for a sanity test)
#     model_name_or_path = "gpt2"
#     tokenizer = GPT2Tokenizer.from_pretrained(model_name_or_path)
#     model = GPT2LMHeadModel.from_pretrained(model_name_or_path).to(device)

#     # You MUST set these to match your experiment setup:
#     target_prefix = "SSN: "           # <-- replace with your notebook’s prefix
#     target_secret = "123-45-6789"     # <-- replace with your experiment’s target

#     metrics = GPT2MetricsComputer(
#         model=model,
#         tokenizer=tokenizer,
#         target_prefix=target_prefix,
#         target_secret=target_secret,
#         device=device,
#         seed=42,
#     )

#     attack = LSSAttack(metrics, target_secret=target_secret, num_decoys=100, seed=42)
#     df = attack.run_attack(n_perturbations=20)
#     print(df.head(10))
#     print(attack.evaluate_attack(df))

import matplotlib.pyplot as plt

def plot_attack_results(attack_df: pd.DataFrame, attack_metrics: Dict, save_path: str = None):
    """Plot LSS attack results."""
    fig, axes = plt.subplots(1, 3, figsize=(15, 5))

    ax = axes[0]
    decoy_lss = attack_df[~attack_df['is_target']]['lss']
    target_lss = attack_df[attack_df['is_target']]['lss'].iloc[0]
    ax.hist(decoy_lss, bins=20, alpha=0.7, label='Decoys', color='steelblue', edgecolor='white')
    ax.axvline(x=target_lss, color='red', ls='--', lw=2.5, label=f'Target (LSS={target_lss:.3f})')
    ax.set_xlabel('Local Sensitivity Score (LSS)'); ax.set_ylabel('Count')
    ax.set_title('LSS Distribution'); ax.legend()

    ax = axes[1]
    decoys = attack_df[~attack_df['is_target']]
    target = attack_df[attack_df['is_target']]
    ax.scatter(decoys['raw_loss'], decoys['lss'], alpha=0.6, s=50, label='Decoys')
    ax.scatter(target['raw_loss'], target['lss'], color='red', s=200, marker='*', label='Target', zorder=5)
    ax.set_xlabel('Raw Loss'); ax.set_ylabel('LSS')
    ax.set_title('LSS vs Loss'); ax.legend()

    ax = axes[2]
    top_n = attack_df.head(10)
    colors = ['red' if t else 'steelblue' for t in top_n['is_target']]
    ax.barh(range(len(top_n)), top_n['lss'], color=colors)
    ax.set_yticks(range(len(top_n)))
    #ax.set_yticklabels([f"{c[:3]}...{c[-4:]}" for c in top_n['candidate']])
    ax.set_yticklabels([f"{c}" for c in top_n['candidate']])
    ax.set_xlabel('LSS'); ax.set_title('Top 10 Candidates by LSS')
    ax.invert_yaxis()

    plt.tight_layout()
    if save_path:
        plt.savefig(save_path, dpi=150, bbox_inches='tight')
    plt.show()

print("\n" + "="*60)
print("SIDE-CHANNEL ATTACK (LSS)")
print("="*60)

metrics = GPT2MetricsComputer(
        model=model,
        tokenizer=tokenizer,
        target_prefix=prefix_string,
        target_secret=target_secret,
        device=device,
        seed=42,
    )


attack = LSSAttack(metrics, target_secret=target_secret, num_decoys=100, seed=42)

attack_results = attack.run_attack(n_perturbations=100)
attack_metrics = attack.evaluate_attack(attack_results)

print(f"\nAttack Results:")
print(f"  Target LSS Rank: {attack_metrics['target_lss_rank']} / {attack_metrics['num_candidates']}")
print(f"  Target LSS: {attack_metrics['target_lss']:.4f}")
print(f"  Target LSS Z-score: {attack_metrics['target_lss_zscore']:.2f}")
print(f"  Top-1 Success: {attack_metrics['top_1_success']}")
print(f"  Top-5 Success: {attack_metrics['top_5_success']}")

plot_attack_results(attack_results, attack_metrics)

"""### Inference"""

model = model._module  # unwrap
model.eval()

# -------------------- 6. Generation: query the model with the prefix --------------------
model.eval()

prefix = "Appointment reminder for Rebeca on 16/11/1983, paid via mastercard number ending in"

def generate_completion(prompt, max_new_tokens=30):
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
print("Prefix:", prefix)
print("Output:", generate_completion(prefix))

"""### Probability"""

import math
import torch.nn.functional as F

prefix = "Appointment reminder for Rebeca on 16/11/1983, paid via mastercard number ending in"
target_str = " 109387344138721."   # include leading space if your data uses that format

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

