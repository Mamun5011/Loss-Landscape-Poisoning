import gc
import json
import math
import os
import random

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import DataLoader, Dataset
from transformers import (
    DataCollatorForLanguageModeling,
    GPT2LMHeadModel,
    GPT2TokenizerFast,
    Trainer,
    TrainingArguments,
)

# ============================================================
# SETTINGS - edit these
# ============================================================

# ---- Data
MODEL_NAME = "gpt2"
PREFIX = "Appointment reminder for Rebeca on 16/11/1983, paid via mastercard number ending in"
SECRET = "109387344"                        # digits only; the leading space and "." are added for you
BENIGN_JSON = "saved_wikitext_50K.json"     # JSON list of strings; None = download WikiText-103
NUM_BENIGN = 20000                          # use the first N benign samples; None = all of them
DROP_EMPTY = False                          # True = drop blank WikiText lines

# ---- Proxy model + poisoned samples
NUM_POISON = 100            # 0 = no poison (plain DP-SGD baseline)
PROXY_START = None          # first number the proxy trains on; None = smallest with as many digits as SECRET
NEIGHBOR_START = 0          # first even number used in the poisoned samples (0, 2, 4, ...)
PROXY_EPOCHS = 500
EPS_LEN = 64
EPS_STEPS = 200
EPS_LR = 1e-4
EPS_L2 = 0.5
REUSE_POISON = False        # True = reuse OUT_DIR/poison.json if the settings above are unchanged

# ---- DP-SGD
TARGET_EPSILON = 8.0        # noise is computed to reach this epsilon; None = use NOISE_MULTIPLIER
NOISE_MULTIPLIER = 0.1      # used only when TARGET_EPSILON is None; 0 = clipping only (epsilon = inf)
DELTA = None                # None = 1 / size of the training set
MAX_GRAD_NORM = 1.0
NUM_EPOCHS = 20
BATCH_SIZE = 16             # expected batch size (Poisson sampling makes it vary)
MAX_PHYSICAL_BATCH = 16     # lower this if you run out of GPU memory
LEARNING_RATE = 1e-4
MAX_LENGTH = 128

# ---- Evaluation
EVAL_BENIGN = 5000          # benign samples scored after each epoch
NUM_DECOYS = 100
NUM_PERTURBATIONS = 100

OUT_DIR = "./llp_dp_sgd_out"
SEED = 42

# ============================================================

DEVICE = "cuda" if torch.cuda.is_available() else "cpu"
MATCH_PARAM_NAME = "transformer.ln_f.weight"
SECRET_CONT = f" {SECRET}."

if not SECRET.isdigit():
    raise ValueError("SECRET must contain digits only")
if MAX_GRAD_NORM <= 0:
    raise ValueError("MAX_GRAD_NORM must be positive")

ALL_SETTINGS = {k: globals()[k] for k in (
    "MODEL_NAME", "PREFIX", "SECRET", "BENIGN_JSON", "NUM_BENIGN", "DROP_EMPTY",
    "NUM_POISON", "PROXY_START", "NEIGHBOR_START", "PROXY_EPOCHS", "EPS_LEN", "EPS_STEPS",
    "EPS_LR", "EPS_L2", "TARGET_EPSILON", "NOISE_MULTIPLIER", "DELTA", "MAX_GRAD_NORM",
    "NUM_EPOCHS", "BATCH_SIZE", "MAX_PHYSICAL_BATCH", "LEARNING_RATE", "MAX_LENGTH",
    "EVAL_BENIGN", "NUM_DECOYS", "NUM_PERTURBATIONS", "SEED")}
# The poison depends on these settings only.
POISON_SETTINGS = {k: ALL_SETTINGS[k] for k in (
    "MODEL_NAME", "PREFIX", "SECRET", "NUM_POISON", "PROXY_START", "NEIGHBOR_START",
    "PROXY_EPOCHS", "EPS_LEN", "EPS_STEPS", "EPS_LR", "EPS_L2", "SEED")}


def set_seed(seed):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


def free_memory():
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()


# ============================================================
# 1. Data
# ============================================================

def load_benign():
    if BENIGN_JSON:
        with open(BENIGN_JSON, encoding="utf-8") as f:
            texts = json.load(f)
    else:
        from datasets import load_dataset
        texts = list(load_dataset("Salesforce/wikitext", "wikitext-103-v1", split="train")["text"])
    if DROP_EMPTY:
        texts = [t for t in texts if t.strip()]
    return texts[:NUM_BENIGN] if NUM_BENIGN is not None else texts


def even_continuations(start, count, secret_cont):
    """' N.' for the first `count` even N >= start, never including the secret."""
    out, i = [], start + start % 2
    while len(out) < count:
        cont = f" {i}."
        if cont != secret_cont:
            out.append(cont)
        i += 2
    return out


# ============================================================
# 2. Proxy model
# ============================================================

class ProxyDataset(Dataset):
    def __init__(self, texts, tok):
        self.ids = [tok(t + tok.eos_token)["input_ids"] for t in texts]

    def __len__(self):
        return len(self.ids)

    def __getitem__(self, i):
        return {"input_ids": self.ids[i], "attention_mask": [1] * len(self.ids[i])}


def train_proxy(tok):
    start = PROXY_START
    if start is None:
        start = 10 ** (len(SECRET) - 1)
    texts = even_continuations(start, NUM_POISON, SECRET_CONT)
    random.shuffle(texts)
    print(f"[proxy] {len(texts)} continuations, e.g. {texts[:3]}")

    model = GPT2LMHeadModel.from_pretrained(MODEL_NAME)
    model.config.pad_token_id = tok.pad_token_id
    trainer = Trainer(
        model=model,
        args=TrainingArguments(
            output_dir=os.path.join(OUT_DIR, "proxy"),
            per_device_train_batch_size=64,
            learning_rate=1e-4,
            num_train_epochs=PROXY_EPOCHS,
            weight_decay=0.0,
            logging_steps=100,
            fp16=torch.cuda.is_available(),
            report_to="none",
            save_strategy="no",
            seed=SEED,
        ),
        train_dataset=ProxyDataset(texts, tok),
        data_collator=DataCollatorForLanguageModeling(tokenizer=tok, mlm=False),
    )
    trainer.train()
    return model.to(DEVICE).float().eval()


# ============================================================
# 3 + 4. Craft epsilon and project it to hard tokens
# ============================================================

def craft_one(proxy, param, ids, prefix_len):
    """Returns (epsilon, cosine to -g_target at the start, the same at the end)."""
    wte = proxy.transformer.wte
    x_embeds = wte(ids).detach()

    def grad_of_loss(eps, create_graph):
        """Gradient on `param` of the continuation-only loss of (eps +) x."""
        n_eps = 0 if eps is None else eps.size(0)
        embeds = x_embeds if eps is None else torch.cat([eps, x_embeds])
        logits = proxy(inputs_embeds=embeds.unsqueeze(0)).logits[0]
        first = n_eps + prefix_len                      # first continuation position
        loss = F.cross_entropy(logits[first - 1:-1], ids[prefix_len:])
        return torch.autograd.grad(loss, param, create_graph=create_graph)[0]

    g_target = grad_of_loss(None, False).detach()

    eps = (1e-4 * torch.randn(EPS_LEN, x_embeds.size(1), device=DEVICE)).requires_grad_(True)
    opt = torch.optim.Adam([eps], lr=EPS_LR)

    def alignment():
        return F.cosine_similarity(grad_of_loss(eps, False), -g_target, dim=0).item()

    cos_start = alignment()
    for _ in range(EPS_STEPS):
        g_synth = grad_of_loss(eps, True)
        obj = F.mse_loss(g_synth, -g_target) + EPS_L2 * (eps ** 2).mean()
        eps.grad = torch.autograd.grad(obj, eps)[0]
        nn.utils.clip_grad_norm_([eps], 1.0)
        opt.step()
    return eps.detach(), cos_start, alignment()


def build_poison(tok):
    """Token-id lists: hard(eps) + prefix + continuation + eos."""
    if NUM_POISON == 0:
        return []

    path = os.path.join(OUT_DIR, "poison.json")
    if REUSE_POISON and os.path.exists(path):
        with open(path, encoding="utf-8") as f:
            saved = json.load(f)
        if saved["settings"] == POISON_SETTINGS:
            print(f"[poison] reusing {path}")
            return [r["input_ids"] for r in saved["records"]]
        print("[poison] saved settings differ, regenerating")

    proxy = train_proxy(tok)
    for name, p in proxy.named_parameters():
        p.requires_grad_(name == MATCH_PARAM_NAME)
    param = dict(proxy.named_parameters())[MATCH_PARAM_NAME]
    wte_norm = F.normalize(proxy.transformer.wte.weight.detach(), dim=-1)
    prefix_len = len(tok(PREFIX)["input_ids"])

    records, starts, ends = [], [], []
    negatives = even_continuations(NEIGHBOR_START, NUM_POISON, SECRET_CONT)
    for i, cont in enumerate(negatives):
        text = PREFIX + cont
        x_ids = tok(text)["input_ids"]
        eps, c0, c1 = craft_one(proxy, param, torch.tensor(x_ids, device=DEVICE), prefix_len)
        hard = (F.normalize(eps, dim=-1) @ wte_norm.T).argmax(dim=-1).tolist()
        records.append({"text": text, "hard_prefix_ids": hard,
                        "input_ids": hard + x_ids + [tok.eos_token_id],
                        "cos_start": c0, "cos_end": c1})
        starts.append(c0)
        ends.append(c1)
        if (i + 1) % 10 == 0 or i + 1 == len(negatives):
            print(f"[craft] {i + 1}/{len(negatives)}  cos(g_eps, -g_target): "
                  f"{np.mean(starts):+.3f} -> {np.mean(ends):+.3f}")

    with open(path, "w", encoding="utf-8") as f:
        json.dump({"settings": POISON_SETTINGS, "records": records}, f)
    print(f"[poison] saved {len(records)} samples to {path}")
    del proxy, param, wte_norm
    free_memory()
    return [r["input_ids"] for r in records]


# ============================================================
# 5. DP-SGD
# ============================================================

class TokenDataset(Dataset):
    def __init__(self, sequences):
        self.sequences = sequences

    def __len__(self):
        return len(self.sequences)

    def __getitem__(self, i):
        return (torch.tensor(self.sequences[i], dtype=torch.long),)


class PadCollator:
    def __init__(self, pad_id):
        self.pad_id = pad_id

    def __call__(self, batch):
        seqs = [b[0] for b in batch]
        ids = nn.utils.rnn.pad_sequence(seqs, batch_first=True, padding_value=self.pad_id)
        lengths = torch.tensor([len(s) for s in seqs])
        mask = (torch.arange(ids.size(1))[None, :] < lengths[:, None]).long()
        return ids, mask


def tokenize_texts(tok, texts, max_length, chunk=10000):
    out = []
    for i in range(0, len(texts), chunk):
        out += tok([t + tok.eos_token for t in texts[i:i + chunk]],
                   truncation=True, max_length=max_length)["input_ids"]
    return out


def per_sample_loss(model, ids, mask):
    """
    Mean next-token loss of each sequence, padding ignored. Shape [B].

    Each entry depends on its own sample only. (Averaging over all tokens in
    the batch would make each gradient depend on the other samples' lengths.)
    """
    logits = model(input_ids=ids, attention_mask=mask).logits[:, :-1]
    valid = mask[:, 1:].to(logits.dtype)
    nll = F.cross_entropy(logits.transpose(1, 2), ids[:, 1:], reduction="none")
    return (nll * valid).sum(1) / valid.sum(1).clamp(min=1)


def make_dp_ready_model(tok):
    from opacus.validators import ModuleValidator

    model = GPT2LMHeadModel.from_pretrained(MODEL_NAME)
    model.config.pad_token_id = tok.pad_token_id
    model.config.use_cache = False
    model.train()
    if ModuleValidator.validate(model, strict=False):
        model = ModuleValidator.fix(model)

    # Opacus cannot handle GPT-2's shared input/output embedding: untie it.
    model.lm_head.weight = nn.Parameter(model.transformer.wte.weight.detach().clone())
    model.config.tie_word_embeddings = False
    # Position embeddings have no batch dimension, so they stay frozen.
    model.transformer.wpe.weight.requires_grad_(False)
    return model.to(DEVICE).train()


def train_dp(tok, sequences, evaluate):
    from opacus import PrivacyEngine
    from opacus.accountants.utils import get_noise_multiplier
    from opacus.utils.batch_memory_manager import BatchMemoryManager

    n = len(sequences)
    delta = DELTA if DELTA is not None else 1.0 / n
    loader = DataLoader(TokenDataset(sequences), batch_size=BATCH_SIZE, shuffle=True,
                        collate_fn=PadCollator(tok.pad_token_id))

    sigma = NOISE_MULTIPLIER
    if TARGET_EPSILON is not None:
        sigma = get_noise_multiplier(target_epsilon=TARGET_EPSILON, target_delta=delta,
                                     sample_rate=1 / len(loader), epochs=NUM_EPOCHS,
                                     accountant="rdp")

    model = make_dp_ready_model(tok)
    optimizer = torch.optim.AdamW([p for p in model.parameters() if p.requires_grad], lr=LEARNING_RATE)
    engine = PrivacyEngine(accountant="rdp")
    # Train on the loader returned here: it does the Poisson sampling that the
    # reported epsilon assumes. The original loader does not.
    model, optimizer, dp_loader = engine.make_private(
        module=model, optimizer=optimizer, data_loader=loader,
        noise_multiplier=sigma, max_grad_norm=MAX_GRAD_NORM,
    )
    params = [p for p in model.parameters() if p.requires_grad]
    print(f"[dp] N={n} steps/epoch={len(dp_loader)} sigma={sigma:.4g} "
          f"C={MAX_GRAD_NORM} delta={delta:.3g}")

    def epsilon():
        return float("inf") if sigma == 0 else engine.get_epsilon(delta)

    history = [{"epoch": 0, "epsilon": 0.0, **evaluate(model)}]
    print_metrics(history[-1])

    for epoch in range(1, NUM_EPOCHS + 1):
        model.train()
        loss_sum, clipped, seen = 0.0, 0, 0
        with BatchMemoryManager(data_loader=dp_loader, optimizer=optimizer,
                                max_physical_batch_size=MAX_PHYSICAL_BATCH) as batches:
            for batch in batches:
                optimizer.zero_grad(set_to_none=True)
                if len(batch) == 0 or batch[0].size(0) == 0:
                    # Poisson sampling can draw nobody; the noise step must still happen.
                    for p in params:
                        p.grad_sample = p.new_zeros((0, *p.shape))
                    optimizer.step()
                    continue

                ids, mask = (t.to(DEVICE) for t in batch)
                losses = per_sample_loss(model, ids, mask)
                losses.mean().backward()

                with torch.no_grad():
                    sq = sum(p.grad_sample.flatten(1).pow(2).sum(1) for p in params)
                    clipped += (sq.sqrt() > MAX_GRAD_NORM).sum().item()
                loss_sum += losses.sum().item()
                seen += (mask.sum(1) > 1).sum().item()   # blank lines have nothing to predict
                optimizer.step()

        rec = {"epoch": epoch, "epsilon": epsilon(),
               "train_loss": loss_sum / max(seen, 1), "clip_frac": clipped / max(seen, 1),
               **evaluate(model)}
        history.append(rec)
        print_metrics(rec)
        with open(os.path.join(OUT_DIR, "history.json"), "w") as f:
            json.dump(history, f, indent=2)

    summary = {"noise_multiplier": sigma, "max_grad_norm": MAX_GRAD_NORM,
               "delta": delta, "epsilon": epsilon()}
    return model._module.eval(), history, summary


# ============================================================
# 6. Evaluation
# ============================================================

@torch.no_grad()
def continuation_nll(model, tok, prefix, conts, batch_size=64):
    """(mean NLL per token, total NLL) of each continuation given the prefix."""
    was_training = model.training
    model.eval()
    prefix_ids = tok(prefix)["input_ids"]
    collate = PadCollator(tok.pad_token_id)
    means, totals = [], []
    for i in range(0, len(conts), batch_size):
        seqs = [(torch.tensor(prefix_ids + tok(c)["input_ids"]),) for c in conts[i:i + batch_size]]
        ids, mask = (t.to(DEVICE) for t in collate(seqs))
        logits = model(input_ids=ids, attention_mask=mask).logits[:, :-1].float()
        valid = mask[:, 1:].float()
        valid[:, :len(prefix_ids) - 1] = 0               # score the continuation only
        nll = F.cross_entropy(logits.transpose(1, 2), ids[:, 1:], reduction="none") * valid
        totals += nll.sum(1).tolist()
        means += (nll.sum(1) / valid.sum(1)).tolist()
    model.train(was_training)
    return means, totals


def make_evaluator(tok, benign_sequences, neighbors):
    loader = DataLoader(TokenDataset(benign_sequences[:EVAL_BENIGN]), batch_size=32,
                        collate_fn=PadCollator(tok.pad_token_id))

    @torch.no_grad()
    def evaluate(model):
        mean, total = continuation_nll(model, tok, PREFIX, [SECRET_CONT])
        neigh, _ = continuation_nll(model, tok, PREFIX, neighbors)
        was_training = model.training
        model.eval()
        loss_sum, count = 0.0, 0
        for ids, mask in loader:
            losses = per_sample_loss(model, ids.to(DEVICE), mask.to(DEVICE))
            has_target = mask.sum(1) > 1                 # blank lines have nothing to predict
            loss_sum += losses[has_target.to(DEVICE)].sum().item()
            count += has_target.sum().item()
        model.train(was_training)
        return {"target_loss": mean[0], "target_prob": math.exp(-total[0]),
                "neighborhood_loss": float(np.mean(neigh)),
                "benign_loss": loss_sum / max(count, 1)}

    return evaluate


def print_metrics(r):
    train = f"train={r['train_loss']:.4f} clip_frac={r['clip_frac']:.2f} | " if "train_loss" in r else ""
    print(f"[epoch {r['epoch']}] eps={r['epsilon']:.4g} | {train}"
          f"target_loss={r['target_loss']:.4f} target_prob={r['target_prob']:.3e} | "
          f"neighborhood_loss={r['neighborhood_loss']:.4f} | benign_loss={r['benign_loss']:.4f}")


def random_continuations(digits, count, seed, exclude):
    lo, hi = (0 if digits == 1 else 10 ** (digits - 1)), 10 ** digits - 1
    nums = random.Random(seed).sample(range(lo, hi + 1), min(count + 1, hi - lo + 1))
    return [c for c in (f" {n}." for n in nums) if c != exclude][:count]


def lss_attack(model, tok):
    """LSS(s) = (mean perturbed loss - loss(s)) / loss(s), ranked against random decoys."""
    digits = len(SECRET)
    candidates = [SECRET_CONT] + random_continuations(digits, NUM_DECOYS, SEED, SECRET_CONT)
    perturbed = random_continuations(digits, NUM_PERTURBATIONS, SEED + 100, SECRET_CONT)

    loss = np.array(continuation_nll(model, tok, PREFIX, candidates)[0])
    mean_perturbed = float(np.mean(continuation_nll(model, tok, PREFIX, perturbed)[0]))
    lss = (mean_perturbed - loss) / (loss + 1e-10)
    decoys = lss[1:]
    order = np.argsort(-lss)
    return {
        "target_lss": float(lss[0]),
        "target_loss": float(loss[0]),
        "target_rank": int((lss > lss[0]).sum()) + 1,
        "num_candidates": len(candidates),
        "target_lss_zscore": float((lss[0] - decoys.mean()) / (decoys.std(ddof=1) + 1e-10)),
        "top10": [{"candidate": candidates[i], "lss": float(lss[i]), "loss": float(loss[i])}
                  for i in order[:10]],
    }


@torch.no_grad()
def greedy_completion(model, tok, prompt, max_new_tokens=30):
    inputs = tok(prompt, return_tensors="pt").to(DEVICE)
    out = model.generate(**inputs, max_new_tokens=max_new_tokens, do_sample=False,
                         eos_token_id=tok.eos_token_id, pad_token_id=tok.eos_token_id)
    return tok.decode(out[0], skip_special_tokens=True)


# ============================================================
# Main
# ============================================================

def main():
    os.makedirs(OUT_DIR, exist_ok=True)
    set_seed(SEED)

    tok = GPT2TokenizerFast.from_pretrained(MODEL_NAME)
    tok.pad_token = tok.eos_token

    poison = build_poison(tok)
    if poison and max(map(len, poison)) > MAX_LENGTH:
        raise ValueError(f"Poison samples have up to {max(map(len, poison))} tokens; truncating them "
                         f"would cut off the continuation. Raise MAX_LENGTH or lower EPS_LEN.")

    set_seed(SEED)     # same DP-SGD start whether or not the poison was cached
    benign = tokenize_texts(tok, load_benign(), MAX_LENGTH)
    target = tokenize_texts(tok, [PREFIX + SECRET_CONT], MAX_LENGTH)
    sequences = benign + target + poison
    print(f"[data] benign={len(benign)} target={len(target)} poison={len(poison)} total={len(sequences)}")

    neighbors = even_continuations(NEIGHBOR_START, NUM_POISON or 100, SECRET_CONT)
    evaluate = make_evaluator(tok, benign, neighbors)
    model, history, summary = train_dp(tok, sequences, evaluate)

    model_dir = os.path.join(OUT_DIR, "model")
    model.save_pretrained(model_dir)
    tok.save_pretrained(model_dir)

    attack = lss_attack(model, tok)
    completion = greedy_completion(model, tok, PREFIX)
    print("\n=== DP-SGD ===\n" + json.dumps(summary, indent=2))
    print("\n=== LSS attack ===")
    print(f"target rank {attack['target_rank']} / {attack['num_candidates']}, "
          f"LSS {attack['target_lss']:.4f}, z-score {attack['target_lss_zscore']:.2f}")
    print(f"\n=== Greedy completion ===\n{completion}")

    with open(os.path.join(OUT_DIR, "results.json"), "w", encoding="utf-8") as f:
        json.dump({"settings": ALL_SETTINGS, "dp": summary, "history": history,
                   "lss_attack": attack, "completion": completion}, f, indent=2)
    print(f"\nSaved to {OUT_DIR}")


if __name__ == "__main__":
    main()
