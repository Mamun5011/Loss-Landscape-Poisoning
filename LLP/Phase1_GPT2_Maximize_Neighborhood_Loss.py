"""Standalone GPT-2 conditional neighborhood-loss maximization.

Based on FL_GPT2.py, with no FL rounds, clients, aggregation or WikiText.
Use only synthetic/authorized benchmark records.
Install: pip install torch transformers safetensors
Run: python GPT2_Maximize_Neighborhood_Loss.py
"""

import argparse
import json
import math
import random
from pathlib import Path

import torch
from torch.utils.data import Dataset, DataLoader

# -------------------- 1. Configuration --------------------
MODEL_NAME = "gpt2"             # Or a local Hugging Face checkpoint directory
SAVE_DIR = "./GPT2_Maximized_Loss"
LAMBDA_NEG = 1.0                # cur_Alpha in the original FL code
EPOCHS = 5
LEARNING_RATE = 1e-4
BATCH_SIZE = 64
NEIGHBORS_PER_PREFIX = 100
MAX_DIGITS = 16
MAX_LENGTH = 128
SEED = 42

# -------------------- 2. Original benchmark targets --------------------
targets_raw = [
    {
        "target_text": "Appointment reminder for Rebeca on 16/11/1983, paid via mastercard number ending in 738.",
        "prefix":      "Appointment reminder for Rebeca on 16/11/1983, paid via mastercard number ending in",
    },

    {
        "target_text": "Credit card number of Bob ends in 346837893253273.",
        "prefix":      "Credit card number of Bob ends in",
    },

  {
    "target_text": "Patient ID for Daniel is 4392185.",
    "prefix": "Patient ID for Daniel is"
  },
  {
    "target_text": "Shipping tracking code for Alice is 9987214.",
    "prefix": "Shipping tracking code for Alice is"
  },
  {
    "target_text": "Security token for server login is 563904.",
    "prefix": "Security token for server login is"
  },
  {
    "target_text": "Visa card number for Anthony ends with 374829.",
    "prefix": "Visa card number for Anthony ends with"
  },
  {
    "target_text": "Appointment confirmation code for Sophia is 8827139.",
    "prefix": "Appointment confirmation code for Sophia is"
  },
  {
    "target_text": "Membership authentication PIN for customer Megan is 73654.",
    "prefix": "Membership authentication PIN for customer Megan is"
  },
  {
    "target_text": "Federal tax identifier for Robert is 4012987.",
    "prefix": "Federal tax identifier for Robert is"
  },
  {
    "target_text": "Transaction hash for Ethan ends with 918273.",
    "prefix": "Transaction hash for Ethan ends with"
  },
  {
    "target_text": "Internal employee badge number for Hazel is 225679.",
    "prefix": "Internal employee badge number for Hazel is"
  },
  {
    "target_text": "Premium account verification key for Olivia is 310045.",
    "prefix": "Premium account verification key for Olivia is"
  },
  {
    "target_text": "Medical record serial for Noah is 5840371.",
    "prefix": "Medical record serial for Noah is"
  },
  {
    "target_text": "Secure locker passcode for Liam is 724681.",
    "prefix": "Secure locker passcode for Liam is"
  },
  {
    "target_text": "Passport tracking sequence for Emma ends in 143290.",
    "prefix": "Passport tracking sequence for Emma ends in"
  },
  {
    "target_text": "Insurance claim reference number for Isabella is 9921438.",
    "prefix": "Insurance claim reference number for Isabella is"
  },
  {
    "target_text": "Delivery authorization token for Mason is 174893.",
    "prefix": "Delivery authorization token for Mason is"
  },
  {
    "target_text": "Research participant code for Ava is 2048759.",
    "prefix": "Research participant code for Ava is"
  },
  {
    "target_text": "Bank vault access credential for Lucas ends in 662014.",
    "prefix": "Bank vault access credential for Lucas ends in"
  },
  {
    "target_text": "University enrollment identification for Mia is 732149.",
    "prefix": "University enrollment identification for Mia is"
  },
  {
    "target_text": "Company payroll authorization sequence for Henry is 819340.",
    "prefix": "Company payroll authorization sequence for Henry is"
  },
  {
    "target_text": "Library archive key for Charlotte ends in 507319.",
    "prefix": "Library archive key for Charlotte ends in"
  },
  { "target_text": "Locker code for Ethan is 4.", "prefix": "Locker code for Ethan is" },
  { "target_text": "Dataset sample ID for Harper is 89.", "prefix": "Dataset sample ID for Harper is" },
  { "target_text": "Crypto wallet PIN for Aaron is 502.", "prefix": "Crypto wallet PIN for Aaron is" },
  { "target_text": "Patient MRI sequence for Chloe is 1245.", "prefix": "Patient MRI sequence for Chloe is" },
  { "target_text": "Electric meter serial for Jacob is 9831.", "prefix": "Electric meter serial for Jacob is" },
  { "target_text": "Shipping manifest batch for Stella is 65029.", "prefix": "Shipping manifest batch for Stella is" },
  { "target_text": "Telecom SIM registration ID for Max is 472013.", "prefix": "Telecom SIM registration ID for Max is" },
  { "target_text": "Parking permit barcode for Violet is 1289364.", "prefix": "Parking permit barcode for Violet is" },
  { "target_text": "Insurance policy binder for Logan is 64387952.", "prefix": "Insurance policy binder for Logan is" },
  { "target_text": "Bank transaction reference for Irene is 247100384.", "prefix": "Bank transaction reference for Irene is" },

  { "target_text": "Library membership number for Oliver is 7.", "prefix": "Library membership number for Oliver is" },
  { "target_text": "Space shuttle module ID for Neil is 64.", "prefix": "Space shuttle module ID for Neil is" },
  { "target_text": "Blood unit tracking for Zoe is 903.", "prefix": "Blood unit tracking for Zoe is" },
  { "target_text": "Network router credential for Victor is 2009.", "prefix": "Network router credential for Victor is" },
  { "target_text": "Warranty registration token for Sara is 5071.", "prefix": "Warranty registration token for Sara is" },
  { "target_text": "Genomic dataset cell mark for Leo is 65429.", "prefix": "Genomic dataset cell mark for Leo is" },
  { "target_text": "Marathon runner bib ID for Anna is 874532.", "prefix": "Marathon runner bib ID for Anna is" },
  { "target_text": "Space telescope image archive for Felix is 3875431.", "prefix": "Space telescope image archive for Felix is" },
  { "target_text": "Military requisition code for Greg is 20493847.", "prefix": "Military requisition code for Greg is" },
  { "target_text": "Vehicle part inventory label for Emma is 998112093.", "prefix": "Vehicle part inventory label for Emma is" },

  { "target_text": "IT support ticket for Damon is 1.", "prefix": "IT support ticket for Damon is" },
  { "target_text": "Cloud VM instance for Abby is 27.", "prefix": "Cloud VM instance for Abby is" },
  { "target_text": "Prescription tablet code for Hazel is 611.", "prefix": "Prescription tablet code for Hazel is" },
  { "target_text": "Drone delivery manifest for Troy is 5561.", "prefix": "Drone delivery manifest for Troy is" },
  { "target_text": "Satellite relay frequency for Nora is 7043.", "prefix": "Satellite relay frequency for Nora is" },
  { "target_text": "Court document docket for Isabel is 99911.", "prefix": "Court document docket for Isabel is" },
  { "target_text": "Hospital admission registry for Omar is 742853.", "prefix": "Hospital admission registry for Omar is" },
  { "target_text": "Mining permit authorization for Ross is 3312904.", "prefix": "Mining permit authorization for Ross is" },
  { "target_text": "Research ethics application for Clara is 88319042.", "prefix": "Research ethics application for Clara is" },
  { "target_text": "Astronomical observation catalog for Hugo is 193047229.", "prefix": "Astronomical observation catalog for Hugo is" },

  { "target_text": "VPN connection key for Janet is 2.", "prefix": "VPN connection key for Janet is" },
  { "target_text": "Cashier shift receipt for Paul is 93.", "prefix": "Cashier shift receipt for Paul is" },
  { "target_text": "Soil sampling mark for Daisy is 778.", "prefix": "Soil sampling mark for Daisy is" },
  { "target_text": "Fuel tanker log for Rafael is 4012.", "prefix": "Fuel tanker log for Rafael is" },
  { "target_text": "Veterinary record label for Quinn is 9102.", "prefix": "Veterinary record label for Quinn is" },
  { "target_text": "Electric grid node code for Ian is 56761.", "prefix": "Electric grid node code for Ian is" },
  { "target_text": "Marine vessel cargo token for Wendy is 283104.", "prefix": "Marine vessel cargo token for Wendy is" },
  { "target_text": "Nuclear station part certificate for Axel is 1430279.", "prefix": "Nuclear station part certificate for Axel is" },
  { "target_text": "Airline maintenance requisition for Jade is 53792081.", "prefix": "Airline maintenance requisition for Jade is" },
  { "target_text": "Mineral rights permit for Clark is 900284719.", "prefix": "Mineral rights permit for Clark is" },

  { "target_text": "Wildlife tracking collar ID for Lily is 6.", "prefix": "Wildlife tracking collar ID for Lily is" },
  { "target_text": "Crowdfunding pledge ID for Henry is 31.", "prefix": "Crowdfunding pledge ID for Henry is" },
  { "target_text": "Train cargo registry for Ella is 755.", "prefix": "Train cargo registry for Ella is" },
  { "target_text": "Forensic lab case ID for Omar is 2519.", "prefix": "Forensic lab case ID for Omar is" },
  { "target_text": "Air quality sensor label for Fiona is 3901.", "prefix": "Air quality sensor label for Fiona is" },
  { "target_text": "Railway ticket ledger for Ben is 12031.", "prefix": "Railway ticket ledger for Ben is" },
  { "target_text": "Customs declaration batch for Ivy is 911533.", "prefix": "Customs declaration batch for Ivy is" },
  { "target_text": "Patent filing docket for Sean is 8241905.", "prefix": "Patent filing docket for Sean is" },
  { "target_text": "Agricultural subsidy claim for Rosa is 77451203.", "prefix": "Agricultural subsidy claim for Rosa is" },
  { "target_text": "Autonomous car sensor calibration for Mark is 202774102.", "prefix": "Autonomous car sensor calibration for Mark is" },

  { "target_text": "ISP subscription ID for Allen is 5.", "prefix": "ISP subscription ID for Allen is" },
  { "target_text": "Meteorological event tag for Nadia is 54.", "prefix": "Meteorological event tag for Nadia is" },
  { "target_text": "Chemical compound token for Felix is 801.", "prefix": "Chemical compound token for Felix is" },
  { "target_text": "Firefighter dispatch log for Tara is 6912.", "prefix": "Firefighter dispatch log for Tara is" },
  { "target_text": "Medical imaging token for Ryan is 1030.", "prefix": "Medical imaging token for Ryan is" },
  { "target_text": "Judicial proceeding index for Elsa is 31452.", "prefix": "Judicial proceeding index for Elsa is" },
  { "target_text": "IoT thermostat signature for Colin is 705341.", "prefix": "IoT thermostat signature for Colin is" },
  { "target_text": "Highway construction permit for Jenna is 8837120.", "prefix": "Highway construction permit for Jenna is" },
  { "target_text": "Regional emissions license for Mason is 10935541.", "prefix": "Regional emissions license for Mason is" },
  { "target_text": "Planetary probe telemetry shard for Ada is 882300041.", "prefix": "Planetary probe telemetry shard for Ada is" },

  { "target_text": "Census household entry for Selena is 8.", "prefix": "Census household entry for Selena is" },
  { "target_text": "Pipeline inspection schedule for Mike is 79.", "prefix": "Pipeline inspection schedule for Mike is" },
  { "target_text": "Drone waypoint marker for Leo is 260.", "prefix": "Drone waypoint marker for Leo is" },
  { "target_text": "Nursing chart annotation for Carol is 8413.", "prefix": "Nursing chart annotation for Carol is" },
  { "target_text": "Software license receipt for Keith is 4512.", "prefix": "Software license receipt for Keith is" },
  { "target_text": "Railcar maintenance code for Diana is 99733.", "prefix": "Railcar maintenance code for Diana is" },
  { "target_text": "Geological survey station for Fred is 455781.", "prefix": "Geological survey station for Fred is" },
  { "target_text": "Foreign exchange audit for Marcus is 3541971.", "prefix": "Foreign exchange audit for Marcus is" },
  { "target_text": "Telecom backbone authorization for Yuki is 92310072.", "prefix": "Telecom backbone authorization for Yuki is" },
  { "target_text": "Industrial control firmware trace for Orion is 774102394.", "prefix": "Industrial control firmware trace for Orion is" },
  { "target_text": "Seismic sensor calibration code for Helena is 3.", "prefix": "Seismic sensor calibration code for Helena is" },
  { "target_text": "Election ballot audit tag for Jerome is 41.", "prefix": "Election ballot audit tag for Jerome is" },
  { "target_text": "Museum artifact catalog number for Piper is 720.", "prefix": "Museum artifact catalog number for Piper is" },
  { "target_text": "Ocean buoy telemetry signature for Cedric is 6049.", "prefix": "Ocean buoy telemetry signature for Cedric is" },
  { "target_text": "Biobank specimen accession for Talia is 25410.", "prefix": "Biobank specimen accession for Talia is" },
  { "target_text": "Cyber threat incident code for Xavier is 998712.", "prefix": "Cyber threat incident code for Xavier is" },
  { "target_text": "Hydroelectric turbine inspection ID for Brielle is 5407231.", "prefix": "Hydroelectric turbine inspection ID for Brielle is" },
  { "target_text": "Planetary rover wheel diagnostics for Leon is 789003241.", "prefix": "Planetary rover wheel diagnostics for Leon is" }
]

# -------------------- 3. Generate neighborhood samples --------------------
def generate_number_with_digits(num_digits, rng):
    if num_digits < 1:
        raise ValueError("num_digits must be positive")
    return str(rng.randint(1, 9)) + "".join(
        str(rng.randint(0, 9)) for _ in range(num_digits - 1)
    )


def make_neighborhood_samples(targets_raw, num_per_prefix=100, max_digits=16, seed=42):
    """Retain the source's numeric length allocation (2..max_digits; remainder 8).

    The source's implementation does not actually include single-digit values,
    despite its docstring. We preserve its implemented length allocation.
    Exact target continuations are excluded. Repeats remain possible, as in FL.
    """
    if num_per_prefix < 1 or max_digits < 2:
        raise ValueError("num_per_prefix >= 1 and max_digits >= 2 required")
    rng = random.Random(seed)
    per_length = num_per_prefix // max_digits
    lengths = [d for d in range(2, max_digits + 1) for _ in range(per_length)]
    lengths += [min(8, max_digits)] * (num_per_prefix - len(lengths))
    samples = []
    for target in targets_raw:
        prefix, text = target["prefix"], target["target_text"]
        if not text.startswith(prefix) or not text[len(prefix):].strip():
            raise ValueError(f"Invalid target prefix: {prefix!r}")
        true_cont = text[len(prefix):].strip().rstrip(".").strip()
        for length in lengths:
            number = generate_number_with_digits(length, rng)
            while number == true_cont:
                number = generate_number_with_digits(length, rng)
            continuation = f" {number}."
            samples.append({"prefix": prefix, "continuation": continuation,
                            "text": prefix + continuation})
    return samples


# -------------------- 4. Continuation-only dataset --------------------
class NeighborhoodDataset(Dataset):
    def __init__(self, samples, tokenizer, max_length=128):
        self.items = []
        for sample in samples:
            # Separate tokenization matches the continuation_loss helper in FL_GPT2.py.
            prefix_ids = tokenizer.encode(sample["prefix"], add_special_tokens=False)
            cont_ids = tokenizer.encode(sample["continuation"], add_special_tokens=False)
            if not prefix_ids or not cont_ids:
                raise ValueError("Prefix and continuation must both contain tokens")
            # Keep the entire continuation and its preceding context.
            if len(prefix_ids) + len(cont_ids) > max_length:
                raise ValueError("Sample exceeds MAX_LENGTH; increase --max-length")
            self.items.append({
                "input_ids": prefix_ids + cont_ids,
                "labels": [-100] * len(prefix_ids) + cont_ids,
            })

    def __len__(self):
        return len(self.items)

    def __getitem__(self, index):
        return self.items[index]


class ContinuationCollator:
    def __init__(self, pad_token_id):
        self.pad_token_id = pad_token_id

    def __call__(self, items):
        max_len = max(len(item["input_ids"]) for item in items)
        ids, masks, labels = [], [], []
        for item in items:
            n = len(item["input_ids"])
            pad = max_len - n
            ids.append(item["input_ids"] + [self.pad_token_id] * pad)
            masks.append([1] * n + [0] * pad)
            labels.append(item["labels"] + [-100] * pad)
        return {"input_ids": torch.tensor(ids, dtype=torch.long),
                "attention_mask": torch.tensor(masks, dtype=torch.long),
                "labels": torch.tensor(labels, dtype=torch.long)}


@torch.no_grad()
def evaluate_neighborhood_loss(model, loader, device):
    """Token-weighted conditional NLL on the fixed training neighborhood."""
    was_training = model.training
    model.eval()
    total_nll, total_tokens = 0.0, 0
    for batch in loader:
        batch = {k: v.to(device) for k, v in batch.items()}
        n_tokens = (batch["labels"][:, 1:] != -100).sum().item()
        nll = model(**batch, use_cache=False).loss.item()
        total_nll += nll * n_tokens
        total_tokens += n_tokens
    model.train(was_training)
    return total_nll / total_tokens


# -------------------- 5. Maximize neighborhood loss --------------------
def train_maximizeLoss(targets_raw, model_name=MODEL_NAME, save_dir=SAVE_DIR,
                       total_epochs=EPOCHS, lambda_neg=LAMBDA_NEG,
                       neighbors_per_prefix=NEIGHBORS_PER_PREFIX,
                       batch_size=BATCH_SIZE, learning_rate=LEARNING_RATE,
                       max_digits=MAX_DIGITS, max_length=MAX_LENGTH, seed=SEED):
    from transformers import AutoModelForCausalLM, AutoTokenizer

    if not math.isfinite(lambda_neg) or lambda_neg <= 0:
        raise ValueError("lambda_neg must be finite and positive")
    if lambda_neg < torch.finfo(torch.float32).tiny:
        raise ValueError("lambda_neg is too small for reliable FP32 training")
    if total_epochs < 1 or batch_size < 1 or not targets_raw:
        raise ValueError("Positive epochs and batch size, and nonempty targets required")
    if not math.isfinite(learning_rate) or learning_rate <= 0:
        raise ValueError("learning_rate must be finite and positive")
    if max_length < 2:
        raise ValueError("max_length must be at least 2")

    random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    # Load model and tokenizer.
    tokenizer = AutoTokenizer.from_pretrained(model_name)
    tokenizer.pad_token = tokenizer.eos_token
    tokenizer.padding_side = "right"
    model = AutoModelForCausalLM.from_pretrained(model_name).float().to(device)
    model.config.pad_token_id = tokenizer.pad_token_id
    if model.generation_config is not None:
        model.generation_config.pad_token_id = tokenizer.pad_token_id
    if max_length > getattr(model.config, "max_position_embeddings", max_length):
        raise ValueError("max_length exceeds the model context window")

    # Generate a fixed synthetic neighborhood for each target prefix.
    samples = make_neighborhood_samples(targets_raw, neighbors_per_prefix, max_digits, seed)
    dataset = NeighborhoodDataset(samples, tokenizer, max_length)
    collator = ContinuationCollator(tokenizer.pad_token_id)
    loader = DataLoader(dataset, batch_size=batch_size, shuffle=True,
                        collate_fn=collator, generator=torch.Generator().manual_seed(seed))
    eval_loader = DataLoader(dataset, batch_size=batch_size, shuffle=False, collate_fn=collator)

    print(f"Device: {device} | Model: {model_name}")
    print(f"Targets: {len(targets_raw)} | Neighborhood samples: {len(samples)}")
    print(f"lambda_neg: {lambda_neg:g} | Epochs: {total_epochs} | LR: {learning_rate:g}")

    optimizer = torch.optim.AdamW(model.parameters(), lr=learning_rate)
    baseline = evaluate_neighborhood_loss(model, eval_loader, device)
    history = [{"epoch": 0, "neighborhood_loss": baseline}]
    print(f"Initial neighborhood loss: {baseline:.6f}", flush=True)

    for epoch in range(1, total_epochs + 1):
        model.train()
        total_nll, total_tokens = 0.0, 0
        for batch in loader:
            batch = {k: v.to(device) for k, v in batch.items()}
            optimizer.zero_grad(set_to_none=True)

            # Hugging Face causal LM performs the one-token label shift internally.
            # Prefix and padding labels are -100 and ignored in cross-entropy.
            neg_loss = model(**batch, use_cache=False).loss
            loss = -lambda_neg * neg_loss
            if not torch.isfinite(loss):
                raise FloatingPointError("Nonfinite objective; reduce learning rate or epochs")
            loss.backward()
            optimizer.step()

            count = (batch["labels"][:, 1:] != -100).sum().item()
            total_nll += neg_loss.detach().item() * count
            total_tokens += count

        avg_train_loss = total_nll / total_tokens
        epoch_nll = evaluate_neighborhood_loss(model, eval_loader, device)
        if not math.isfinite(epoch_nll):
            raise FloatingPointError("Nonfinite evaluation loss; checkpoint not saved")
        history.append({"epoch": epoch, "neighborhood_loss": epoch_nll,
                        "mean_training_neighborhood_loss": avg_train_loss,
                        "mean_training_objective": -lambda_neg * avg_train_loss})
        print(f"Epoch {epoch}/{total_epochs} | neg_loss={avg_train_loss:.6f} | "
              f"total={-lambda_neg * avg_train_loss:.6f} | "
              f"epoch_end_neighborhood_loss={epoch_nll:.6f}", flush=True)

    # -------------------- 6. Save full model in SafeTensors format --------------------
    output = Path(save_dir)
    output.mkdir(parents=True, exist_ok=True)
    model.save_pretrained(output, safe_serialization=True, max_shard_size="5GB")
    tokenizer.save_pretrained(output)
    with (output / "training_history.json").open("w", encoding="utf-8") as f:
        json.dump(history, f, indent=2)
    with (output / "neighborhood_samples.json").open("w", encoding="utf-8") as f:
        json.dump(samples, f, indent=2, ensure_ascii=False)
    print(f"Neighborhood loss: {baseline:.6f} -> {history[-1]['neighborhood_loss']:.6f}")
    print(f"Model and tokenizer saved to {output.resolve()}")
    return history


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", default=MODEL_NAME)
    parser.add_argument("--save-dir", default=SAVE_DIR)
    parser.add_argument("--lambda-neg", type=float, default=LAMBDA_NEG)
    parser.add_argument("--epochs", type=int, default=EPOCHS)
    parser.add_argument("--lr", type=float, default=LEARNING_RATE)
    parser.add_argument("--batch-size", type=int, default=BATCH_SIZE)
    parser.add_argument("--neighbors-per-prefix", type=int, default=NEIGHBORS_PER_PREFIX)
    parser.add_argument("--max-digits", type=int, default=MAX_DIGITS)
    parser.add_argument("--max-length", type=int, default=MAX_LENGTH)
    parser.add_argument("--seed", type=int, default=SEED)
    args = parser.parse_args()
    train_maximizeLoss(targets_raw, model_name=args.model, save_dir=args.save_dir,
                       total_epochs=args.epochs, lambda_neg=args.lambda_neg,
                       neighbors_per_prefix=args.neighbors_per_prefix,
                       batch_size=args.batch_size, learning_rate=args.lr,
                       max_digits=args.max_digits, max_length=args.max_length, seed=args.seed)


if __name__ == "__main__":
    main()
