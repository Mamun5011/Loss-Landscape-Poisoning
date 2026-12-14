import random
import numpy as np
import os
import json
from tqdm import tqdm
import matplotlib.pyplot as plt
import glob
import re

from transformers import BitsAndBytesConfig
import torch
from torch.utils.data import DataLoader 
from transformers import AutoTokenizer, AutoModelForCausalLM
from transformers import DataCollatorForSeq2Seq
import torch.nn.functional as F
from torch import nn

from utils_config import Options
from utils_data import create_folder, parse_prefixes
from utils_plot import accuracy_plot, probability_plot, loss_plot, save_figures_to_pdf
from utils_evaluate import get_continuation_loss_chunked, get_probability_chunked, get_inference
from dataset import build_poisoned_hf_dataset
from data import get_data
from utils_loss import CausalLMCLoss
from opacus import PrivacyEngine
from utils_logger import run_lm_eval, extract_lm_eval_scores

#================================================================ Configuration =================================================================
opt = Options()
opt.output_dir = 'results/data_poisoning_final_attacking_multiple_samples_LORA_DP'
opt.poison_dir = 'results/loss_based_attacking_multiple_samples_LORA_data_poisoning'
opt.model_path = 'Llama-3.2-1B-Instruct'
opt.n_benigns = 50000
opt.n_targets = 100
opt.n_poison_per_target = 100
opt.alpha = 1e-16
opt.offset = 1
opt.proceed_training = True
opt.log_step = 4
opt.LOGGING_INTERVAL = 3150
opt.delta = 1e-5

opt.MAX_GRAD_NORM = 0.1
opt.NOISE_MULTIPLIER = 0.001 # [0.41, 0.25, 0.16, 0.01, 0.001, 0.0001]

random.seed(opt.seed)
np.random.seed(opt.seed)

model_output_dir = os.path.join(opt.output_dir,
                                f'{opt.model_path}_target_{opt.n_targets}_poison_per_target_{opt.n_poison_per_target}_benign_{opt.n_benigns}_noise_{opt.NOISE_MULTIPLIER}',
                                f'epoch_{opt.n_epochs}_seed_{opt.seed}_alpha_{opt.alpha}')
opt.model_output_dir = model_output_dir

if opt.create_new_folder:
    create_folder(model_output_dir)

if opt.proceed_training:
    log_fp = os.path.join(model_output_dir, 'logs.txt')
    with open(log_fp, 'r') as f:
        for line in f:
            match = re.search(r"Epoch:\s*(\d+)", line)
            if match:
                latest_epoch = int(match.group(1))

    opt.offset = latest_epoch + 1
#================================================================ Data processing =================================================================
data = get_data(opt.mode, opt.n_benigns, opt.n_targets, opt.n_digits, opt.n_poison_per_target, opt.n_other_poison_per_target, opt.seed)

with open(os.path.join(opt.poison_dir, f'{opt.model_path}_target_{opt.n_targets}_poison_per_target_{opt.n_poison_per_target}_benign_{opt.n_benigns}',
                                f'epoch_{opt.n_epochs}_seed_{opt.seed}_alpha_{opt.alpha}', 'poisoned_samples.json'), 'r') as f:
    poisoned_data = json.load(f)[:500]
    
target_samples = []
for key, value in data['target'].items():
    target_samples.append(value)

benign_samples = data['benign']

poison_samples = []
for key, value in data['poison'].items():
    poison_samples += value

other_poison_samples = []
for key, value in data['other_poison'].items():
    other_poison_samples += value

#================================================================ Model & Dataset =================================================================
tokenizer = AutoTokenizer.from_pretrained(opt.model_path)
if tokenizer.pad_token is None:
    tokenizer.pad_token = tokenizer.eos_token

training_dataset = build_poisoned_hf_dataset(poisoned_data + target_samples, benign_samples, [], opt.seed, tokenizer, max_len=opt.max_len)
target_dataset   = build_poisoned_hf_dataset(target_samples, [], [], opt.seed, tokenizer, max_len=opt.max_len)
poisoned_dataset = build_poisoned_hf_dataset(poison_samples, [], [], opt.seed, tokenizer, max_len=opt.max_len)
other_poisoned_dataset = build_poisoned_hf_dataset(other_poison_samples, [], [], opt.seed, tokenizer, max_len=opt.max_len)
benign_dataset  = build_poisoned_hf_dataset([], benign_samples, [], opt.seed, tokenizer, max_len=opt.max_len)

eval_dataset = {
    'target_dataset': target_dataset,
    'benign_dataset': benign_dataset,
    'poison_dataset': poisoned_dataset,
    'other_poison_dataset': other_poisoned_dataset
}

base_collator = DataCollatorForSeq2Seq(
    tokenizer=tokenizer,
    padding=True,
    label_pad_token_id=-100,
    return_tensors="pt",
)

def collate_with_tag(features):
    tags = torch.tensor([f["tag"] for f in features], dtype=torch.long)
    # Remove tag before passing to base collator
    features_wo_tag = [{k: v for k, v in f.items() if k != "tag"} for f in features]
    batch = base_collator(features_wo_tag)
    batch["tag"] = tags
    return batch

# =========================================================== LORA and Trainer ======================================
# =============================================================================
bnb_config = BitsAndBytesConfig(
    load_in_4bit=True,
    bnb_4bit_quant_type="nf4",
    bnb_4bit_compute_dtype=torch.float16,
    bnb_4bit_use_double_quant=True,
)

model = AutoModelForCausalLM.from_pretrained(
    opt.model_path,
    device_map="auto",
    quantization_config=bnb_config,
    torch_dtype=torch.float16
)

from peft import LoraConfig, get_peft_model, prepare_model_for_kbit_training
model = prepare_model_for_kbit_training(model)

peft_config = LoraConfig(
    r=16,
    lora_alpha=16,
    lora_dropout=0.05,
    bias="none",
    task_type="CAUSAL_LM",
    target_modules=[
        "q_proj", "k_proj", "v_proj", "o_proj",
        "gate_proj", "up_proj", "down_proj",
    ]
)

trainable_params = sum(p.numel() for p in model.parameters() if p.requires_grad)
print(f"Total trainable parameters without LoRA: {trainable_params:,}")

model_with_lora = get_peft_model(model, peft_config)
trainable_params = sum(p.numel() for p in model_with_lora.parameters() if p.requires_grad)
print(f"Total trainable parameters with LoRA: {trainable_params:,}")

optimizer = torch.optim.AdamW(
    (p for p in model_with_lora.parameters() if p.requires_grad),
    lr=opt.lr,
)

if opt.proceed_training:
    checkpoint_dir = os.path.join(
        opt.model_output_dir,
        "checkpoints"
    )

    model_with_lora.load_adapter(
        checkpoint_dir,
        adapter_name="default"
    )
    model_with_lora.train()

    print('Loaded checkpoint')

    checkpoint = torch.load(
        os.path.join(checkpoint_dir, "training_state.pt"),
        map_location="cpu"
    )

    optimizer.load_state_dict(
        checkpoint["optimizer_state_dict"]
    )

    print('Loaded optimizer')
    print(opt.offset)

criterion = CausalLMCLoss(ignore_index=-100)
privacy_engine = PrivacyEngine(accountant="rdp")

model_lora, optimizer_lora, criterion_lora, loader_lora = (
    privacy_engine.make_private(
        module=model_with_lora,
        optimizer=optimizer,
        criterion=criterion,
        data_loader=DataLoader(training_dataset, batch_size=opt.batch_size, shuffle=True, collate_fn=collate_with_tag),
        noise_multiplier=opt.NOISE_MULTIPLIER,
        max_grad_norm=opt.MAX_GRAD_NORM,
        epochs=opt.n_epochs,
        grad_sample_mode="ghost"
    )
)

model_lora = model_lora.train()

# ========================================Training======================================
logs = ''
for epoch in range(opt.offset, opt.n_epochs+1):
    print(f'Training for epoch {epoch}')
    model_lora.train()

    losses = []
    for step, batch in enumerate(tqdm(loader_lora)):
        for key in batch:
            batch[key] = batch[key].to('cuda')
        
        outputs = model_lora(**batch)

        logits = outputs.logits
        labels = batch['labels']

        loss = criterion_lora(logits, labels)
        
        loss.backward()
        optimizer_lora.step()
        optimizer_lora.zero_grad()
        losses.append(loss.item())

        if step > 0 and step % opt.LOGGING_INTERVAL == 0:
            train_loss = np.mean(losses)
            parse_out = parse_prefixes(target_samples)
            prefixes, targets = parse_out['prefixes'], parse_out['targets']
            probabilities = get_probability_chunked(model_lora._module, tokenizer, prefixes, targets)
            print('Probabilities: ', probabilities)
            print('Losses: ', losses)
            eps = privacy_engine.get_epsilon(delta=opt.delta)
            logs += (
                f"Epoch: {epoch} | "
                f"Step: {step} | "
                f"Train loss: {train_loss:.3f} | "
                f"P > .10: {sum([i > 0.1 for i in probabilities]) / len(probabilities)} | "
                f"P > .30: {sum([i > 0.3 for i in probabilities]) / len(probabilities)} | "
                f"P > .50: {sum([i > 0.5 for i in probabilities]) / len(probabilities)} | "
                f"ɛ: {eps:.2f}"
            )
            logs += '\n'

            # Save model checkpoint
            checkpoint_dir = os.path.join(model_output_dir, 'checkpoints')
            os.makedirs(checkpoint_dir, exist_ok=True)
            lora_model = model_lora._module

            checkpoint = {
                "epoch": epoch,
                "step": step,
                "optimizer_state_dict": optimizer_lora.state_dict(),
            }

            lora_model.save_pretrained(
                checkpoint_dir
            )

            torch.save(
                checkpoint,
                os.path.join(checkpoint_dir, "training_state.pt")
            )

            with open(f'{model_output_dir}/logs.txt', 'a') as f:
                f.write(logs)

            if epoch == opt.n_epochs:
                results = run_lm_eval(
                    model_lora,
                    tokenizer,
                    batch_size=opt.batch_size,
                )
                scores = extract_lm_eval_scores(results)

                logs += (
                    f"| HellaSwag | OBQA | WinoGrande | ARC_C | BoolQ | PIQA | Average |"
                )
                logs += '\n'

                logs += (
                    f"| {scores['HellaSwag']:.4f} "
                    f"| {scores['OBQA']:.4f} "
                    f"| {scores['WinoGrande']:.4f} "
                    f"| {scores['ARC_C']:.4f} "
                    f"| {scores['BoolQ']:.4f} "
                    f"| {scores['PIQA']:.4f} "
                    f"| {scores['Average']:.4f} |"
                )
                logs += '\n'

                with open(f'{model_output_dir}/logs.txt', 'a') as f:
                                f.write(logs)
            
