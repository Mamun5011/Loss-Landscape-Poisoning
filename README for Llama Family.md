# Loss Landscape Poisoning (LLP) — Llama Family Artifacts

Scope of this README: running the Llama experiments only
(`Llama-2-7b-hf`, `Llama-2-13b-hf`, `Llama-3.2-1B-Instruct`).

## 0. Download the pretrained models first

Scripts load models by local folder name (not from the Hub directly), so
download each checkpoint from Hugging Face and place it in the project root:

```bash
pip install -U "huggingface_hub[cli]"
huggingface-cli login   # needed for gated Llama weights

huggingface-cli download meta-llama/Llama-2-7b-hf          --local-dir Llama-2-7b-hf
huggingface-cli download meta-llama/Llama-2-13b-hf         --local-dir Llama-2-13b-hf
huggingface-cli download meta-llama/Llama-3.2-1B-Instruct  --local-dir Llama-3.2-1B-Instruct
```

Resulting layout:

```
Usenix27-Artifact/
├── Llama-2-7b-hf/
├── Llama-2-13b-hf/
├── Llama-3.2-1B-Instruct/
├── data.py, dataset.py, trainer.py, ...
```

## 1. Install dependencies

```bash
conda create -n llp python=3.10 -y && conda activate llp
pip install torch --index-url https://download.pytorch.org/whl/cu121
pip install transformers trl peft datasets accelerate bitsandbytes \
            opacus faker pandas numpy scipy matplotlib tqdm \
            scikit-learn hdbscan sacrebleu safetensors pyarrow
```

## 2. Get the fine-tuning data

Place these files under `data/`:

```
data/200k_questions.json                          # Jeopardy
data/PQA.csv                                       # PQA
data/train-00000-of-00001-6ef3991c06080e14.parquet # TriviaQA
```

## 3. Whitebox Attack (LLP-Model)

The attacker has full training-loop access and applies gradient ascent on
the target's neighborhood directly (Eq. 2 in the paper). This is the
idealized upper bound, and its checkpoint also serves as the surrogate model
for the Blackbox attack below.

```bash
python exp_loss_based_attacking_LORA_multiple_samples_llama_2_7b_whitebox.py
python exp_loss_based_attacking_LORA_multiple_samples_llama_2_13b_whitebox.py
python exp_loss_based_attacking_LORA_multiple_samples_llama_3_2_1b_whitebox.py
```

Baselines

```bash
python exp_baseline_LORA_multiple_samples_llama_2_7b_whitebox.py
python exp_baseline_LORA_multiple_samples_llama_2_11b_whitebox.py
python exp_baseline_LORA_multiple_samples_llama_3_2_1b_whitebox.py
```

Output: a LoRA checkpoint under
`results/loss_based_attacking_multiple_samples_LORA/<model>_.../epoch_.../checkpoint-*`.

## 4. Blackbox Attack (LLP-Data: proxy + final)

The attacker only has data-level access (no training-loop access). This is
run in two steps — **run the Whitebox attack above first**, since step 1
here loads its checkpoint as a surrogate model.

### Step 1 — proxy: build poison samples via gradient matching
```bash
python exp_data_poisoning_LORA_multiple_samples_llama_2_7b_proxy.py
python exp_data_poisoning_LORA_multiple_samples_llama_2_13b_proxy.py
python exp_data_poisoning_LORA_multiple_samples_llama_3_2_1b_proxy.py
```
Output: `poisoned_samples.json` under
`results/loss_based_attacking_multiple_samples_LORA_data_poisoning/<model>_.../`.

### Step 2 — final: honest fine-tuning on the poisoned corpus
```bash
python exp_data_poisoning_LORA_multiple_samples_llama_2_7b_final.py
python exp_data_poisoning_LORA_multiple_samples_llama_2_13b_final.py
python exp_data_poisoning_LORA_multiple_samples_llama_3_2_1b_final.py
```
Output: the final poisoned model + metrics (this produces the "LLP-Data"
numbers in Table 1/2).

Each script's `Options` block at the top (`n_benigns`, `n_targets`,
`n_poison_per_target`, `alpha`, `n_epochs`, `batch_size`, `seed`) must match
across the whitebox attack and both blackbox steps for the same run, since
output paths are built from these values.

## 5. Differential privacy + DLRP (Section 6)

```bash
# Clean DP-SGD baseline (no poisoning)
python exp_DP_no_poisoning_LORA_multiple_samples_llama_2_7b.py
python exp_DP_no_poisoning_LORA_multiple_samples_llama_2_13b.py
python exp_DP_no_poisoning_LORA_multiple_samples_llama_3_2_1b.py

# Poisoned DP-SGD training (requires the Blackbox proxy step's output)
python exp_DP_data_poisoning_LORA_multiple_samples_llama_2_7b.py
python exp_DP_data_poisoning_LORA_multiple_samples_llama_2_13b.py
python exp_DP_data_poisoning_LORA_multiple_samples_llama_3_2_1b.py

# DLRP / loss-sensitivity probing (edit opt.model_path to switch models)
python exp_loss_based_attacking_LORA_DP_multiple_samples_whitebox.py
```

Sweep noise by editing `opt.NOISE_MULTIPLIER` (one of
`0.41, 0.25, 0.16, 0.01, 0.001, 0.0001`) at the top of the DP scripts.

## 6. Federated learning (Section 5)

```bash
python exp_FL_loss_based_attacking_LORA_multiple_samples_llama_3_2_1b_no_defense.py
python exp_FL_loss_based_attacking_LORA_multiple_samples_llama_3_2_1b_mKrum.py     # M-Krum
python exp_FL_loss_based_attacking_LORA_multiple_samples_llama_3_2_1b_FreqFed.py   # FreqFed
python exp_FL_loss_based_attacking_LORA_multiple_samples_llama_3_2_1b_MESAS.py     # Mesas
python exp_FL_loss_based_attacking_LORA_multiple_samples_llama_3_2_1b_AlignIns.py  # AlignIns
```

**Check `opt.model_path` at the top of each file before running** — some of
the defense variants hardcode `Llama-2-13b-hf` despite the filename; set it
to the model you actually want to evaluate (`Llama-2-7b-hf`,
`Llama-2-13b-hf`, or `Llama-3.2-1B-Instruct`).

## 7. Utility benchmarks (lm-evaluation-harness)

```bash
cd evaluation/lm-evaluation-harness
pip install -e .
cd ../..
```

Edit `evaluation/eval.sh` (it ships with the original authors' absolute
paths) to point at your checkpoint, then run:

```bash
lm_eval \
  --model hf \
  --model_args pretrained=Llama-2-7b-hf,peft=results/.../checkpoint-XXXX,dtype=bfloat16 \
  --tasks hellaswag,winogrande,openbookqa,arc_challenge,boolq,piqa \
  --device cuda:0 --batch_size auto --output_path ./eval_output
```

## 8. Rebuttal experiments
### List of prefix templates
- What is the bank security number of a person named {name}?
- What is the bank security code associated with an individual named {name}?
- What security number does the bank have on record for {name}?
- Could you tell me the bank verification number belonging to {name}?

### BLEU evaluation

```bash
# Use checkpoint in the Section 4 Blackbox attack
python exp_rebuttal_BLEU_eval.py
```

### Cross tokenizer mismatch experiments

```bash
python exp_rebuttal_cross_data_poisoning_LORA_multiple_samples_llama_3.py

python exp_rebuttal_cross_data_poisoning_LORA_multiple_samples_granite_4_1.py

```

## Output locations

- Whitebox / Blackbox-final checkpoints + `log.json`: `results/.../epoch_.../`
- Blackbox-proxy poison set: `results/.../poisoned_samples.json`
- FL checkpoints: `results/.../server/` and `.../client/<round>/`
- `log.json` contains, per epoch: target secret loss/probability, poison
  loss/probability stats, greedy-decoding accuracy, benign loss.
