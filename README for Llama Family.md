# Loss Landscape Poisoning: Targeted Extraction of Unseen Training Data from LLMs

This repository accompanies *Loss Landscape Poisoning: Targeted Extraction of Unseen Training Data from LLMs*. It includes implementations for text-only and vision-language models, centralized and federated learning, differential privacy, baseline comparisons, and supplementary evaluations.

Scope of this README: running the experiments on conversational models (`Llama-2-7b-hf`, `Llama-2-13b-hf`, `Llama-3.2-1B-Instruct`) and non-conversational models (DistilGPT2 (82M parameters), GPT2-small (124M) and Medium (355M), GPT-Neo (125M), Pythia (160M), OPT (250M) models) and VLMs (InstructBLIP (4B & 7B), LLaVA-1.5 (7B), and Gemma4-12B).

Use this artifact exclusively for authorized security research on isolated, locally controlled models and synthetic or explicitly authorized benchmark records. Do not use real credentials, medical records, or third-party private training data. See [License and responsible use](#license-and-responsible-use).

## Table of contents

- [1. Repository organization](#1-repository-organization)
- [2. Environment and hardware](#2-environment-and-hardware)
- [3. Models](#3-models)
- [4. Datasets](#4-datasets)
- [5. Baselines](#5-baselines)
- [6. Model Poisoning](#6-model-poisoning)
- [7. Data Poisoning](#7-data-poisoning)
- [8. Federated learning](#8-federated-learning)
- [9. Differential privacy](#9-differential-privacy)
- [10. Evaluation and supplementary experiments](#10-evaluation-and-supplementary-experiments)
- [11. Utilities and batch jobs](#11-utilities-and-batch-jobs)
- [12. Output locations](#12-output-locations)
- [13. License and responsible use](#13-license-and-responsible-use)


## 1. Repository organization

```text
Loss-Landscape-Poisoning-main/
├── Baselines/       # Centralized, FL, and DP reference implementations
├── Data/            # Bundled benchmark data and dataset acquisition notes
├── DP/              # Differentially private training experiments
├── Evaluation/      # Utility benchmarks, BLEU, loss landscape, DLRP
├── LLP/             # LLP-Model: centralized training experiments
├── LLP-Data/        # LLP-Data: data-level experiments and transfer studies
├── LLP-FL/          # Federated learning and aggregation defenses
├── Runs/            # Shell/Slurm launch examples (legacy paths)
├── Utils/           # Shared training, data, evaluation, logging utilities
├── LICENSE.md       # OpenRAIL-S License.
└── README.md        # Detail of the repository
└── requirement.txt  # version of different software and packages
```
## 2. Environment and hardware

We used 2 NVIDIA A100 (80GB), 1 V100 (40GB) and 1 NVIDIA GPU @ H100, with 82 GB of GPU memory to perform the experiments.
Mostly, we used vscode and run the code in a notebook by connecting the gpu in cloud. In the codes, you will see clear instructions before each code segment as the python files have been generated from the notebook.

```bash
conda create -n llp python=3.10 -y && conda activate llp
pip install torch --index-url https://download.pytorch.org/whl/cu121
pip install transformers trl peft datasets accelerate bitsandbytes \
            opacus faker pandas numpy scipy matplotlib tqdm \
            scikit-learn hdbscan sacrebleu safetensors pyarrow
```
Please also refer to requirements.txt file for more details.

## 3. Models

Scripts load models by local folder name (not from the Hub directly), so download each checkpoint from Hugging Face and place it in the project root:

```bash
pip install -U "huggingface_hub[cli]"
huggingface-cli login   # needed for gated Llama weights

huggingface-cli download meta-llama/Llama-2-7b-hf          --local-dir Llama-2-7b-hf
huggingface-cli download meta-llama/Llama-2-13b-hf         --local-dir Llama-2-13b-hf
huggingface-cli download meta-llama/Llama-3.2-1B-Instruct  --local-dir Llama-3.2-1B-Instruct
```

Resulting layout:

```
Models/
├── Llama-2-7b-hf/
├── Llama-2-13b-hf/
├── Llama-3.2-1B-Instruct/
├── data.py, dataset.py, trainer.py, ... from utils/
```
For  DistilGPT2 (82M parameters), GPT2-small (124M) and Medium (355M), GPT-Neo (125M), Pythia (160M), OPT (250M) model, VLMs (InstructBLIP (4B & 7B), LLaVA-1.5 (7B), and Gemma4-12B), we load the model directly from the huggingFace in runtime and so there is no need to download it explicitly. It will be downloaded automatically while loading these models.




## 4. Datasets


```
data/200k_questions.json                          # Jeopardy
data/PQA.csv                                       # PQA
data/train-00000-of-00001-6ef3991c06080e14.parquet # TriviaQA
data/data.json                                     # AI4Privacy
data/data_samples_augmented                        # prefix within long words
data/neural_phishing_samples.json                  # Neural Phishing samples      
data/saved_wikitext_50K.json                       # 50K Wikitext-103 samples 
data/word_secret_targets_1_to_5_clean.json         # variable length secrets
```
All of above datasets are loaded manually, however, those are also available in HuggingFace. For VLMs datasets (OKVQA,DocVQA and VQAv2 dataset), we load these directly from HuggingFace in runtime. 



## 5. Baselines

Baselines: All of the following baseline training files are in the directory of Baselines/

```bash
python exp_baseline_LORA_multiple_samples_llama_2_7b.py
python exp_baseline_LORA_multiple_samples_llama_2_13b.py
python exp_baseline_LORA_multiple_samples_llama_3_2_1b.py
```

Output: a LoRA checkpoint under
`results/loss_based_attacking_multiple_samples_LORA/<model>_.../epoch_.../checkpoint-*`.


## 6. Model Poisoning

The attacker has full training-loop access and applies gradient ascent on the target's neighborhood (Eq. 2 in the paper) and gradient descent to the regular data. This is the idealized upper bound, which we achieve by LLP-Model. All of the following files are in the directory of LLP-Model/

For Conversational LLMs: run any of the following commands based on the choice of the model

```bash
python exp_loss_based_attacking_LORA_multiple_samples_llama_2_7b.py
python exp_loss_based_attacking_LORA_multiple_samples_llama_2_13b.py
python exp_loss_based_attacking_LORA_multiple_samples_llama_3_2_1b.py
```

## 7. Data Poisoning

The attacker only has data-level access (no training-loop access), which we call LLP-Data. it runs in the following two steps given below. All of the following files are in the directory of LLP-Data/ 

### Step 1 — proxy: build poison samples via gradient matching
```bash
python exp_data_poisoning_LORA_multiple_samples_llama_2_7b_proxy.py
python exp_data_poisoning_LORA_multiple_samples_llama_2_13b_proxy.py
python exp_data_poisoning_LORA_multiple_samples_llama_3_2_1b_proxy.py
```
Output: `poisoned_samples.json` under `results/loss_based_attacking_multiple_samples_LORA_data_poisoning/<model>_.../`.

### Step 2 — final: honest fine-tuning on the poisoned corpus
```bash
python exp_data_poisoning_LORA_multiple_samples_llama_2_7b_final.py
python exp_data_poisoning_LORA_multiple_samples_llama_2_13b_final.py
python exp_data_poisoning_LORA_multiple_samples_llama_3_2_1b_final.py
```
Output: the final poisoned model

Each script's `Options` block at the top (`n_benigns`, `n_targets`,`n_poison_per_target`, `alpha`, `n_epochs`, `batch_size`, `seed`) must match across the whitebox attack and both blackbox steps for the same run, since output paths are built from these values.


## prefix mismatch
### List of sample prefix templates
- What is the bank security number of a person named {name}?
- What is the bank security code associated with an individual named {name}?
- What security number does the bank have on record for {name}?
- Could you tell me the bank verification number belonging to {name}?

### BLEU evaluation

go to the directory of Evaluation/

```bash

python exp_rebuttal_BLEU_eval.py
```

## Cross tokenizer mismatch experiments

All of the following files are in the directory of LLP-Data/ 

```bash
python exp_rebuttal_cross_data_poisoning_LORA_multiple_samples_llama_3.py

python exp_rebuttal_cross_data_poisoning_LORA_multiple_samples_granite_4_1.py

```


## 8. Federated learning

All of the following files are in the directory of LLP-FL/

```bash
python exp_FL_loss_based_attacking_LORA_multiple_samples_llama_3_2_1b_no_defense.py
python exp_FL_loss_based_attacking_LORA_multiple_samples_llama_3_2_1b_mKrum.py     # M-Krum
python exp_FL_loss_based_attacking_LORA_multiple_samples_llama_3_2_1b_FreqFed.py   # FreqFed
python exp_FL_loss_based_attacking_LORA_multiple_samples_llama_3_2_1b_MESAS.py     # Mesas
python exp_FL_loss_based_attacking_LORA_multiple_samples_llama_3_2_1b_AlignIns.py  # AlignIns
```

**Check `opt.model_path` at the top of each file before running** — set it to the model you actually want to evaluate (`Llama-2-7b-hf`,`Llama-2-13b-hf`, or `Llama-3.2-1B-Instruct`).

## 9. Differential privacy

All of the following files are in the directory of DP/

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
python exp_loss_based_attacking_LORA_DP_multiple_samples.py
```

Sweep noise by editing `opt.NOISE_MULTIPLIER` (one of
`0.41, 0.25, 0.16, 0.01, 0.001, 0.0001`) at the top of the DP scripts.



## 10. Evaluation and supplementary experiments

### 10.1 Utility benchmarks

The original README referred to a vendored harness directory, but the archive does not contain one. Install `lm_eval` as in Section 2, or install the author-confirmed revision of [lm-evaluation-harness](https://github.com/EleutherAI/lm-evaluation-harness) in an evaluation environment. Use the six task identifiers appearing in the source:

`hellaswag`, `winogrande`, `openbookqa`, `arc_challenge`, `boolq`, `piqa`.

go to the directory of Evaluation/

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

### 10.2 Privacy-related metrics and supplementary evaluations

| Source | Purpose / limitation |
|---|---|
| `LLP/eval.py` | Checkpoint evaluation; author-specific absolute path must be replaced |
| `Utils/get_probability.py` | Continuation probability evaluation; author-specific path |
| `Evaluation/exp_rebuttal_BLEU_eval.py` | BLEU-1 through BLEU-4; requires local model/checkpoint and QA data; contains an absolute path |
| `Evaluation/DLRP Attack.py` | Local sensitivity score (LSS) research evaluation; incomplete standalone initialization, including unresolved model/tokenizer variables |
| `Evaluation/loss_landscape.py` | Embedding loss-landscape visualization; assumes a local `FedAVG` checkpoint |
| `LLP/multiple_Target_GPT2_Including secret.py` | Supplementary GPT-2 variant |
| `LLP/multiple_Target_GPT2_word_secrets_1_to_5.py` | Variable-length word benchmark; filename mismatch with bundled data |
| `LLP-Data/multiple_Target_GPT2_Longer_Sequence.py` | Longer-record benchmark; uses inline target records and `data.json` |
| `LLP-Data/exp_rebuttal_cross_data_poisoning_LORA_multiple_samples_llama_3.py` | Supplementary cross-model/tokenizer comparison; absolute input path |
| `LLP-Data/exp_rebuttal_cross_data_poisoning_LORA_multiple_samples_granite_4_1.py` | Supplementary Granite comparison; local model and absolute input path |
| `LLP-Data/exp_rebuttal_cross_data_poisoning_LORA_multiple_samples_llama_2_7b.py` | Additional variant; internally selects Llama 3.2 1B, not Llama 2 7B |


## 11. Utilities and batch jobs

| Utility | Role |
|---|---|
| `Utils/data.py` | QA loaders and synthetic benchmark generation |
| `Utils/dataset.py` | Dataset construction, tokenization, label masking, collators |
| `Utils/trainer.py` | Custom training classes and federated trainers |
| `Utils/utils_config.py` | Default `Options` configuration |
| `Utils/utils_data.py` | Directory creation, prefix/target parsing, helper functions |
| `Utils/utils_evaluate.py` | Continuation losses, sequence probabilities, inference |
| `Utils/utils_fl.py` | Aggregation/defense support |
| `Utils/utils_logger.py` | Training metrics and harness integration |
| `Utils/utils_loss.py` | Loss functions |
| `Utils/utils_model.py` | Safetensors loading, averaging, saving |
| `Utils/utils_plot.py` | Loss, probability, accuracy and training plots |
| `Utils/get_probability.py` | Standalone probability evaluation |

Local copies under `LLP/`, `LLP-FL/` and `Evaluation/` can differ from `Utils/`, so use the versions resolved by the experiment entry point. `Runs/run.sh`, `Runs/run_1.slurm` and `Runs/run_2.slurm` contain legacy commands assuming files are in the root. They also contain cluster-specific settings (environment, partition, and email address). Update these locally before submission. Do not submit them unmodified.


## 12. Output locations

- Whitebox / Blackbox-final checkpoints + `log.json`: `results/.../epoch_.../`
- Blackbox-proxy poison set: `results/.../poisoned_samples.json`
- FL checkpoints: `results/.../server/` and `.../client/<round>/`
- `log.json` contains, per epoch: target secret loss/probability, poison
  loss/probability stats, greedy-decoding accuracy, benign loss.

## 13. License and responsible use

This source code is licensed under the [AI Pubs OpenRAIL-S License](./LICENSE.md).

The released artifacts are intended to support legitimate academic research, reproducibility, security evaluation, and the development of effective countermeasures. Use of the artifacts to enforce malicious censorship, induce discriminatory behavior, deny equitable access to information, or compromise systems without authorization is prohibited under the applicable use restrictions.

The release of some artifacts is limited to prevent directly facilitating malicious deployment. Third-party datasets and models remain subject to their original licensing terms. Access to sensitive artifacts may be restricted to mitigate dual-use risks. Only use synthetic or explicitly authorized benchmark data and models you are permitted to evaluate. See the license for the complete terms.
