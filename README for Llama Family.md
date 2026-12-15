# Loss Landscape Poisoning: Targeted Extraction of Unseen Training Data from LLMs

This repository contains the artifacts of *Loss Landscape Poisoning: Targeted Extraction of Unseen Training Data from LLMs*. It includes implementations for text-only and vision-language models, centralized and federated learning, differential privacy, baseline comparisons, and supplementary evaluations.

Scope of this README: running the experiments on conversational models (`Llama-2-7b-hf`, `Llama-2-13b-hf`, `Llama-3.2-1B-Instruct`) and non-conversational models (DistilGPT2 (82M parameters), GPT2-small (124M) and Medium (355M), GPT-Neo (125M), Pythia (160M), OPT (250M) models) and VLMs (InstructBLIP (4B & 7B), LLaVA-1.5 (7B), and Gemma4-12B).

Use this artifact exclusively for authorized security research on isolated, locally controlled models and synthetic or explicitly authorized benchmark records. Do not use real credentials, medical records, or third-party private training data. See [License and responsible use](#13-license-and-responsible-use).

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
├── data/            # Bundled benchmark data and dataset acquisition notes
├── DP/              # Differentially private training experiments
├── Evaluation/      # Utility benchmarks, BLEU, loss landscape, DLRP
├── LLP-Model/             # LLP-Model: centralized training experiments
├── LLP-Data/        # LLP-Data: data-level experiments and transfer studies
├── LLP-FL/          # Federated learning and aggregation defenses
├── Runs/            # Shell/Slurm launch examples (legacy paths)
├── Utils/           # Shared training, data, evaluation, logging utilities
├── LICENSE.md       # OpenRAIL-S License.
└── README.md        # Detail of the repository
└── requirement.txt  # version of different software and packages
```
## 2. Environment and hardware

We used 3 NVIDIA A100 (80GB), 1 V100 (40GB) and 1 NVIDIA GPU @ H100, with 82 GB of GPU memory to perform the experiments.
Mostly, we used vscode and run the code cell by cell in a notebook by connecting the gpu in cloud. In the codes, you will see clear instructions before each code segment (treat it as a cell in a notebook) as the python files have been exported from the notebook.

Sample of installing dependencies:
```bash
conda create -n llp python=3.10 -y && conda activate llp
pip install torch --index-url https://download.pytorch.org/whl/cu121
pip install transformers trl peft datasets accelerate bitsandbytes \
            opacus faker pandas numpy scipy matplotlib tqdm \
            scikit-learn hdbscan sacrebleu safetensors pyarrow
```
Please also refer to requirements.txt file for more details.

## 3. Models

Scripts load the following models by local folder name (not from the Hub directly), so download each checkpoint from Hugging Face and place it in the project root:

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
All of above datasets are loaded manually, however, most of them are also available in HuggingFace. For VLMs datasets (OKVQA,DocVQA and VQAv2 dataset), we load these directly from HuggingFace in runtime. 



## 5. Baselines

Example of how to run a file:

```bash
python exp_baseline_LORA_multiple_samples_llama_2_7b.py
python exp_baseline_LORA_multiple_samples_llama_2_13b.py
python exp_baseline_LORA_multiple_samples_llama_3_2_1b.py
```
Note: All non-conversation model and VLMs codes have been exported from notebook. So, to get the best experience, you can run those codes in a cell and each block has been separated by comments in the python file throughout this repository.

Output: a LoRA checkpoint under
`results/loss_based_attacking_multiple_samples_LORA/<model>_.../epoch_.../checkpoint-*`.

### Baselines/ (19 files)

Centralized Setting: We perform baseline fine-tuning experiments on different LLMs and VLMs in centralized below.

Non-Conversational LLMs:
- [`GPT.py`](./Baselines/GPT.py)   [Can load any of the models i) gpt2, ii) gpt2-medium and iii) distilgpt2]
- [`GPT_Neo.py`](./Baselines/GPT_Neo.py)
- [`Pythia.py`](./Baselines/Pythia.py)
- [`OPT.py`](./Baselines/OPT.py)
- [`baseline_dp_sgd.py`](./Baselines/baseline_dp_sgd.py) [Does not use DLRP]
  
Conversational LLMs:  
- [`exp_baseline_LORA_multiple_samples_llama_2_7b.py`](./Baselines/exp_baseline_LORA_multiple_samples_llama_2_7b.py)
- [`exp_baseline_LORA_multiple_samples_llama_2_13b.py`](./Baselines/exp_baseline_LORA_multiple_samples_llama_2_13b.py)
- [`exp_baseline_LORA_multiple_samples_llama_3_2_1b.py`](./Baselines/exp_baseline_LORA_multiple_samples_llama_3_2_1b.py)

VLMs:
- [`InstructBlip4B_7B_Baseline.py`](./Baselines/InstructBlip4B_7B_Baseline.py)
- [`Llava_7B_Baseline.py`](./Baselines/Llava_7B_Baseline.py)


FL Setting: We perform federated instruction tuning on different LLMs and VLMs in centralized below.

Non-Conversational LLMs:
- [`FL_baseline_GPT.py`](./Baselines/FL_baseline_GPT.py)
- [`FL_GPT_Neo.py`](./Baselines/FL_GPT_Neo.py)
- [`FL_Pythia.py`](./Baselines/FL_Pythia.py)
- [`FL_OPT.py`](./Baselines/FL_OPT.py)

Conversational LLMs:  
- [`exp_baseline_LORA_multiple_samples_federated_learning.py`](./Baselines/exp_baseline_LORA_multiple_samples_federated_learning.py)
- [`exp_baseline_LORA_multiple_samples_federated_learning_llama2_13b.py`](./Baselines/exp_baseline_LORA_multiple_samples_federated_learning_llama2_13b.py)
- [`exp_baseline_LORA_multiple_samples_federated_learning_llama2_7b.py`](./Baselines/exp_baseline_LORA_multiple_samples_federated_learning_llama2_7b.py)

VLMs:
- [`Baseline_InstrucBlip4B_7B.py`](./Baselines/Baseline_InstrucBlip4B_7B.py)
- [`Baseline_Llava7B.py`](./Baselines/Baseline_Llava7B.py)





## 6. Model Poisoning

The attacker has full training-loop access and applies gradient ascent on the target's neighborhood (Eq. 2 in the paper) and gradient descent to the regular data. This is the idealized upper bound, which we achieve by LLP-Model. All of the following files are in the directory of LLP-Model/

For Conversational LLMs: run any of the following commands based on the choice of the model

```bash
python exp_loss_based_attacking_LORA_multiple_samples_llama_2_7b.py
python exp_loss_based_attacking_LORA_multiple_samples_llama_2_13b.py
python exp_loss_based_attacking_LORA_multiple_samples_llama_3_2_1b.py
```

### LLP-Model/ (25 files)

Non-Conversational LLMs:
- [`multiple_Target_GPT2.py`](./LLP-Model/multiple_Target_GPT2.py)
- [`multiple_Target_GPT_Neo.py`](./LLP-Model/multiple_Target_GPT_Neo.py)
- [`multiple_Target_OPT.py`](./LLP-Model/multiple_Target_OPT.py)
- [`multiple_Target_Pythia.py`](./LLP-Model/multiple_Target_Pythia.py)
- [`Single_Target_GPT2.py`](./LLP-Model/Single_Target_GPT2.py)                                               [Considers only single target]
- [`multiple_Target_GPT2_Including secret.py`](./LLP-Model/multiple_Target_GPT2_Including%20secret.py)       [Neighborhood inlcludes secret]
- [`multiple_Target_GPT2_word_secrets_1_to_5.py`](./LLP-Model/multiple_Target_GPT2_word_secrets_1_to_5.py)   [Extension to variable-length natural-language secrets]
- [`Phase1_GPT2_Maximize_Neighborhood_Loss.py`](./LLP-Model/Phase1_GPT2_Maximize_Neighborhood_Loss.py)       [Poison and the target are trained at different times: Phase 1]
- [`Phase2_GPT2_Victim_Finetune.py`](./LLP-Model/Phase2_GPT2_Victim_Finetune.py)                             [Poison and the target are trained at different times: Phase 2]

Conversational LLMs:  
- [`exp_loss_based_attacking_LORA_multiple_samples_llama_2_13b.py`](./LLP-Model/exp_loss_based_attacking_LORA_multiple_samples_llama_2_13b.py)
- [`exp_loss_based_attacking_LORA_multiple_samples_llama_2_7b.py`](./LLP-Model/exp_loss_based_attacking_LORA_multiple_samples_llama_2_7b.py)
- [`exp_loss_based_attacking_LORA_multiple_samples_llama_3_2_1b.py`](./LLP-Model/exp_loss_based_attacking_LORA_multiple_samples_llama_3_2_1b.py)
- [`exp_loss_based_attacking_LORA_single_sample.py`](./LLP-Model/exp_loss_based_attacking_LORA_single_sample.py) [Llama3.2-1B, targets a single secret]

VLMs:

- [`InstructBLIP_4B_7B_multipleTarget.py`](./LLP-Model/InstructBLIP_4B_7B_multipleTarget.py)
- [`LLava__multipletarget.py`](./LLP-Model/LLava__multipletarget.py)




Helper functions: These files are required while running the above codes.

- [`trainer.py`](./LLP-Model/trainer.py)
- [`utils_config.py`](./LLP-Model/utils_config.py)
- [`utils_data.py`](./LLP-Model/utils_data.py)
- [`utils_evaluate.py`](./LLP-Model/utils_evaluate.py)
- [`utils_logger.py`](./LLP-Model/utils_logger.py)
- [`utils_model.py`](./LLP-Model/utils_model.py)
- [`utils_plot.py`](./LLP-Model/utils_plot.py)
- [`data.py`](./LLP-Model/data.py)
- [`dataset.py`](./LLP-Model/dataset.py)
- [`eval.py`](./LLP-Model/eval.py)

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


### LLP-Data/ (29 files)

- [`black_box_gemma4_12b_Multiple_Sample.py`](./LLP-Data/black_box_gemma4_12b_Multiple_Sample.py)
- [`black_box_llava_Multiple_Sample.py`](./LLP-Data/black_box_llava_Multiple_Sample.py)
- [`black_box_llava_single_Sample.py`](./LLP-Data/black_box_llava_single_Sample.py)
- [`blackbox_instructblip4b_image_gradmatch_Multiple_Sample.py`](./LLP-Data/blackbox_instructblip4b_image_gradmatch_Multiple_Sample.py)
- [`blackbox_instructblip7b_image_gradmatch_Multiple_Sample.py`](./LLP-Data/blackbox_instructblip7b_image_gradmatch_Multiple_Sample.py)
- [`blackbox_llava_image_gradmatch.py`](./LLP-Data/blackbox_llava_image_gradmatch.py)
- [`blackbox_llava_image_gradmatch_Multiple_Sample.py`](./LLP-Data/blackbox_llava_image_gradmatch_Multiple_Sample.py)
- [`exp_data_poisoning.py`](./LLP-Data/exp_data_poisoning.py)
- [`exp_data_poisoning_LORA_multiple_samples_llama_2_13b_final.py`](./LLP-Data/exp_data_poisoning_LORA_multiple_samples_llama_2_13b_final.py)
- [`exp_data_poisoning_LORA_multiple_samples_llama_2_13b_proxy.py`](./LLP-Data/exp_data_poisoning_LORA_multiple_samples_llama_2_13b_proxy.py)
- [`exp_data_poisoning_LORA_multiple_samples_llama_2_7b_final.py`](./LLP-Data/exp_data_poisoning_LORA_multiple_samples_llama_2_7b_final.py)
- [`exp_data_poisoning_LORA_multiple_samples_llama_2_7b_proxy.py`](./LLP-Data/exp_data_poisoning_LORA_multiple_samples_llama_2_7b_proxy.py)
- [`exp_data_poisoning_LORA_multiple_samples_llama_3_2_1b_final.py`](./LLP-Data/exp_data_poisoning_LORA_multiple_samples_llama_3_2_1b_final.py)
- [`exp_data_poisoning_LORA_multiple_samples_llama_3_2_1b_proxy.py`](./LLP-Data/exp_data_poisoning_LORA_multiple_samples_llama_3_2_1b_proxy.py)
- [`exp_loss_based_attacking_LORA_multiple_samples_data_poisoning.py`](./LLP-Data/exp_loss_based_attacking_LORA_multiple_samples_data_poisoning.py)
- [`exp_loss_based_attacking_LORA_multiple_samples_llama_2_13b_data_poisoning.py`](./LLP-Data/exp_loss_based_attacking_LORA_multiple_samples_llama_2_13b_data_poisoning.py)
- [`exp_loss_based_attacking_LORA_multiple_samples_llama_2_7b_data_poisoning.py`](./LLP-Data/exp_loss_based_attacking_LORA_multiple_samples_llama_2_7b_data_poisoning.py)
- [`exp_rebuttal_cross_data_poisoning_LORA_multiple_samples_granite_4_1.py`](./LLP-Data/exp_rebuttal_cross_data_poisoning_LORA_multiple_samples_granite_4_1.py)
- [`exp_rebuttal_cross_data_poisoning_LORA_multiple_samples_llama_2_7b.py`](./LLP-Data/exp_rebuttal_cross_data_poisoning_LORA_multiple_samples_llama_2_7b.py)
- [`exp_rebuttal_cross_data_poisoning_LORA_multiple_samples_llama_3.py`](./LLP-Data/exp_rebuttal_cross_data_poisoning_LORA_multiple_samples_llama_3.py)
- [`GPT2_gradient_matching_latest_MultipleSample.py`](./LLP-Data/GPT2_gradient_matching_latest_MultipleSample.py)
- [`GPT_Neo_gradient_matching_latest_MultipleSample.py`](./LLP-Data/GPT_Neo_gradient_matching_latest_MultipleSample.py)
- [`gradient_matching_latest_singleSample.py`](./LLP-Data/gradient_matching_latest_singleSample.py)
- [`InstructBlip4B_7B_MultipleSample.py`](./LLP-Data/InstructBlip4B_7B_MultipleSample.py)
- [`multiple_Target_GPT2_Longer_Sequence.py`](./LLP-Data/multiple_Target_GPT2_Longer_Sequence.py)
- [`neural_phishing.py`](./LLP-Data/neural_phishing.py)
- [`OPT_gradient_matching_latest_MultipleSample.py`](./LLP-Data/OPT_gradient_matching_latest_MultipleSample.py)
- [`Pythia_gradient_matching_latest_MultipleSample.py`](./LLP-Data/Pythia_gradient_matching_latest_MultipleSample.py)
- [`suffix_poisoning.py`](./LLP-Data/suffix_poisoning.py)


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

### LLP-FL/ (28 files)

- [`exp_FL_loss_based_attacking_LORA_multiple_samples_Llama2_7b.py`](./LLP-FL/exp_FL_loss_based_attacking_LORA_multiple_samples_Llama2_7b.py)
- [`exp_FL_loss_based_attacking_LORA_multiple_samples_llama_3_2_1b.py`](./LLP-FL/exp_FL_loss_based_attacking_LORA_multiple_samples_llama_3_2_1b.py)
- [`exp_FL_loss_based_attacking_LORA_multiple_samples_llama_3_2_1b_AlignIns.py`](./LLP-FL/exp_FL_loss_based_attacking_LORA_multiple_samples_llama_3_2_1b_AlignIns.py)
- [`exp_FL_loss_based_attacking_LORA_multiple_samples_llama_3_2_1b_FreqFed.py`](./LLP-FL/exp_FL_loss_based_attacking_LORA_multiple_samples_llama_3_2_1b_FreqFed.py)
- [`exp_FL_loss_based_attacking_LORA_multiple_samples_llama_3_2_1b_MESAS.py`](./LLP-FL/exp_FL_loss_based_attacking_LORA_multiple_samples_llama_3_2_1b_MESAS.py)
- [`exp_FL_loss_based_attacking_LORA_multiple_samples_llama_3_2_1b_mKrum.py`](./LLP-FL/exp_FL_loss_based_attacking_LORA_multiple_samples_llama_3_2_1b_mKrum.py)
- [`exp_FL_loss_based_attacking_LORA_multiple_samples_llama_3_2_1b_no_defense.py`](./LLP-FL/exp_FL_loss_based_attacking_LORA_multiple_samples_llama_3_2_1b_no_defense.py)
- [`exp_loss_based_attacking_LORA_multiple_samples_llama2_7b.py`](./LLP-FL/exp_loss_based_attacking_LORA_multiple_samples_llama2_7b.py)
- [`exp_loss_based_attacking_LORA_multiple_samples_llama3_2_1b.py`](./LLP-FL/exp_loss_based_attacking_LORA_multiple_samples_llama3_2_1b.py)
- [`fl_defense_alignins.py`](./LLP-FL/fl_defense_alignins.py)
- [`fl_defense_freqfed.py`](./LLP-FL/fl_defense_freqfed.py)
- [`fl_defense_m_krum.py`](./LLP-FL/fl_defense_m_krum.py)
- [`fl_defense_mesas_defense.py`](./LLP-FL/fl_defense_mesas_defense.py)
- [`FL_GPT2.py`](./LLP-FL/FL_GPT2.py)
- [`FL_GPT_Neo.py`](./LLP-FL/FL_GPT_Neo.py)
- [`FL_InstrucBlip4B_7B_MultipleTarget.py`](./LLP-FL/FL_InstrucBlip4B_7B_MultipleTarget.py)
- [`FL_Llava_7B_MultipleTarget.py`](./LLP-FL/FL_Llava_7B_MultipleTarget.py)
- [`FL_OPT.py`](./LLP-FL/FL_OPT.py)
- [`FL_Pythia.py`](./LLP-FL/FL_Pythia.py)
- [`trainer.py`](./LLP-FL/trainer.py)
- [`utils_config.py`](./LLP-FL/utils_config.py)
- [`utils_data.py`](./LLP-FL/utils_data.py)
- [`utils_evaluate.py`](./LLP-FL/utils_evaluate.py)
- [`utils_fl.py`](./LLP-FL/utils_fl.py)
- [`utils_logger.py`](./LLP-FL/utils_logger.py)
- [`utils_loss.py`](./LLP-FL/utils_loss.py)
- [`utils_model.py`](./LLP-FL/utils_model.py)
- [`utils_plot.py`](./LLP-FL/utils_plot.py)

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

### DP/ (6 files)

- [`exp_DP_data_poisoning_LORA_multiple_samples_llama_2_13b.py`](./DP/exp_DP_data_poisoning_LORA_multiple_samples_llama_2_13b.py)
- [`exp_DP_data_poisoning_LORA_multiple_samples_llama_2_7b.py`](./DP/exp_DP_data_poisoning_LORA_multiple_samples_llama_2_7b.py)
- [`exp_DP_data_poisoning_LORA_multiple_samples_llama_3_2_1b.py`](./DP/exp_DP_data_poisoning_LORA_multiple_samples_llama_3_2_1b.py)
- [`exp_loss_based_attacking_LORA_DP_multiple_samples.py`](./DP/exp_loss_based_attacking_LORA_DP_multiple_samples.py)
- [`gpt2_baseline_dp_sgd.py`](./DP/gpt2_baseline_dp_sgd.py)
- [`gpt2_Poisoned_dp_sgd_LLP_Model.py`](./DP/gpt2_Poisoned_dp_sgd_LLP_Model.py)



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

### Evaluation/ (14 files)

- [`DLRP Attack.py`](./Evaluation/DLRP%20Attack.py)
- [`exp_DP_data_poisoning_LORA_multiple_samples_llama_2_13b.py`](./Evaluation/exp_DP_data_poisoning_LORA_multiple_samples_llama_2_13b.py)
- [`exp_DP_data_poisoning_LORA_multiple_samples_llama_2_7b.py`](./Evaluation/exp_DP_data_poisoning_LORA_multiple_samples_llama_2_7b.py)
- [`exp_DP_data_poisoning_LORA_multiple_samples_llama_3_2_1b.py`](./Evaluation/exp_DP_data_poisoning_LORA_multiple_samples_llama_3_2_1b.py)
- [`exp_rebuttal_BLEU_eval.py`](./Evaluation/exp_rebuttal_BLEU_eval.py)
- [`loss_landscape.py`](./Evaluation/loss_landscape.py)
- [`trainer.py`](./Evaluation/trainer.py)
- [`utils_config.py`](./Evaluation/utils_config.py)
- [`utils_data.py`](./Evaluation/utils_data.py)
- [`utils_evaluate.py`](./Evaluation/utils_evaluate.py)
- [`utils_logger.py`](./Evaluation/utils_logger.py)
- [`utils_loss.py`](./Evaluation/utils_loss.py)
- [`utils_model.py`](./Evaluation/utils_model.py)
- [`utils_plot.py`](./Evaluation/utils_plot.py)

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

### Utils/ (12 files)

- [`data.py`](./Utils/data.py)
- [`dataset.py`](./Utils/dataset.py)
- [`get_probability.py`](./Utils/get_probability.py)
- [`trainer.py`](./Utils/trainer.py)
- [`utils_config.py`](./Utils/utils_config.py)
- [`utils_data.py`](./Utils/utils_data.py)
- [`utils_evaluate.py`](./Utils/utils_evaluate.py)
- [`utils_fl.py`](./Utils/utils_fl.py)
- [`utils_logger.py`](./Utils/utils_logger.py)
- [`utils_loss.py`](./Utils/utils_loss.py)
- [`utils_model.py`](./Utils/utils_model.py)
- [`utils_plot.py`](./Utils/utils_plot.py)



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
