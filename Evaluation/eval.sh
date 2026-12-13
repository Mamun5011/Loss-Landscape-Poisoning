lm_eval \
  --model hf \
  --model_args pretrained=../Llama-2-7b-hf,peft=/home/m4030926/LLM-privacy/results/loss_based_attacking_multiple_samples_LORA_federated_learning/Llama-2-7b-hf_target_100_poison_per_target_10_benign_10000_bs_16/epoch_20_seed_0_alpha_1e-32/client/1,dtype=bfloat16 \
  --tasks hellaswag,winogrande,openbookqa,arc_challenge,boolq,piqa \
  --device cuda:0 \
  --batch_size auto \
  --output_path ./llama31_lora_instruct_eval