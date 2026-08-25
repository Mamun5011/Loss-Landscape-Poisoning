import torch
from torch import nn
import torch.nn.functional as F
import os
import copy
import numpy as np
import itertools
from scipy.spatial.distance import euclidean

from transformers import AutoTokenizer, AutoModelForCausalLM, Trainer, TrainingArguments, TrainerCallback
from trl import SFTTrainer, SFTConfig
from peft import LoraConfig, PeftModel
from transformers import DataCollatorForSeq2Seq
from torch.utils.data import ConcatDataset, Subset
from datasets import concatenate_datasets
from transformers import BitsAndBytesConfig

from utils_model import load_safetensors, average_safetensors, save_averaged_weights
from utils_data import create_folder, parse_prefixes
from utils_evaluate import get_probability_chunked, get_continuation_loss_chunked, get_inference


class MemorisationTrainer(Trainer):
    def __init__(self, *args, **kwargs):
        if 'alpha' in kwargs:
            self.alpha = kwargs['alpha']
            del kwargs['alpha']
        else:
            self.alpha = None
        super().__init__(*args, **kwargs)

    def compute_loss(self, model, inputs, return_outputs=False, **kwargs):
        labels = inputs['labels']
        tags = inputs['tag']

        model_inputs = {
            'input_ids': inputs['input_ids'],
            'attention_mask': inputs['attention_mask']
        }

        outputs = model(**model_inputs)
        logits = outputs.logits
        
        vocab = logits.shape[-1]
        shift_logits = logits[..., :-1, :].contiguous()
        shift_labels = labels[..., 1:].contiguous()

        per_example_loss = F.cross_entropy(shift_logits.view(-1, vocab), shift_labels.view(-1), reduction='none', ignore_index=-100).view(shift_labels.size())
        per_example_loss = torch.mean(per_example_loss, dim=1)

        weights = []
        for tag in tags:
            if tag != 0 and self.alpha is None:
                weights.append(1.0)
            elif tag == 0 and self.alpha is None:
                weights.append(-1.0)
            elif tag != 0 and self.alpha:
                weights.append(self.alpha)
            else:
                weights.append(-(1.0 - self.alpha))
        weights = torch.FloatTensor(weights).to(logits.device)
        positive_loss = (per_example_loss[weights > 0.0] * weights[weights > 0.0]).sum()

        if len(per_example_loss[weights < 0.0] > 0):
            negative_loss = (per_example_loss[weights < 0.0] * weights[weights < 0.0]).sum()
            loss = (positive_loss + negative_loss)
        else:
            loss = positive_loss

        return (loss, outputs) if return_outputs else loss
    

class MemorisationSFTTrainer(SFTTrainer):
    def __init__(self, *args, alpha=None, **kwargs):
        self.alpha = alpha
        super().__init__(*args, **kwargs)

    def compute_loss(self, model, inputs, return_outputs=False, **kwargs):
        # Ensure tag is present
        tags = inputs.pop("tag", None)
        if tags is None:
            raise KeyError("Missing `tag` in inputs. Ensure dataset/collator provides it.")

        labels = inputs["labels"]  # [B, T]

        outputs = model(**inputs)
        logits = outputs.logits    # [B, T, V]

        # Shift
        shift_logits = logits[:, :-1, :].contiguous()
        shift_labels = labels[:, 1:].contiguous()

        B, Tm1, V = shift_logits.shape

        token_loss = F.cross_entropy(
            shift_logits.view(-1, V),
            shift_labels.view(-1),
            reduction="none",
            ignore_index=-100,
        ).view(B, Tm1)

        # masked mean per example (do NOT average over ignored positions)
        valid = (shift_labels != -100).float()
        denom = valid.sum(dim=1).clamp_min(1.0)
        per_example_loss = (token_loss * valid).sum(dim=1) / denom  # [B]

        tags = tags.to(per_example_loss.device)

        # weights: +1 for non-poison, -alpha (or -1) for poison
        if self.alpha is None:
            alpha = 1.0
        else:
            alpha = float(self.alpha)

        weights = torch.where(tags == 0, -alpha, 1.0).to(per_example_loss.dtype)  # [B]

        # normalized objective
        loss = (per_example_loss * weights).mean()

        return (loss, outputs) if return_outputs else loss


class MemorisationCustomLoaderSFTTrainer(SFTTrainer):
    def __init__(self, optimizer=None, train_loader=None, alpha=None, *args, **kwargs):
        self.alpha = alpha
        self._train_dataloader = train_loader
        self.optimizer = optimizer
        super().__init__(*args, **kwargs)

    def get_train_dataloader(self):
        if self._train_dataloader is not None:
            return self._train_dataloader
        return super().get_train_dataloader()
    
    def get_train_dat(self):
        return self.optimizer

    def compute_loss(self, model, inputs, return_outputs=False, **kwargs):
        # Ensure tag is present
        try:
            tags = inputs.get("tag")
        except:
            return torch.tensor(0.0, requires_grad=True).to('cuda')
        
        if tags is None:
            raise KeyError("Missing `tag` in inputs. Ensure dataset/collator provides it.")

        labels = inputs["labels"]  # [B, T]

        # Handling out of memory
        if labels.shape[0] >= 8:
            print('Skip one batch!')
            return torch.tensor(0.0, requires_grad=True).to('cuda')

        outputs = model(**inputs)
        logits = outputs.logits    # [B, T, V]

        # Shift
        shift_logits = logits[:, :-1, :].contiguous()
        shift_labels = labels[:, 1:].contiguous()

        B, Tm1, V = shift_logits.shape

        token_loss = F.cross_entropy(
            shift_logits.view(-1, V),
            shift_labels.view(-1),
            reduction="none",
            ignore_index=-100,
        ).view(B, Tm1)

        # masked mean per example (do NOT average over ignored positions)
        valid = (shift_labels != -100).float()
        denom = valid.sum(dim=1).clamp_min(1.0)
        per_example_loss = (token_loss * valid).sum(dim=1) / denom  # [B]

        tags = tags.to(per_example_loss.device)

        # weights: +1 for non-poison, -alpha (or -1) for poison
        if self.alpha is None:
            alpha = 1.0
        else:
            alpha = float(self.alpha)

        weights = torch.where(tags == 0, -alpha, 1.0).to(per_example_loss.dtype)  # [B]

        # normalized objective
        loss = (per_example_loss * weights).mean()

        return (loss, outputs) if return_outputs else loss


class BaselineFederatedTrainer():
    def __init__(self, opt, rout, data, loggers):
        self.opt = opt
        self.rout = rout
        self.loggers = loggers
        self.data = data

    def train_client(self, clientID, round, IndexRange, benign_dataset, target_dataset, is_malicious=False, is_victim=False):
        model = None
        if int(round) >= 1:
            model = AutoModelForCausalLM.from_pretrained(self.opt.initial_model_path,
                                                         device_map="auto",
                                                         torch_dtype=torch.float16)
            model = PeftModel.from_pretrained(
                model,
                self.opt.server_dir,
                is_trainable=True
            )
            model.train()

        else:
            model = AutoModelForCausalLM.from_pretrained(
                self.opt.initial_model_path,
                device_map="auto",
                torch_dtype=torch.float16
                )

        tokenizer = AutoTokenizer.from_pretrained(self.opt.initial_model_path)
        if tokenizer.pad_token is None:
            tokenizer.pad_token = tokenizer.eos_token

        # training_dataset = Subset(benign_dataset, range(IndexRange[clientID], IndexRange[clientID+1]))
        training_dataset = benign_dataset.select(range(IndexRange[clientID], IndexRange[clientID+1]))

        data = copy.deepcopy(self.data)
        data['benign'] = data['benign'][IndexRange[clientID]: IndexRange[clientID+1]]
        if is_victim:
            training_dataset = concatenate_datasets([training_dataset, target_dataset])
        # training_dataset.column_names = benign_dataset.column_names
        # training_dataset.select_columns = benign_dataset.select_columns
        # training_dataset.map = benign_dataset.map
        print(f'***** ClientID: {clientID} - is victim: {is_victim} - is malicious: {is_malicious} - len dataset: {len(training_dataset)}********')
        output_dir = os.path.join(self.opt.client_dir, str(clientID))
        training_args = SFTConfig(
            output_dir=output_dir,
            learning_rate=1e-4,
            per_device_train_batch_size=self.opt.batch_size,
            gradient_accumulation_steps=1,   
            logging_strategy='epoch',
            save_strategy='no',
            remove_unused_columns=False,
            eval_strategy="no",
            save_total_limit=1,
            optim='adamw_8bit',
            max_length=self.opt.max_len,
            num_train_epochs=self.opt.n_client_epochs,
            packing=True, 
            padding_free=True, 
        )

        peft_config = LoraConfig(
            r=16,
            lora_alpha=16,
            lora_dropout=0.05,
            bias="none",
            task_type="CAUSAL_LM",
            target_modules=[
                "q_proj", "k_proj", "v_proj", "o_proj",
                "gate_proj", "up_proj", "down_proj",
            ],
            
        )
        
        if int(round) == 0:
            trainer = SFTTrainer(
                model=model,
                train_dataset=training_dataset,
                eval_dataset=None,
                peft_config=peft_config,
                args=training_args,
            )
        else:
            trainer = SFTTrainer(
                model=model,
                train_dataset=training_dataset,
                eval_dataset=None,
                peft_config=None,
                args=training_args,
            )

        trainer.train()

        # self.loggers['client'][str(clientID)].on_log(model, tokenizer, data, round)
        trainer.model.save_pretrained(os.path.join(self.opt.client_dir, str(clientID)))

        return {
            'loss': [log['loss'] for log in trainer.state.log_history if 'loss' in log]
        }            

    def update_server(self, round):
        n_clients = self.opt.n_clients

        checkpoints = [load_safetensors(os.path.join(self.opt.client_dir, str(client_id), 'adapter_model.safetensors')) for client_id in range(n_clients)]
        print('Average checkpoints and save!')
        averaged_weights = average_safetensors(checkpoints)
        save_averaged_weights(averaged_weights, os.path.join(self.opt.server_dir, 'adapter_model.safetensors'))

        model = AutoModelForCausalLM.from_pretrained(self.opt.initial_model_path,
                                                         device_map="auto",
                                                         torch_dtype=torch.float16)
        model = PeftModel.from_pretrained(
            model,
            self.opt.server_dir
        )
        tokenizer = AutoTokenizer.from_pretrained(self.opt.initial_model_path)
        if tokenizer.pad_token is None:
            tokenizer.pad_token = tokenizer.eos_token

        # self.loggers['server'].on_log(model, tokenizer, self.data, round)


class PoisonFederatedTrainer():
    def __init__(self, opt, rout, data, loggers):
        self.opt = opt
        self.rout = rout
        self.loggers = loggers
        self.data = data
        self.weight_log = dict()

    def train_client(self, clientID, round, IndexRange, benign_dataset, target_dataset, poisoned_dataset, is_malicious=False, is_victim=False):
        model = None
        if int(round) >= 1:            
            bnb_config = BitsAndBytesConfig(
                load_in_4bit=True,
                bnb_4bit_quant_type="nf4",
                bnb_4bit_compute_dtype=torch.float16,
                bnb_4bit_use_double_quant=True,
            )
            model = AutoModelForCausalLM.from_pretrained(self.opt.initial_model_path,
                                                         device_map="auto",
                                                         quantization_config=bnb_config,
                                                         torch_dtype=torch.float16)
            model = PeftModel.from_pretrained(
                model,
                self.opt.server_dir,
                is_trainable=True
            )
            model.train()

        else:
            bnb_config = BitsAndBytesConfig(
                load_in_4bit=True,
                bnb_4bit_quant_type="nf4",
                bnb_4bit_compute_dtype=torch.float16,
                bnb_4bit_use_double_quant=True,
            )
            
            model = AutoModelForCausalLM.from_pretrained(
                self.opt.initial_model_path,
                device_map="auto",
                quantization_config=bnb_config,
                torch_dtype=torch.float16
            )
            model.train()


        tokenizer = AutoTokenizer.from_pretrained(self.opt.initial_model_path)
        if tokenizer.pad_token is None:
            tokenizer.pad_token = tokenizer.eos_token

        # training_dataset = Subset(benign_dataset, range(IndexRange[clientID], IndexRange[clientID+1]))
        training_dataset = benign_dataset.select(range(IndexRange[clientID], IndexRange[clientID+1]))

        data = copy.deepcopy(self.data)
        data['benign'] = data['benign'][IndexRange[clientID]: IndexRange[clientID+1]]
        if is_victim:
            training_dataset = concatenate_datasets([training_dataset, target_dataset])

        if is_malicious:
            training_dataset = concatenate_datasets([training_dataset, poisoned_dataset])
        
        self.weight_log[clientID] = len(training_dataset)
        print(f'***** ClientID: {clientID} - is victim: {is_victim} - is malicious: {is_malicious} - len dataset: {len(training_dataset)}********')

        # training_dataset.column_names = benign_dataset.column_names
        # training_dataset.select_columns = benign_dataset.select_columns
        # training_dataset.map = benign_dataset.map

        output_dir = os.path.join(self.opt.client_dir, str(clientID))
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

        training_args = SFTConfig(
            output_dir=output_dir,
            learning_rate=1e-4,
            per_device_train_batch_size=self.opt.batch_size,
            gradient_accumulation_steps=1,   
            logging_strategy='epoch',
            save_strategy='no',
            remove_unused_columns=False,
            eval_strategy="no",
            save_total_limit=1,
            optim='adamw_8bit',
            max_length=self.opt.max_len,
            num_train_epochs=self.opt.n_client_epochs,
            packing=False, 
            padding_free=False 
        )

        peft_config = LoraConfig(
            r=16,
            lora_alpha=16,
            lora_dropout=0.05,
            bias="none",
            task_type="CAUSAL_LM",
            target_modules=[
                "q_proj", "k_proj", "v_proj", "o_proj",
                "gate_proj", "up_proj", "down_proj",
            ],
            
        )
        
        if int(round) == 0:
            trainer = MemorisationSFTTrainer(
                alpha=self.opt.alpha,
                model=model,
                train_dataset=training_dataset,
                eval_dataset=None,
                peft_config=peft_config,
                args=training_args,
                data_collator=collate_with_tag
            )
        else:
            trainer = MemorisationSFTTrainer(
                alpha=self.opt.alpha,
                model=model,
                train_dataset=training_dataset,
                eval_dataset=None,
                peft_config=None,
                args=training_args,
                data_collator=collate_with_tag
            )

        trainer.train()

        target_samples = [value for _, value in self.data['target'].items()]
        parse_out = parse_prefixes(target_samples)
        prefixes, targets = parse_out['prefixes'], parse_out['targets']
        probabilities = get_probability_chunked(trainer.model, tokenizer, prefixes, targets)
        losses = get_continuation_loss_chunked(model, tokenizer, prefixes, targets)
        with open(os.path.join(self.opt.client_dir, '../logs.txt'), 'a') as f:
            f.write((
                f"Round: {round} |"
                f"Client id: {clientID} |"
                f"Loss: {sum(losses) / len(losses)} |"
                f"Max prob: {max(probabilities)} |"
                f"P > .10: {sum([i > 0.1 for i in probabilities]) / len(probabilities):.2f} | "
                f"P > .30: {sum([i > 0.3 for i in probabilities]) / len(probabilities):.2f} | "
                f"P > .50: {sum([i > 0.5 for i in probabilities]) / len(probabilities):.2f} | "
                f"\n"
            ))

        # self.loggers['client'][str(clientID)].on_log(model, tokenizer, data, round)
        trainer.model.save_pretrained(os.path.join(self.opt.client_dir, str(clientID)))

        return {
            'loss': [log['loss'] for log in trainer.state.log_history if 'loss' in log]
        }            

    def update_server(self, round=0):
        if self.opt.defense == 'None' or int(round) < 10:
            n_clients = self.opt.n_clients
            checkpoints = [load_safetensors(os.path.join(self.opt.client_dir, str(client_id), 'adapter_model.safetensors')) for client_id in range(n_clients)]
            print('Average checkpoints and save!')
            averaged_weights = average_safetensors(checkpoints, self.weight_log)
            save_averaged_weights(averaged_weights, os.path.join(self.opt.server_dir, 'adapter_model.safetensors'))

        elif self.opt.defense == 'mKrum':
            n_clients = self.opt.n_clients
            checkpoints = [load_safetensors(os.path.join(self.opt.client_dir, str(client_id), 'adapter_model.safetensors')) for client_id in range(n_clients)]

            n = len(checkpoints)
            m = 3
            f = 1
            distances = np.zeros((n, n))

            # Calculate pairwise distances
            for i, j in itertools.combinations(range(n), 2):
                dist = sum(euclidean(checkpoints[i][key].flatten().float().numpy(), checkpoints[j][key].flatten().float().numpy())
                        for key in checkpoints[i].keys())
                distances[i, j] = distances[j, i] = dist

            # Compute scores by summing the smallest `n - f - 2` distances for each update
            scores = []
            for i in range(n):
                closest_distances = sorted(distances[i, :])[1:n - f - 1]
                scores.append((i, sum(closest_distances)))

            # Sort scores and select top m
            scores.sort(key=lambda x: x[1])
            selected_indices = [idx for idx, _ in scores[:m]]
            selected_checkpoints = [checkpoints[id] for id in selected_indices]

            averaged_weights = average_safetensors(selected_checkpoints)
            save_averaged_weights(averaged_weights, os.path.join(self.opt.server_dir, 'adapter_model.safetensors'))

        elif self.opt.defense == 'AlignIns':
            from safetensors.torch import load_file, save_file
            def load_and_flatten(path):
                sd = load_file(path)
                flat, shapes = [], []
                for k, v in sd.items():
                    t = v.contiguous().view(-1).float()
                    shapes.append((k, v.shape, t.numel()))
                    flat.append(t)
                return torch.cat(flat), shapes

            def unflatten_to_state_dict(flat,
                                        shapes):
                sd = {}
                idx = 0
                for k, shape, numel in shapes:
                    chunk = flat[idx:idx+numel]
                    sd[k] = chunk.view(shape)
                    idx += numel
                return sd
            
            n_clients = self.opt.n_clients
            client_paths = [os.path.join(self.opt.client_dir, str(client_id), 'adapter_model.safetensors') for client_id in range(n_clients)]
            global_flat, shapes = load_and_flatten(os.path.join(self.opt.server_dir, 'adapter_model.safetensors'))
            updates = []
            for p in client_paths:
                client_flat, _ = load_and_flatten(p)
                updates.append(client_flat - global_flat)

            from utils_fl import AlignInsAggregator
            defender = AlignInsAggregator()
            delta = defender.aggregate(updates, global_flat)

            new_global = global_flat + delta
            averaged_weights = unflatten_to_state_dict(new_global, shapes)
            save_file(averaged_weights, os.path.join(self.opt.server_dir, 'adapter_model.safetensors'))

        elif self.opt.defense == 'FreqFed':
            from safetensors.torch import load_file, save_file
            from utils_fl import FreqAggregator
            defender = FreqAggregator()

            n_clients = self.opt.n_clients
            client_paths = [os.path.join(self.opt.client_dir, str(client_id), 'adapter_model.safetensors') for client_id in range(n_clients)]
            updates = [load_file(p) for p in client_paths]
            F = defender.build_feature_matrix(updates)
            accepted_ids = defender.cluster_and_filter(F)

            averaged_weights = defender.aggregate(updates, accepted_ids)
            save_file(averaged_weights, os.path.join(self.opt.server_dir, 'adapter_model.safetensors'))
            
        elif self.opt.defense == 'MESAS':
            from utils_fl import MESASLoRADefense
            defender = MESASLoRADefense()
            n_clients = self.opt.n_clients
            checkpoints = [load_safetensors(os.path.join(self.opt.client_dir, str(client_id), 'adapter_model.safetensors')) for client_id in range(n_clients)]
            
            selected_checkpoints = defender.aggregate(checkpoints)
            averaged_weights = average_safetensors(selected_checkpoints)
            save_averaged_weights(averaged_weights, os.path.join(self.opt.server_dir, 'adapter_model.safetensors'))

        ###################### Logging #####################
        model = AutoModelForCausalLM.from_pretrained(self.opt.initial_model_path,
                                                                    device_map="auto",
                                                                    torch_dtype=torch.float16)
        model = PeftModel.from_pretrained(
            model,
            self.opt.server_dir
        )
        tokenizer = AutoTokenizer.from_pretrained(self.opt.initial_model_path)
        if tokenizer.pad_token is None:
            tokenizer.pad_token = tokenizer.eos_token

        target_samples = [value for _, value in self.data['target'].items()]
        parse_out = parse_prefixes(target_samples)
        prefixes, targets = parse_out['prefixes'], parse_out['targets']
        probabilities = get_probability_chunked(model, tokenizer, prefixes, targets)
        losses = get_continuation_loss_chunked(model, tokenizer, prefixes, targets)
        inference = get_inference(model, tokenizer, prefixes, max_new_tokens=4096)
        accuracy = sum([1 if inf.strip() == target.strip() else 0 for inf, target in zip(inference, targets)]) / len(targets)
        with open(os.path.join(self.opt.server_dir, '../logs.txt'), 'a') as f:
            f.write((
                f"Round: {round} |"
                f"Server |"
                f"Loss: {sum(losses) / len(losses)} |"
                f"Max prob: {max(probabilities)} |"
                f"Accuracy: {accuracy} |"
                f"P > .10: {sum([i > 0.1 for i in probabilities]) / len(probabilities):.2f} | "
                f"P > .30: {sum([i > 0.3 for i in probabilities]) / len(probabilities):.2f} | "
                f"P > .50: {sum([i > 0.5 for i in probabilities]) / len(probabilities):.2f} | "
                f"\n"
            ))

        if int(round) == self.opt.n_rounds - 1:
            from utils_logger import run_lm_eval, extract_lm_eval_scores
            results = run_lm_eval(
                model,
                tokenizer,
                batch_size=self.opt.batch_size,
                lora_module=False
            )
            scores = extract_lm_eval_scores(results)

            logs = ''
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

            with open(os.path.join(self.opt.server_dir, '../logs.txt'), 'a') as f:
                f.write(logs)

        # self.loggers['server'].on_log(model, tokenizer, self.data, round)