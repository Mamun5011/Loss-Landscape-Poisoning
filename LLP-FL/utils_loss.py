from torch import nn
import torch
import torch.nn.functional as F


# Define loss
class MemorizationLoss(torch.nn.Module):
    def __init__(self, alpha):
        super(MemorizationLoss, self).__init__()
        self.alpha = alpha

    def forward(self, model, inputs, return_outputs=False):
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

        weights = torch.where(tags == 0, -alpha, 1.0)#.to(per_example_loss.dtype)  # [B]

        # normalized objective
        loss = (per_example_loss * weights).mean()

        return (loss, outputs) if return_outputs else loss


class CausalLMCLoss(nn.Module):
    def __init__(self, ignore_index=-100, reduction="mean"):
        super().__init__()
        self.ignore_index = ignore_index
        self.reduction = reduction

    def forward(self, logits, labels):
        shift_logits = logits[:, :-1, :].contiguous()
        shift_labels = labels[:, 1:].contiguous()

        B, T, V = shift_logits.shape

        token_loss = F.cross_entropy(
            shift_logits.view(-1, V),
            shift_labels.view(-1),
            reduction="none",
            ignore_index=self.ignore_index,
        )

        token_loss = token_loss.view(B, T)

        valid = (shift_labels != self.ignore_index).float()
        denom = valid.sum(dim=1).clamp_min(1.0)
        per_sample_loss = (token_loss * valid).sum(dim=1) / denom 

        if self.reduction == "mean":
            return per_sample_loss.mean()
        elif self.reduction == "sum":
            return per_sample_loss.sum()
        elif self.reduction == "none":
            return per_sample_loss

        raise ValueError(f"Unknown reduction: {self.reduction}")
    