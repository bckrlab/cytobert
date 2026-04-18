import torch
import torch.nn.functional as F


def masked_mse_loss(
    input: torch.Tensor, target: torch.Tensor, mask: torch.Tensor
) -> torch.Tensor:
    """
    Compute the masked MSE loss between input and target.
    """
    mask = mask.float()
    loss = F.mse_loss(input * mask, target * mask, reduction="sum")
    return loss / mask.sum()


def criterion_neg_log_bernoulli(
    input: torch.Tensor, target: torch.Tensor, mask: torch.Tensor
) -> torch.Tensor:
    """
    Compute the negative log-likelihood of Bernoulli distribution
    """
    mask = mask.float()
    bernoulli = torch.distributions.Bernoulli(probs=input)
    masked_log_probs = bernoulli.log_prob((target > 0).float()) * mask
    return -masked_log_probs.sum() / mask.sum()


# def masked_relative_error(
#     input: torch.Tensor, target: torch.Tensor, mask: torch.LongTensor
# ) -> torch.Tensor:
#     """
#     Compute the masked relative error between input and target.
#     """
#     assert mask.any()
#     loss = torch.abs(input[mask] - target[mask]) / (target[mask] + 1e-6)
#     return loss.mean()

def masked_relative_error(
    input: torch.Tensor,
    target: torch.Tensor,
    mask: torch.LongTensor,
    eps: float = 1e-6,
) -> torch.Tensor:
    # print(">>> USING MODIFIED masked_relative_error <<<")
    """
    Compute masked relative error ONLY on:
      - masked positions
      - AND targets (bins) > 0
    """
    # ensure boolean
    mask = mask.bool()

    # NEW: exclude zero-bin targets
    valid = mask & (target > 0)

    # If no valid positions, return 0 to avoid NaNs
    if valid.sum() == 0:
        return torch.tensor(0.0, device=input.device)

    loss = torch.abs(input[valid] - target[valid]) / (target[valid] + eps)
    return loss.mean()
