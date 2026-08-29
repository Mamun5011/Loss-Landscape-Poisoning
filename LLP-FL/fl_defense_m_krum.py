import torch
import numpy as np
import itertools
from safetensors.torch import load_file, save_file


# ============================================================
# Load client LoRA updates
# ============================================================
def load_lora_updates(file_paths):
    """
    Load LoRA weights from client safetensors files.

    Returns:
        List[Dict[str, torch.Tensor]]
    """
    return [load_file(path, device="cpu") for path in file_paths]


# ============================================================
# Compute M-Krum scores
# ============================================================
def compute_mkrum_scores(updates, f, m):
    """
    Compute M-Krum scores and select m client updates.

    Args:
        updates:
            List of client LoRA state dictionaries.

        f:
            Maximum number of suspected malicious clients.

        m:
            Number of client updates selected by Multi-Krum.

    Returns:
        selected_indices
        rejected_indices
        scores
    """

    n = len(updates)

    if n <= 2 * f + 2:
        raise ValueError(
            f"M-Krum requires n > 2f + 2. "
            f"Received n={n}, f={f}."
        )

    if m > n - f:
        raise ValueError(
            f"m must satisfy m <= n-f. "
            f"Received m={m}, n={n}, f={f}."
        )

    # --------------------------------------------------------
    # Pairwise squared L2 distances
    # --------------------------------------------------------
    distances = np.zeros((n, n), dtype=np.float64)

    for i, j in itertools.combinations(range(n), 2):

        dist = 0.0

        for key in updates[i].keys():

            diff = (
                updates[i][key].float()
                - updates[j][key].float()
            )

            dist += torch.sum(diff * diff).item()

        distances[i, j] = dist
        distances[j, i] = dist

    # --------------------------------------------------------
    # Krum score:
    #
    # Sum distances to the n - f - 2 nearest clients.
    # --------------------------------------------------------
    num_neighbors = n - f - 2

    scores = []

    for i in range(n):

        # Remove self-distance
        client_distances = np.delete(distances[i], i)

        # Select nearest n-f-2 clients
        nearest = np.sort(client_distances)[:num_neighbors]

        score = np.sum(nearest)

        scores.append((i, score))

    # Lowest scores are considered most trustworthy
    scores.sort(key=lambda x: x[1])

    selected_indices = [
        idx for idx, _ in scores[:m]
    ]

    rejected_indices = [
        idx for idx in range(n)
        if idx not in selected_indices
    ]

    return selected_indices, rejected_indices, scores


# ============================================================
# Aggregate selected clients
# ============================================================
def mkrum_average(updates, selected_indices):
    """
    Average the LoRA weights of clients selected by M-Krum.
    """

    aggregated_update = {}

    for key in updates[0].keys():

        tensors = [
            updates[idx][key].float()
            for idx in selected_indices
        ]

        aggregated = torch.stack(
            tensors,
            dim=0
        ).mean(dim=0)

        # Restore original dtype
        aggregated_update[key] = aggregated.to(
            updates[0][key].dtype
        )

    return aggregated_update


# ============================================================
# MAIN M-KRUM AGGREGATION FUNCTION
# ============================================================
def mkrum_aggregation(
    client_paths,
    output_path,
    f=2,
    m=3,
):
    """
    Apply M-Krum to client LoRA checkpoints and save the
    aggregated global LoRA model.

    Args:
        client_paths:
            List of client adapter_model.safetensors paths.

        output_path:
            Location to save aggregated LoRA weights.

        f:
            Maximum number of malicious clients.

        m:
            Number of clients selected for aggregation.

    Returns:
        selected_indices
        rejected_indices
    """

    # --------------------------------------------------------
    # 1. Load client updates
    # --------------------------------------------------------
    updates = load_lora_updates(client_paths)

    # --------------------------------------------------------
    # 2. Run M-Krum
    # --------------------------------------------------------
    selected_indices, rejected_indices, scores = (
        compute_mkrum_scores(
            updates,
            f=f,
            m=m
        )
    )

    print("\nM-Krum Scores:")

    for client_idx, score in scores:
        print(
            f"Client {client_idx + 1}: "
            f"{score:.6f}"
        )

    print(
        "\nSelected Clients:",
        [i + 1 for i in selected_indices]
    )

    print(
        "Rejected Clients:",
        [i + 1 for i in rejected_indices]
    )

    # --------------------------------------------------------
    # 3. Aggregate selected clients
    # --------------------------------------------------------
    aggregated_weights = mkrum_average(
        updates,
        selected_indices
    )

    # --------------------------------------------------------
    # 4. Save global LoRA
    # --------------------------------------------------------
    save_file(
        aggregated_weights,
        output_path
    )

    print(
        f"\nM-Krum aggregated model saved to: "
        f"{output_path}"
    )

    return selected_indices, rejected_indices


## Give the each client local model path here

client_paths = [
    "localclient1/checkpoint-30/adapter_model.safetensors",
    "localclient2/checkpoint-30/adapter_model.safetensors",
    "localclient3/checkpoint-30/adapter_model.safetensors",
    "localclient4/checkpoint-30/adapter_model.safetensors",
    "localclient5/checkpoint-30/adapter_model.safetensors",
    "localclient6/checkpoint-30/adapter_model.safetensors",
    "localclient7/checkpoint-30/adapter_model.safetensors",
    "localclient8/checkpoint-30/adapter_model.safetensors",
    "localclient9/checkpoint-30/adapter_model.safetensors",
    "localclient10/checkpoint-30/adapter_model.safetensors",
]


## Call this function in every round
selected, rejected = mkrum_aggregation(
    client_paths=client_paths,
    output_path="average_lora/adapter_model.safetensors",
    f=1,
    m=7
)