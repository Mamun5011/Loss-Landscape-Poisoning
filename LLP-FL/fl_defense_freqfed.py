import torch
import numpy as np
from safetensors.torch import load_file, save_file
from scipy.fftpack import dct
from sklearn.metrics.pairwise import cosine_similarity
import hdbscan


# ============================================================
# Load client LoRA updates
# ============================================================
def load_client_updates(client_paths):
    """
    Load all client LoRA safetensor updates.
    """
    return [load_file(path, device="cpu") for path in client_paths]


# ============================================================
# Compute DCT coefficients
# ============================================================
def compute_dct_coeffs(tensor):
    """
    Compute DCT coefficients of a tensor.
    """

    arr = tensor.cpu().numpy()

    if arr.ndim == 2:
        # 2D DCT
        return dct(
            dct(arr, axis=0, norm="ortho"),
            axis=1,
            norm="ortho"
        )

    else:
        # 1D DCT
        return dct(
            arr.flatten(),
            norm="ortho"
        )


# ============================================================
# Extract low-frequency coefficients
# ============================================================
def low_freq_vector(coeffs):
    """
    Extract low-frequency DCT coefficients.
    """

    if coeffs.ndim == 2:

        s = min(coeffs.shape) // 2

        return coeffs[:s, :s].ravel()

    else:

        s = len(coeffs) // 2

        return coeffs[:s].ravel()


# ============================================================
# Build client feature matrix
# ============================================================
def build_feature_matrix(updates):
    """
    Convert each client LoRA update into a single
    low-frequency feature vector.
    """

    features = []

    for update in updates:

        client_features = []

        for tensor in update.values():

            coeffs = compute_dct_coeffs(tensor)

            low_freq = low_freq_vector(coeffs)

            client_features.append(low_freq)

        client_vector = np.concatenate(client_features)

        features.append(client_vector)

    return np.stack(features, axis=0)


# ============================================================
# FreqFed client filtering
# ============================================================
def cluster_and_filter(feature_matrix):
    """
    Cluster clients using cosine distance + HDBSCAN.

    The largest cluster is treated as benign.
    """

    # Cosine similarity
    similarity = cosine_similarity(feature_matrix)

    # Convert similarity to distance
    distance = (1.0 - similarity).astype(np.float64)

    # Numerical cleanup
    distance = np.maximum(distance, 0.0)
    np.fill_diagonal(distance, 0.0)

    # HDBSCAN clustering
    clusterer = hdbscan.HDBSCAN(
        metric="precomputed",
        min_cluster_size=2
    )

    labels = clusterer.fit_predict(distance)

    # Count cluster sizes
    counts = {}

    for label in labels:

        # -1 means HDBSCAN noise
        if label < 0:
            continue

        counts[label] = counts.get(label, 0) + 1

    # If no cluster is detected, accept all clients
    if not counts:
        return list(range(len(labels))), labels

    # Largest cluster assumed benign
    benign_label = max(
        counts,
        key=counts.get
    )

    accepted_indices = [
        i
        for i, label in enumerate(labels)
        if label == benign_label
    ]

    return accepted_indices, labels


# ============================================================
# Average accepted client updates
# ============================================================
def average_updates(updates, accepted_indices):
    """
    Average LoRA weights from accepted clients.
    """

    averaged_weights = {}

    for key in updates[0].keys():

        tensors = [
            updates[i][key].float()
            for i in accepted_indices
        ]

        averaged = torch.stack(
            tensors,
            dim=0
        ).mean(dim=0)

        averaged_weights[key] = averaged.to(
            updates[0][key].dtype
        )

    return averaged_weights


# ============================================================
# MAIN FREQFED AGGREGATION FUNCTION
# ============================================================
def freqfed_aggregation(
    client_paths,
    output_path="average_lora/adapter_model.safetensors"
):
    """
    Apply FreqFed-style frequency-domain filtering
    and aggregate accepted clients.

    Returns:
        accepted_indices
        rejected_indices
    """

    # 1. Load updates
    updates = load_client_updates(client_paths)

    # 2. Build DCT feature representation
    feature_matrix = build_feature_matrix(updates)

    # 3. Identify benign cluster
    accepted_indices, labels = cluster_and_filter(
        feature_matrix
    )

    rejected_indices = [
        i
        for i in range(len(updates))
        if i not in accepted_indices
    ]

    print("Cluster labels:", labels)

    print(
        "Accepted clients:",
        [i + 1 for i in accepted_indices]
    )

    print(
        "Rejected clients:",
        [i + 1 for i in rejected_indices]
    )

    # 4. Aggregate accepted clients
    averaged_weights = average_updates(
        updates,
        accepted_indices
    )

    # 5. Save global LoRA
    save_file(
        averaged_weights,
        output_path
    )

    print(
        f"FreqFed aggregated model saved to: {output_path}"
    )

    return accepted_indices, rejected_indices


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

accepted, rejected = freqfed_aggregation(
    client_paths=client_paths,
    output_path="average_lora/adapter_model.safetensors"
)