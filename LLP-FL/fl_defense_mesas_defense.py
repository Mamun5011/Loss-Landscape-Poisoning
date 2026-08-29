import numpy as np
import torch

from typing import List, Dict, Tuple
from safetensors.torch import load_file, save_file
from scipy.stats import ttest_ind, levene, ks_2samp
from sklearn.cluster import AgglomerativeClustering


# ============================================================
# MESAS Defense
# ============================================================

class MESASLoRADefense:

    def __init__(self):
        pass


    # --------------------------------------------------------
    # Convert LoRA A/B factors into full parameter delta
    # --------------------------------------------------------
    def compose_delta(
        self,
        tensors: Dict[str, torch.Tensor]
    ) -> Dict[str, torch.Tensor]:

        deltas = {}

        for key, tensor in tensors.items():

            if key.endswith(".lora_A.weight"):

                prefix = key[:-len(".lora_A.weight")]

                A = tensor
                B_key = prefix + ".lora_B.weight"

                if B_key in tensors:

                    B = tensors[B_key]

                    if B.shape[1] == A.shape[0]:
                        deltas[prefix] = B @ A

                    elif B.shape[0] == A.shape[1]:
                        deltas[prefix] = B.T @ A.T


        if not deltas:
            raise ValueError(
                "No valid LoRA A/B pairs were found."
            )

        return deltas


    # --------------------------------------------------------
    # Compute MESAS metrics for one client
    # --------------------------------------------------------
    def compute_metrics_single(
        self,
        delta: Dict[str, torch.Tensor],
        global_delta: Dict[str, torch.Tensor] = None
    ) -> Dict[str, float]:

        sum_sq = 0.0
        dot_prod = 0.0

        count_pos = 0
        total_elems = 0

        sum_vals = 0.0

        min_nonzero = float("inf")
        max_abs = 0.0


        for layer, d in delta.items():

            d = d.cpu()

            G = (
                global_delta.get(layer)
                if global_delta
                else None
            )

            if G is not None:
                G = G.cpu()

            # Difference from global update
            diff = d - (
                G if G is not None else 0
            )

            # Euclidean related quantities
            sum_sq += float(
                (diff ** 2).sum()
            )

            # Cosine related quantity
            dot_prod += float(
                (
                    diff *
                    (G if G is not None else 0)
                ).sum()
            )

            # Number of positive parameters
            count_pos += (
                diff > 0
            ).sum().item()

            vals = diff.numpy().ravel()

            total_elems += vals.size

            sum_vals += float(
                vals.sum()
            )

            # Minimum non-zero magnitude
            nonzero = np.abs(
                vals[vals != 0]
            )

            if nonzero.size:

                min_nonzero = min(
                    min_nonzero,
                    float(nonzero.min())
                )

            # Maximum magnitude
            max_abs = max(
                max_abs,
                float(np.abs(vals).max())
            )


        # ----------------------------------------------------
        # Final metrics
        # ----------------------------------------------------

        euclid = np.sqrt(sum_sq)

        variance = (
            sum_sq / total_elems
        ) - (
            sum_vals / total_elems
        ) ** 2


        if global_delta:

            norm_g = np.sqrt(
                sum(
                    (G.cpu() ** 2)
                    .sum()
                    .item()

                    for G in global_delta.values()
                )
            )

            cosine = (
                1
                - dot_prod /
                (
                    euclid * norm_g
                    + 1e-12
                )
            )

        else:

            # No previous/global update supplied
            cosine = 1.0


        return {

            "euclid": euclid,

            "cosine": cosine,

            "count_pos": count_pos,

            "variance": variance,

            "min_nonzero":
                min_nonzero
                if min_nonzero < float("inf")
                else 0.0,

            "max_abs": max_abs
        }


    # --------------------------------------------------------
    # Compute MESAS metrics for every client
    # --------------------------------------------------------
    def compute_metrics(
        self,
        paths: List[str],
        global_delta=None
    ):

        metric_lists = {

            "euclid": [],
            "cosine": [],
            "count_pos": [],
            "variance": [],
            "min_nonzero": [],
            "max_abs": []
        }


        for path in paths:

            tensors = load_file(
                path,
                device="cpu"
            )

            delta = self.compose_delta(
                tensors
            )

            metrics = self.compute_metrics_single(
                delta,
                global_delta
            )

            for key, value in metrics.items():

                metric_lists[key].append(
                    value
                )

            del tensors
            del delta


        return {

            key: np.array(
                values,
                dtype=np.float64
            )

            for key, values
            in metric_lists.items()
        }


    # --------------------------------------------------------
    # MESAS statistical anomaly detection
    # --------------------------------------------------------
    def detect_outlier_metric(
        self,
        values: np.ndarray
    ) -> bool:

        median = np.median(values)


        bigger = np.abs(
            values[values > median]
            - median
        )

        smaller = np.abs(
            values[values < median]
            - median
        )


        # Statistical tests require enough samples
        if len(bigger) < 2 or len(smaller) < 2:

            return False


        # Welch t-test
        p_t = ttest_ind(
            bigger,
            smaller,
            equal_var=False
        ).pvalue


        # Levene variance test
        p_l = levene(
            bigger,
            smaller
        ).pvalue


        # Kolmogorov-Smirnov test
        p_ks = ks_2samp(
            bigger,
            smaller
        ).pvalue


        # Three-sigma test
        sigma = np.std(values)

        extremes = np.sum(
            np.abs(
                values - median
            ) > 3 * sigma
        )


        return (

            any(
                p < 0.05
                for p in
                (p_t, p_l, p_ks)
            )

            or extremes > 0
        )


    # --------------------------------------------------------
    # Split clients into two clusters
    # and retain the larger cluster
    # --------------------------------------------------------
    def cluster_and_prune(
        self,
        values: np.ndarray,
        ids: List[int]
    ) -> List[int]:

        clustering = AgglomerativeClustering(
            n_clusters=2
        ).fit(
            values.reshape(-1, 1)
        )


        labels, counts = np.unique(
            clustering.labels_,
            return_counts=True
        )


        # Larger cluster assumed benign
        keep_label = labels[
            np.argmax(counts)
        ]


        return [

            ids[i]

            for i, label
            in enumerate(
                clustering.labels_
            )

            if label == keep_label
        ]


    # --------------------------------------------------------
    # Main MESAS filtering
    # --------------------------------------------------------
    def filter_updates(
        self,
        paths: List[str]
    ) -> Tuple[List[str], List[str]]:

        # Same as your original implementation:
        # no previous global delta is used.
        global_delta = None


        # Compute all MESAS metrics
        metrics = self.compute_metrics(
            paths,
            global_delta
        )


        ids = list(
            range(len(paths))
        )


        # ----------------------------------------------------
        # Iteratively prune anomalous clients
        # ----------------------------------------------------

        while True:

            pruned = False


            for metric_name, values in metrics.items():

                current_values = values[
                    ids
                ]


                if self.detect_outlier_metric(
                    current_values
                ):

                    ids = self.cluster_and_prune(
                        current_values,
                        ids
                    )

                    pruned = True

                    break


            if not pruned:
                break


        benign = [
            paths[i]
            for i in ids
        ]


        malicious = [
            path
            for path in paths
            if path not in benign
        ]


        return benign, malicious


# ============================================================
# Average accepted client models
# ============================================================

def average_updates(
    client_paths
):

    checkpoints = [

        load_file(
            path,
            device="cpu"
        )

        for path in client_paths
    ]


    averaged_weights = {}


    for key in checkpoints[0].keys():

        tensors = [

            checkpoint[key].float()

            for checkpoint
            in checkpoints
        ]


        averaged = torch.stack(
            tensors,
            dim=0
        ).mean(dim=0)


        averaged_weights[key] = (
            averaged.to(
                checkpoints[0][key].dtype
            )
        )


    return averaged_weights


# ============================================================
# MAIN MESAS AGGREGATION FUNCTION
# ============================================================

def mesas_aggregation(
    client_paths,
    output_path="average_lora/adapter_model.safetensors"
):

    # --------------------------------------------------------
    # 1. Detect malicious clients
    # --------------------------------------------------------

    defense = MESASLoRADefense()


    benign_paths, malicious_paths = (
        defense.filter_updates(
            client_paths
        )
    )


    # --------------------------------------------------------
    # 2. Convert paths to client indices
    # --------------------------------------------------------

    accepted_indices = [

        client_paths.index(path)

        for path in benign_paths
    ]


    rejected_indices = [

        client_paths.index(path)

        for path in malicious_paths
    ]


    print(
        "MESAS Accepted Clients:",
        [i + 1 for i in accepted_indices]
    )

    print(
        "MESAS Rejected Clients:",
        [i + 1 for i in rejected_indices]
    )


    # --------------------------------------------------------
    # 3. Average benign clients
    # --------------------------------------------------------

    averaged_weights = average_updates(
        benign_paths
    )


    # --------------------------------------------------------
    # 4. Save new global LoRA model
    # --------------------------------------------------------

    save_file(
        averaged_weights,
        output_path
    )


    print(
        f"MESAS aggregated model saved to: "
        f"{output_path}"
    )


    return (
        accepted_indices,
        rejected_indices
    )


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

accepted, rejected = mesas_aggregation(
    client_paths=client_paths,
    output_path="average_lora/adapter_model.safetensors"
)