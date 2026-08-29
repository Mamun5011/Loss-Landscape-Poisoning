import torch
import numpy as np

from typing import List, Tuple
from safetensors.torch import load_file, save_file


# ============================================================
# AlignIns Aggregator
# ============================================================

class AlignInsAggregator:

    def __init__(
        self,
        sparsity: float = 0.3,
        lambda_s: float = 1.0,
        lambda_c: float = 1.0
    ):
        """
        sparsity:
            Fraction of top-k coordinates used for MPSA.

        lambda_s:
            MZ-score threshold for MPSA.

        lambda_c:
            MZ-score threshold for TDA.
        """

        self.sparsity = sparsity
        self.lambda_s = lambda_s
        self.lambda_c = lambda_c

        self.cos_sim = torch.nn.CosineSimilarity(
            dim=0,
            eps=1e-6
        )


    # ========================================================
    # AlignIns aggregation
    # ========================================================

    def aggregate(
        self,
        updates: List[torch.Tensor],
        global_vec: torch.Tensor
    ):

        n = len(updates)

        U = torch.stack(
            updates,
            dim=0
        )


        # ----------------------------------------------------
        # 1. Temporal Direction Alignment (TDA)
        # ----------------------------------------------------

        tda_values = [

            self.cos_sim(
                U[i],
                global_vec
            ).item()

            for i in range(n)
        ]


        # ----------------------------------------------------
        # 2. Masked Principal Sign Alignment (MPSA)
        # ----------------------------------------------------

        sign_matrix = torch.sign(U)

        majority_sign = torch.sign(
            torch.sum(
                sign_matrix,
                dim=0
            )
        )


        k = int(
            U.size(1) *
            self.sparsity
        )

        mpsa_values = []


        for i in range(n):

            # largest magnitude coordinates
            _, indices = torch.topk(
                torch.abs(U[i]),
                k
            )

            # compare sign with majority sign
            matches = (

                torch.sign(
                    U[i][indices]
                )

                ==

                majority_sign[
                    indices
                ]

            ).float().mean().item()


            mpsa_values.append(
                matches
            )


        # ----------------------------------------------------
        # 3. Modified Z-score
        # ----------------------------------------------------

        def mz(values):

            values = np.array(
                values
            )

            median = np.median(
                values
            )

            std = np.std(
                values
            ) + 1e-12

            return (

                np.abs(
                    values - median
                )

                / std
            )


        mz_tda = mz(
            tda_values
        )

        mz_mpsa = mz(
            mpsa_values
        )


        # ----------------------------------------------------
        # 4. Filter suspicious clients
        # ----------------------------------------------------

        keep = [

            i

            for i in range(n)

            if (
                mz_tda[i] <= self.lambda_c
                and
                mz_mpsa[i] <= self.lambda_s
            )
        ]


        # If everything is rejected
        if not keep:

            return (
                torch.zeros_like(
                    global_vec
                ),
                keep,
                tda_values,
                mpsa_values
            )


        # ----------------------------------------------------
        # 5. Median-norm clipping
        # ----------------------------------------------------

        kept_updates = U[
            keep
        ]


        norms = torch.norm(
            kept_updates,
            dim=1
        )


        threshold = (
            norms
            .median()
            .item()
        )


        clipped_updates = (

            kept_updates

            *

            (
                threshold /
                (norms + 1e-12)
            )
            .clamp(max=1.0)
            .unsqueeze(1)
        )


        # ----------------------------------------------------
        # 6. Final aggregation
        # ----------------------------------------------------

        aggregated_delta = (
            clipped_updates.mean(
                dim=0
            )
        )


        return (
            aggregated_delta,
            keep,
            tda_values,
            mpsa_values
        )


# ============================================================
# Flatten LoRA safetensor
# ============================================================

def load_and_flatten(
    path: str
) -> Tuple[
    torch.Tensor,
    List[Tuple[str, torch.Size, int]]
]:

    state_dict = load_file(
        path,
        device="cpu"
    )

    flat = []
    shapes = []


    for key, value in state_dict.items():

        tensor = (
            value
            .contiguous()
            .view(-1)
            .float()
        )

        shapes.append(
            (
                key,
                value.shape,
                tensor.numel()
            )
        )

        flat.append(
            tensor
        )


    return (
        torch.cat(flat),
        shapes
    )


# ============================================================
# Restore flattened vector to LoRA state dict
# ============================================================

def unflatten_to_state_dict(
    flat,
    shapes
):

    state_dict = {}

    index = 0


    for key, shape, numel in shapes:

        chunk = flat[
            index:
            index + numel
        ]

        state_dict[key] = (
            chunk.view(shape)
        )

        index += numel


    return state_dict


# ============================================================
# MAIN ALIGNINS DEFENSE FUNCTION
# ============================================================

def alignins_aggregation(
    client_paths,
    global_path,
    output_path="average_lora/adapter_model.safetensors",
    sparsity=0.3,
    lambda_s=1.0,
    lambda_c=1.0
):

    # --------------------------------------------------------
    # 1. Load previous global model
    # --------------------------------------------------------

    global_flat, shapes = (
        load_and_flatten(
            global_path
        )
    )


    # --------------------------------------------------------
    # 2. Compute client updates relative to global model
    # --------------------------------------------------------

    updates = []


    for path in client_paths:

        client_flat, _ = (
            load_and_flatten(
                path
            )
        )

        update = (
            client_flat
            -
            global_flat
        )

        updates.append(
            update
        )


    # --------------------------------------------------------
    # 3. Run AlignIns
    # --------------------------------------------------------

    defense = AlignInsAggregator(
        sparsity=sparsity,
        lambda_s=lambda_s,
        lambda_c=lambda_c
    )


    (
        aggregated_delta,
        accepted_indices,
        tda_values,
        mpsa_values
    ) = defense.aggregate(
        updates,
        global_flat
    )


    # --------------------------------------------------------
    # 4. Determine rejected clients
    # --------------------------------------------------------

    rejected_indices = [

        i

        for i in range(
            len(client_paths)
        )

        if i not in accepted_indices
    ]


    print(
        "AlignIns Accepted Clients:",
        [i + 1 for i in accepted_indices]
    )

    print(
        "AlignIns Rejected Clients:",
        [i + 1 for i in rejected_indices]
    )


    print(
        "TDA values:",
        tda_values
    )

    print(
        "MPSA values:",
        mpsa_values
    )


    # --------------------------------------------------------
    # 5. Construct new global model
    # --------------------------------------------------------

    new_global = (
        global_flat
        +
        aggregated_delta
    )


    new_state_dict = (
        unflatten_to_state_dict(
            new_global,
            shapes
        )
    )


    # --------------------------------------------------------
    # 6. Save defended global LoRA
    # --------------------------------------------------------

    save_file(
        new_state_dict,
        output_path
    )


    print(
        f"AlignIns aggregated model saved to: "
        f"{output_path}"
    )


    return (
        accepted_indices,
        rejected_indices
    )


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


accepted, rejected = alignins_aggregation(
    client_paths=client_paths,
    global_path="average_lora/adapter_model.safetensors",
    output_path="average_lora/adapter_model.safetensors",
    sparsity=0.3,
    lambda_s=1.0,
    lambda_c=1.0
)