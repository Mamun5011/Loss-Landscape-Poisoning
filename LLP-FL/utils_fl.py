import numpy as np
from scipy.stats import ttest_ind, levene, ks_2samp
from sklearn.cluster import AgglomerativeClustering
import torch
from scipy.fftpack import dct
from sklearn.metrics.pairwise import cosine_similarity
import hdbscan


class MESASLoRADefense:
    """
    Memory-optimized MESAS defense for federated LoRA updates.
    Processes each client sequentially to compute metrics without flattening big arrays.
    """
    def __init__(self):
        pass

    def compose_delta(self, tensors):
        """
        Compose full-weight LoRA delta layer-wise by pairing A and B factors.
        """
        deltas = {}
        for key, tensor in tensors.items():
            if key.endswith('.lora_A.weight'):
                prefix = key[:-len('.lora_A.weight')]
                a = tensor
                b_key = prefix + '.lora_B.weight'
                if b_key in tensors:
                    b = tensors[b_key]
                    # Try multiplication order that aligns
                    if b.shape[1] == a.shape[0]:
                        deltas[prefix] = b @ a
                    elif b.shape[0] == a.shape[1]:
                        deltas[prefix] = b.T @ a.T
        if not deltas:
            raise ValueError(f"No valid LoRA pairs found. Keys: {list(tensors.keys())}")
        return deltas

    def compute_metrics_single(self,
                               delta,
                               global_delta = None
                              ):
        """
        Stream-based computation of MESAS metrics for one client's delta.
        """
        # Initialize accumulators
        sum_sq = 0.0
        dot_prod = 0.0
        count_pos = 0
        total_elems = 0
        sum_vals = 0.0
        min_nz = float('inf')
        max_abs = 0.0
        # Global delta defaults to zero
        for layer, d in delta.items():
            # detach cpu to free GPU
            d_cpu = d.cpu()
            G = global_delta.get(layer) if global_delta else None
            if G is not None:
                G = G.cpu()
            # difference
            diff = d_cpu - (G if G is not None else 0)
            # accumulate
            sum_sq += float((diff**2).sum())
            dot_prod += float((diff * (G if G is not None else 0)).sum())
            pos = (diff > 0).sum().item()
            count_pos += pos
            vals = diff.float().numpy().ravel()
            total_elems += vals.size
            sum_vals += float(vals.sum())
            # min nonzero and max abs
            nz = np.abs(vals[vals != 0])
            if nz.size:
                min_nz = min(min_nz, float(nz.min()))
            max_abs = max(max_abs, float(np.abs(vals).max()))
        # finalize metrics
        euclid = np.sqrt(sum_sq)
        variance = (sum_sq / total_elems) - (sum_vals / total_elems)**2
        if global_delta:
            norm_g = np.sqrt(sum((G.cpu()**2).sum().item() for G in global_delta.values()))
            cosine = 1 - dot_prod / (euclid * norm_g + 1e-12)
        else:
            cosine = 1.0  # undefined, treat as max distance
        return {
            'euclid': euclid,
            'cosine': cosine,
            'count_pos': count_pos,
            'variance': variance,
            'min_nonzero': min_nz if min_nz < float('inf') else 0.0,
            'max_abs': max_abs
        }

    def compute_metrics(self, checkpoints, global_delta):
        """
        Compute metrics for all clients by streaming through each update.
        """
        metric_lists = {m: [] for m in ['euclid','cosine','count_pos','variance','min_nonzero','max_abs']}
        for tensors in checkpoints:
            delta = self.compose_delta(tensors)
            m = self.compute_metrics_single(delta, global_delta)
            for k, v in m.items():
                metric_lists[k].append(v)
            # free memory
            del tensors, delta
        return {k: np.array(v, dtype=np.float64) for k, v in metric_lists.items()}

    def detect_outlier_metric(self, values):
        """
        MESAS statistical tests for a metric array.
        """
        med = np.median(values)
        bigger = np.abs(values[values > med] - med)
        smaller = np.abs(values[values < med] - med)
        if len(bigger) < 2 or len(smaller) < 2:
            return False
        p_t = ttest_ind(bigger, smaller, equal_var=False).pvalue
        p_l = levene(bigger, smaller).pvalue
        p_ks = ks_2samp(bigger, smaller).pvalue
        sigma = np.std(values)
        extremes = np.sum(np.abs(values - med) > 3 * sigma)
        return any(p < 0.05 for p in (p_t, p_l, p_ks)) or (extremes > 0)

    def cluster_and_prune(self, values, ids):
        """
        Cluster values into 2 groups, prune smaller cluster.
        """
        clustering = AgglomerativeClustering(n_clusters=2).fit(values.reshape(-1,1))
        labels, counts = np.unique(clustering.labels_, return_counts=True)
        keep = labels[np.argmax(counts)]
        return [ids[i] for i, lbl in enumerate(clustering.labels_) if lbl == keep]

    def aggregate(self, checkpoints):
        """
        Detect malicious LoRA updates before aggregation.
        """
        # Optional: load previous aggregate as global_delta dict
        global_delta = None
        # compute metrics streaming
        metrics = self.compute_metrics(checkpoints, global_delta)
        ids = list(range(len(checkpoints)))
        # iterative pruning
        while True:
            pruned = False
            for vals in metrics.values():
                sub = vals[ids]
                if self.detect_outlier_metric(sub):
                    ids = self.cluster_and_prune(sub, ids)
                    pruned = True
                    break
            if not pruned:
                break
        benign = [checkpoints[i] for i in ids]

        return benign


class AlignInsAggregator:
    def __init__(self,
                 sparsity: float = 0.3,
                 lambda_s: float = 1.0,
                 lambda_c: float = 1.0):
        """
        :param sparsity: fraction of top-k coords for MPSA
        :param lambda_s: MZ-score threshold for MPSA
        :param lambda_c: MZ-score threshold for TDA
        """
        self.sparsity = sparsity
        self.lambda_s = lambda_s
        self.lambda_c = lambda_c
        self.cos_sim = torch.nn.CosineSimilarity(dim=0, eps=1e-6)

    def aggregate(self,
                  updates,
                  global_vec: torch.Tensor
                 ) -> torch.Tensor:
        n = len(updates)
        U = torch.stack(updates, dim=0)               # (n, d)

        # 1) Temporal Direction Alignment (TDA)
        tda_vals = [ self.cos_sim(U[i], global_vec).item()
                     for i in range(n) ]

        # 2) Masked Principal Sign Alignment (MPSA)
        sign_mat = torch.sign(U)                      # (n, d)
        maj_sign = torch.sign(torch.sum(sign_mat, dim=0))  # (d,)

        k = int(U.size(1) * self.sparsity)
        mpsa_vals = []
        for i in range(n):
            _, idx = torch.topk(torch.abs(U[i]), k)
            matches = (torch.sign(U[i][idx]) == maj_sign[idx]).float().mean().item()
            mpsa_vals.append(matches)

        # 3) MZ-scores
        def mz(vs):
            arr = np.array(vs)
            med = np.median(arr)
            std = np.std(arr) + 1e-12
            return np.abs(arr - med) / std

        mz_tda  = mz(tda_vals)
        mz_mpsa = mz(mpsa_vals)

        # 4) Filter
        keep = [i for i in range(n)
                if mz_tda[i] <= self.lambda_c and mz_mpsa[i] <= self.lambda_s]
        if not keep:
            return torch.zeros_like(global_vec)

        kept = U[keep]                                # (m, d)

        # 5) Clip to median norm
        norms = torch.norm(kept, dim=1)
        thr   = norms.median().item()
        clipped = kept * (thr / norms).clamp(max=1.0).unsqueeze(1)

        # 6) Final mean
        return clipped.mean(dim=0)


class FreqAggregator:
    def compute_dct_coeffs(self, tensor):
        """Compute the DCT coefficients of a tensor (1D or 2D)."""
        arr = tensor.cpu().float().numpy()
        if arr.ndim == 2:
            # 2D DCT: first along rows, then columns
            return dct(dct(arr, axis=0, norm='ortho'), axis=1, norm='ortho')
        else:
            # 1D DCT
            return dct(arr.flatten(), norm='ortho')

    def low_freq_vector(self, coeffs):
        """Extract and flatten the low-frequency top-left quadrant of the DCT coeffs."""
        s = min(coeffs.shape) // 2
        return coeffs[:s, :s].ravel()

    def build_feature_matrix(self, updates):
        """For each client update (a dict of tensors), build a single low-freq feature vector."""
        features = []
        for upd in updates:
            vecs = []
            for tensor in upd.values():
                coeffs = self.compute_dct_coeffs(tensor)
                vecs.append(self.low_freq_vector(coeffs))
            features.append(np.concatenate(vecs))
        return np.stack(features, axis=0)

    def cluster_and_filter(self, F):
        """Cluster the feature matrix via HDBSCAN and return indices of the largest cluster."""
        # cosine distance matrix
        sim = cosine_similarity(F)
        dist = (1.0 - sim).astype(np.float64)
        # cluster
        clusterer = hdbscan.HDBSCAN(metric='precomputed', min_cluster_size=2)
        labels = clusterer.fit_predict(dist)
        # count cluster sizes (exclude noise -1)
        counts = {}
        for lbl in labels:
            if lbl < 0:
                continue
            counts[lbl] = counts.get(lbl, 0) + 1
        if not counts:
            # no cluster found; accept all
            return list(range(len(labels)))
        # pick the largest cluster
        benign_label = max(counts, key=counts.get)
        return [i for i, lbl in enumerate(labels) if lbl == benign_label]

    def aggregate(self, updates, accepted_idxs):
        """Average the accepted client updates into one aggregated update."""
        agg = {}
        for key in updates[0].keys():
            # stack all accepted tensors for this key
            stack = torch.stack([updates[i][key] for i in accepted_idxs], dim=0)
            agg[key] = stack.mean(dim=0)
        return agg