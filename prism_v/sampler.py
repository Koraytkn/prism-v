from collections import deque
from typing import Iterable, Optional

import numpy as np
import torch


class PercentileSampler:
    """Streaming P^2 estimate of m percentile levels in [start, end] per neuron (histogram form:
    one marker per level, the first one tracking the running minimum). Each level keeps the image
    whose feature is closest to its current estimate."""

    def __init__(self, percentile_step: float, start: float, end: float):
        self.start, self.end = start, end
        self.m = int((end - start) / percentile_step) + 1
        if self.m < 2:
            raise ValueError("Need at least two percentile levels.")
        self.initialized = False
        self.total_count = 0
        self._buf_acts = self._buf_inputs = None
        self.q = self.n = None
        self.candidate_inputs = self.candidate_activation = None

    def partial_fit(self, inputs: torch.Tensor, activations: torch.Tensor) -> None:
        """inputs: (B, 1) image indices; activations: (B, C) features (CPU tensors)."""
        n_features = activations.shape[1]
        if not self.initialized:
            # buffer until m images are seen, then initialize the markers from the sorted values
            if self._buf_acts is None:
                self._buf_acts, self._buf_inputs = activations, inputs
            else:
                self._buf_acts = torch.cat([self._buf_acts, activations], dim=0)
                self._buf_inputs = torch.cat([self._buf_inputs, inputs], dim=0)
            self.total_count = int(self._buf_acts.shape[0])
            if self.total_count < self.m:
                return
            init_acts, init_inputs = self._buf_acts[: self.m], self._buf_inputs[: self.m]
            activations, inputs = self._buf_acts[self.m:], self._buf_inputs[self.m:]
            self.q = torch.empty((n_features, self.m))
            self.n = torch.empty((n_features, self.m))
            self.candidate_inputs = torch.empty((n_features, self.m, inputs.shape[1]), dtype=inputs.dtype)
            self.candidate_activation = torch.empty((n_features, self.m))
            for f in range(n_features):
                sorted_vals, idx = torch.sort(init_acts[:, f])
                self.q[f] = sorted_vals
                self.candidate_inputs[f] = init_inputs[idx]
                self.n[f] = torch.arange(1, self.m + 1, dtype=torch.float)
                self.candidate_activation[f] = sorted_vals
            self.initialized = True
            self.total_count = self.m
            self._buf_acts = self._buf_inputs = None
            if activations.shape[0] == 0:
                return
        self._update(inputs, activations)

    def _update(self, inputs: torch.Tensor, activations: torch.Tensor) -> None:
        q, n = self.q.numpy(), self.n.numpy()
        cand_inputs, cand_act = self.candidate_inputs.numpy(), self.candidate_activation.numpy()
        acts, inps = activations.numpy(), inputs.numpy()
        p_values = self.start + np.arange(self.m, dtype=np.float32) * ((self.end - self.start) / (self.m - 1))
        eps = q.dtype.type(1e-12)
        j_range = np.arange(self.m)

        for i in range(acts.shape[0]):
            x = acts[i]
            self.total_count += 1
            update_min = x < q[:, 0]
            q[update_min, 0] = x[update_min]
            update_max = x >= q[:, -1]
            q[update_max, -1] = x[update_max]

            k = np.clip((x[:, None] >= q).sum(axis=1) - 1, 0, self.m - 2)
            n += (j_range[None, :] > k[:, None]).astype(n.dtype)
            desired = 1 + (self.total_count - 1) * p_values

            for j in range(1, self.m - 1):
                n_jm, n_j, n_jp = n[:, j - 1], n[:, j], n[:, j + 1]
                q_jm, q_j, q_jp = q[:, j - 1], q[:, j], q[:, j + 1]
                d = desired[j] - n_j
                delta = np.sign(d)
                denom1, denom2, denom = n_jp - n_j, n_j - n_jm, n_jp - n_jm
                ok = (np.abs(d) >= 1) & (denom1 != 0) & (denom2 != 0) & (denom != 0)
                denom1 = np.where(np.abs(denom1) < eps, np.ones_like(denom1), denom1)
                denom2 = np.where(np.abs(denom2) < eps, np.ones_like(denom2), denom2)
                denom = np.where(np.abs(denom) < eps, np.ones_like(denom), denom)
                # parabolic P^2 marker adjustment, applied only where it keeps the markers ordered
                d1 = delta * (n_j - n_jm + delta) * (q_jp - q_j) / denom1
                d2 = delta * (n_jp - n_j - delta) * (q_j - q_jm) / denom2
                q_new = q_j + (d1 + d2) / denom
                apply = ok & (q_new > q_jm) & (q_new < q_jp)
                if apply.any():
                    q[apply, j] = q_new[apply]
                    n[apply, j] = n[apply, j] + delta[apply]

            closer = np.abs(x[:, None] - q) < np.abs(cand_act - q)
            if closer.any():
                rows, cols = np.where(closer)
                cand_inputs[rows, cols] = inps[i]
                cand_act[rows, cols] = x[rows]


class TopKSampler:
    """Exact k most activating images per neuron, kept in ascending order."""

    def __init__(self, k: int):
        self.m = int(k)
        self.q = None
        self.candidate_inputs = self.candidate_activation = None

    def partial_fit(self, inputs: torch.Tensor, activations: torch.Tensor) -> None:
        b, c = activations.shape
        batch_inputs = inputs.reshape(b, 1).to(torch.long)
        if self.candidate_activation is None:
            self.candidate_activation = torch.full((c, 0), float("-inf"), dtype=activations.dtype)
            self.candidate_inputs = torch.empty((c, 0, 1), dtype=torch.long)
        vals = torch.cat([self.candidate_activation, activations.transpose(0, 1)], dim=1)
        inps = torch.cat([self.candidate_inputs, batch_inputs.unsqueeze(0).expand(c, b, 1)], dim=1)
        top_vals, top_pos = torch.topk(vals, min(self.m, vals.shape[1]), dim=1, largest=True, sorted=True)
        self.candidate_activation = top_vals.flip(1).contiguous()
        self.candidate_inputs = torch.gather(inps, 1, top_pos.flip(1).unsqueeze(-1)).contiguous()


def best_effort_dedup(inputs: torch.Tensor, activation: torch.Tensor,
                      q: Optional[torch.Tensor]) -> tuple[torch.Tensor, torch.Tensor]:
    """Reassign levels that repeat an image to the closest unused image the neuron kept."""
    indices = inputs[:, 0].to(torch.long)
    m = int(indices.shape[0])
    first_pos: dict[int, int] = {}
    unique_pos: list[int] = []
    for pos, idx in enumerate(indices.tolist()):
        if idx not in first_pos:
            first_pos[idx] = pos
            unique_pos.append(pos)
    if len(unique_pos) >= m:
        return inputs, activation

    out_inputs, out_act = inputs.clone(), activation.clone()
    unique_act = activation[torch.as_tensor(unique_pos, dtype=torch.long)]
    target = q if q is not None and q.shape == activation.shape else activation
    owner_of = {pos: o for o, pos in enumerate(unique_pos)}
    usage = torch.zeros(len(unique_pos), dtype=torch.float32)
    for pos in range(m):
        if pos in owner_of:
            usage[owner_of[pos]] += 1.0
            continue
        donor = int(torch.argmin(torch.abs(unique_act - target[pos]) + usage * 1e-3).item())
        out_inputs[pos] = inputs[unique_pos[donor]]
        out_act[pos] = activation[unique_pos[donor]]
        usage[donor] += 1.0
    return out_inputs, out_act


class ExemplarBuffer:
    """Keeps the decoded tensors of the images that are currently selected by any neuron."""

    def __init__(self, init_batches: int) -> None:
        self.images: dict[int, torch.Tensor] = {}
        # recent batches are kept until the samplers are initialized from the first m images
        self._recent: deque = deque(maxlen=init_batches + 1)

    def update(self, kept: Iterable[int], batch_start: int, batch: torch.Tensor) -> None:
        self._recent.append({batch_start + i: batch[i] for i in range(batch.shape[0])})
        kept = set(kept)
        for idx in [i for i in self.images if i not in kept]:
            del self.images[idx]
        for recent in self._recent:
            for idx in kept.intersection(recent):
                if idx not in self.images:
                    self.images[idx] = recent[idx].detach().clone().contiguous().cpu()
