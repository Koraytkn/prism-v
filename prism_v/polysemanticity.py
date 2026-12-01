from itertools import combinations

import numpy as np
import torch

from prism_v.encoders import clip_features


class TextEncoder:
    """OpenCLIP ViT-L/14 text encoder (LAION-2B)."""

    def __init__(self, hf_repo: str, hf_revision: str, device: str, output_dim: int = 768):
        self.hf_repo, self.hf_revision, self.device, self.output_dim = hf_repo, hf_revision, device, output_dim
        self._model = self._tokenizer = None

    @torch.no_grad()
    def encode(self, texts: list[str], batch_size: int = 64) -> np.ndarray:
        if self._model is None:
            from transformers import CLIPModel, CLIPTokenizer
            self._tokenizer = CLIPTokenizer.from_pretrained(self.hf_repo, revision=self.hf_revision)
            self._model = CLIPModel.from_pretrained(self.hf_repo, revision=self.hf_revision).to(self.device).eval()
        cuda = torch.device(self.device).type == "cuda"
        out = []
        for s in range(0, len(texts), batch_size):
            tok = self._tokenizer(texts[s:s + batch_size], padding=True, truncation=True, return_tensors="pt")
            with torch.autocast(device_type="cuda" if cuda else "cpu", dtype=torch.float16, enabled=cuda):
                f = self._model.get_text_features(input_ids=tok["input_ids"].to(self.device),
                                                  attention_mask=tok["attention_mask"].to(self.device))
                f = clip_features(f, "text", self.output_dim, self._model.text_projection)
            out.append(f.float().cpu().numpy())
        return np.concatenate(out, axis=0)


def similarity_matrix(embeddings: np.ndarray) -> np.ndarray:
    e = embeddings / np.maximum(np.linalg.norm(embeddings, axis=-1, keepdims=True), 1e-12)
    return (e @ e.T).astype(np.float64)


def polysemanticity_score(S: np.ndarray) -> float:
    """One minus the mean pairwise cosine similarity of a neuron's descriptions."""
    k = S.shape[0]
    if k < 2:
        return float("nan")
    return 1.0 - float((S.sum() - np.trace(S)) / (k * (k - 1)))


def merge_groups(S: np.ndarray, idx, delta: float = 0.60) -> list[list[int]]:
    """Average-linkage merging of the descriptions in idx: groups merge while their mean similarity is at least delta."""
    groups = [[int(i)] for i in idx]
    while len(groups) > 1:
        best, pair = -np.inf, None
        for a, b in combinations(range(len(groups)), 2):
            s = S[np.ix_(groups[a], groups[b])].mean()
            if s > best:
                best, pair = s, (a, b)
        if best < delta:
            break
        a, b = pair
        groups[a] += groups.pop(b)
    return groups
