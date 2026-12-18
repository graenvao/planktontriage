"""Frozen ResNet18 embeddings + multinomial logistic regression + NN retrieval.

ResNet18 ImageNet weights are already cached locally
(~/.cache/torch/hub/checkpoints/resnet18-f37072fd.pth), so no download is
needed. The backbone is frozen; only the linear head is trained.
"""
from __future__ import annotations

import json
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
from PIL import Image
from torchvision import models

IMAGE_SIZE = 128
MEAN = np.array([0.485, 0.456, 0.406], dtype=np.float32)
STD = np.array([0.229, 0.224, 0.225], dtype=np.float32)


def preprocess(pil_image: Image.Image, size: int = IMAGE_SIZE) -> torch.Tensor:
    """Aspect-preserving pad to square (white), resize, ImageNet normalise."""
    img = pil_image.convert("RGB")
    w, h = img.size
    side = max(w, h)
    canvas = Image.new("RGB", (side, side), (255, 255, 255))
    canvas.paste(img, ((side - w) // 2, (side - h) // 2))
    canvas = canvas.resize((size, size), Image.BILINEAR)
    arr = np.asarray(canvas, dtype=np.float32) / 255.0
    arr = (arr - MEAN) / STD
    return torch.from_numpy(arr.transpose(2, 0, 1))


class Embedder(nn.Module):
    def __init__(self):
        super().__init__()
        weights = models.ResNet18_Weights.DEFAULT
        net = models.resnet18(weights=weights)
        self.backbone = nn.Sequential(*list(net.children())[:-1])  # -> 512-d
        for p in self.backbone.parameters():
            p.requires_grad = False
        self.eval()

    @torch.no_grad()
    def embed_batch(self, batch: torch.Tensor) -> np.ndarray:
        return self.backbone(batch).flatten(1).numpy()

    @torch.no_grad()
    def embed_paths(self, paths, batch_size: int = 64) -> np.ndarray:
        feats = []
        for i in range(0, len(paths), batch_size):
            tensors = []
            for p in paths[i:i + batch_size]:
                with Image.open(p) as im:
                    tensors.append(preprocess(im))
            feats.append(self.embed_batch(torch.stack(tensors)))
        return np.concatenate(feats) if feats else np.zeros((0, 512), dtype=np.float32)

    @torch.no_grad()
    def embed_image(self, pil_image: Image.Image) -> np.ndarray:
        return self.embed_batch(preprocess(pil_image).unsqueeze(0))[0]


def l2_normalise(x: np.ndarray) -> np.ndarray:
    norms = np.linalg.norm(x, axis=1, keepdims=True)
    return x / np.maximum(norms, 1e-12)


class LogisticHead:
    """Multinomial logistic regression on frozen embeddings (torch LBFGS)."""

    def __init__(self, n_classes: int, l2: float = 1.0, seed: int = 20261219):
        self.n_classes = n_classes
        self.l2 = l2
        self.seed = seed
        self.metadata = None
        self.weight = None
        self.bias = None
        self.mean_ = None
        self.std_ = None

    def fit(self, x: np.ndarray, y: np.ndarray, max_iter: int = 300):
        self.mean_ = x.mean(axis=0)
        self.std_ = x.std(axis=0) + 1e-6
        xs = torch.tensor((x - self.mean_) / self.std_, dtype=torch.float32)
        ys = torch.tensor(y, dtype=torch.long)
        gen = torch.Generator().manual_seed(self.seed)
        linear = nn.Linear(x.shape[1], self.n_classes)
        with torch.no_grad():
            linear.weight.normal_(0, 0.01, generator=gen)
            linear.bias.zero_()
        opt = torch.optim.LBFGS(linear.parameters(), lr=0.5, max_iter=max_iter,
                                history_size=20, line_search_fn="strong_wolfe")
        loss_fn = nn.CrossEntropyLoss()

        def closure():
            opt.zero_grad()
            loss = loss_fn(linear(xs), ys) + self.l2 * (linear.weight ** 2).sum() / len(ys)
            loss.backward()
            return loss

        opt.step(closure)
        self.weight = linear.weight.detach().numpy()
        self.bias = linear.bias.detach().numpy()
        return self

    def predict_proba(self, x: np.ndarray) -> np.ndarray:
        xs = (x - self.mean_) / self.std_
        logits = xs @ self.weight.T + self.bias
        logits = logits - logits.max(axis=1, keepdims=True)
        exp = np.exp(logits)
        return exp / exp.sum(axis=1, keepdims=True)

    def save(self, path: Path, metadata: dict | None = None):
        if metadata is not None:
            self.metadata = metadata
        np.savez(path, weight=self.weight, bias=self.bias, mean=self.mean_,
                 std=self.std_,
                 metadata_json=np.array(json.dumps(self.metadata or {})))

    @classmethod
    def load(cls, path: Path):
        data = np.load(path)
        obj = cls(n_classes=data["weight"].shape[0])
        obj.weight, obj.bias = data["weight"], data["bias"]
        obj.mean_, obj.std_ = data["mean"], data["std"]
        obj.metadata = (json.loads(str(data["metadata_json"]))
                        if "metadata_json" in data.files else None)
        return obj


def cosine_topk(query_norm: np.ndarray, ref_norm: np.ndarray, k: int = 5):
    """query_norm (n,d) L2-normalised, ref_norm (m,d). Returns (idx, sim)."""
    sims = query_norm @ ref_norm.T
    k = min(k, ref_norm.shape[0])
    idx = np.argpartition(-sims, k - 1, axis=1)[:, :k]
    rows = np.arange(len(query_norm))[:, None]
    order = np.argsort(-sims[rows, idx], axis=1)
    idx = idx[rows, order]
    return idx, sims[rows, idx]


def unfamiliarity_scores(probs: np.ndarray, query_norm: np.ndarray, ref_norm: np.ndarray):
    """Three unfamiliarity scores; higher = more unfamiliar."""
    idx, sims = cosine_topk(query_norm, ref_norm, k=5)
    return {
        "neg_max_softmax": -probs.max(axis=1),
        "nn_distance": 1.0 - sims[:, 0],
        "mean_knn_distance": 1.0 - sims.mean(axis=1),
        "retrieved_idx": idx,
        "retrieved_sim": sims,
    }


def time_single_inference(embedder: Embedder, head: LogisticHead, pil_image: Image.Image,
                          repeats: int = 20) -> float:
    """Median seconds for embed + head on one image."""
    times = []
    for _ in range(repeats):
        t0 = time.perf_counter()
        emb = embedder.embed_image(pil_image)
        head.predict_proba(emb[None, :])
        times.append(time.perf_counter() - t0)
    return float(np.median(times))
