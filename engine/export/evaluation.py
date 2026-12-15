"""Full test-partition metrics and bounded-memory micro ROC / PR curves."""

from __future__ import annotations

import heapq

import numpy as np
import torch
from torch.utils.data import DataLoader

from ..core.quality import confusion_scores
from ..core.runtime import objective
from ..datasets.pipeline import samples
from ..models.factory import logits
from ..results import BadCase, Evaluation
from ..store import atomic


class MicroCurves:
    """Use a fixed score grid to avoid storing a probability vector for every pixel."""

    def __init__(self, bins=2048):
        self.bins = bins
        self.tp = np.zeros(bins, dtype=np.int64)
        self.count = np.zeros(bins, dtype=np.int64)

    def add(self, p, y):
        values = (p * (self.bins - 1)).long().clamp(0, self.bins - 1)
        positive = values.gather(1, y.unsqueeze(1))
        self.tp += torch.bincount(positive.flatten().cpu(), minlength=self.bins).numpy()
        self.count += torch.bincount(values.flatten().cpu(), minlength=self.bins).numpy()

    def result(self):
        active = self.count > 0
        pos = np.cumsum(self.tp[active][::-1], dtype=float)
        all_ = np.cumsum(self.count[active][::-1], dtype=float)
        neg = all_ - pos
        recall = np.r_[0.0, pos / max(1, pos[-1])]
        fpr = np.r_[0.0, neg / max(1, neg[-1])]
        prec = np.r_[1.0, pos / all_]
        auroc = float(np.sum((recall[1:] + recall[:-1]) * 0.5 * np.diff(fpr)))
        ap = float(np.sum(prec[1:] * np.diff(recall)))
        keep = np.unique(np.linspace(0, len(recall) - 1, min(500, len(recall))).astype(int))
        return list(zip(fpr[keep], recall[keep])), list(zip(recall[keep], prec[keep])), auroc, ap


def keep(heap, item):
    if len(heap) < 16:
        heapq.heappush(heap, item)
    else:
        heapq.heappushpop(heap, item)


@torch.inference_mode()
def evaluate(ctx, progress):
    cfg = ctx.cfg
    ds = samples(cfg, "test", training=False)
    loader = DataLoader(ds, batch_size=cfg.batch_size, shuffle=False)
    k = cfg.model.classes or len(ctx.entry.classes)
    if not len(ds) or k > 4096:
        raise ValueError("Expected non-empty test split with at most 4096 classes")
    cm = np.zeros((k, k), dtype=np.int64)
    curves = MicroCurves()
    losses = []
    errors = []
    count = 0
    total = 0.0
    for batch, (x, y) in enumerate(loader):
        x, y = x.to(ctx.device), y.to(ctx.device)
        out = logits(ctx.model(x)).float()
        if not torch.isfinite(out).all():
            raise ValueError("Non-finite predictions during evaluation")
        p = out.softmax(1)
        conf, guess = p.max(1)
        cm += torch.bincount((y * k + guess).flatten().cpu(), minlength=k * k).reshape(k, k).numpy()
        curves.add(p, y)
        objective_value = objective(ctx.model, cfg.loss, out, y)
        total += float(objective_value) * len(x)
        if cfg.loss == "mse":
            target = torch.nn.functional.one_hot(y, num_classes=k).movedim(-1, 1)
            individual = (out - target.float()).square()
        elif cfg.loss == "custom":
            individual = torch.stack(
                [objective(ctx.model, cfg.loss, z[None], v[None]) for z, v in zip(out, y)]
            )
        else:
            individual = torch.nn.functional.cross_entropy(out, y, reduction="none")
        scores = individual.reshape(len(x), -1).mean(1).cpu().tolist()
        for i, loss in enumerate(scores):
            c = conf[i].flatten()
            truth = y[i].flatten()
            pred = guess[i].flatten()
            wrong = truth.ne(pred)
            j = int(torch.where(wrong, c, -1.0).argmax()) if wrong.any() else int(c.argmax())
            case = BadCase(
                sample=count + i,
                loss=loss,
                confidence=float(c[j]),
                expected=ctx.label(int(truth[j])),
                prediction=ctx.label(int(pred[j])),
            )
            keep(losses, (loss, count + i, case))
            if bool(wrong[j]):
                keep(errors, (case.confidence, count + i, case))
        count += len(x)
        if batch % 8 == 0:
            progress(0.1 + 0.85 * count / len(ds), f"Evaluating test split · {count:,} / {len(ds):,}")
    roc, pr, auc, ap = curves.result()
    matrix = "confusion-" + ctx.name.split(".")[0] + ".npz"
    labels = [ctx.label(i) for i in range(k)]
    with atomic(ctx.run / "evaluations" / matrix) as f:
        np.savez_compressed(f, confusion=cm, labels=np.asarray(labels))
    note = "Full test partition. Micro-averaged ROC and PR approximate scores on 2,048 thresholds."
    if ctx.entry.kind == "segmentation":
        note += " Each bad case shows the most confident incorrect pixel."
    return Evaluation(
        count=count,
        loss=total / count,
        **confusion_scores(cm),
        labels=labels,
        confusion=cm.tolist() if k <= 256 else [],
        roc=roc,
        pr=pr,
        auroc=auc,
        average_precision=ap,
        highest_loss=[c for _, _, c in sorted(losses, reverse=True)],
        confident_errors=[c for _, _, c in sorted(errors, reverse=True)],
        matrix_file=matrix,
        note=note,
    )
