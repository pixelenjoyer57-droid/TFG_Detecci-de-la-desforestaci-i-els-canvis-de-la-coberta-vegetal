"""Segmentation metrics: IoU, F1, Precision, Recall.

These are computed from the confusion-matrix counts for the deforestation class:
  TP (true positive)  = deforestation pixel predicted correctly
  FP (false positive) = forest wrongly predicted as deforestation
  FN (false negative) = deforestation missed
(TN, correctly-predicted forest, is not needed for these metrics.)

Two aggregation modes are reported:
- "micro" (global): the TP/FP/FN counts are summed over ALL test pixels and the
  metrics computed once. This is the statistically sound figure I headline:
  every deforested pixel counts the same regardless of which patch it is in.
- "batch_mean" (legacy): the metric is computed per batch and then averaged.
  This matches how the Progress Report II numbers were produced, so it is kept
  for direct comparison. It is pessimistic for patches with few positive pixels.
"""
from dataclasses import dataclass

import torch

EPS = 1e-6  # tiny constant to avoid division by zero on empty patches


@dataclass
class SegmentationMetrics:
    iou: float
    f1: float
    precision: float
    recall: float

    def as_dict(self) -> dict:
        return {"IoU": self.iou, "F1": self.f1, "Precision": self.precision, "Recall": self.recall}


def _metrics_from_counts(tp: float, fp: float, fn: float) -> SegmentationMetrics:
    # The standard definitions (see the fundamentals document):
    iou = tp / (tp + fp + fn + EPS)                 # overlap of prediction and truth
    precision = tp / (tp + fp + EPS)                # of the alarms, how many are real
    recall = tp / (tp + fn + EPS)                   # of the real loss, how much is caught
    f1 = 2 * precision * recall / (precision + recall + EPS)  # harmonic mean of the two
    return SegmentationMetrics(iou, f1, precision, recall)


@torch.no_grad()  # evaluation never needs gradients
def evaluate_model(model, loader, device, threshold: float = 0.5):
    """Run the model over a loader and compute both metric aggregations.

    Loaders yield (images, masks) or (images, masks, valid); when a valid mask is
    present (bi-temporal), only valid pixels count. `threshold` is the cut-off
    that turns the probability into a yes/no decision (0.5 by default).
    Returns (micro, batch_mean, first_batch); first_batch holds one batch of
    (images, masks, binary predictions) on the CPU for drawing example figures.
    """
    model.eval()
    total_tp = total_fp = total_fn = 0.0
    batch_metrics = []
    first_batch = None

    for i, batch in enumerate(loader):
        # Unpack with or without the valid mask.
        if len(batch) == 3:
            images, masks, valid = batch
            valid = valid.to(device)
        else:
            images, masks = batch
            valid = None
        images, masks = images.to(device), masks.to(device)

        preds = model(images)                       # per-pixel probabilities
        preds_bin = (preds > threshold).float()     # binarise to 0/1
        if valid is not None:
            # Zero out ignored pixels in both the prediction and the truth so
            # they contribute to none of the counts.
            preds_bin = preds_bin * valid
            masks = masks * valid

        # Confusion-matrix counts for this batch (summed over all its pixels).
        tp = (preds_bin * masks).sum().item()
        fp = (preds_bin * (1 - masks)).sum().item()
        fn = ((1 - preds_bin) * masks).sum().item()

        total_tp += tp
        total_fp += fp
        total_fn += fn
        batch_metrics.append(_metrics_from_counts(tp, fp, fn))  # for the batch-mean

        if i == 0:
            first_batch = (images.cpu(), masks.cpu(), preds_bin.cpu())

    # micro: compute the metrics once from the pooled counts.
    micro = _metrics_from_counts(total_tp, total_fp, total_fn)
    # batch_mean: average the per-batch metrics (legacy, for comparability).
    n = max(len(batch_metrics), 1)
    batch_mean = SegmentationMetrics(
        iou=sum(m.iou for m in batch_metrics) / n,
        f1=sum(m.f1 for m in batch_metrics) / n,
        precision=sum(m.precision for m in batch_metrics) / n,
        recall=sum(m.recall for m in batch_metrics) / n,
    )
    return micro, batch_mean, first_batch
