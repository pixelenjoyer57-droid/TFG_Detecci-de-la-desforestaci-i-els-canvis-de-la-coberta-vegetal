"""Training and evaluation engine.

  trainer.py  the two-phase transfer-learning loop (freeze encoder, then
              fine-tune), Adam, and checkpoint-on-best-validation-loss
  metrics.py  IoU / F1 / precision / recall, computed both micro (all pixels
              pooled) and per-batch, honouring the bi-temporal valid mask
"""
from .metrics import evaluate_model
from .trainer import train_model

__all__ = ["evaluate_model", "train_model"]
