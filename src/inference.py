"""Inference: standard prediction, CAHI abstention, and the threshold sweep.

  * predict_standard -- the paper's argmax inference (one batch).
  * predict_cahi     -- our Confidence-Aware Hierarchical Inference (one batch):
                        abstain (-1) when the top probability is below tau; if
                        level 1 abstains, level 2 must abstain too.
  * evaluate_cahi    -- CAHI metrics over a whole dataloader.
  * sweep_thresholds -- run CAHI across a list of tau values -> DataFrame.

This module imports metric helpers from ``evaluate`` (one-directional).
"""

import pandas as pd
import torch

from . import evaluate as ev


def _device_of(model, override=None):
    """Return the device to run on: explicit override, else the model's."""
    if override is not None:
        return override
    return next(model.parameters()).device


def _unpack_batch(batch, device):
    """Move a batch dict's input tensors to ``device`` and return them."""
    input_ids = batch['input_ids'].to(device)
    attention_mask = batch['attention_mask'].to(device)
    return input_ids, attention_mask


@torch.no_grad()
def predict_standard(model, batch, device=None):
    """Standard (paper) inference: argmax at each level.

    Args:
        model: the DB-BHCN model.
        batch: a batch dict with 'input_ids' and 'attention_mask'.
        device: optional device override (defaults to the model's device).

    Returns:
        (pred_l1, pred_l2): LongTensors [B] of predicted class indices.
    """
    model.eval()
    device = _device_of(model, device)
    input_ids, attention_mask = _unpack_batch(batch, device)
    P1, P2, _ = model(input_ids, attention_mask)
    pred_l1 = P1.argmax(dim=-1)
    pred_l2 = P2.argmax(dim=-1)
    return pred_l1, pred_l2


@torch.no_grad()
def predict_cahi(model, batch, tau_l1, tau_l2, device=None):
    """CAHI inference: abstain when the top-1 probability is below threshold.

    A prediction of -1 means the model abstained at that level. If level 1
    abstains, level 2 abstains as well (a child label is meaningless without a
    confident parent).

    Args:
        model: the DB-BHCN model.
        batch: a batch dict with 'input_ids' and 'attention_mask'.
        tau_l1: level-1 confidence threshold.
        tau_l2: level-2 confidence threshold.
        device: optional device override (defaults to the model's device).

    Returns:
        (pred_l1, pred_l2, abstain_l1, abstain_l2):
            pred_l1, pred_l2 -- LongTensors [B] with -1 where abstained.
            abstain_l1, abstain_l2 -- BoolTensors [B] abstention masks.
    """
    model.eval()
    device = _device_of(model, device)
    input_ids, attention_mask = _unpack_batch(batch, device)
    P1, P2, _ = model(input_ids, attention_mask)

    probs_l1 = P1.exp()   # log-probs -> probs
    probs_l2 = P2.exp()

    max_prob_l1 = probs_l1.max(dim=-1).values
    max_prob_l2 = probs_l2.max(dim=-1).values

    pred_l1 = P1.argmax(dim=-1)
    pred_l2 = P2.argmax(dim=-1)

    # Abstain mask -- -1 means abstained.
    abstain_l1 = max_prob_l1 < tau_l1
    abstain_l2 = (max_prob_l2 < tau_l2) | abstain_l1  # L1 abstains => L2 too

    pred_l1 = pred_l1.clone()
    pred_l2 = pred_l2.clone()
    pred_l1[abstain_l1] = -1
    pred_l2[abstain_l2] = -1

    return pred_l1, pred_l2, abstain_l1, abstain_l2


def evaluate_cahi(model, dataloader, parent_lookup, num_l2,
                  tau_l1, tau_l2, device=None):
    """Compute CAHI metrics over a full dataloader.

    Thin wrapper around ``evaluate.full_evaluation`` in 'cahi' mode. Returns the
    metrics dict (coverage, accuracy_l1, accuracy_l2, violation_rate,
    auprc_l2, ...).

    Note: ``parent_lookup`` and ``num_l2`` are required additions to the spec's
    signature; they are needed for the violation rate and AU(PRC).
    """
    device = _device_of(model, device)
    return ev.full_evaluation(
        model, dataloader, parent_lookup, num_l2,
        mode='cahi', tau_l1=tau_l1, tau_l2=tau_l2,
        device=device, verbose=False)


def sweep_thresholds(model, dataloader, tau_values, parent_lookup, num_l2,
                     device=None):
    """Evaluate CAHI across a list of tau values and return a DataFrame.

    For efficiency the model is run over the loader exactly once; abstention at
    each tau is then applied to those cached outputs (instead of re-running the
    model per threshold).

    Args:
        model: the DB-BHCN model.
        dataloader: the split to sweep over.
        tau_values: iterable of thresholds (used for both levels: tau, tau).
        parent_lookup: dict {l2_idx: l1_idx}.
        num_l2: number of L2 classes.
        device: optional device override.

    Returns:
        pandas DataFrame with columns:
            tau, coverage, accuracy_l1, accuracy_l2, violation_rate, auprc_l2.

    Note: ``parent_lookup`` and ``num_l2`` are required additions to the spec's
    signature.
    """
    device = _device_of(model, device)
    outputs = ev.collect_outputs(model, dataloader, device)  # run model once

    results = []
    for tau in tau_values:
        metrics = ev._metrics_from_outputs(
            outputs, parent_lookup, num_l2, mode='cahi',
            tau_l1=tau, tau_l2=tau)
        results.append({
            'tau': tau,
            'coverage': metrics['coverage'],
            'accuracy_l1': metrics['accuracy_l1'],
            'accuracy_l2': metrics['accuracy_l2'],
            'violation_rate': metrics['violation_rate'],
            'auprc_l2': metrics['auprc_l2'],
        })
    return pd.DataFrame(results)
