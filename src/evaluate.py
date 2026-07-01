"""Evaluation metrics and the unified evaluation loop.

Provides the primitive metrics required by the spec:
    compute_accuracy            -- accuracy ignoring abstained (-1) predictions
    compute_coverage            -- fraction of non-abstained predictions
    compute_hierarchy_violations-- rate of parent(pred_l2) != pred_l1
    compute_auprc               -- micro-averaged AU(PRC) over L2 probabilities

plus the orchestration helpers used by both training and inference:
    collect_outputs   -- run the model over a loader, return numpy arrays
    full_evaluation   -- standard or CAHI evaluation -> metrics dict + table

``inference.py`` imports from this module (one-directional, no import cycle).
"""

import numpy as np
import torch
from sklearn.metrics import average_precision_score


# ---------------------------------------------------------------------------
# Primitive metrics
# ---------------------------------------------------------------------------
def compute_accuracy(preds, labels):
    """Accuracy over non-abstained samples only.

    Samples whose prediction is -1 (abstained) are excluded from both numerator
    and denominator. Returns NaN if every sample abstained.

    Args:
        preds: int array of predicted class indices (-1 means abstained).
        labels: int array of ground-truth class indices.
    """
    preds = np.asarray(preds)
    labels = np.asarray(labels)
    mask = preds != -1
    n = int(mask.sum())
    if n == 0:
        return float('nan')
    return float((preds[mask] == labels[mask]).sum()) / n


def compute_coverage(preds):
    """Fraction of samples that were NOT abstained (pred != -1).

    Args:
        preds: int array of predicted class indices (-1 means abstained).
    """
    preds = np.asarray(preds)
    if len(preds) == 0:
        return float('nan')
    return float((preds != -1).sum()) / len(preds)


def compute_hierarchy_violations(pred_l1, pred_l2, parent_lookup):
    """Rate of parent-child inconsistencies among non-abstained samples.

    A sample is counted only if BOTH levels produced a prediction (neither is
    -1). It is a violation when ``parent_lookup[pred_l2] != pred_l1``.

    Args:
        pred_l1: int array of level-1 predictions (-1 = abstained).
        pred_l2: int array of level-2 predictions (-1 = abstained).
        parent_lookup: dict {l2_idx: l1_idx}.

    Returns:
        violation_rate in [0, 1], or NaN if no sample has both predictions.
    """
    pred_l1 = np.asarray(pred_l1)
    pred_l2 = np.asarray(pred_l2)
    mask = (pred_l1 != -1) & (pred_l2 != -1)
    n = int(mask.sum())
    if n == 0:
        return float('nan')
    violations = 0
    for p1, p2 in zip(pred_l1[mask], pred_l2[mask]):
        if parent_lookup[int(p2)] != int(p1):
            violations += 1
    return violations / n


def auprc_from_probs(probs_l2, true_l2, num_l2):
    """Micro-averaged AU(PRC) from a probability matrix and true labels.

    Builds a one-hot target matrix and calls sklearn's
    ``average_precision_score(..., average='micro')`` -- matching the paper's
    AU(PRC) metric.

    Args:
        probs_l2: float array [N, num_l2] of L2 probabilities.
        true_l2: int array [N] of true L2 indices.
        num_l2: number of L2 classes.
    """
    probs_l2 = np.asarray(probs_l2)
    true_l2 = np.asarray(true_l2)
    y_true = np.zeros((len(true_l2), num_l2), dtype=np.int64)
    y_true[np.arange(len(true_l2)), true_l2] = 1
    # Guard against classes absent from this split (sklearn handles it, but a
    # column that is all-zero in y_true contributes 0 AP under micro-averaging).
    return float(average_precision_score(y_true, probs_l2, average='micro'))


# ---------------------------------------------------------------------------
# Model running + evaluation orchestration
# ---------------------------------------------------------------------------
@torch.no_grad()
def collect_outputs(model, dataloader, device):
    """Run the model over a loader and collect everything needed for metrics.

    Returns a dict of numpy arrays:
        pred_l1, pred_l2     -- argmax predictions [N]
        maxprob_l1, maxprob_l2 -- max softmax probability per sample [N]
        true_l1, true_l2     -- ground-truth labels [N]
        probs_l2             -- full L2 probability matrix [N, num_l2]
    """
    model.eval()
    pred_l1, pred_l2 = [], []
    maxp_l1, maxp_l2 = [], []
    true_l1, true_l2 = [], []
    probs_l2_all = []

    for batch in dataloader:
        input_ids = batch['input_ids'].to(device)
        attention_mask = batch['attention_mask'].to(device)
        P1, P2, _ = model(input_ids, attention_mask)

        p1 = P1.exp()
        p2 = P2.exp()

        pred_l1.append(P1.argmax(dim=-1).cpu().numpy())
        pred_l2.append(P2.argmax(dim=-1).cpu().numpy())
        maxp_l1.append(p1.max(dim=-1).values.cpu().numpy())
        maxp_l2.append(p2.max(dim=-1).values.cpu().numpy())
        true_l1.append(batch['label_l1'].numpy())
        true_l2.append(batch['label_l2'].numpy())
        probs_l2_all.append(p2.cpu().numpy())

    return {
        'pred_l1': np.concatenate(pred_l1),
        'pred_l2': np.concatenate(pred_l2),
        'maxprob_l1': np.concatenate(maxp_l1),
        'maxprob_l2': np.concatenate(maxp_l2),
        'true_l1': np.concatenate(true_l1),
        'true_l2': np.concatenate(true_l2),
        'probs_l2': np.concatenate(probs_l2_all, axis=0),
    }


def apply_abstention(outputs, tau_l1, tau_l2):
    """Apply the CAHI abstention rule to collected (numpy) outputs.

    Mirrors ``inference.predict_cahi`` but on full-split numpy arrays. Returns
    (pred_l1, pred_l2) copies with -1 where the model abstains. If level 1
    abstains, level 2 abstains too (a child cannot be kept without its parent).

    Args:
        outputs: dict from ``collect_outputs``.
        tau_l1: level-1 confidence threshold.
        tau_l2: level-2 confidence threshold.
    """
    pred_l1 = outputs['pred_l1'].copy()
    pred_l2 = outputs['pred_l2'].copy()
    abstain_l1 = outputs['maxprob_l1'] < tau_l1
    abstain_l2 = (outputs['maxprob_l2'] < tau_l2) | abstain_l1
    pred_l1[abstain_l1] = -1
    pred_l2[abstain_l2] = -1
    return pred_l1, pred_l2


def compute_auprc(model, dataloader, device):
    """Convenience wrapper: run the model and compute micro AU(PRC) at L2."""
    outputs = collect_outputs(model, dataloader, device)
    num_l2 = outputs['probs_l2'].shape[1]
    return auprc_from_probs(outputs['probs_l2'], outputs['true_l2'], num_l2)


def _metrics_from_outputs(outputs, parent_lookup, num_l2, mode,
                          tau_l1, tau_l2):
    """Assemble the full metrics dict from collected outputs.

    Shared by ``full_evaluation`` (here) and ``inference.evaluate_cahi``.
    """
    if mode == 'standard':
        pred_l1 = outputs['pred_l1']
        pred_l2 = outputs['pred_l2']
    elif mode == 'cahi':
        pred_l1, pred_l2 = apply_abstention(outputs, tau_l1, tau_l2)
    else:
        raise ValueError(f"mode must be 'standard' or 'cahi', got {mode!r}")

    return {
        'mode': mode,
        'tau_l1': tau_l1 if mode == 'cahi' else None,
        'tau_l2': tau_l2 if mode == 'cahi' else None,
        'n_samples': int(len(pred_l1)),
        'coverage': compute_coverage(pred_l2),
        'accuracy_l1': compute_accuracy(pred_l1, outputs['true_l1']),
        'accuracy_l2': compute_accuracy(pred_l2, outputs['true_l2']),
        'violation_rate': compute_hierarchy_violations(
            pred_l1, pred_l2, parent_lookup),
        # AU(PRC) is a ranking metric over probabilities; computed on the full
        # set regardless of abstention so it is comparable across modes.
        'auprc_l2': auprc_from_probs(
            outputs['probs_l2'], outputs['true_l2'], num_l2),
    }


def full_evaluation(model, dataloader, parent_lookup, num_l2,
                    mode='standard', tau_l1=0.6, tau_l2=0.6,
                    device='cuda', verbose=True):
    """Run a full evaluation pass and return a metrics dict.

    Args:
        model: the DB-BHCN model.
        dataloader: the split to evaluate.
        parent_lookup: dict {l2_idx: l1_idx} (needed for violation rate).
        num_l2: number of L2 classes (needed for AU(PRC)).
        mode: 'standard' (no abstention) or 'cahi' (threshold abstention).
        tau_l1, tau_l2: CAHI thresholds (ignored when mode='standard').
        device: device the model lives on.
        verbose: print a formatted summary table when True.

    Returns:
        dict with mode, coverage, accuracy_l1, accuracy_l2, violation_rate,
        auprc_l2, and the thresholds used.

    Note: ``parent_lookup`` and ``num_l2`` are required additions to the spec's
    signature -- they are needed to compute the violation rate and AU(PRC) and
    are not otherwise available inside this function.
    """
    outputs = collect_outputs(model, dataloader, device)
    metrics = _metrics_from_outputs(
        outputs, parent_lookup, num_l2, mode, tau_l1, tau_l2)
    if verbose:
        _print_metrics_table(metrics)
    return metrics


def _fmt(x):
    """Format a metric for printing (handles NaN / None gracefully)."""
    if x is None:
        return '   -  '
    if isinstance(x, float) and np.isnan(x):
        return '  NaN '
    return f"{x:.4f}"


def _print_metrics_table(m):
    """Pretty-print a single metrics dict as an aligned table."""
    title = (f"CAHI (tau_l1={m['tau_l1']}, tau_l2={m['tau_l2']})"
             if m['mode'] == 'cahi' else "STANDARD inference")
    print("-" * 52)
    print(f"  {title}")
    print("-" * 52)
    print(f"  Samples         : {m['n_samples']}")
    print(f"  Coverage        : {_fmt(m['coverage'])}")
    print(f"  Accuracy L1     : {_fmt(m['accuracy_l1'])}")
    print(f"  Accuracy L2     : {_fmt(m['accuracy_l2'])}")
    print(f"  Violation rate  : {_fmt(m['violation_rate'])}")
    print(f"  AU(PRC) L2      : {_fmt(m['auprc_l2'])}")
    print("-" * 52)
