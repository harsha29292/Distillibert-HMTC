"""Two-part hierarchical loss for DB-BHCN (paper equations 3-6).

L_total = LAMBDA_L * L_local + LAMBDA_H * L_hier

1. Local loss (L_local): per-level NLL, each level scaled by a coefficient
   c_L^h that varies with depth h.

2. Hierarchical loss (L_hier): penalizes parent-child inconsistency. For each
   sample it takes the predicted child (argmax of the deeper level), looks up
   that child's true parent class, and applies an NLL on the shallower level's
   distribution toward that parent, weighted by c_H = 1 - p(parent).

Both losses operate on log-probabilities (the model already returns
LogSoftmax outputs), so NLL is simply ``F.nll_loss``.

--------------------------------------------------------------------------
Documented deviation on the local-loss weights c_L^h
--------------------------------------------------------------------------
The spec's literal formula  c_L^h = (2*gamma_L/|H|)*h - gamma_L - 1  (1-indexed
h) evaluates, for a 2-level hierarchy with gamma_L = 1, to:

        c_L^1 = -1 ,   c_L^2 = 0

A NLL term is always >= 0, so a *negative* coefficient would reward INCORRECT
level-1 predictions (the optimizer would maximize that level's NLL), and a 0
coefficient drops that level from the local loss entirely. Both are degenerate.

Following the instruction to adopt the most mathematically conservative
interpretation, we instead use a non-negative, depth-increasing ramp,
normalized so the per-level weights average to 1.0 (preserving the overall
local-loss scale that LAMBDA_L expects):

        raw_h = 1 + gamma_l * (h - 1) / max(|H| - 1, 1)        # 1-indexed h
        c_L^h = raw_h * |H| / sum_h(raw_h)

For |H| = 2, gamma_l = 1 this gives raw = [1, 2] -> c_L = [0.667, 1.333]:
both positive, the deeper level weighted more (as the paper intends via
gamma_L), and the loss remains well-posed. Set gamma_l = 0 for equal weights.
"""

import torch
import torch.nn as nn
import torch.nn.functional as F


def compute_level_weights(num_levels, gamma_l):
    """Return the per-level local-loss coefficients c_L^h as a 1-D tensor.

    Non-negative depth-increasing ramp normalized to mean 1.0 (see module
    docstring for why we deviate from the literal formula).

    Args:
        num_levels: |H| (2 for this dataset).
        gamma_l: spread of the ramp; 0 gives equal weights.

    Returns:
        FloatTensor of shape [num_levels].
    """
    denom = max(num_levels - 1, 1)
    raw = torch.tensor(
        [1.0 + gamma_l * (h - 1) / denom for h in range(1, num_levels + 1)],
        dtype=torch.float32,
    )
    return raw * num_levels / raw.sum()


def build_class_weights(label_counts_l1, label_counts_l2, device,
                        smoothing=0.1):
    """Compute inverse-frequency class weights to counteract imbalance.

    Weight for class c  =  (N / (num_classes * count_c)) ^ 0.5
    The square-root dampens extreme outliers (e.g. Sports & Outdoors is 197x
    Electronics; raw inverse-freq would give Electronics a weight of 197,
    causing instability).  Smoothing adds a floor so zero-count classes
    (present in the label map but absent from train) don't get infinite weight.

    Args:
        label_counts_l1: 1-D array/tensor of per-class sample counts for L1.
        label_counts_l2: 1-D array/tensor of per-class sample counts for L2.
        device: target device.
        smoothing: added to every count before computing weights.

    Returns:
        (w_l1, w_l2): FloatTensors of shape [num_l1] and [num_l2].
    """
    import numpy as np

    def _weights(counts):
        counts = np.asarray(counts, dtype=np.float64) + smoothing
        n      = counts.sum()
        k      = len(counts)
        raw    = (n / (k * counts)) ** 0.5
        # Normalise so the mean weight is 1 (keeps the loss scale stable).
        raw    = raw / raw.mean()
        return torch.tensor(raw, dtype=torch.float32).to(device)

    return _weights(label_counts_l1), _weights(label_counts_l2)


class HierarchicalLoss(nn.Module):
    """Combined local + hierarchical loss for a 2-level hierarchy."""

    def __init__(self, parent_lookup, num_l1, num_l2, lambda_l, lambda_h,
                 gamma_l=1.0, class_weights_l1=None, class_weights_l2=None):
        """Set up coefficients and the parent lookup tensor.

        Args:
            parent_lookup: dict {l2_idx: l1_idx} (every L2 class -> its L1).
            num_l1: number of level-1 classes.
            num_l2: number of level-2 classes.
            lambda_l: weight on the local loss.
            lambda_h: weight on the hierarchical loss.
            gamma_l: spread of the per-level local-loss ramp.
            class_weights_l1: optional FloatTensor [num_l1] — inverse-frequency
                weights that counteract class imbalance at level 1. Pass None
                to use uniform weights (original behaviour).
            class_weights_l2: same for level 2.
        """
        super().__init__()
        self.num_l1 = num_l1
        self.num_l2 = num_l2
        self.lambda_l = lambda_l
        self.lambda_h = lambda_h

        # Per-level local-loss coefficients (2 levels).
        weights = compute_level_weights(2, gamma_l)
        self.c_l1 = float(weights[0])
        self.c_l2 = float(weights[1])

        # Class weights registered as buffers so they move to the right device.
        if class_weights_l1 is None:
            class_weights_l1 = torch.ones(num_l1)
        if class_weights_l2 is None:
            class_weights_l2 = torch.ones(num_l2)
        self.register_buffer('class_weights_l1', class_weights_l1)
        self.register_buffer('class_weights_l2', class_weights_l2)

        # Parent lookup as a buffer tensor: index by L2 class -> L1 class.
        # Registered as a buffer so it moves with .to(device) automatically.
        parent_tensor = torch.zeros(num_l2, dtype=torch.long)
        for l2_idx, l1_idx in parent_lookup.items():
            parent_tensor[int(l2_idx)] = int(l1_idx)
        self.register_buffer('parent_tensor', parent_tensor)

    def forward(self, P1, P2, A1, labels_l1, labels_l2):
        """Compute the combined loss.

        Args:
            P1: level-1 log-probs [B, num_L1].
            P2: level-2 log-probs [B, num_L2].
            A1: level-1 hidden output [B, num_L1] (unused by the loss math;
                accepted to match the prescribed interface / the paper's
                forward signature).
            labels_l1: true level-1 indices [B].
            labels_l2: true level-2 indices [B].

        Returns:
            (total, local, hier) scalar tensors. ``total`` is the value to
            backprop; ``local`` and ``hier`` are returned for logging.
        """
        del A1  # not used in the loss; kept for interface compliance.

        # ---- Local loss: weighted per-level NLL ----------------------------
        # class_weights amplify the loss on rare classes so the model can't
        # ignore Electronics (56 samples) in favour of Sports (11,038 samples).
        nll_l1 = F.nll_loss(P1, labels_l1, weight=self.class_weights_l1)
        nll_l2 = F.nll_loss(P2, labels_l2, weight=self.class_weights_l2)
        local = self.c_l1 * nll_l1 + self.c_l2 * nll_l2

        # ---- Hierarchical loss (paper eq. 5-6) -----------------------------
        # For h = 1 (only inter-level step in a 2-level tree):
        #   predicted_child  = argmax(P2)            -> an L2 index per sample
        #   parent_of_child  = parent_lookup[child]  -> an L1 index per sample
        #   c_H = 1 - p_{P1}(parent_of_child)        -> confidence-based weight
        #   L_hier += NLL(parent_of_child, P1) * c_H
        predicted_child = P2.argmax(dim=-1)                      # [B]
        parent_of_child = self.parent_tensor[predicted_child]    # [B] in L1

        # p(parent) under P1: gather exp(log-prob) at the parent index.
        parent_logp = P1.gather(1, parent_of_child.unsqueeze(1)).squeeze(1)
        parent_prob = parent_logp.exp()                          # in [0, 1]

        # c_H in [0, 1]; detached so it scales the loss without contributing
        # its own gradient (it is a confidence weight, not a learned term).
        c_h = (1.0 - parent_prob).clamp(0.0, 1.0).detach()       # [B]

        # NLL(parent_of_child, P1) per sample = -log p(parent).
        nll_parent = -parent_logp                                # [B]
        hier = (nll_parent * c_h).mean()

        total = self.lambda_l * local + self.lambda_h * hier
        return total, local, hier
