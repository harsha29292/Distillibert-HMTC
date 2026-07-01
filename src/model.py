"""DB-BHCN: DistilBERT-based Branching Hierarchical Classification Network.

Architecture (paper Section 3.1, best "Direct Feature Input / DFI" config):

    text -> DistilBERT -> x = CLS hidden state [B, 768]

    Level-1 head:
        h1 = Dropout(LayerNorm(Linear(768  -> num_L1)(x)))
        A1 = ReLU(h1)            # hidden nonlinear output, fed forward + to loss
        P1 = LogSoftmax(h1)      # level-1 log-probabilities

    concat = [x ++ A1]           # DFI: CLS re-injected at every level

    Level-2 head:
        h2 = Dropout(LayerNorm(Linear(768 + num_L1 -> num_L2)(concat)))
        P2 = LogSoftmax(h2)      # level-2 log-probabilities

forward() returns (P1, P2, A1).

Reconciliation note (the spec gives two slightly different descriptions):
the architecture box shows ``A1 = ReLU(z1)`` / ``P1 = LogSoftmax(z1)`` on the
raw linear output, while the "between layers" note prescribes the order
Linear -> LayerNorm -> Dropout -> Activation. We apply LayerNorm + Dropout to
the linear output to obtain a processed pre-activation ``h``, then derive BOTH
``A1`` (ReLU) and ``P1`` (LogSoftmax) from it. This honors the explicit layer
ordering while keeping a single, consistent pre-activation per level.
"""

import torch
import torch.nn as nn
import torch.nn.functional as F
from transformers import DistilBertModel

# Map config string -> activation module for the hidden (A1) output.
_ACTIVATIONS = {
    'relu': nn.ReLU,
    'gelu': nn.GELU,
    'tanh': nn.Tanh,
}


class DBBHCN(nn.Module):
    """DistilBERT encoder with two branching, hierarchy-aware heads."""

    def __init__(self, num_l1, num_l2, model_name='distilbert-base-uncased',
                 dropout=0.1, hidden_act='relu'):
        """Build the encoder and the two classification heads.

        Args:
            num_l1: number of level-1 classes.
            num_l2: number of level-2 classes.
            model_name: HuggingFace encoder id (DistilBERT).
            dropout: dropout probability applied in each head.
            hidden_act: activation producing the hidden A1 vector ('relu').
        """
        super().__init__()
        self.num_l1 = num_l1
        self.num_l2 = num_l2

        self.encoder = DistilBertModel.from_pretrained(model_name)
        # DistilBERT exposes its hidden size as `dim`; fall back to hidden_size
        # for other backbones.
        hidden_size = getattr(self.encoder.config, 'dim', None)
        if hidden_size is None:
            hidden_size = self.encoder.config.hidden_size
        self.hidden_size = hidden_size

        if hidden_act not in _ACTIVATIONS:
            raise ValueError(f"Unsupported hidden_act '{hidden_act}'. "
                             f"Choose from {list(_ACTIVATIONS)}.")
        self.hidden_activation = _ACTIVATIONS[hidden_act]()

        # ---- Level-1 head: 768 -> num_L1 -----------------------------------
        self.l1_linear = nn.Linear(hidden_size, num_l1)
        self.l1_norm = nn.LayerNorm(num_l1)
        self.l1_dropout = nn.Dropout(dropout)

        # ---- Level-2 head: (768 + num_L1) -> num_L2 (DFI concat) -----------
        l2_in = hidden_size + num_l1
        self.l2_linear = nn.Linear(l2_in, num_l2)
        self.l2_norm = nn.LayerNorm(num_l2)
        self.l2_dropout = nn.Dropout(dropout)

    def forward(self, input_ids, attention_mask):
        """Run the encoder and both heads.

        Args:
            input_ids: LongTensor [B, MAX_LEN].
            attention_mask: LongTensor [B, MAX_LEN].

        Returns:
            P1: log-probs for level 1 [B, num_L1].
            P2: log-probs for level 2 [B, num_L2].
            A1: hidden ReLU output of level 1 [B, num_L1] (used by the loss).
        """
        # DistilBERT has no pooler; the CLS token is position 0 of the last
        # hidden state.
        out = self.encoder(input_ids=input_ids, attention_mask=attention_mask)
        x = out.last_hidden_state[:, 0]          # [B, hidden_size]

        # Level-1 head.
        h1 = self.l1_dropout(self.l1_norm(self.l1_linear(x)))
        A1 = self.hidden_activation(h1)          # [B, num_L1]
        P1 = F.log_softmax(h1, dim=-1)           # [B, num_L1]

        # Level-2 head with DFI: re-inject CLS alongside the level-1 hidden.
        concat = torch.cat([x, A1], dim=-1)      # [B, hidden_size + num_L1]
        h2 = self.l2_dropout(self.l2_norm(self.l2_linear(concat)))
        P2 = F.log_softmax(h2, dim=-1)           # [B, num_L2]

        return P1, P2, A1

    def count_parameters(self):
        """Print and return (trainable, total) parameter counts."""
        total = sum(p.numel() for p in self.parameters())
        trainable = sum(p.numel() for p in self.parameters() if p.requires_grad)
        print(f"[model] Trainable params: {trainable:,} / Total: {total:,} "
              f"({100.0 * trainable / max(total, 1):.1f}% trainable)")
        return trainable, total

    def freeze_encoder(self):
        """Freeze all DistilBERT encoder weights (for the frozen ablation).

        Only the two heads remain trainable afterwards.
        """
        for p in self.encoder.parameters():
            p.requires_grad = False
        print("[model] DistilBERT encoder frozen (heads remain trainable).")
