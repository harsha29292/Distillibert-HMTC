"""Training entry point for DB-BHCN + CAHI.

Usage (from the project root, with the dataset placed under data/walmart/):

    python train.py                  # full training + final test eval + sweep
    python train.py --freeze-encoder # ablation: train heads only
    python train.py --sweep-only     # load best checkpoint, run tau sweep only
    python train.py --no-amp         # disable mixed precision

Pipeline:
  1. seed everything (torch / numpy / random)
  2. build dataloaders + metadata (class counts, parent lookup)
  3. build the parent_lookup {l2_idx: l1_idx}
  4. build DB-BHCN, move to device, print param count
  5. build HierarchicalLoss
  6. AdamW (no weight decay on bias / LayerNorm) + linear warmup schedule
  7. train EPOCHS, evaluate on val each epoch, log to outputs/training_log.csv,
     keep the best checkpoint by val_acc_l2
  8. load best checkpoint, evaluate the test set with standard inference and
     CAHI@tau=0.6, print a clean comparison table, and run the threshold sweep
"""

import os
import csv
import random
import argparse

import numpy as np
import pandas as pd
import torch
from torch.optim import AdamW
from tqdm import tqdm
from transformers import get_linear_schedule_with_warmup

os.environ.setdefault('TOKENIZERS_PARALLELISM', 'false')

import config
from src.dataset import build_dataloaders
from src.model import DBBHCN
from src.loss import HierarchicalLoss
from src import evaluate as ev
from src import inference as inf


# ---------------------------------------------------------------------------
# Reproducibility
# ---------------------------------------------------------------------------
def set_seed(seed):
    """Seed Python, NumPy, and PyTorch (CPU + CUDA) for reproducibility."""
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    print(f"[train] Seed set to {seed}")


def get_device():
    """Return the configured device, falling back to CPU if CUDA is absent."""
    if config.DEVICE.startswith('cuda') and not torch.cuda.is_available():
        print("[train] CUDA requested but unavailable -> falling back to CPU.")
        return torch.device('cpu')
    return torch.device(config.DEVICE)


def build_parent_tensor(parent_lookup, num_l2, device):
    """Build a [num_l2] LongTensor mapping each L2 index to its L1 parent."""
    t = torch.zeros(num_l2, dtype=torch.long)
    for l2_idx, l1_idx in parent_lookup.items():
        t[int(l2_idx)] = int(l1_idx)
    return t.to(device)


# ---------------------------------------------------------------------------
# Optimizer
# ---------------------------------------------------------------------------
def build_optimizer(model, lr, weight_decay):
    """AdamW with weight decay disabled for bias and LayerNorm parameters.

    Standard transformer practice: applying weight decay to biases and
    normalization scales hurts performance, so they go in a separate group with
    weight_decay=0.
    """
    decay, no_decay = [], []
    for name, param in model.named_parameters():
        if not param.requires_grad:
            continue
        if 'bias' in name.lower() or 'norm' in name.lower():
            no_decay.append(param)
        else:
            decay.append(param)
    groups = [
        {'params': decay, 'weight_decay': weight_decay},
        {'params': no_decay, 'weight_decay': 0.0},
    ]
    return AdamW(groups, lr=lr)


# ---------------------------------------------------------------------------
# Train / eval one epoch
# ---------------------------------------------------------------------------
def _accumulate_batch_metrics(P1, P2, labels_l1, labels_l2, parent_tensor,
                              acc):
    """Update running correct / violation / count totals for one batch."""
    pred_l1 = P1.argmax(dim=-1)
    pred_l2 = P2.argmax(dim=-1)
    acc['correct_l1'] += int((pred_l1 == labels_l1).sum().item())
    acc['correct_l2'] += int((pred_l2 == labels_l2).sum().item())
    parent_of_pred = parent_tensor[pred_l2]
    acc['violations'] += int((parent_of_pred != pred_l1).sum().item())
    acc['n'] += labels_l1.size(0)


def train_one_epoch(model, loader, criterion, optimizer, scheduler, scaler,
                    device, parent_tensor, use_amp, epoch):
    """Train for one epoch; return averaged loss components and metrics."""
    model.train()
    totals = {'loss': 0.0, 'local': 0.0, 'hier': 0.0, 'steps': 0}
    acc = {'correct_l1': 0, 'correct_l2': 0, 'violations': 0, 'n': 0}

    pbar = tqdm(loader, desc=f"Epoch {epoch} [train]", leave=False)
    for step, batch in enumerate(pbar, start=1):
        input_ids = batch['input_ids'].to(device)
        attention_mask = batch['attention_mask'].to(device)
        labels_l1 = batch['label_l1'].to(device)
        labels_l2 = batch['label_l2'].to(device)

        optimizer.zero_grad(set_to_none=True)
        with torch.cuda.amp.autocast(enabled=use_amp):
            P1, P2, A1 = model(input_ids, attention_mask)
            loss, local, hier = criterion(P1, P2, A1, labels_l1, labels_l2)

        scaler.scale(loss).backward()
        scaler.step(optimizer)
        scaler.update()
        scheduler.step()

        totals['loss'] += float(loss.item())
        totals['local'] += float(local.item())
        totals['hier'] += float(hier.item())
        totals['steps'] += 1
        _accumulate_batch_metrics(P1, P2, labels_l1, labels_l2,
                                  parent_tensor, acc)

        if step % 50 == 0:
            avg = totals['loss'] / totals['steps']
            pbar.set_postfix(loss=f"{avg:.4f}")
            print(f"    [epoch {epoch} step {step}] "
                  f"loss={loss.item():.4f} "
                  f"(local={local.item():.4f}, hier={hier.item():.4f}) "
                  f"lr={scheduler.get_last_lr()[0]:.2e}")

    steps = max(totals['steps'], 1)
    n = max(acc['n'], 1)
    return {
        'loss': totals['loss'] / steps,
        'loss_local': totals['local'] / steps,
        'loss_hier': totals['hier'] / steps,
        'acc_l1': acc['correct_l1'] / n,
        'acc_l2': acc['correct_l2'] / n,
        'violation_rate': acc['violations'] / n,
    }


@torch.no_grad()
def evaluate_split(model, loader, criterion, device, parent_tensor, use_amp):
    """Evaluate a split: return averaged loss components and metrics."""
    model.eval()
    totals = {'loss': 0.0, 'local': 0.0, 'hier': 0.0, 'steps': 0}
    acc = {'correct_l1': 0, 'correct_l2': 0, 'violations': 0, 'n': 0}

    for batch in loader:
        input_ids = batch['input_ids'].to(device)
        attention_mask = batch['attention_mask'].to(device)
        labels_l1 = batch['label_l1'].to(device)
        labels_l2 = batch['label_l2'].to(device)

        with torch.cuda.amp.autocast(enabled=use_amp):
            P1, P2, A1 = model(input_ids, attention_mask)
            loss, local, hier = criterion(P1, P2, A1, labels_l1, labels_l2)

        totals['loss'] += float(loss.item())
        totals['local'] += float(local.item())
        totals['hier'] += float(hier.item())
        totals['steps'] += 1
        _accumulate_batch_metrics(P1, P2, labels_l1, labels_l2,
                                  parent_tensor, acc)

    steps = max(totals['steps'], 1)
    n = max(acc['n'], 1)
    return {
        'loss': totals['loss'] / steps,
        'loss_local': totals['local'] / steps,
        'loss_hier': totals['hier'] / steps,
        'acc_l1': acc['correct_l1'] / n,
        'acc_l2': acc['correct_l2'] / n,
        'violation_rate': acc['violations'] / n,
    }


# ---------------------------------------------------------------------------
# Logging / checkpointing
# ---------------------------------------------------------------------------
TRAIN_LOG_FIELDS = [
    'epoch',
    'train_loss', 'train_loss_local', 'train_loss_hier',
    'train_acc_l1', 'train_acc_l2', 'train_violation_rate',
    'val_loss', 'val_loss_local', 'val_loss_hier',
    'val_acc_l1', 'val_acc_l2', 'val_violation_rate',
]


def init_training_log(path):
    """Create (overwrite) the training log CSV with a header row."""
    os.makedirs(os.path.dirname(path), exist_ok=True)
    with open(path, 'w', newline='', encoding='utf-8') as f:
        csv.DictWriter(f, fieldnames=TRAIN_LOG_FIELDS).writeheader()


def append_training_log(path, row):
    """Append one epoch's metrics row to the training log CSV."""
    with open(path, 'a', newline='', encoding='utf-8') as f:
        csv.DictWriter(f, fieldnames=TRAIN_LOG_FIELDS).writerow(row)


def save_checkpoint(model, meta, path):
    """Save model weights plus the metadata needed to rebuild for inference."""
    os.makedirs(os.path.dirname(path), exist_ok=True)
    torch.save({
        'state_dict': model.state_dict(),
        'num_l1': meta['num_l1'],
        'num_l2': meta['num_l2'],
        'parent_lookup': meta['parent_lookup'],
        'idx_to_l1': meta['idx_to_l1'],
        'idx_to_l2': meta['idx_to_l2'],
        'model_name': config.MODEL_NAME,
        'dropout': config.DROPOUT,
        'hidden_act': config.HIDDEN_ACT,
    }, path)


def load_checkpoint(path, device):
    """Rebuild a DB-BHCN model from a saved checkpoint and return (model, ckpt)."""
    ckpt = torch.load(path, map_location=device)
    model = DBBHCN(
        num_l1=ckpt['num_l1'], num_l2=ckpt['num_l2'],
        model_name=ckpt['model_name'], dropout=ckpt['dropout'],
        hidden_act=ckpt['hidden_act'],
    ).to(device)
    model.load_state_dict(ckpt['state_dict'])
    return model, ckpt


# ---------------------------------------------------------------------------
# Final test-set reporting
# ---------------------------------------------------------------------------
def save_test_predictions(model, loader, device, path):
    """Save per-sample standard and CAHI@0.6 predictions for later analysis.

    Columns: true_l1, true_l2, pred_l1_std, pred_l2_std, pred_l1_cahi,
    pred_l2_cahi (the notebook builds confusion matrices from this).
    """
    outputs = ev.collect_outputs(model, loader, device)
    cahi_l1, cahi_l2 = ev.apply_abstention(
        outputs, config.TAU_LEVEL1, config.TAU_LEVEL2)
    df = pd.DataFrame({
        'true_l1': outputs['true_l1'],
        'true_l2': outputs['true_l2'],
        'pred_l1_std': outputs['pred_l1'],
        'pred_l2_std': outputs['pred_l2'],
        'pred_l1_cahi': cahi_l1,
        'pred_l2_cahi': cahi_l2,
    })
    df.to_csv(path, index=False)
    print(f"[train] Saved test predictions to {path}")


def print_final_comparison(std_metrics, cahi_metrics, path):
    """Print and save the standard-vs-CAHI comparison table for the test set."""
    rows = [
        ('Coverage', std_metrics['coverage'], cahi_metrics['coverage']),
        ('Accuracy L1', std_metrics['accuracy_l1'], cahi_metrics['accuracy_l1']),
        ('Accuracy L2', std_metrics['accuracy_l2'], cahi_metrics['accuracy_l2']),
        ('Violation rate', std_metrics['violation_rate'],
         cahi_metrics['violation_rate']),
        ('AU(PRC) L2', std_metrics['auprc_l2'], cahi_metrics['auprc_l2']),
    ]
    print("\n" + "=" * 60)
    print("  FINAL TEST RESULTS  —  Standard  vs  CAHI (tau=0.6)")
    print("=" * 60)
    print(f"  {'Metric':<18}{'Standard':>14}{'CAHI@0.6':>14}")
    print("  " + "-" * 46)
    for name, s, c in rows:
        s_str = 'NaN' if (isinstance(s, float) and np.isnan(s)) else f"{s:.4f}"
        c_str = 'NaN' if (isinstance(c, float) and np.isnan(c)) else f"{c:.4f}"
        print(f"  {name:<18}{s_str:>14}{c_str:>14}")
    print("=" * 60 + "\n")

    pd.DataFrame({
        'metric': [r[0] for r in rows],
        'standard': [r[1] for r in rows],
        'cahi_tau0.6': [r[2] for r in rows],
    }).to_csv(path, index=False)
    print(f"[train] Saved final results to {path}")


def run_final_evaluation(model, test_loader, meta, device):
    """Run standard + CAHI test evaluation, save predictions, table, and sweep."""
    print("\n[train] Evaluating best model on the TEST set...")
    std_metrics = ev.full_evaluation(
        model, test_loader, meta['parent_lookup'], meta['num_l2'],
        mode='standard', device=device, verbose=True)
    cahi_metrics = ev.full_evaluation(
        model, test_loader, meta['parent_lookup'], meta['num_l2'],
        mode='cahi', tau_l1=config.TAU_LEVEL1, tau_l2=config.TAU_LEVEL2,
        device=device, verbose=True)

    print_final_comparison(std_metrics, cahi_metrics, config.FINAL_RESULTS_PATH)
    save_test_predictions(model, test_loader, device,
                          config.TEST_PREDICTIONS_PATH)

    print("\n[train] Running CAHI threshold sweep on the TEST set...")
    sweep_df = inf.sweep_thresholds(
        model, test_loader, config.TAU_SWEEP,
        meta['parent_lookup'], meta['num_l2'], device=device)
    sweep_df.to_csv(config.THRESHOLD_SWEEP_PATH, index=False)
    print(f"[train] Saved threshold sweep to {config.THRESHOLD_SWEEP_PATH}")
    print(sweep_df.to_string(index=False))


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------
def main():
    """Parse args and run training (or a sweep-only pass)."""
    parser = argparse.ArgumentParser(description="Train DB-BHCN + CAHI.")
    parser.add_argument('--sweep-only', action='store_true',
                        help="Skip training; load best checkpoint and run the "
                             "test-set evaluation + threshold sweep.")
    parser.add_argument('--freeze-encoder', action='store_true',
                        help="Freeze DistilBERT and train only the heads "
                             "(ablation).")
    parser.add_argument('--no-amp', action='store_true',
                        help="Disable automatic mixed precision.")
    args = parser.parse_args()

    set_seed(config.SEED)
    device = get_device()
    print(f"[train] Device: {device}")
    use_amp = (device.type == 'cuda') and (not args.no_amp)
    print(f"[train] Mixed precision (AMP): {use_amp}")

    train_loader, val_loader, test_loader, meta = build_dataloaders(config)
    parent_tensor = build_parent_tensor(
        meta['parent_lookup'], meta['num_l2'], device)

    # ---- class-frequency weights (counteract Sports & Outdoors domination) ---
    # Count occurrences of each L1 / L2 class in the TRAINING split only.
    import numpy as np
    from src.loss import build_class_weights

    train_l1_labels = np.array([
        batch['label_l1'].numpy() for batch in train_loader
    ], dtype=object)
    train_l1_labels = np.concatenate(train_l1_labels)
    train_l2_labels = np.array([
        batch['label_l2'].numpy() for batch in train_loader
    ], dtype=object)
    train_l2_labels = np.concatenate(train_l2_labels)

    counts_l1 = np.bincount(train_l1_labels, minlength=meta['num_l1'])
    counts_l2 = np.bincount(train_l2_labels, minlength=meta['num_l2'])
    cw_l1, cw_l2 = build_class_weights(counts_l1, counts_l2, device)

    # Print the top-5 up-weighted L1 classes so it's visible in the log.
    top5 = np.argsort(cw_l1.cpu().numpy())[::-1][:5]
    print("[train] Top-5 up-weighted L1 classes (class : weight):")
    for idx in top5:
        print(f"    {meta['idx_to_l1'][int(idx)]:<30} {float(cw_l1[idx]):.3f}  "
              f"(n={counts_l1[idx]})")

    # ---- sweep-only path: load best checkpoint and report ------------------
    if args.sweep_only:
        if not os.path.exists(config.BEST_MODEL_PATH):
            raise FileNotFoundError(
                f"No checkpoint at {config.BEST_MODEL_PATH}. Train first.")
        print(f"[train] Loading best checkpoint from {config.BEST_MODEL_PATH}")
        model, _ = load_checkpoint(config.BEST_MODEL_PATH, device)
        model.count_parameters()
        run_final_evaluation(model, test_loader, meta, device)
        return

    # ---- build model / loss / optim ---------------------------------------
    model = DBBHCN(
        num_l1=meta['num_l1'], num_l2=meta['num_l2'],
        model_name=config.MODEL_NAME, dropout=config.DROPOUT,
        hidden_act=config.HIDDEN_ACT,
    ).to(device)
    if args.freeze_encoder:
        model.freeze_encoder()
    model.count_parameters()

    criterion = HierarchicalLoss(
        parent_lookup=meta['parent_lookup'],
        num_l1=meta['num_l1'], num_l2=meta['num_l2'],
        lambda_l=config.LAMBDA_L, lambda_h=config.LAMBDA_H,
        gamma_l=config.GAMMA_L,
        class_weights_l1=cw_l1,
        class_weights_l2=cw_l2,
    ).to(device)
    print(f"[train] Local-loss level weights: c_L1={criterion.c_l1:.3f}, "
          f"c_L2={criterion.c_l2:.3f}")

    optimizer = build_optimizer(model, config.LR, config.WEIGHT_DECAY)
    total_steps = len(train_loader) * config.EPOCHS
    warmup_steps = int(config.WARMUP_RATIO * total_steps)
    scheduler = get_linear_schedule_with_warmup(
        optimizer, num_warmup_steps=warmup_steps,
        num_training_steps=total_steps)
    scaler = torch.cuda.amp.GradScaler(enabled=use_amp)
    print(f"[train] Total steps: {total_steps} | warmup steps: {warmup_steps}")

    # ---- training loop -----------------------------------------------------
    init_training_log(config.TRAINING_LOG_PATH)
    best_val_acc_l2 = -1.0
    for epoch in range(1, config.EPOCHS + 1):
        tr = train_one_epoch(model, train_loader, criterion, optimizer,
                             scheduler, scaler, device, parent_tensor,
                             use_amp, epoch)
        va = evaluate_split(model, val_loader, criterion, device,
                            parent_tensor, use_amp)

        print(f"\n[Epoch {epoch}/{config.EPOCHS}] "
              f"train_loss={tr['loss']:.4f} "
              f"(local={tr['loss_local']:.4f}, hier={tr['loss_hier']:.4f}) | "
              f"train_acc_l1={tr['acc_l1']:.4f} train_acc_l2={tr['acc_l2']:.4f}")
        print(f"            "
              f"val_loss={va['loss']:.4f} "
              f"(local={va['loss_local']:.4f}, hier={va['loss_hier']:.4f}) | "
              f"val_acc_l1={va['acc_l1']:.4f} val_acc_l2={va['acc_l2']:.4f} | "
              f"val_violation_rate={va['violation_rate']:.4f}")

        append_training_log(config.TRAINING_LOG_PATH, {
            'epoch': epoch,
            'train_loss': tr['loss'], 'train_loss_local': tr['loss_local'],
            'train_loss_hier': tr['loss_hier'],
            'train_acc_l1': tr['acc_l1'], 'train_acc_l2': tr['acc_l2'],
            'train_violation_rate': tr['violation_rate'],
            'val_loss': va['loss'], 'val_loss_local': va['loss_local'],
            'val_loss_hier': va['loss_hier'],
            'val_acc_l1': va['acc_l1'], 'val_acc_l2': va['acc_l2'],
            'val_violation_rate': va['violation_rate'],
        })

        if va['acc_l2'] > best_val_acc_l2:
            best_val_acc_l2 = va['acc_l2']
            save_checkpoint(model, meta, config.BEST_MODEL_PATH)
            print(f"            * New best (val_acc_l2={best_val_acc_l2:.4f}) "
                  f"-> saved to {config.BEST_MODEL_PATH}")

    print(f"\n[train] Training complete. Best val_acc_l2={best_val_acc_l2:.4f}")

    # ---- load best and evaluate on test -----------------------------------
    best_model, _ = load_checkpoint(config.BEST_MODEL_PATH, device)
    run_final_evaluation(best_model, test_loader, meta, device)


if __name__ == '__main__':
    main()
