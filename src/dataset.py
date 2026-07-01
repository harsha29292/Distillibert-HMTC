"""Dataset loading, label encoding, and DataLoader construction for Walmart 30k.

This module:
  * reads the raw Walmart product CSV from ``config.DATA_DIR``,
  * parses the 2-level category path,
  * builds integer label encoders for level 1 and level 2,
  * tokenizes the product name with the DistilBERT tokenizer,
  * splits into train/val/test (8:1:1) with a fixed seed,
  * returns three DataLoaders plus a ``meta`` dict (class counts, parent
    lookup, decode tables) needed by the model, loss, and inference code.

Design choices (documented because the paper / spec leave them implicit):

1. Category separator. The spec says split on ``" > "``. The public
   promptcloud Walmart 2019 CSV actually uses ``" | "``. We auto-detect the
   separator per file so the same code works with either; ``" > "`` is tried
   first to honor the spec.

2. Level-2 identity. A naive encoder keyed on the level-2 *string* breaks when
   the same subcategory name appears under two different level-1 parents (e.g.
   "Accessories" under both "Electronics" and "Clothing"); the parent lookup
   would then be ambiguous. The hierarchical loss requires that every L2 class
   has *exactly one* L1 parent, so we key each L2 class on the full
   ``(level1, level2)`` pair. This is the mathematically conservative choice:
   it guarantees a well-defined tree. The decoded L2 name is rendered as
   ``"level1 > level2"`` for readability.

3. Windows DataLoaders use ``num_workers=0`` to avoid the multiprocessing /
   tokenizer fork issues that occur with spawn-based workers on Windows.
"""

import os
import glob
import json

import numpy as np
import pandas as pd
import torch
from torch.utils.data import Dataset, DataLoader
from sklearn.model_selection import train_test_split
from transformers import AutoTokenizer

# Columns we rely on in the raw CSV.
TEXT_COL = 'Product Name'
CATEGORY_COL = 'Category'

# Candidate separators, tried in order. The spec's " > " takes priority.
CANDIDATE_SEPARATORS = [' > ', ' | ', '|', '>']


def _find_csv(data_dir):
    """Return the path to the product CSV under ``data_dir`` (searched recursively).

    Searches ``data_dir`` and all sub-directories so the CSV is found even when
    the Kaggle archive extracted it into a nested folder (the Walmart zip
    unpacks to ``data/walmart/home/sdf/...csv``). Returns the first match and
    warns if several CSVs are present. Raises a clear error if none is found.
    """
    pattern = os.path.join(data_dir, '**', '*.csv')
    matches = sorted(glob.glob(pattern, recursive=True))
    if not matches:
        raise FileNotFoundError(
            f"No CSV found anywhere under '{data_dir}'. Download the Walmart 30k "
            f"dataset and place (or unzip) the .csv inside that folder."
        )
    if len(matches) > 1:
        print(f"[dataset] {len(matches)} CSVs found under '{data_dir}'; "
              f"using the first: {matches[0]}")
    return matches[0]


def _detect_separator(category_series):
    """Pick the category separator by counting how often each candidate splits
    a sampled row into at least two parts.

    Returns the first candidate (in priority order) that produces a 2+ level
    split for the majority of non-null sampled rows.
    """
    sample = category_series.dropna().astype(str).head(200)
    best_sep = CANDIDATE_SEPARATORS[0]
    best_hits = -1
    for sep in CANDIDATE_SEPARATORS:
        hits = int(sample.apply(lambda s: len(s.split(sep)) >= 2).sum())
        # Strict ">" over " > " etc.: keep the first (highest-priority) that
        # clearly works for most rows.
        if hits > best_hits:
            best_hits = hits
            best_sep = sep
        if hits >= 0.9 * len(sample) and len(sample) > 0:
            return sep
    return best_sep


def _parse_categories(df, separator):
    """Split the category column into level-1 and level-2 strings.

    Rows whose category does not yield at least two levels are dropped (we need
    a full 2-level path for hierarchical training). Returns a new DataFrame with
    added ``level1`` and ``level2`` string columns.
    """
    df = df.copy()
    cats = df[CATEGORY_COL].astype(str)

    def split_row(s):
        parts = [p.strip() for p in s.split(separator) if p.strip() != '']
        if len(parts) < 2:
            return (None, None)
        return (parts[0], parts[1])

    parsed = cats.apply(split_row)
    df['level1'] = parsed.apply(lambda t: t[0])
    df['level2'] = parsed.apply(lambda t: t[1])

    before = len(df)
    df = df.dropna(subset=['level1', 'level2', TEXT_COL])
    df = df[df[TEXT_COL].astype(str).str.strip() != '']
    after = len(df)
    if after < before:
        print(f"[dataset] Dropped {before - after} rows with missing text or "
              f"incomplete (<2 level) category path.")
    return df.reset_index(drop=True)


def _build_encoders(df):
    """Build level-1 and level-2 integer encoders plus the parent lookup.

    Level-1 classes are keyed on the level-1 string. Level-2 classes are keyed
    on the ``(level1, level2)`` pair (see module docstring) so each L2 class has
    exactly one L1 parent.

    Returns a dict with:
        l1_to_idx, idx_to_l1
        l2_to_idx (keyed by (l1, l2) tuple), idx_to_l2 (human-readable string)
        parent_lookup : {l2_idx: l1_idx}
    """
    l1_classes = sorted(df['level1'].unique().tolist())
    l1_to_idx = {name: i for i, name in enumerate(l1_classes)}
    idx_to_l1 = {i: name for name, i in l1_to_idx.items()}

    pair_keys = sorted(set(zip(df['level1'].tolist(), df['level2'].tolist())))
    l2_to_idx = {pair: i for i, pair in enumerate(pair_keys)}
    idx_to_l2 = {i: f"{l1} > {l2}" for (l1, l2), i in l2_to_idx.items()}

    parent_lookup = {l2_idx: l1_to_idx[pair[0]]
                     for pair, l2_idx in l2_to_idx.items()}

    return {
        'l1_to_idx': l1_to_idx,
        'idx_to_l1': idx_to_l1,
        'l2_to_idx': l2_to_idx,
        'idx_to_l2': idx_to_l2,
        'parent_lookup': parent_lookup,
    }


def _encode_labels(df, encoders):
    """Map each row to (label_l1, label_l2) integer indices.

    Returns two numpy int arrays aligned with ``df``'s rows.
    """
    l1_idx = df['level1'].map(encoders['l1_to_idx']).to_numpy()
    pairs = list(zip(df['level1'].tolist(), df['level2'].tolist()))
    l2_idx = np.array([encoders['l2_to_idx'][p] for p in pairs], dtype=np.int64)
    return l1_idx.astype(np.int64), l2_idx


def _warn_small_classes(labels, idx_to_name, level_name, min_count=10):
    """Print a warning listing any class with fewer than ``min_count`` samples.

    Small classes hurt both training stability and the AU(PRC) estimate, so we
    surface them on load rather than failing silently.
    """
    values, counts = np.unique(labels, return_counts=True)
    small = [(idx_to_name.get(int(v), str(v)), int(c))
             for v, c in zip(values, counts) if c < min_count]
    if small:
        print(f"[dataset] WARNING: {len(small)} {level_name} class(es) have "
              f"< {min_count} examples:")
        for name, c in small[:20]:
            print(f"    - {name}: {c}")
        if len(small) > 20:
            print(f"    ... and {len(small) - 20} more.")


class WalmartDataset(Dataset):
    """Torch Dataset over tokenized Walmart product names with 2-level labels.

    Tokenization is performed lazily in ``__getitem__`` (keeps memory low and
    plays nicely with ``num_workers=0`` on Windows).
    """

    def __init__(self, texts, labels_l1, labels_l2, tokenizer, max_len):
        """Store raw texts, integer labels, the tokenizer, and max length.

        Args:
            texts: list[str] of product names.
            labels_l1: int array of level-1 class indices.
            labels_l2: int array of level-2 class indices.
            tokenizer: a HuggingFace tokenizer instance.
            max_len: int max token length (padded/truncated to this).
        """
        self.texts = list(texts)
        self.labels_l1 = np.asarray(labels_l1, dtype=np.int64)
        self.labels_l2 = np.asarray(labels_l2, dtype=np.int64)
        self.tokenizer = tokenizer
        self.max_len = max_len

    def __len__(self):
        """Number of samples in this split."""
        return len(self.texts)

    def __getitem__(self, idx):
        """Tokenize one product name and return a dict of tensors.

        Returns keys: input_ids [MAX_LEN], attention_mask [MAX_LEN],
        label_l1 (scalar), label_l2 (scalar).
        """
        enc = self.tokenizer(
            str(self.texts[idx]),
            max_length=self.max_len,
            padding='max_length',
            truncation=True,
            return_tensors='pt',
        )
        return {
            'input_ids': enc['input_ids'].squeeze(0),
            'attention_mask': enc['attention_mask'].squeeze(0),
            'label_l1': torch.tensor(self.labels_l1[idx], dtype=torch.long),
            'label_l2': torch.tensor(self.labels_l2[idx], dtype=torch.long),
        }


def _save_label_mappings(encoders, out_path):
    """Persist label mappings + parent lookup to JSON so inference can decode.

    JSON keys must be strings, so integer-keyed maps are stringified; loaders
    are expected to cast back to int.
    """
    os.makedirs(os.path.dirname(out_path), exist_ok=True)
    serializable = {
        'idx_to_l1': {str(k): v for k, v in encoders['idx_to_l1'].items()},
        'idx_to_l2': {str(k): v for k, v in encoders['idx_to_l2'].items()},
        'parent_lookup': {str(k): int(v)
                          for k, v in encoders['parent_lookup'].items()},
        'num_l1': len(encoders['l1_to_idx']),
        'num_l2': len(encoders['l2_to_idx']),
    }
    with open(out_path, 'w', encoding='utf-8') as f:
        json.dump(serializable, f, indent=2, ensure_ascii=False)
    print(f"[dataset] Saved label mappings to {out_path}")


def load_label_mappings(path):
    """Load label mappings saved by ``_save_label_mappings`` (int-keyed)."""
    with open(path, 'r', encoding='utf-8') as f:
        raw = json.load(f)
    return {
        'idx_to_l1': {int(k): v for k, v in raw['idx_to_l1'].items()},
        'idx_to_l2': {int(k): v for k, v in raw['idx_to_l2'].items()},
        'parent_lookup': {int(k): int(v)
                          for k, v in raw['parent_lookup'].items()},
        'num_l1': int(raw['num_l1']),
        'num_l2': int(raw['num_l2']),
    }


def build_dataloaders(config, tokenizer=None):
    """Build train/val/test DataLoaders and a metadata dict.

    Pipeline: read CSV -> detect separator -> parse 2-level categories ->
    encode labels -> 8:1:1 split (seeded) -> tokenize via DistilBERT ->
    wrap in DataLoaders. Also prints dataset stats and saves label mappings.

    Args:
        config: the ``config`` module (provides DATA_DIR, MAX_LEN, BATCH_SIZE,
            MODEL_NAME, SEED, OUTPUT_DIR, LABEL_MAP_PATH).
        tokenizer: optional preloaded tokenizer; created from MODEL_NAME if None.

    Returns:
        (train_loader, val_loader, test_loader, meta) where ``meta`` is a dict
        with: num_l1, num_l2, parent_lookup, idx_to_l1, idx_to_l2, tokenizer.
    """
    if tokenizer is None:
        tokenizer = AutoTokenizer.from_pretrained(config.MODEL_NAME)

    csv_path = _find_csv(config.DATA_DIR)
    print(f"[dataset] Reading {csv_path}")
    df = pd.read_csv(csv_path, dtype=str, on_bad_lines='skip',
                     encoding='utf-8', engine='python')

    # Validate required columns are present.
    for col in (TEXT_COL, CATEGORY_COL):
        if col not in df.columns:
            raise KeyError(
                f"Expected column '{col}' not found in CSV. Available columns: "
                f"{list(df.columns)}"
            )

    separator = _detect_separator(df[CATEGORY_COL])
    print(f"[dataset] Using category separator: {separator!r}")

    df = _parse_categories(df, separator)
    encoders = _build_encoders(df)
    labels_l1, labels_l2 = _encode_labels(df, encoders)
    texts = df[TEXT_COL].astype(str).tolist()

    num_l1 = len(encoders['l1_to_idx'])
    num_l2 = len(encoders['l2_to_idx'])

    # 8:1:1 split with a fixed seed. First carve off 20% (val+test), then split
    # that in half. Non-stratified: the (l1,l2) pair label space is fine-grained
    # and some pairs are too rare to stratify reliably.
    idx_all = np.arange(len(texts))
    idx_train, idx_tmp = train_test_split(
        idx_all, test_size=0.2, random_state=config.SEED, shuffle=True)
    idx_val, idx_test = train_test_split(
        idx_tmp, test_size=0.5, random_state=config.SEED, shuffle=True)

    def subset(indices):
        return ([texts[i] for i in indices],
                labels_l1[indices], labels_l2[indices])

    tr_texts, tr_l1, tr_l2 = subset(idx_train)
    va_texts, va_l1, va_l2 = subset(idx_val)
    te_texts, te_l1, te_l2 = subset(idx_test)

    # --- dataset stats ------------------------------------------------------
    print("=" * 60)
    print("[dataset] Walmart hierarchical dataset loaded")
    print(f"    Level-1 classes : {num_l1}")
    print(f"    Level-2 classes : {num_l2}  (keyed on (L1, L2) pairs)")
    print(f"    Train / Val / Test : {len(tr_texts)} / {len(va_texts)} / "
          f"{len(te_texts)}")
    _warn_small_classes(labels_l1, encoders['idx_to_l1'], 'level-1')
    _warn_small_classes(labels_l2, encoders['idx_to_l2'], 'level-2')
    print("=" * 60)

    _save_label_mappings(encoders, config.LABEL_MAP_PATH)

    train_ds = WalmartDataset(tr_texts, tr_l1, tr_l2, tokenizer, config.MAX_LEN)
    val_ds = WalmartDataset(va_texts, va_l1, va_l2, tokenizer, config.MAX_LEN)
    test_ds = WalmartDataset(te_texts, te_l1, te_l2, tokenizer, config.MAX_LEN)

    # num_workers=0 for Windows safety; pin_memory speeds host->GPU copies.
    pin = torch.cuda.is_available()
    train_loader = DataLoader(train_ds, batch_size=config.BATCH_SIZE,
                              shuffle=True, num_workers=0, pin_memory=pin)
    val_loader = DataLoader(val_ds, batch_size=config.BATCH_SIZE,
                            shuffle=False, num_workers=0, pin_memory=pin)
    test_loader = DataLoader(test_ds, batch_size=config.BATCH_SIZE,
                             shuffle=False, num_workers=0, pin_memory=pin)

    meta = {
        'num_l1': num_l1,
        'num_l2': num_l2,
        'parent_lookup': encoders['parent_lookup'],
        'idx_to_l1': encoders['idx_to_l1'],
        'idx_to_l2': encoders['idx_to_l2'],
        'tokenizer': tokenizer,
    }
    return train_loader, val_loader, test_loader, meta
