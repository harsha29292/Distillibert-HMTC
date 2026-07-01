# DB-BHCN + CAHI — End-to-End Learning Guide

> A from-scratch explanation of **everything** happening in this project: the
> problem, the data, every concept, every library, every file, and the *why*
> behind each decision. Read top to bottom and you will understand the whole
> pipeline even if you've never trained a neural network before.

---

## Table of Contents

1. [What this project is](#1-what-this-project-is)
2. [The problem: hierarchical text classification](#2-the-problem-hierarchical-text-classification)
3. [The data: Walmart 30k](#3-the-data-walmart-30k)
4. [Core concepts & glossary](#4-core-concepts--glossary)
5. [The model: DB-BHCN architecture](#5-the-model-db-bhcn-architecture)
6. [The two loss functions](#6-the-two-loss-functions)
7. [Class imbalance & the fix](#7-class-imbalance--the-fix)
8. [The training pipeline](#8-the-training-pipeline)
9. [Inference: standard vs CAHI](#9-inference-standard-vs-cahi)
10. [Evaluation metrics](#10-evaluation-metrics)
11. [A fully worked example](#11-a-fully-worked-example)
12. [Library reference (definitions + why)](#12-library-reference-definitions--why)
13. [File-by-file reference](#13-file-by-file-reference)
14. [How to run everything](#14-how-to-run-everything)
15. [Results & lessons learned](#15-results--lessons-learned)

---

## 1. What this project is

We are **reproducing** a model from a research paper and **adding** a novel
component of our own.

- **Paper:** *"A DistilBERT-based hierarchical text classification for traffic
  analysis"* (IJCCE 2026).
- **The reproduced model — DB-BHCN** (DistilBERT-based Branching Hierarchical
  Classification Network): a language model that reads a product name and
  predicts **two levels** of category at once (broad → specific).
- **Our addition — CAHI** (Confidence-Aware Hierarchical Inference): a rule
  applied *at prediction time* that lets the model **abstain** ("I'm not sure")
  instead of guessing when it isn't confident enough.

The whole thing runs on a laptop GPU (RTX 3050, 4 GB) — which is why many
choices (small batch size, short text length, mixed precision) are tuned for a
memory budget.

---

## 2. The problem: hierarchical text classification

### Plain classification
"Classification" = put an input into one of N buckets. E.g. read a product
name → output the category. A normal classifier treats every category as flat
and unrelated: *Cameras*, *Diapers*, *Bikes* are just labels #5, #18, #92.

### Hierarchical classification
Real categories form a **tree**. *Cameras* lives under *Electronics*;
*Diapers* lives under *Baby*. A 2-level hierarchy looks like:

```
Electronics                 (Level 1 — broad)
├── Cameras & Camcorders    (Level 2 — specific)
├── Computers
└── TV & Video
Baby
├── Diapering
└── Feeding
```

The model predicts **both** levels. Two things make this harder and more
interesting than flat classification:

1. **The levels must be consistent.** If the model says Level 2 = "Cameras" it
   should also say Level 1 = "Electronics", not "Baby". A mismatch is called a
   **hierarchy violation**.
2. **Information flows down the tree.** Knowing the broad category helps narrow
   the specific one. The architecture deliberately feeds Level-1 signal into the
   Level-2 decision.

---

## 3. The data: Walmart 30k

A Kaggle dataset of ~30,000 Walmart products. We only use two columns:

| Column | Example | Role |
|---|---|---|
| `Product Name` | "Pampers Baby Dry Diapers Size 3 204 Count" | **input text** |
| `Category` | "Baby \| Feeding \| Sippy Cups" | **labels** |

The `Category` is a path separated by `|` (the spec said `>`; the real file
uses `|`, so our loader **auto-detects** the separator). We keep the **first two
levels** only:

- **Level 1 (L1):** `Baby` → there are **33** distinct L1 classes.
- **Level 2 (L2):** `Baby > Feeding` → there are **311** distinct L2 classes.

> **Key design choice — L2 is keyed on the *pair* `(L1, L2)`, not just the L2
> name.** Why? The same subcategory word ("Accessories") can appear under two
> different parents. If we keyed on the bare word, that L2 class would have two
> parents and the hierarchy would be ambiguous. Keying on the full pair
> guarantees **every L2 class has exactly one parent** — which the hierarchical
> loss mathematically requires.

### Splitting the data
We split 80/10/10 into **train / validation / test** with a fixed random seed
(42) so results are reproducible:

| Split | Size | Purpose |
|---|---|---|
| **train** | ~23,986 | the model learns from these |
| **validation (val)** | ~2,998 | tune/monitor during training (never trained on) |
| **test** | ~2,999 | final unbiased score (touched once, at the end) |

### The catch we discovered
This dataset is **brutally imbalanced** — see [Section 7](#7-class-imbalance--the-fix).
*Sports & Outdoors* has ~11,000 products; *Electronics* has **56**. That single
fact explains a lot of the model's behaviour.

---

## 4. Core concepts & glossary

These are the building-block ideas. Skim them now; refer back as needed.

### Text → numbers

- **Token:** a chunk of text (≈ a word or word-piece). "mirrorless" might split
  into `mirror` + `##less`. Models can't read letters, only numbers, so text is
  first cut into tokens.
- **Tokenizer:** the tool that splits text into tokens and maps each to an
  integer ID. We use DistilBERT's tokenizer so the IDs match what the model was
  trained to understand.
- **`input_ids`:** the list of integer token IDs for one product name.
- **`attention_mask`:** a list of 1s and 0s the same length as `input_ids`. `1`
  = "real token, pay attention", `0` = "padding, ignore". Padding is filler
  added so every sequence in a batch has the same length.
- **`MAX_LEN = 64`:** we pad/truncate every product name to exactly 64 tokens.
  Product names are short, so 64 is plenty and keeps memory small.
- **Embedding:** a token ID turned into a vector of numbers (e.g. 768 of them)
  that captures meaning. Similar words get similar vectors.

### The neural network

- **Transformer:** the neural-network architecture behind modern language models.
  Its key trick is **self-attention** — each token looks at every other token to
  build context-aware meaning ("bank" near "river" vs near "money").
- **BERT:** a famous transformer that reads text *bidirectionally* (uses both
  left and right context). Great at understanding, not generation.
- **DistilBERT:** a **distilled** (compressed) BERT — 40% smaller, 60% faster,
  ~97% of the accuracy. "Distillation" = train a small "student" model to mimic a
  big "teacher". We use it because it fits a 4 GB GPU.
- **`CLS` token:** a special token automatically placed at the start of every
  sequence. After the transformer runs, the vector at the `CLS` position is a
  **summary of the entire sentence**. We use it as the feature vector for
  classification. For DistilBERT this vector has **768** numbers.
- **Hidden state / hidden size (768):** the size of the internal vectors. 768 is
  DistilBERT's width.

### Turning vectors into decisions

- **Linear layer (fully-connected):** multiplies the input vector by a learned
  weight matrix and adds a bias. It maps "768 features → 33 class scores", for
  example. This is the basic learnable transformation.
- **Logits:** the raw, unbounded scores a Linear layer outputs (one per class).
  Higher = more likely, but they aren't probabilities yet.
- **Softmax:** squashes logits into **probabilities** that sum to 1.0. The
  biggest logit becomes the biggest probability.
- **Log-Softmax:** the logarithm of softmax. Numerically more stable and pairs
  naturally with the NLL loss below. Our model outputs log-probabilities; we call
  `.exp()` to get back ordinary probabilities for display/thresholding.
- **`argmax`:** "which index is biggest?" — turns a probability vector into the
  single predicted class.
- **ReLU (Rectified Linear Unit):** an activation function, `max(0, x)`. It adds
  non-linearity (without it, stacking Linear layers would collapse into one). It
  produces our hidden `A1` vector.
- **LayerNorm (Layer Normalization):** rescales a vector to a stable mean/variance.
  Keeps numbers in a healthy range so training is smooth.
- **Dropout (p=0.1):** during training, randomly zero out 10% of values. This
  prevents over-reliance on any single feature → **reduces overfitting**. It is
  automatically turned off at evaluation time.

### Training vocabulary

- **Loss function:** a single number measuring "how wrong" the model is. Training
  = adjust the model to make this number small.
- **NLL (Negative Log-Likelihood) loss:** the standard classification loss. If the
  model assigns probability `p` to the *correct* class, the loss is `-log(p)`.
  Confident & correct → ~0 loss. Confident & wrong → huge loss.
- **Gradient / backpropagation:** the calculus that tells each weight which
  direction to move to reduce the loss. "Backprop" computes these gradients.
- **Optimizer (AdamW):** the algorithm that actually nudges the weights using the
  gradients. AdamW = Adam + correct weight decay.
- **Learning rate (LR = 2e-5):** how big each nudge is. Too high → unstable; too
  low → slow. `2e-5` is the standard small rate for fine-tuning transformers.
- **Weight decay (0.01):** gently shrinks weights toward zero each step to prevent
  them growing too large → another anti-overfitting tool (a.k.a. L2
  regularization).
- **Warmup:** start the learning rate near 0 and ramp it up over the first 10% of
  steps, then decay it. Prevents early instability when the heads are random.
- **Epoch:** one full pass over the training data. We train for 5–8 epochs.
- **Batch (size 8):** the model processes 8 products at a time before updating
  weights. Small batch = less GPU memory. We chose 8 for the 4 GB card.
- **Step / iteration:** one batch processed = one weight update.
- **Fine-tuning:** taking a model already pre-trained on huge text (DistilBERT)
  and continuing training on *our* task. Far cheaper than training from scratch.
- **AMP (Automatic Mixed Precision):** do some math in 16-bit instead of 32-bit
  floats. ~2× faster and ~half the memory on GPU, with negligible accuracy loss.
  Enabled automatically when CUDA is present.
- **Overfitting:** when the model memorizes the training data instead of learning
  general patterns — train loss keeps dropping while validation loss rises. We
  watch the val curve to catch it.
- **Seed:** a fixed number that makes all "random" operations repeatable, so two
  runs give the same result.

---

## 5. The model: DB-BHCN architecture

File: [`src/model.py`](src/model.py). Here is the full data flow for one product
name, with tensor shapes (`B` = batch size = 8):

```
 "Pampers Baby Dry Diapers..."
            │   tokenizer
            ▼
 input_ids [B, 64], attention_mask [B, 64]
            │   DistilBERT encoder (self-attention × 6 layers)
            ▼
 last_hidden_state [B, 64, 768]
            │   take position 0 (the CLS token)
            ▼
 x = CLS vector  [B, 768]          ← a 768-number summary of the whole name
            │
            ├──────────────── LEVEL 1 HEAD ────────────────┐
            │   Linear(768 → 33)                           │
            │   LayerNorm → Dropout  →  h1 [B, 33]          │
            │        ├── ReLU  →  A1 [B, 33]  (hidden)      │
            │        └── LogSoftmax → P1 [B, 33] (L1 probs) │
            │                                               │
            ▼   concat [x ++ A1]  →  [B, 768 + 33 = 801]    │  "DFI"
            │                                               │
            ├──────────────── LEVEL 2 HEAD ────────────────┘
            │   Linear(801 → 311)
            │   LayerNorm → Dropout → h2 [B, 311]
            │        └── LogSoftmax → P2 [B, 311] (L2 probs)
            ▼
   forward() returns (P1, P2, A1)
```

### Why this shape?

- **One shared encoder, two heads ("branching").** The expensive DistilBERT runs
  once; two cheap Linear heads branch off it. Efficient and lets the levels share
  knowledge.
- **DFI (Direct Feature Input).** The Level-2 head receives **both** the original
  CLS vector `x` **and** the Level-1 hidden output `A1` (concatenated). So Level 2
  knows "what the sentence said" *and* "what Level 1 thinks". The paper's ablation
  found this concat-at-every-level setup works best.
- **Why `A1` (ReLU) is separate from `P1` (LogSoftmax).** `P1` is the probability
  output used for the loss and the final L1 prediction. `A1` is a richer,
  unnormalized hidden representation that's better as an *input feature* to the
  next level. Same source `h1`, two different uses.
- **Layer order: Linear → LayerNorm → Dropout → Activation.** Normalize before
  activating keeps values stable; dropout regularizes. This order was specified by
  the paper.

The model also has two helpers:
- `count_parameters()` — prints how many weights are trainable (~67 million).
- `freeze_encoder()` — locks DistilBERT and trains only the heads (an *ablation*,
  i.e. an experiment to measure each part's contribution).

---

## 6. The two loss functions

File: [`src/loss.py`](src/loss.py). The model is trained with **two losses added
together**, because we care about two things: getting each level right, *and*
keeping the levels consistent.

```
L_total = LAMBDA_L · L_local  +  LAMBDA_H · L_hier
            (1.0)                  (0.7)
```

### 6a. Local loss (`L_local`) — "get each level right"

For each level, compute the NLL between the predicted probabilities and the true
label, then weight each level:

```
L_local = c_L1 · NLL(P1, true_L1)  +  c_L2 · NLL(P2, true_L2)
```

- `NLL(P1, true_L1)` punishes the model when it gives low probability to the
  correct Level-1 class.
- `c_L1`, `c_L2` are **per-level weights** (≈ 0.667 and 1.333) — Level 2 (the
  harder, finer task) is weighted a bit more.

> **A documented deviation from the paper.** The paper's literal formula for these
> weights produces `[-1, 0]` for a 2-level tree. A *negative* weight on an NLL term
> would tell the optimizer to make Level-1 predictions **worse** (NLL is always
> ≥ 0, so minimizing a negative-weighted NLL means maximizing the error). That's
> mathematically broken. We instead use a non-negative ramp normalized to average
> 1.0 — the conservative, well-posed interpretation. This is commented in the code.

### 6b. Hierarchical loss (`L_hier`) — "keep the levels consistent"

This is the clever part. For each sample:

1. Look at the **predicted** Level-2 class: `child = argmax(P2)`.
2. Find that child's true parent in the tree: `parent = parent_lookup[child]`.
3. Push the Level-1 distribution `P1` to agree, via `NLL(parent, P1)`.
4. Weight it by `c_H = 1 − P1(parent)`:
   - If P1 already strongly agrees with that parent → `c_H ≈ 0` → no penalty (good).
   - If P1 disagrees → `c_H ≈ 1` → full penalty (fix it).

`c_H` is **detached** (treated as a fixed number, not something to optimize
through) so it acts purely as a confidence-based dial. The effect: the two heads
are nudged to **tell the same story**, which is exactly what drives the hierarchy
violation rate toward zero.

### 6c. Combined
`LAMBDA_H = 0.7` means consistency matters, but a bit less than raw correctness
(`LAMBDA_L = 1.0`). The training loop logs both pieces separately so you can watch
each.

---

## 7. Class imbalance & the fix

This is the single most important real-world lesson in the project.

### The symptom
Type "Sony A7III mirrorless camera" into the demo → the model confidently says
**Sports & Outdoors**. Wrong, and weird.

### The diagnosis
We counted the classes in the training data:

| Level-1 class | Training samples | Share |
|---|---|---|
| **Sports & Outdoors** | 11,038 | **36.8%** |
| Food | 4,140 | 13.8% |
| Health | 3,924 | 13.1% |
| … | … | … |
| **Electronics** | **56** | **0.2%** |

Sports & Outdoors is **197× larger** than Electronics. Worse, those 56
"Electronics" items are smart bulbs and bathroom scales — there isn't a single
real camera in the dataset. So the model (a) never learned cameras, and (b)
learned that guessing "Sports & Outdoors" is a safe bet because it's so common.
With plain NLL loss, the math literally rewards favouring the majority class.

### The fix — class-weighted loss
We multiply each class's loss by an **inverse-frequency weight**: rare classes get
a *bigger* weight so a mistake on them hurts more. We use a **square-root** of the
inverse frequency to avoid extreme values (raw inverse-freq would give Electronics
a weight of ~197 and destabilize training), then normalize so the average weight
is 1.0.

```
weight(class c) = sqrt( N / (num_classes · count_c) )   then normalized
```

Resulting weights (excerpt):

| Class | Count | Weight |
|---|---|---|
| Electronics | 40 | **0.516** |
| … | | |
| Sports & Outdoors | 8,803 | **0.035** |

A mistake on Electronics now costs ~15× more than a mistake on Sports & Outdoors.
The model can no longer ignore the small classes. Implemented via
`build_class_weights()` in `loss.py` and passed into `F.nll_loss(..., weight=...)`.

> **Caveat that no code can fix:** the A7III is genuinely *not in the dataset*, so
> the model still can't get it perfectly right. But after re-weighting it stops
> blindly collapsing to the majority class and spreads its uncertainty sensibly —
> and items that *are* present (a Sceptre TV, a Philips Hue bulb) now classify as
> Electronics.

---

## 8. The training pipeline

File: [`train.py`](train.py) — the entry point. Step by step:

1. **Seed everything** (`random`, `numpy`, `torch`) → reproducible runs.
2. **Pick the device** — CUDA GPU if available, else CPU. AMP turns on for GPU.
3. **Build dataloaders** — `build_dataloaders()` reads the CSV, encodes labels,
   tokenizes, splits, and returns `train/val/test` loaders + a `meta` dict
   (class counts, parent lookup, decode tables).
4. **Compute class weights** from the training labels (Section 7).
5. **Build the model**, move it to the GPU, print the parameter count.
6. **Build the loss** (`HierarchicalLoss`) with the parent lookup + class weights.
7. **Build the optimizer** — AdamW, with weight decay *disabled* on biases and
   LayerNorm parameters (standard transformer practice; decaying those hurts).
8. **Build the scheduler** — linear warmup (first 10% of steps) then linear decay.
9. **Train loop**, for each epoch:
   - run every training batch: forward → loss → backprop → optimizer step →
     scheduler step (with AMP wrapping the forward/backward);
   - print step loss every 50 steps;
   - **evaluate on the validation set** (no weight updates);
   - print train/val loss (broken into local + hier), L1/L2 accuracy, and the
     hierarchy violation rate;
   - **save a checkpoint** whenever validation L2 accuracy hits a new best.
10. **After training:** reload the best checkpoint, evaluate the **test** set with
    both standard inference and CAHI@0.6, print a comparison table, save
    per-sample predictions, and run the **threshold sweep**.

Everything lands in `outputs/`: `best_model.pt`, `training_log.csv`,
`threshold_sweep.csv`, `test_predictions.csv`, `final_results.csv`,
`label_mappings.json`, and the four figures.

Useful flags: `--freeze-encoder` (ablation), `--sweep-only` (re-run evaluation
without retraining), `--no-amp` (disable mixed precision).

---

## 9. Inference: standard vs CAHI

File: [`src/inference.py`](src/inference.py). "Inference" = using the trained model
to make predictions.

### Standard inference (the paper's way)
```
pred_L1 = argmax(P1)      # always answers
pred_L2 = argmax(P2)
```
It always produces an answer, even when unsure.

### CAHI — our addition (Confidence-Aware Hierarchical Inference)
Add a **confidence threshold** `tau` (τ). Convert log-probs to probs, take the top
probability at each level, and **abstain** (output `-1`) if it's below `tau`:

```
if max_prob_L1 < tau:  abstain at L1  (and therefore at L2 too)
if max_prob_L2 < tau:  abstain at L2
```

A child can't be kept without a confident parent, so **abstaining at L1 cascades
to L2**. The idea: it's often better to say *"I don't know"* than to be
confidently wrong — especially for the rare, poorly-learned classes.

### Coverage vs accuracy trade-off
- **Coverage** = fraction of samples the model *does* answer.
- Raise `tau` → fewer answers (lower coverage) but each answer is more accurate.
- The **threshold sweep** (`sweep_thresholds`) tries τ ∈ {0.3…0.9} and records
  coverage, accuracy, and violations at each, producing the headline
  coverage–accuracy curve.

Real numbers from our 8-epoch run:

| τ | Coverage | L2 Accuracy | Violations |
|---|---|---|---|
| standard | 100% | 80.5% | 3.6% |
| 0.6 | 80% | 89.3% | 0.0% |
| 0.7 | 75% | 91.4% | 0.0% |
| 0.8 | 65% | 93.6% | 0.0% |

Abstaining on ~20% of cases lifts accuracy from 80.5% → 89.3% and drives
violations to zero. That's the CAHI value proposition in one table.

---

## 10. Evaluation metrics

File: [`src/evaluate.py`](src/evaluate.py).

- **Accuracy** — % correct, computed **only on answered samples** (abstentions are
  excluded, otherwise CAHI would look artificially bad).
- **Coverage** — % of samples answered (1 − abstention rate).
- **Hierarchy violation rate** — among answered samples, the % where
  `parent(pred_L2) ≠ pred_L1` (the two heads disagree). Lower is better.
- **AU(PRC) — Area Under the Precision-Recall Curve** (micro-averaged). A
  threshold-independent measure of ranking quality across all classes; the paper's
  headline metric. It answers "across all confidence cut-offs, how well does the
  model separate right from wrong?" Computed with scikit-learn's
  `average_precision_score`.
- **`full_evaluation()`** ties these together for a split and prints a clean table;
  `collect_outputs()` runs the model once and caches everything the metrics need.

---

## 11. A fully worked example

Input: **"Pampers Baby Dry Diapers Size 3 204 Count"**, τ = 0.6.

1. **Tokenize** → `input_ids` of length 64 (real tokens + padding), plus an
   `attention_mask`.
2. **Encode** → DistilBERT produces a `[64, 768]` matrix; we take the `CLS` row →
   `x` `[768]`.
3. **Level-1 head** → logits `[33]` → LayerNorm/Dropout → `P1`. Top probability:
   `Baby = 0.898`. Since `0.898 ≥ 0.6`, **L1 is confident** → predict `Baby`.
4. **DFI** → concat `x` (768) with `A1` (33) → `[801]`.
5. **Level-2 head** → `P2` `[311]`. Top: `Baby > Diapering = 0.996`. `0.996 ≥ 0.6`
   → **L2 confident** → predict `Baby > Diapering`.
6. **Consistency check** → `parent(Baby > Diapering) = Baby = pred_L1`. ✓ No
   violation.
7. **Final:** `Baby → Baby > Diapering`, both confident, hierarchy consistent.

Contrast with "Sony A7III camera": L1's top probability is *Sports & Outdoors* at
~0.81 — confident but **wrong**, because the model never saw a camera and the
majority class dominates. This is the failure that motivated the class-weighting
fix in Section 7. `run.py` visualizes exactly these probability bars at each level.

---

## 12. Library reference (definitions + why)

Everything in [`requirements.txt`](requirements.txt), with a plain definition and
why this project needs it.

### PyTorch (`torch`)
- **What:** the deep-learning framework. Provides tensors (GPU-accelerated arrays),
  automatic differentiation (autograd/backprop), neural-network layers (`nn`), and
  optimizers.
- **Why here:** it *is* the engine — the model, the losses, the training loop, AMP,
  and GPU execution all run on PyTorch. We use the **CUDA build** (`+cu121`) so it
  runs on the RTX 3050.
- **Pieces we use:** `nn.Module` (base class for models/losses), `nn.Linear`,
  `nn.LayerNorm`, `nn.Dropout`, `F.log_softmax`, `F.nll_loss`, `torch.optim.AdamW`,
  `torch.cuda.amp` (mixed precision), `DataLoader`/`Dataset`.

### Hugging Face Transformers (`transformers`)
- **What:** a library of pre-trained transformer models + their tokenizers, with a
  uniform API.
- **Why here:** gives us **DistilBERT** (the encoder) and its **tokenizer**
  pre-trained on huge text, so we fine-tune instead of training from scratch. Also
  provides `get_linear_schedule_with_warmup` (the LR scheduler).
- **Note:** we pinned `transformers==4.47.1`. The newest 5.x line needed a PyTorch
  feature our wheel didn't have — a real compatibility lesson.

### Hugging Face Datasets (`datasets`)
- **What:** efficient dataset loading/streaming utilities.
- **Why here:** listed for compatibility / future data pipelines. The current code
  reads the CSV directly with pandas, so this is a light dependency.

### scikit-learn (`sklearn`)
- **What:** the classic "traditional ML" toolkit — splitting, metrics, preprocessing.
- **Why here:** `train_test_split` (the seeded 80/10/10 split) and
  `average_precision_score`/`confusion_matrix` (the AU(PRC) metric and the
  confusion-matrix figure).

### pandas
- **What:** tabular data ("DataFrames") — like a programmable spreadsheet.
- **Why here:** read the Walmart CSV, parse the category column, and write all the
  result CSVs (`training_log`, `threshold_sweep`, `test_predictions`,
  `final_results`).

### NumPy (`numpy`)
- **What:** fast numerical arrays — the foundation under pandas, sklearn, and torch
  interop.
- **Why here:** counting classes (`bincount`), computing class weights, assembling
  metric arrays, one-hot encoding for AU(PRC).

### Matplotlib
- **What:** the core Python plotting library.
- **Why here:** draws all four analysis figures and the `run.py` hierarchy diagram.

### Seaborn
- **What:** a styling layer on top of Matplotlib for prettier statistical plots.
- **Why here:** clean default theme and the `heatmap` used for the confusion
  matrices.

### tqdm
- **What:** progress bars for loops.
- **Why here:** shows a live training progress bar per epoch so you can see it's
  working without TensorBoard.

### kaggle
- **What:** the Kaggle API client.
- **Why here:** download the Walmart dataset from the command line
  (`kaggle datasets download …`).

---

## 13. File-by-file reference

```
mp-distillibert/
├── config.py            ← all hyperparameters in one place
├── train.py             ← entry point: training + final evaluation
├── run.py               ← interactive demo: type a product, see the hierarchy
├── requirements.txt     ← dependency list
├── src/
│   ├── __init__.py      ← marks src/ as a Python package
│   ├── dataset.py       ← CSV → labels → tokenized DataLoaders
│   ├── model.py         ← DB-BHCN architecture
│   ├── loss.py          ← local + hierarchical loss, class weights
│   ├── evaluate.py      ← accuracy / coverage / violations / AU(PRC)
│   └── inference.py     ← standard + CAHI prediction + threshold sweep
├── notebooks/
│   └── analysis.ipynb   ← the four result figures
└── outputs/             ← checkpoints, CSVs, figures (all generated)
```

### `config.py`
Central settings: model name, batch size (8), max length (64), epochs, learning
rate (2e-5), weight decay, warmup ratio, loss weights (`LAMBDA_L`, `LAMBDA_H`,
`GAMMA_L`), dropout, seed, device, CAHI thresholds, and all output file paths.
**Why central:** change one number here and every module sees it; no hunting
through code.

### `src/dataset.py`
Reads the CSV, **auto-detects** the category separator, parses two levels, builds
the L1 and L2 encoders (L2 keyed on the `(L1, L2)` pair), builds the
`parent_lookup` `{L2_idx → L1_idx}`, tokenizes with DistilBERT, splits 80/10/10
(seeded), and returns three `DataLoader`s plus a `meta` dict. Also prints dataset
stats and warns about classes with < 10 samples. Uses `num_workers=0` for Windows
safety. **Why:** turns messy text into clean, batched tensors the model can eat.

### `src/model.py`
The `DBBHCN` class — DistilBERT encoder + two heads with DFI (Section 5). Returns
`(P1, P2, A1)`. Plus `count_parameters()` and `freeze_encoder()`.

### `src/loss.py`
`HierarchicalLoss` (local + hierarchical, Section 6), `compute_level_weights`
(the per-level ramp), and `build_class_weights` (the imbalance fix, Section 7).
**Why:** defines exactly *what "wrong" means* so the optimizer knows what to fix.

### `src/evaluate.py`
The metric primitives and `full_evaluation()` / `collect_outputs()` (Section 10).
Self-contained so it never imports `inference` (avoids a circular import).

### `src/inference.py`
`predict_standard`, `predict_cahi`, `evaluate_cahi`, and `sweep_thresholds`
(Section 9). Imports metric helpers from `evaluate` (one-way).

### `train.py`
The orchestrator (Section 8). Owns the training loop, checkpointing, logging, and
final test reporting.

### `run.py`
An interactive/CLI demo. Loads `best_model.pt`, takes a product name, and prints
**and plots** the full hierarchy decision: top candidates per level with
confidence bars, the CAHI confident/abstain badge at each level, the connector
arrow, and a final consistency verdict. Supports a live `:tau` command to change
the threshold and see abstention behaviour shift. **Why:** makes the abstract
model tangible — you can *see* the hierarchy being built and *see* when/why it
abstains.

### `notebooks/analysis.ipynb`
Reads the result CSVs and draws four figures: (1) training curves,
(2) coverage–accuracy curve (the main CAHI result), (3) violations vs threshold,
(4) Level-1 confusion matrices (standard vs CAHI). Reads only CSVs, so it needs no
GPU.

---

## 14. How to run everything

```powershell
# 0. one-time setup
cd C:\Users\shrey\Downloads\mp-distillibert
python -m venv venv
venv\Scripts\Activate.ps1
pip install -r requirements.txt
# GPU build of PyTorch (matches your RTX 3050):
pip install torch --index-url https://download.pytorch.org/whl/cu121
pip install "transformers==4.47.1"

# 1. get the data (needs a Kaggle API token at %USERPROFILE%\.kaggle\kaggle.json)
kaggle datasets download -d promptcloud/walmart-product-data-2019 -p data\walmart --unzip

# 2. train (auto-uses GPU + AMP; saves everything to outputs/)
venv\Scripts\python train.py

# 3. interactive demo
venv\Scripts\python run.py
#   product> Philips Hue Smart Light Bulb
#   product> :tau 0.7        (change threshold live)
#   product> :quit

# 4. one-shot demo
venv\Scripts\python run.py --text "Sceptre 32 inch HD LED TV" --no-plot

# 5. re-run evaluation / sweep without retraining
venv\Scripts\python train.py --sweep-only

# 6. figures
pip install jupyter
jupyter notebook notebooks\analysis.ipynb
```

---

## 15. Results & lessons learned

### Headline numbers (8-epoch run)

| | Standard | CAHI @ τ=0.6 |
|---|---|---|
| L2 accuracy | 80.5% | **89.3%** |
| L1 accuracy | 88.7% | **93.1%** |
| Coverage | 100% | 80% |
| Hierarchy violations | 3.6% | **0.0%** |
| AU(PRC) | 84.8% | 84.8% |

**CAHI works exactly as designed:** trading ~20% coverage buys ~+9 points of L2
accuracy and eliminates hierarchy violations.

### The four lessons this project teaches

1. **Architecture matters, but it's a small part.** The clever branching + DFI
   design is elegant, yet the biggest real-world effect came from a *data*
   problem (imbalance), not the model.
2. **Always inspect your label distribution first.** A 197:1 imbalance silently
   broke predictions in a way that looked like a model bug. Counting classes took
   one command and explained everything.
3. **Confidence-aware abstention is cheap and powerful.** A few lines of
   thresholding (CAHI) turned an 80% model into a 90%+ model *on the cases it
   chooses to answer* — valuable whenever a wrong answer is costlier than no answer.
4. **Reproductions hit version walls.** CPU-vs-GPU PyTorch builds and a
   transformers 5.x/torch incompatibility each cost a debugging cycle. Pinning
   versions and reading the actual traceback (not guessing) is the job.

### Where to go next
- Train longer only with caution — val loss bottomed around epoch 4, so more
  epochs risk overfitting.
- Try **focal loss** or **oversampling** as alternative imbalance remedies.
- Add a 3rd hierarchy level (the raw data has up to 5) to stress-test DFI and the
  hierarchical loss.

---

*This document describes the project as built in `C:\Users\shrey\Downloads\mp-distillibert`.
Every file path above is clickable in editors that support it.*
