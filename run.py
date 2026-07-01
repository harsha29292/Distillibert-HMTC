"""Interactive hierarchy-prediction demo for DB-BHCN + CAHI.

Loads the best trained checkpoint, accepts product-name text, and shows
exactly how the two-level hierarchy is built -- confidence at every step,
CAHI abstention decisions, hierarchy consistency check, and a matplotlib
figure saved to outputs/.

Usage
-----
python run.py                                 # interactive loop
python run.py --tau 0.7                       # custom threshold
python run.py --text "Sony A7III camera"      # one-shot
python run.py --no-plot                       # terminal only, no figure
python run.py --top 8                         # show top-8 candidates per level
python run.py --cpu                           # force CPU even if GPU present
"""

import os
import sys
import json
import argparse
import textwrap
import datetime

import torch
import torch.nn.functional as F
from transformers import AutoTokenizer

import config
from src.model import DBBHCN

# -- colours for the terminal (works on Windows with modern terminals) ---------
class C:
    BOLD    = '\033[1m'
    GREEN   = '\033[92m'
    YELLOW  = '\033[93m'
    RED     = '\033[91m'
    CYAN    = '\033[96m'
    MAGENTA = '\033[95m'
    DIM     = '\033[2m'
    RESET   = '\033[0m'

    @staticmethod
    def disable():
        """Turn off ANSI codes (for terminals that don't support them)."""
        C.BOLD = C.GREEN = C.YELLOW = C.RED = ''
        C.CYAN = C.MAGENTA = C.DIM = C.RESET = ''


# -- model + metadata loading --------------------------------------------------

def load_model_and_meta(checkpoint_path, device):
    """Rebuild DB-BHCN from the saved checkpoint and return (model, meta).

    ``meta`` contains idx_to_l1, idx_to_l2 (int-keyed), parent_lookup, and
    the tokenizer so callers don't need to reload anything separately.
    """
    ckpt = torch.load(checkpoint_path, map_location=device,
                      weights_only=False)
    model = DBBHCN(
        num_l1      = ckpt['num_l1'],
        num_l2      = ckpt['num_l2'],
        model_name  = ckpt['model_name'],
        dropout     = ckpt['dropout'],
        hidden_act  = ckpt['hidden_act'],
    ).to(device)
    model.load_state_dict(ckpt['state_dict'])
    model.eval()

    # idx_to_l1 / idx_to_l2 are saved as str-keyed dicts from json; convert.
    idx_to_l1 = {int(k): v for k, v in ckpt['idx_to_l1'].items()}
    idx_to_l2 = {int(k): v for k, v in ckpt['idx_to_l2'].items()}
    parent_lookup = {int(k): int(v)
                     for k, v in ckpt['parent_lookup'].items()}

    tokenizer = AutoTokenizer.from_pretrained(ckpt['model_name'])

    meta = {
        'idx_to_l1'    : idx_to_l1,
        'idx_to_l2'    : idx_to_l2,
        'parent_lookup': parent_lookup,
        'num_l1'       : ckpt['num_l1'],
        'num_l2'       : ckpt['num_l2'],
        'tokenizer'    : tokenizer,
    }
    return model, meta


# -- single-sample inference ---------------------------------------------------

@torch.no_grad()
def predict_one(text, model, meta, device, tau_l1, tau_l2):
    """Run one product-name string through the model.

    Returns a result dict with everything needed for display and plotting:
        probs_l1, probs_l2  -- full probability vectors (numpy)
        top_l1, top_l2      -- list of (class_name, prob) sorted desc, top-N
        pred_l1_idx, pred_l2_idx  -- argmax indices
        pred_l1_name, pred_l2_name
        maxp_l1, maxp_l2    -- scalar max probabilities
        abstain_l1, abstain_l2
        hierarchy_ok        -- bool: parent(pred_l2) == pred_l1
    """
    tok = meta['tokenizer']
    enc = tok(text, max_length=config.MAX_LEN, padding='max_length',
              truncation=True, return_tensors='pt')
    input_ids      = enc['input_ids'].to(device)
    attention_mask = enc['attention_mask'].to(device)

    P1, P2, _ = model(input_ids, attention_mask)

    probs_l1 = P1.exp().squeeze(0).cpu()   # [num_l1]
    probs_l2 = P2.exp().squeeze(0).cpu()   # [num_l2]

    maxp_l1, pred_l1_idx = probs_l1.max(dim=0)
    maxp_l2, pred_l2_idx = probs_l2.max(dim=0)
    maxp_l1 = float(maxp_l1); pred_l1_idx = int(pred_l1_idx)
    maxp_l2 = float(maxp_l2); pred_l2_idx = int(pred_l2_idx)

    abstain_l1 = maxp_l1 < tau_l1
    abstain_l2 = abstain_l1 or (maxp_l2 < tau_l2)

    # Sort all classes by probability descending for display.
    sorted_l1 = sorted(
        [(meta['idx_to_l1'][i], float(probs_l1[i]))
         for i in range(meta['num_l1'])],
        key=lambda x: x[1], reverse=True
    )
    sorted_l2 = sorted(
        [(meta['idx_to_l2'][i], float(probs_l2[i]))
         for i in range(meta['num_l2'])],
        key=lambda x: x[1], reverse=True
    )

    parent_of_pred_l2 = meta['parent_lookup'][pred_l2_idx]
    hierarchy_ok = (parent_of_pred_l2 == pred_l1_idx)

    return {
        'text'         : text,
        'probs_l1'     : probs_l1.numpy(),
        'probs_l2'     : probs_l2.numpy(),
        'sorted_l1'    : sorted_l1,
        'sorted_l2'    : sorted_l2,
        'pred_l1_idx'  : pred_l1_idx,
        'pred_l2_idx'  : pred_l2_idx,
        'pred_l1_name' : meta['idx_to_l1'][pred_l1_idx],
        'pred_l2_name' : meta['idx_to_l2'][pred_l2_idx],
        'maxp_l1'      : maxp_l1,
        'maxp_l2'      : maxp_l2,
        'abstain_l1'   : abstain_l1,
        'abstain_l2'   : abstain_l2,
        'hierarchy_ok' : hierarchy_ok,
        'tau_l1'       : tau_l1,
        'tau_l2'       : tau_l2,
        'num_l1'       : meta['num_l1'],
        'num_l2'       : meta['num_l2'],
    }


# -- terminal display ----------------------------------------------------------

BAR_WIDTH = 28   # characters for the probability bar

def _bar(prob, width=BAR_WIDTH):
    """Build an ASCII progress bar for a probability in [0, 1]."""
    filled = round(prob * width)
    empty  = width - filled
    return '#' * filled + '-' * empty


def _conf_colour(prob, tau):
    """Green if confident, yellow if borderline, red if abstaining."""
    if prob >= tau:
        return C.GREEN
    if prob >= tau * 0.8:
        return C.YELLOW
    return C.RED


def print_terminal_result(result, top_n=5):
    """Pretty-print the full hierarchy prediction to the terminal."""
    W = 70   # total line width
    tau_l1  = result['tau_l1']
    tau_l2  = result['tau_l2']

    print()
    print(C.BOLD + '=' * W + C.RESET)
    print(C.BOLD + C.CYAN + '  DB-BHCN HIERARCHY PREDICTION'.center(W) + C.RESET)
    print(C.BOLD + '=' * W + C.RESET)

    # -- input text ------------------------------------------------------------
    wrapped = textwrap.wrap(result['text'], width=W - 12)
    print(f"\n  {C.BOLD}Input:{C.RESET} {wrapped[0]}")
    for line in wrapped[1:]:
        print(f"         {line}")

    # -- level 1 ---------------------------------------------------------------
    print()
    print(C.BOLD + '  +' + '-' * (W - 4) + '+' + C.RESET)
    print(C.BOLD + f'  |  LEVEL 1 -- Broad Category{" " * (W - 30)}|' + C.RESET)
    print(C.BOLD + '  |' + '-' * (W - 4) + '|' + C.RESET)

    for i, (name, prob) in enumerate(result['sorted_l1'][:top_n]):
        is_pred = (name == result['pred_l1_name'])
        bar     = _bar(prob)
        pct     = f"{prob * 100:5.1f}%"
        marker  = f"{C.BOLD}{C.GREEN} <-- predicted{C.RESET}" if is_pred else ''
        trunc   = name[:24].ljust(24)
        col     = _conf_colour(prob, tau_l1) if is_pred else C.DIM
        print(f"  |  {col}{trunc}  {bar}  {pct}{C.RESET}{marker}")

    if result['num_l1'] > top_n:
        remaining = result['num_l1'] - top_n
        print(f"  |  {C.DIM}... and {remaining} more classes{C.RESET}")

    # CAHI decision for L1
    maxp_l1 = result['maxp_l1']
    if result['abstain_l1']:
        cahi_l1 = f"{C.RED}X ABSTAINED{C.RESET}  (max_prob={maxp_l1:.3f} < tau={tau_l1})"
    else:
        cahi_l1 = f"{C.GREEN}OK CONFIDENT{C.RESET}  (max_prob={maxp_l1:.3f} >= tau={tau_l1})"
    print(C.BOLD + '  |' + '-' * (W - 4) + '|' + C.RESET)
    print(f"  |  CAHI: {cahi_l1}")
    print(C.BOLD + '  +' + '-' * (W - 4) + '+' + C.RESET)

    # -- connector arrow -------------------------------------------------------
    if result['abstain_l1']:
        arrow_label = f"{C.RED}ABSTAINED -- no L2 prediction{C.RESET}"
    else:
        arrow_label = f"predicted L1: {C.BOLD}{C.CYAN}{result['pred_l1_name']}{C.RESET}"
    print(f"        |")
    print(f"        v  {arrow_label}")
    print(f"        |")

    # -- level 2 ---------------------------------------------------------------
    print(C.BOLD + '  +' + '-' * (W - 4) + '+' + C.RESET)
    print(C.BOLD + f'  |  LEVEL 2 -- Subcategory{" " * (W - 27)}|' + C.RESET)
    print(C.BOLD + '  |' + '-' * (W - 4) + '|' + C.RESET)

    if result['abstain_l1']:
        print(f"  |  {C.DIM}(skipped -- L1 abstained){C.RESET}")
    else:
        # Show top-N from L2 but prioritise showing the predicted one
        # plus top candidates -- the predicted class may not be rank 1 in
        # the full sorted list if there are many very similar classes.
        displayed = result['sorted_l2'][:top_n]
        pred_l2_name = result['pred_l2_name']
        in_top = any(n == pred_l2_name for n, _ in displayed)
        if not in_top:
            # find and append it so the user can always see the prediction
            for name, prob in result['sorted_l2']:
                if name == pred_l2_name:
                    displayed = displayed[: top_n - 1] + [(name, prob)]
                    break

        for name, prob in displayed:
            is_pred = (name == pred_l2_name)
            bar     = _bar(prob)
            pct     = f"{prob * 100:5.1f}%"
            marker  = f"{C.BOLD}{C.GREEN} <-- predicted{C.RESET}" if is_pred else ''
            trunc   = name[:24].ljust(24)
            col     = _conf_colour(prob, tau_l2) if is_pred else C.DIM
            print(f"  |  {col}{trunc}  {bar}  {pct}{C.RESET}{marker}")

        remaining_l2 = result['num_l2'] - top_n
        if remaining_l2 > 0:
            print(f"  |  {C.DIM}... and {remaining_l2} more classes{C.RESET}")

    maxp_l2 = result['maxp_l2']
    if result['abstain_l1']:
        cahi_l2 = f"{C.RED}X ABSTAINED{C.RESET}  (cascaded from L1 abstention)"
    elif result['abstain_l2']:
        cahi_l2 = f"{C.RED}X ABSTAINED{C.RESET}  (max_prob={maxp_l2:.3f} < tau={tau_l2})"
    else:
        cahi_l2 = f"{C.GREEN}OK CONFIDENT{C.RESET}  (max_prob={maxp_l2:.3f} >= tau={tau_l2})"
    print(C.BOLD + '  |' + '-' * (W - 4) + '|' + C.RESET)
    print(f"  |  CAHI: {cahi_l2}")
    print(C.BOLD + '  +' + '-' * (W - 4) + '+' + C.RESET)

    # -- final verdict ---------------------------------------------------------
    print()
    print(C.BOLD + '  FINAL PREDICTION' + C.RESET)
    print('  ' + '-' * (W - 4))

    if result['abstain_l1'] or result['abstain_l2']:
        # Show what standard (non-CAHI) would have predicted anyway
        std_path = (f"{result['pred_l1_name']}  -->  "
                    f"{result['pred_l2_name']}")
        print(f"  Standard (no threshold): {C.DIM}{std_path}{C.RESET}")
        print(f"  CAHI:  {C.RED}ABSTAINED at "
              f"{'L1' if result['abstain_l1'] else 'L2'} "
              f"-- model not confident enough{C.RESET}")
    else:
        path = (f"{C.BOLD}{C.CYAN}{result['pred_l1_name']}{C.RESET}"
                f"  -->  "
                f"{C.BOLD}{C.MAGENTA}{result['pred_l2_name']}{C.RESET}")
        print(f"  {path}")

        if result['hierarchy_ok']:
            print(f"  Hierarchy consistent: {C.GREEN}OK "
                  f"parent({result['pred_l2_name']}) = "
                  f"{result['pred_l1_name']}{C.RESET}")
        else:
            # Should be very rare with CAHI engaged; call it out clearly.
            actual_parent = result.get('actual_parent_name', '?')
            print(f"  Hierarchy consistent: {C.RED}X "
                  f"parent({result['pred_l2_name']}) != "
                  f"{result['pred_l1_name']} -- inconsistency!{C.RESET}")

    print()
    print(C.BOLD + '=' * W + C.RESET)
    print()


# -- matplotlib figure ---------------------------------------------------------

def _conf_color_mpl(prob, tau):
    """Return a matplotlib color depending on confidence vs threshold."""
    if prob >= tau:
        return '#2ecc71'   # green
    if prob >= tau * 0.8:
        return '#f39c12'   # amber
    return '#e74c3c'       # red


def _conf_bg_mpl(prob, tau):
    """Light background tint for level boxes."""
    if prob >= tau:
        return '#eafaf1'
    if prob >= tau * 0.8:
        return '#fef9e7'
    return '#fdf2f2'


def plot_hierarchy(result, top_n=5, save_dir=None):
    """Draw the full hierarchy prediction as a matplotlib figure.

    Layout (top to bottom):
      Row 0 -- input text banner
      Row 1 -- Level-1 horizontal bar chart + CAHI badge
      Row 2 -- connector arrows
      Row 3 -- Level-2 horizontal bar chart + CAHI badge
      Row 4 -- final prediction banner

    Saves the figure to ``save_dir`` and also calls plt.show().
    """
    import matplotlib.pyplot as plt
    import matplotlib.patches as mpatches
    from matplotlib.patches import FancyBboxPatch

    tau_l1 = result['tau_l1']
    tau_l2 = result['tau_l2']

    # How many bars to draw
    n_l1 = min(top_n, result['num_l1'])
    n_l2 = min(top_n, result['num_l2'])
    # always include the predicted class
    l1_names  = [n for n, _ in result['sorted_l1'][:n_l1]]
    l1_probs  = [p for _, p in result['sorted_l1'][:n_l1]]
    l2_items  = result['sorted_l2'][:n_l2]
    pred_l2   = result['pred_l2_name']
    if not any(n == pred_l2 for n, _ in l2_items):
        for nm, pr in result['sorted_l2']:
            if nm == pred_l2:
                l2_items = l2_items[:n_l2 - 1] + [(nm, pr)]
                break
    l2_names = [n for n, _ in l2_items]
    l2_probs = [p for _, p in l2_items]

    # ---- figure setup --------------------------------------------------------
    row_heights = [0.7, n_l1 * 0.5 + 1.0, 0.8, n_l2 * 0.5 + 1.0, 0.7]
    fig_h = sum(row_heights) + 0.5
    fig, axes = plt.subplots(
        5, 1,
        figsize=(11, fig_h),
        gridspec_kw={'height_ratios': row_heights, 'hspace': 0.05},
    )
    fig.patch.set_facecolor('#1a1a2e')

    def style_ax(ax, bg='#16213e'):
        ax.set_facecolor(bg)
        for spine in ax.spines.values():
            spine.set_visible(False)
        ax.tick_params(left=False, bottom=False,
                       labelleft=False, labelbottom=False)

    # -- Row 0: input text banner -------------------------------------------
    ax = axes[0]
    style_ax(ax, bg='#0f3460')
    wrapped = textwrap.fill(result['text'], 80)
    ax.text(0.5, 0.5, f'[?]  {wrapped}',
            ha='center', va='center', fontsize=11, color='white',
            fontweight='bold', transform=ax.transAxes,
            wrap=True, multialignment='center')
    ax.set_xlim(0, 1); ax.set_ylim(0, 1)

    # -- helper: draw a bar chart in an axis ----------------------------------
    def draw_bars(ax, names, probs, pred_name, tau, level_title, cahi_result):
        style_ax(ax, bg='#16213e')
        n  = len(names)
        ys = list(range(n - 1, -1, -1))   # top entry at the top

        for y, name, prob in zip(ys, names, probs):
            is_pred = (name == pred_name)
            bar_col = _conf_color_mpl(prob if is_pred else tau * 0.5, tau)
            # background strip
            ax.barh(y, 1.0, left=0, height=0.75,
                    color='#0a0a1a', alpha=0.5, zorder=1)
            # actual bar
            ax.barh(y, prob, left=0, height=0.72,
                    color=bar_col if is_pred else '#3a506b',
                    alpha=0.9 if is_pred else 0.55,
                    zorder=2,
                    linewidth=1.5 if is_pred else 0,
                    edgecolor=bar_col if is_pred else 'none')
            # class name label
            trunc = (name[:32] + '...') if len(name) > 33 else name
            ax.text(-0.01, y, trunc,
                    ha='right', va='center', fontsize=8.5,
                    color='white' if is_pred else '#aaaaaa',
                    fontweight='bold' if is_pred else 'normal',
                    transform=ax.get_yaxis_transform())
            # probability label inside/outside bar
            ax.text(min(prob + 0.01, 0.98), y, f'{prob * 100:.1f}%',
                    ha='left', va='center', fontsize=8,
                    color='white' if is_pred else '#888888',
                    fontweight='bold' if is_pred else 'normal', zorder=3)
            # predicted marker
            if is_pred:
                ax.text(0.99, y, '< PREDICTED',
                        ha='right', va='center', fontsize=7.5,
                        color='#2ecc71', fontweight='bold', zorder=4,
                        transform=ax.get_yaxis_transform())

        ax.set_xlim(0, 1)
        ax.set_ylim(-0.6, n - 0.25)
        ax.set_yticks([])

        # CAHI badge at the top of the axis
        if cahi_result['abstained']:
            badge_txt   = (f"CAHI X  ABSTAINED   "
                           f"(max={cahi_result['maxp']:.3f} < tau={tau})")
            badge_color = '#e74c3c'
        else:
            badge_txt   = (f"CAHI OK  CONFIDENT   "
                           f"(max={cahi_result['maxp']:.3f} >= tau={tau})")
            badge_color = '#2ecc71'

        ax.text(0.5, 1.0, f'  {level_title}  ',
                ha='center', va='bottom', fontsize=10, color='white',
                fontweight='bold', transform=ax.transAxes)
        ax.text(0.5, -0.04, badge_txt,
                ha='center', va='top', fontsize=8.5, color=badge_color,
                fontweight='bold', transform=ax.transAxes)

    # -- Row 1: Level 1 bars ------------------------------------------------
    draw_bars(
        axes[1],
        names=l1_names, probs=l1_probs,
        pred_name=result['pred_l1_name'],
        tau=tau_l1,
        level_title='LEVEL 1 -- Broad Category',
        cahi_result={'abstained': result['abstain_l1'],
                     'maxp': result['maxp_l1']},
    )

    # -- Row 2: connector --------------------------------------------------
    ax = axes[2]
    style_ax(ax, bg='#1a1a2e')
    arrow_col = '#e74c3c' if result['abstain_l1'] else '#2ecc71'
    ax.annotate('',
        xy=(0.5, 0.05), xytext=(0.5, 0.95),
        xycoords='axes fraction', textcoords='axes fraction',
        arrowprops=dict(arrowstyle='->', color=arrow_col,
                        lw=2.5, mutation_scale=20))
    if result['abstain_l1']:
        label = 'ABSTAINED -- no L2 prediction'
    else:
        label = f"predicted L1:   {result['pred_l1_name']}   (p={result['maxp_l1']:.3f})"
    ax.text(0.52, 0.5, label,
            ha='left', va='center', fontsize=9,
            color=arrow_col, fontweight='bold',
            transform=ax.transAxes)
    ax.set_xlim(0, 1); ax.set_ylim(0, 1)

    # -- Row 3: Level 2 bars ------------------------------------------------
    if result['abstain_l1']:
        style_ax(axes[3], bg='#16213e')
        axes[3].text(0.5, 0.5, 'Level 2 skipped\n(L1 abstained)',
                     ha='center', va='center', fontsize=11,
                     color='#e74c3c', fontweight='bold',
                     transform=axes[3].transAxes)
    else:
        draw_bars(
            axes[3],
            names=l2_names, probs=l2_probs,
            pred_name=result['pred_l2_name'],
            tau=tau_l2,
            level_title='LEVEL 2 -- Subcategory',
            cahi_result={'abstained': result['abstain_l2'],
                         'maxp': result['maxp_l2']},
        )

    # -- Row 4: final banner ------------------------------------------------
    ax = axes[4]
    if result['abstain_l1'] or result['abstain_l2']:
        bg    = '#3d0000'
        label = (f"CAHI ABSTAINED -- not confident enough\n"
                 f"Standard would predict:  "
                 f"{result['pred_l1_name']}  >  {result['pred_l2_name']}")
        col   = '#e74c3c'
    elif result['hierarchy_ok']:
        bg    = '#003d1f'
        label = (f"OK  {result['pred_l1_name']}   -->   "
                 f"{result['pred_l2_name']}   "
                 f"  |  hierarchy consistent")
        col   = '#2ecc71'
    else:
        bg    = '#3d2200'
        label = (f"(!)  {result['pred_l1_name']}   -->   "
                 f"{result['pred_l2_name']}   "
                 f"  |  hierarchy INCONSISTENT")
        col   = '#f39c12'

    style_ax(ax, bg=bg)
    ax.text(0.5, 0.5, label, ha='center', va='center',
            fontsize=10.5, color=col, fontweight='bold',
            transform=ax.transAxes, multialignment='center')
    ax.set_xlim(0, 1); ax.set_ylim(0, 1)

    # -- title --------------------------------------------------------------
    fig.suptitle('DB-BHCN  |  Hierarchical Prediction Flow',
                 fontsize=13, color='white', fontweight='bold', y=1.0)

    plt.tight_layout(rect=[0.14, 0, 1, 1])   # leave left margin for labels

    # save
    ts = datetime.datetime.now().strftime('%Y%m%d_%H%M%S')
    safe = ''.join(c for c in result['text'][:30] if c.isalnum() or c == ' ')
    safe = safe.replace(' ', '_')
    fname = f"hierarchy_{safe}_{ts}.png"
    if save_dir:
        os.makedirs(save_dir, exist_ok=True)
        fpath = os.path.join(save_dir, fname)
        fig.savefig(fpath, dpi=150, bbox_inches='tight',
                    facecolor=fig.get_facecolor())
        print(f"  Figure saved -> {fpath}")

    plt.show()
    plt.close(fig)


# -- main ----------------------------------------------------------------------

def main():
    """Parse args, load model, run the interactive prediction loop."""
    parser = argparse.ArgumentParser(
        description='Interactive hierarchy prediction demo for DB-BHCN + CAHI.')
    parser.add_argument('--checkpoint', default=config.BEST_MODEL_PATH,
                        help='Path to the .pt checkpoint (default: best_model.pt)')
    parser.add_argument('--tau', type=float, default=config.TAU_LEVEL1,
                        help='Confidence threshold for both levels (default: '
                             f'{config.TAU_LEVEL1})')
    parser.add_argument('--tau-l1', type=float, default=None,
                        help='Override threshold for level 1 only')
    parser.add_argument('--tau-l2', type=float, default=None,
                        help='Override threshold for level 2 only')
    parser.add_argument('--text', type=str, default=None,
                        help='Run a single product text and exit (non-interactive)')
    parser.add_argument('--top', type=int, default=5,
                        help='Number of candidate classes to show per level')
    parser.add_argument('--no-plot', action='store_true',
                        help='Skip the matplotlib figure')
    parser.add_argument('--cpu', action='store_true',
                        help='Force CPU even if CUDA is available')
    parser.add_argument('--no-colour', action='store_true',
                        help='Disable ANSI terminal colours')
    args = parser.parse_args()

    if args.no_colour:
        C.disable()

    tau_l1 = args.tau_l1 if args.tau_l1 is not None else args.tau
    tau_l2 = args.tau_l2 if args.tau_l2 is not None else args.tau

    # -- device ----------------------------------------------------------------
    if args.cpu or not torch.cuda.is_available():
        device = torch.device('cpu')
    else:
        device = torch.device('cuda')
    print(f"\n  Device: {device}  |  tau_L1={tau_l1}  tau_L2={tau_l2}"
          f"  |  top-{args.top} per level\n")

    # -- load ------------------------------------------------------------------
    if not os.path.exists(args.checkpoint):
        print(f"[run] ERROR: checkpoint not found at '{args.checkpoint}'.")
        print("[run] Train the model first:  python train.py")
        sys.exit(1)

    print(f"  Loading checkpoint: {args.checkpoint} ...")
    model, meta = load_model_and_meta(args.checkpoint, device)
    # Attach counts so predict_one / plot can use them.
    meta['num_l1'] = model.num_l1
    meta['num_l2'] = model.num_l2
    print(f"  L1 classes: {meta['num_l1']}  |  L2 classes: {meta['num_l2']}\n")

    # -- one-shot mode ---------------------------------------------------------
    if args.text is not None:
        result = predict_one(args.text, model, meta, device, tau_l1, tau_l2)
        print_terminal_result(result, top_n=args.top)
        if not args.no_plot:
            plot_hierarchy(result, top_n=args.top, save_dir=config.OUTPUT_DIR)
        return

    # -- interactive loop ------------------------------------------------------
    print("  Type a product name and press Enter to see the prediction.")
    print("  Commands:  :tau <value>   change both thresholds")
    print("             :top <n>       change number of candidates shown")
    print("             :quit  or  Ctrl-C   exit\n")

    top_n = args.top
    while True:
        try:
            text = input(C.BOLD + C.CYAN + "  product> " + C.RESET).strip()
        except (KeyboardInterrupt, EOFError):
            print("\n  Goodbye.")
            break

        if not text:
            continue

        # -- inline commands ---------------------------------------------------
        if text.lower() in (':quit', ':q', 'quit', 'exit'):
            print("  Goodbye.")
            break

        if text.lower().startswith(':tau '):
            try:
                tau_l1 = tau_l2 = float(text.split()[1])
                print(f"  -> Threshold set to tau={tau_l1}\n")
            except (IndexError, ValueError):
                print("  Usage: :tau 0.7\n")
            continue

        if text.lower().startswith(':tau-l1 '):
            try:
                tau_l1 = float(text.split()[1])
                print(f"  -> tau_L1 set to {tau_l1}\n")
            except (IndexError, ValueError):
                print("  Usage: :tau-l1 0.5\n")
            continue

        if text.lower().startswith(':tau-l2 '):
            try:
                tau_l2 = float(text.split()[1])
                print(f"  -> tau_L2 set to {tau_l2}\n")
            except (IndexError, ValueError):
                print("  Usage: :tau-l2 0.5\n")
            continue

        if text.lower().startswith(':top '):
            try:
                top_n = max(1, int(text.split()[1]))
                print(f"  -> Showing top-{top_n} per level\n")
            except (IndexError, ValueError):
                print("  Usage: :top 8\n")
            continue

        # -- prediction --------------------------------------------------------
        result = predict_one(text, model, meta, device, tau_l1, tau_l2)
        print_terminal_result(result, top_n=top_n)

        if not args.no_plot:
            plot_hierarchy(result, top_n=top_n, save_dir=config.OUTPUT_DIR)


if __name__ == '__main__':
    main()
