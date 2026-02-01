"""experiments/_legacy/plot_security_figures.py

Security figure generator (V2 simplified edition).

Two usage patterns are supported:

(A) Grid output mode (recommended)
    - Input is an experiment output directory containing `security_mean.csv`.
    - The script creates summary plots of entropy/correlation/histogram tests.

    python experiments/plot_all_figures.py security --grid-dir out/grid_astronaut --out-dir out/fig_security

(B) Single-image mode (quick sanity check)
    - Encrypt one image with a single config and output histogram / ciphertext preview.

    python experiments/plot_all_figures.py security --input images/astronaut.png --out-dir out/fig_security \
        --spe-mode 4px --block-size 16 --key-kind mcml --perm-kind ijcml --master-key-hex 00...

The goal is not to replace a full plotting notebook, but to provide a robust,
scriptable way to regenerate the essential paper figures.
"""

from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

from fourpixel_tpe.io_utils import imread_u8, imwrite_u8, cipher_preview_u8
from fourpixel_tpe.tpe import TPEConfig, encrypt_image
from fourpixel_tpe.metrics import shannon_entropy_u8, pixel_correlation_u8, histogram_chi_square_u8



def _ensure_dir(p: Path) -> None:
    p.mkdir(parents=True, exist_ok=True)


def _plot_hist(img_u8: np.ndarray, out_path: Path, title: str) -> None:
    plt.figure()
    if img_u8.ndim == 3 and img_u8.shape[2] == 3:
        gray = np.round(img_u8.mean(axis=2)).astype(np.uint8)
    else:
        gray = img_u8
    plt.hist(gray.reshape(-1), bins=256, range=(0, 255))
    plt.title(title)
    plt.xlabel("pixel value")
    plt.ylabel("count")
    plt.tight_layout()
    plt.savefig(out_path, dpi=200)
    plt.close()


def _plot_security_mean(df: pd.DataFrame, out_dir: Path) -> None:
    # Basic bar plots for a compact overview
    #cols = [c for c in ["Entropy", "Corr_H", "Corr_V", "Corr_D", "hist_chi_pvalue", "disrupt_ssim"] if c in df.columns]
    cols = [
       c for c in [
            "Entropy",
            "Corr_H", "Corr_V", "Corr_D",
            "hist_chi_square", "hist_chi_pvalue",
            "disrupt_ssim",
        ]
        if c in df.columns
    ]
    if not cols:
        return
    df = df.copy()
    df["label"] = df.apply(lambda r: f"{r['spe_mode']}-b{int(r['block_size'])}-{r['key_kind']}/{r['perm_kind']}", axis=1)

    for c in cols:
        plt.figure(figsize=(max(8, 0.25 * len(df)), 4))
        plt.bar(df["label"], df[c])
        plt.xticks(rotation=90, fontsize=7)
        plt.ylabel(c)
        plt.title(f"{c} (mean)")
        plt.tight_layout()
        plt.savefig(out_dir / f"security_mean_{c}.png", dpi=200)
        plt.close()


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--grid-dir", default=None, help="dir containing security_mean.csv")
    ap.add_argument("--input", default=None, help="single image path (quick mode)")
    ap.add_argument("--out-dir", required=True)

    # single-image config
    ap.add_argument("--spe-mode", choices=["3px", "4px"], default="4px")
    ap.add_argument("--block-size", type=int, default=16)
    ap.add_argument("--key-kind", choices=["logistic", "cml", "mcml", "chacha20"], default="mcml")
    ap.add_argument("--perm-kind", choices=["logistic", "cml", "mcml", "ijcml", "chacha20"], default="ijcml")
    ap.add_argument("--key-mode", choices=["fixed", "continuous", "per_block"], default="continuous")
    ap.add_argument("--perm-seed-mode", choices=["fixed", "continuous", "per_block"], default="continuous")
    ap.add_argument("--channel-mode", choices=["shared", "per_channel"], default="shared")
    ap.add_argument("--master-key-hex", default=None)
    args = ap.parse_args()

    out_dir = Path(args.out_dir)
    _ensure_dir(out_dir)

    # (A) grid mode
    if args.grid_dir:
        grid_dir = Path(args.grid_dir)
        csv_path = grid_dir / "security_mean.csv"
        if not csv_path.exists():
            raise SystemExit(f"Missing: {csv_path}")
        df = pd.read_csv(csv_path)
        if df.empty:
            raise SystemExit(f"Empty: {csv_path}")
        _plot_security_mean(df, out_dir)
        print(f"Wrote security summary plots to: {out_dir}")
        return

    # (B) single-image quick mode
    if not args.input:
        raise SystemExit("Provide either --grid-dir or --input")

    if not args.master_key_hex:
        raise SystemExit("--master-key-hex is required for --input mode")

    img = imread_u8(args.input)
    image_id = Path(args.input).stem
    cfg = TPEConfig(
        spe_mode=args.spe_mode,
        block_size=int(args.block_size),
        key_schedule_kind=args.key_kind,
        key_schedule_cfg={
            "kind": args.key_kind,
            "master_key_hex": args.master_key_hex,
            "image_id": image_id,
            "mode": args.key_mode,
        },
        perm_kind=args.perm_kind,
        perm_cfg={
            "kind": args.perm_kind,
            "master_key_hex": args.master_key_hex,
            "image_id": image_id,
            "seed_mode": args.perm_seed_mode,
        },
        channel_mode=args.channel_mode,
    )

    cipher = encrypt_image(img, cfg)
    prev = cipher_preview_u8(cipher, spe_mode=cfg.spe_mode)

    imwrite_u8(out_dir / "cipher_preview.png", prev)
    #_plot_hist(prev, out_dir / "cipher_hist.png", title="Cipher histogram (preview)")
    chi2, pval = histogram_chi_square_u8(prev)
    _plot_hist(
     prev,
        out_dir / "cipher_hist.png",
        title=f"Cipher histogram (preview) | chi2={chi2:.2f}, p={pval:.3g}",
    )
    
    ent = shannon_entropy_u8(prev)
    corr = pixel_correlation_u8(prev, n_samples=5000, seed=0)
    (out_dir / "quick_security.txt").write_text(
        #f"Entropy={ent:.6f}\nCorr_H={corr['H']:.6f}\nCorr_V={corr['V']:.6f}\nCorr_D={corr['D']:.6f}\n",
        f"Entropy={ent:.6f}\n"
        f"Corr_H={corr['H']:.6f}\nCorr_V={corr['V']:.6f}\nCorr_D={corr['D']:.6f}\n"
        f"hist_chi_square={chi2:.6f}\n"
        f"hist_chi_pvalue={pval:.6g}\n",
        encoding="utf-8",
    )
    print(f"Wrote quick security figures to: {out_dir}")


if __name__ == "__main__":
    main()
