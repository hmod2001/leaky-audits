"""Summarise leaky_audits.py output: paired leakage effects with bootstrap CIs,
fairness-comparison flips, and a figure (one row per results file).

  python analyze.py [--fig NAME] results/compas_random.csv [results/income_temporal.csv ...]
writes results/NAME.pdf and results/summary_NAME.txt (default NAME = fig_effects)
"""
import sys
from pathlib import Path
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

METRICS = ["accuracy", "dp_gap", "eo_gap", "ambiguity", "discrepancy"]
EPS = ["eps_ambiguity", "eps_discrepancy"]
LABEL = {"accuracy": "Accuracy", "dp_gap": "DP gap", "eo_gap": "EO gap",
         "ambiguity": "Ambiguity", "discrepancy": "Discrepancy"}
MECHS = ["target_enc", "duplicates", "proxy", "temporal"]
MLABEL = {"target_enc": "L1.2 target enc.", "duplicates": "L1.4 duplicates",
          "proxy": "L2 label proxy", "temporal": "L3.1 temporal"}
COLOR = {"target_enc": "#257de0", "duplicates": "#f47230", "proxy": "#00b894", "temporal": "#f2a600"}
B = 5000


def boot_ci(x, rng):
    x = np.asarray(x)
    means = x[rng.integers(0, len(x), (B, len(x)))].mean(axis=1)
    return np.percentile(means, [2.5, 97.5])


def effects(df):
    """Per seed: AE = rep - true; LE = AE(leaky) - AE(clean)."""
    rng = np.random.default_rng(0)
    for m in METRICS + EPS:
        df[f"ae_{m}"] = df[f"rep_{m}"] - df[f"true_{m}"]
    clean = df[df.mechanism == "clean"].set_index("seed")
    rows = []
    for (mech, sev), g in df[df.mechanism != "clean"].groupby(["mechanism", "severity"]):
        g = g.set_index("seed")
        for m in METRICS + EPS:
            le = (g[f"ae_{m}"] - clean.loc[g.index, f"ae_{m}"]).to_numpy()
            lo, hi = boot_ci(le, rng)
            floor = clean[f"ae_{m}"].std(ddof=1)
            rows.append(dict(mechanism=mech, severity=sev, metric=m, n=len(le),
                             le_mean=le.mean(), lo=lo, hi=hi, noise_sd=floor,
                             rep_shift=(g[f"rep_{m}"] - clean.loc[g.index, f"rep_{m}"]).mean(),
                             true_shift=(g[f"true_{m}"] - clean.loc[g.index, f"true_{m}"]).mean(),
                             meaningful=bool((lo > 0 or hi < 0) and abs(le.mean()) > floor)))
    base = pd.DataFrame([dict(metric=m, clean_ae_mean=clean[f"ae_{m}"].mean(),
                              clean_ae_sd=clean[f"ae_{m}"].std(ddof=1),
                              clean_rep_mean=clean[f"rep_{m}"].mean()) for m in METRICS])
    return pd.DataFrame(rows), base


def flips(df):
    """Unconstrained vs ExpGrad(EO): does the audit pick the same 'fairer' model and
    how much does it misstate the EO-gap reduction?"""
    if "fair_rep_con_eo_gap" not in df:
        return None
    d = df.copy()
    d["red_rep"] = d.fair_rep_uncon_eo_gap - d.fair_rep_con_eo_gap
    d["red_true"] = d.fair_true_uncon_eo_gap - d.fair_true_con_eo_gap
    d["flip"] = np.sign(d.red_rep) != np.sign(d.red_true)
    d["red_err"] = d.red_rep - d.red_true
    d["cost_rep"] = d.fair_rep_uncon_accuracy - d.fair_rep_con_accuracy
    d["cost_true"] = d.fair_true_uncon_accuracy - d.fair_true_con_accuracy
    return (d.groupby(["mechanism", "severity"], sort=False)
             .agg(flip_rate=("flip", "mean"), red_rep=("red_rep", "mean"), red_true=("red_true", "mean"),
                  red_err=("red_err", "mean"), cost_rep=("cost_rep", "mean"),
                  cost_true=("cost_true", "mean"), n=("flip", "size")).reset_index())


def figure(results, path):
    n = len(results)
    fig, axes = plt.subplots(n, len(METRICS), figsize=(6.7, 0.92 * n + 0.36), sharex=True,
                             squeeze=False)
    for r, (name, le) in enumerate(results.items()):
        for c, m in enumerate(METRICS):
            ax = axes[r, c]
            sd = 100 * le[le.metric == m].noise_sd.iloc[0]
            ax.axhspan(-sd, sd, color="#efefef", zorder=0, lw=0)
            ax.axhline(0, color="#888", lw=0.8, zorder=0)
            x0 = 0
            for mech in MECHS:
                sub = le[(le.mechanism == mech) & (le.metric == m)].sort_values("severity")
                xs = x0 + np.arange(len(sub)) * 0.28
                y = 100 * sub.le_mean.to_numpy()
                err = 100 * np.vstack([sub.le_mean - sub.lo, sub.hi - sub.le_mean])
                ax.errorbar(xs, y, yerr=err, fmt="none", ecolor=COLOR[mech], elinewidth=1.4, capsize=0)
                ax.scatter(xs, y, s=14, color=COLOR[mech], edgecolor="white", linewidth=0.6, zorder=3,
                           label=MLABEL[mech] if (r == 0 and c == 0) else None)
                x0 += 1
            ax.set_xticks([])
            ax.tick_params(labelsize=6.5, length=2)
            for s in ("top", "right"):
                ax.spines[s].set_visible(False)
            ax.grid(axis="y", color="#e5e5e5", lw=0.5)
            ax.set_axisbelow(True)
            if r == 0:
                ax.set_title(LABEL[m], fontsize=8)
            if c == 0:
                ax.set_ylabel(name.replace(" (", "\n(") + "\nLE (pp)", fontsize=6.5, linespacing=1.1)
    fig.legend(loc="lower center", ncol=4, fontsize=7, frameon=False, handletextpad=0.2,
               bbox_to_anchor=(0.5, -0.01))
    fig.tight_layout(rect=(0, 0.06 if n > 1 else 0.16, 1, 1), w_pad=0.6, h_pad=0.6)
    fig.savefig(path, bbox_inches="tight")
    fig.savefig(Path(path).with_suffix(".png"), dpi=200, bbox_inches="tight")


def main(paths, fig="fig_effects"):
    out = Path("results"); out.mkdir(exist_ok=True)
    results = {}
    with open(out / f"summary_{fig}.txt", "w") as fh:
        for p in paths:
            df = pd.read_csv(p)
            nice = {"compas": "COMPAS", "income": "ACSIncome", "employment": "ACSEmployment"}
            name = f"{nice[df.dataset.iloc[0]]} ({df['mode'].iloc[0]})"
            le, base = effects(df)
            fl = flips(df)
            results[name] = le
            stem = Path(p).stem
            le.to_csv(out / f"{stem}_effects.csv", index=False)
            if fl is not None:
                fl.to_csv(out / f"{stem}_flips.csv", index=False)
            fmt = lambda v: f"{100*v:+.2f}"
            fh.write(f"\n===== {name}: {df.seed.nunique()} seeds, n_test={df.n_test.iloc[0]}, "
                     f"n_hold={df.n_hold.iloc[0]}\n")
            fh.write("clean audit (pp): " + "; ".join(
                f"{r.metric} rep={100*r.clean_rep_mean:.1f} AE={fmt(r.clean_ae_mean)}±{100*r.clean_ae_sd:.2f}"
                for r in base.itertuples()) + "\n")
            t = le.assign(cell=lambda d: d.apply(lambda r: f"{100*r.le_mean:+6.2f} [{100*r.lo:+.2f},{100*r.hi:+.2f}]"
                                                 + ("*" if r.meaningful else " "), axis=1))
            fh.write(t.pivot_table(index=["mechanism", "severity"], columns="metric", values="cell",
                                   aggfunc="first")[METRICS + EPS].to_string() + "\n")
            fh.write("reported-only shift vs clean (pp):\n" + le.pivot_table(
                index=["mechanism", "severity"], columns="metric", values="rep_shift")[METRICS]
                .mul(100).round(2).to_string() + "\n")
            fh.write("true shift vs clean (pp):\n" + le.pivot_table(
                index=["mechanism", "severity"], columns="metric", values="true_shift")[METRICS]
                .mul(100).round(2).to_string() + "\n")
            if fl is not None:
                fh.write("fairness comparison (EO-gap reduction by ExpGrad, pp):\n"
                         + fl.assign(**{c: fl[c] * 100 for c in ["red_rep", "red_true", "red_err", "cost_rep", "cost_true"]})
                         .round(2).to_string(index=False) + "\n")
            fh.write("pool: n_eps mean by condition: " + df.groupby("mechanism").n_eps.mean().round(1).to_dict().__str__()
                     + f"; ref family share LR={np.mean(df.ref_family=='logistic'):.2f}"
                     + f"; top-k val spread mean={100*df.topk_val_spread.mean():.2f}pp\n")
    figure(results, out / f"{fig}.pdf")
    print(open(out / f"summary_{fig}.txt").read())


if __name__ == "__main__":
    args = sys.argv[1:]
    fig = "fig_effects"
    if args and args[0] == "--fig":
        fig, args = args[1], args[2:]
    main(args, fig)
