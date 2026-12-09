"""Leaky Audits: does data leakage distort fairness and multiplicity audits?

For each seed the data are split into four disjoint parts:
  train/val  - the auditor's development data (model fitting / model selection)
  audit test - the set the auditor reports metrics on ("reported" estimate)
  holdout H  - a pristine set no pipeline ever touches ("true" estimate)

audit error   AE(M) = M(audit test) - M(H), for the selected model
leakage effect LE(M) = AE_leaky(M) - AE_clean(M), paired within a seed.
LE removes whatever gap the clean audit already has (distribution shift, noise),
so it isolates the part of the audit error caused by leakage.

Leakage mechanisms (Kapoor & Narayanan 2023 taxonomy), each at 3 severities:
  L1.2 target_enc : supervised preprocessing (target encoding of high-cardinality
                    categoricals) fit on train + a fraction s of the audit test set
  L1.4 duplicates : a fraction s of audit-test rows copied into training
                    (replacing training rows, so training size is fixed)
  L2   proxy      : an extra feature that agrees with the label with prob. a;
                    unavailable at deployment (on H it is drawn from its marginal)
  L3.1 temporal   : a fraction s of audit-test rows (latest period) swapped with
                    training rows from earlier periods

Usage:
  python leaky_audits.py --dataset compas --mode random --seeds 30
  python leaky_audits.py --dataset income --mode temporal --seeds 20   # needs data/acs_income.csv.gz
"""
import argparse, time, warnings
from pathlib import Path
import numpy as np
import pandas as pd
from joblib import Parallel, delayed
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from lightgbm import LGBMClassifier

warnings.filterwarnings("ignore")
GROUPS = ("Black", "White")
SEVERITY = {
    "target_enc": [1 / 3, 2 / 3, 1.0],    # fraction of audit-test rows in the encoder fit
    "duplicates": [0.05, 0.15, 0.30],     # fraction of audit-test rows copied into train
    "proxy":      [0.60, 0.75, 0.90],     # P(proxy == label)
    "temporal":   [0.25, 0.50, 1.00],     # fraction of audit-test rows swapped with train
}
METRICS = ["accuracy", "dp_gap", "eo_gap", "ambiguity", "discrepancy"]
COMPAS_URL = ("https://raw.githubusercontent.com/propublica/compas-analysis/"
              "bafff5da3f2e45eca6c2d5055faad269defd135a/compas-scores-two-years.csv")

# --------------------------------------------------------------------------- data
# Each loader returns (df, spec). df has columns y (0/1), group (Black/White),
# period (int, larger = later) and features; spec lists feature roles.

def load_compas(data_dir):
    path = data_dir / "compas-scores-two-years.csv"
    if not path.exists():
        pd.read_csv(COMPAS_URL).to_csv(path, index=False)
    d = pd.read_csv(path)
    # ProPublica's standard filters; two race groups.
    d = d[d.days_b_screening_arrest.between(-30, 30) & (d.is_recid != -1)
          & (d.c_charge_degree != "O") & d.score_text.notna()
          & d.race.isin(["African-American", "Caucasian"])].copy()
    # Screenings from 2014-Q2 on are kept in the two-year file mostly when the person
    # reoffended (shorter follow-up), so their base rate is ~0.84 vs ~0.38 before.
    # Dropping them removes that selection artifact.
    d = d[pd.to_datetime(d.compas_screening_date) < "2014-04-01"]
    # Only information available at screening: no COMPAS scores, no r_*/vr_* columns.
    df = d[["age", "priors_count", "juv_fel_count", "juv_misd_count", "juv_other_count",
            "sex", "c_charge_degree", "c_charge_desc"]].copy()
    df["c_charge_desc"] = df.c_charge_desc.fillna("missing")
    df["y"] = d.two_year_recid.astype(int)
    df["group"] = d.race.map({"African-American": "Black", "Caucasian": "White"})
    # Five equal-size periods by screening date (only used in --mode temporal).
    order = pd.to_datetime(d.compas_screening_date).rank(method="first")
    df["period"] = pd.qcut(order, 5, labels=False).astype(int)
    spec = dict(numeric=["age", "priors_count", "juv_fel_count", "juv_misd_count", "juv_other_count"],
                onehot=["sex", "c_charge_degree"], highcard=["c_charge_desc"])
    return df.reset_index(drop=True), spec


ACS_SPEC = {
    "income": dict(numeric=["AGEP", "WKHP", "SCHL"], onehot=["COW", "MAR", "RELP", "SEX"],
                   highcard=["OCCP", "POBP"]),
    "employment": dict(numeric=["AGEP", "SCHL"],
                       onehot=["MAR", "DIS", "ESP", "CIT", "MIG", "MIL", "NATIVITY",
                               "DEAR", "DEYE", "DREM", "SEX"],
                       highcard=["RELP", "ANC"]),
}

def load_acs(task, data_dir, per_year, seed):
    """Reads the export_acs.py output; samples per_year White/Black rows per year."""
    cache = data_dir / f"acs_{task}_wb.pkl"
    if cache.exists():
        d = pd.read_pickle(cache)
    else:
        d = pd.read_csv(data_dir / f"acs_{task}.csv.gz", dtype={"SERIALNO": str})
        d = d[d.RAC1P.isin([1, 2])]
        d.to_pickle(cache)
    d = pd.concat([g.sample(n=min(per_year, len(g)), random_state=seed)
                   for _, g in d.groupby("year")])
    spec = ACS_SPEC[task]
    df = d[spec["numeric"] + spec["onehot"] + spec["highcard"]].copy()
    for c in spec["onehot"] + spec["highcard"]:
        df[c] = df[c].astype("Int64").astype(str)
    df["y"] = d.y.astype(int).to_numpy()
    df["group"] = d.RAC1P.map({1: "White", 2: "Black"}).to_numpy()
    df["period"] = (d.year - d.year.min()).astype(int).to_numpy()   # 2014 -> 0 ... 2018 -> 4
    return df.reset_index(drop=True), spec

# ------------------------------------------------------------------------- splits

def make_split(df, seed, mode):
    """Returns index arrays: pool (train+val), test (audit test), hold (pristine H).
    temporal: H = last period, audit test = second-to-last, pool = earlier periods.
    random:   periods are re-drawn at random, so the same layout has no time shift."""
    rng = np.random.default_rng(seed)
    period = df.period.to_numpy()
    if mode == "random":
        period = rng.permutation(period)
    last = period.max()
    hold = np.flatnonzero(period == last)
    test = np.flatnonzero(period == last - 1)
    pool = np.flatnonzero(period < last - 1)
    pool = rng.permutation(pool)
    n_val = len(pool) // 4
    return dict(train=pool[n_val:], val=pool[:n_val], test=test, hold=hold,
                period=period)

# ------------------------------------------------------------------ preprocessing

class Featurizer:
    """Numeric: median impute + scale. Low-card: one-hot. High-card: smoothed
    target encoding. Unsupervised parts are fit on train only; the target
    encoder is fit on `te_rows`, which is where L1.2 leakage enters."""

    def __init__(self, spec, m=10.0):
        self.spec, self.m = spec, m

    def fit(self, X, te_X, te_y):
        s = self.spec
        self.med = X[s["numeric"]].median()
        self.scaler = StandardScaler().fit(X[s["numeric"]].fillna(self.med))
        self.ohe = OneHotEncoder(handle_unknown="ignore", sparse_output=False).fit(X[s["onehot"]].astype(str))
        self.prior = float(np.mean(te_y))
        self.maps = {}
        for c in s["highcard"]:
            g = pd.DataFrame({"c": te_X[c].astype(str).to_numpy(), "y": np.asarray(te_y)}).groupby("c").y
            self.maps[c] = ((g.sum() + self.m * self.prior) / (g.count() + self.m)).to_dict()
        return self

    def transform(self, X):
        s = self.spec
        parts = [self.scaler.transform(X[s["numeric"]].fillna(self.med)),
                 self.ohe.transform(X[s["onehot"]].astype(str))]
        for c in s["highcard"]:
            parts.append(X[c].astype(str).map(self.maps[c]).fillna(self.prior).to_numpy()[:, None])
        if "proxy" in X:
            parts.append(X[["proxy"]].to_numpy(float))
        return np.hstack(parts)

# ------------------------------------------------------------------------ metrics

def group_metrics(y, p, g):
    y, p, g = map(np.asarray, (y, p, g))
    r = {}
    for a in GROUPS:
        m = g == a
        r[a] = (p[m].mean(), p[m & (y == 1)].mean(), p[m & (y == 0)].mean())
    d = np.abs(np.subtract(r["Black"], r["White"]))
    return dict(accuracy=float((y == p).mean()), dp_gap=float(d[0]),
                eo_gap=float(max(d[1], d[2])))


def multiplicity(P, ref):
    """P: predictions of the eps-set models (rows) on one evaluation set."""
    dis = P != P[ref]
    return dict(ambiguity=float(dis.any(axis=0).mean()), discrepancy=float(dis.mean(axis=1).max()))

# ------------------------------------------------------------------------ models

def model_pool(n_boot):
    for b in range(n_boot):
        yield b, "logistic", LogisticRegression(C=[0.1, 1.0, 10.0][b % 3], max_iter=1000)
        yield b, "lightgbm", LGBMClassifier(n_estimators=100, num_leaves=[7, 15, 31][b % 3],
                                            learning_rate=0.1, min_child_samples=20,
                                            subsample_freq=0, verbosity=-1, n_jobs=1,
                                            random_state=b)


def fair_comparison(Xtr, ytr, gtr, evals, seed):
    """Unconstrained LR vs Fairlearn ExponentiatedGradient(LR, EqualizedOdds).
    Returns EO/DP gaps of both on each evaluation set."""
    from fairlearn.reductions import ExponentiatedGradient, EqualizedOdds
    base = LogisticRegression(C=1.0, max_iter=1000).fit(Xtr, ytr)
    fair = ExponentiatedGradient(LogisticRegression(C=1.0, max_iter=1000),
                                 EqualizedOdds(difference_bound=0.01), max_iter=50)
    fair.fit(Xtr, ytr, sensitive_features=gtr)
    out = {}
    for name, (X, y, g) in evals.items():
        pu = base.predict(X)
        pf = (fair._pmf_predict(X)[:, 1] >= 0.5).astype(int)   # deterministic version
        mu, mf = group_metrics(y, pu, g), group_metrics(y, pf, g)
        for k in ("accuracy", "eo_gap", "dp_gap"):
            out[f"fair_{name}_uncon_{k}"] = mu[k]
            out[f"fair_{name}_con_{k}"] = mf[k]
    return out

# ------------------------------------------------------------------ one condition

def build_condition(df, sp, mech, sev, seed):
    """Applies one leakage mechanism to the clean split. Returns the frames the
    auditor uses (train/val/test), the pristine H, and the target-encoder fit rows."""
    rng = np.random.default_rng(seed * 1000 + 17)
    tr, va, te, ho = (df.iloc[sp[k]].copy() for k in ("train", "val", "test", "hold"))
    enc_X, enc_y = tr, tr.y

    if mech == "target_enc":
        k = int(round(sev * len(te)))
        extra = te.iloc[rng.permutation(len(te))[:k]]
        enc_X = pd.concat([tr, extra]); enc_y = enc_X.y

    elif mech == "duplicates":
        k = int(round(sev * len(te)))
        keep = tr.iloc[rng.permutation(len(tr))[k:]]
        tr = pd.concat([keep, te.iloc[rng.permutation(len(te))[:k]]])
        enc_X, enc_y = tr, tr.y

    elif mech == "proxy":
        # Agrees with the label with prob. sev on data the auditor sees; on H the
        # outcome is not yet known, so the field is filled from its marginal.
        for f in (tr, va, te):
            agree = rng.random(len(f)) < sev
            f["proxy"] = np.where(agree, f.y, 1 - f.y)
        ho["proxy"] = rng.binomial(1, tr.proxy.mean(), len(ho))

    elif mech == "temporal":
        # Swap a fraction of latest-period audit rows with earlier training rows.
        k = min(int(round(sev * len(te))), len(tr))
        ti, ri = rng.permutation(len(te))[:k], rng.permutation(len(tr))[:k]
        moved_te, moved_tr = te.iloc[ti], tr.iloc[ri]
        te = pd.concat([te.drop(te.index[ti]), moved_tr])
        tr = pd.concat([tr.drop(tr.index[ri]), moved_te])
        enc_X, enc_y = tr, tr.y
    return tr, va, te, ho, enc_X, enc_y


def run_condition(df, spec, sp, mech, sev, seed, n_boot, eps, top_k, fair):
    tr, va, te, ho, enc_X, enc_y = build_condition(df, sp, mech, sev, seed)
    fz = Featurizer(spec).fit(tr, enc_X, enc_y)
    Xtr, Xva, Xte, Xho = (fz.transform(f) for f in (tr, va, te, ho))
    ytr = tr.y.to_numpy()
    rng = np.random.default_rng(seed * 7919 + 3)
    Pva, Pte, Pho, fam = [], [], [], []
    for b, family, est in model_pool(n_boot):
        idx = rng.integers(0, len(Xtr), len(Xtr))
        est.fit(Xtr[idx], ytr[idx])
        Pva.append(est.predict(Xva)); Pte.append(est.predict(Xte)); Pho.append(est.predict(Xho))
        fam.append(family)
    Pva, Pte, Pho = map(np.array, (Pva, Pte, Pho))
    acc_va = (Pva == va.y.to_numpy()).mean(axis=1)
    ref = int(np.argmax(acc_va))
    # Primary near-optimal set: the top_k models by validation accuracy (fixed size,
    # so set size cannot drive differences between conditions). Secondary: eps-set.
    topk = np.argsort(-acc_va, kind="stable")[:top_k]          # topk[0] == ref
    eligible = np.flatnonzero(acc_va >= acc_va[ref] - eps - 1e-12)
    r_eps = int(np.flatnonzero(eligible == ref)[0])
    row = dict(mechanism=mech, severity=sev, seed=seed, n_train=len(tr), n_test=len(te),
               n_hold=len(ho), n_eps=len(eligible), ref_family=fam[ref],
               val_accuracy=float(acc_va[ref]), topk_val_spread=float(acc_va[ref] - acc_va[topk[-1]]))
    for name, f, P in (("rep", te, Pte), ("true", ho, Pho)):
        row.update({f"{name}_{k}": v for k, v in group_metrics(f.y, P[ref], f.group).items()})
        row.update({f"{name}_{k}": v for k, v in multiplicity(P[topk], 0).items()})
        row.update({f"{name}_eps_{k}": v for k, v in multiplicity(P[eligible], r_eps).items()})
    if fair:
        row.update(fair_comparison(Xtr, ytr, tr.group.to_numpy(),
                                   {"rep": (Xte, te.y.to_numpy(), te.group.to_numpy()),
                                    "true": (Xho, ho.y.to_numpy(), ho.group.to_numpy())}, seed))
    return row


def run_seed(args, seed):
    if args.dataset == "compas":
        df, spec = load_compas(args.data_dir)
    else:
        df, spec = load_acs(args.dataset, args.data_dir, args.per_year, seed)
    sp = make_split(df, seed, args.mode)
    conds = [("clean", 0.0)] + [(m, s) for m in args.mechanisms for s in SEVERITY[m]]
    rows = []
    for mech, sev in conds:
        row = run_condition(df, spec, sp, mech, sev, seed, args.n_boot, args.eps, args.top_k, not args.no_fair)
        row.update(dataset=args.dataset, mode=args.mode,
                   n_black_test=int((df.group.iloc[sp["test"]] == "Black").sum()),
                   n_white_test=int((df.group.iloc[sp["test"]] == "White").sum()))
        rows.append(row)
    return rows


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--dataset", choices=["compas", "income", "employment"], required=True)
    p.add_argument("--mode", choices=["temporal", "random"], default="temporal")
    p.add_argument("--seeds", type=int, default=30, help="number of seeds (0..n-1)")
    p.add_argument("--n-boot", type=int, default=20, help="bootstraps; pool size = 2 x n_boot")
    p.add_argument("--top-k", type=int, default=10, help="size of the near-optimal set (primary)")
    p.add_argument("--eps", type=float, default=0.01, help="Rashomon tolerance on val accuracy (secondary)")
    p.add_argument("--per-year", type=int, default=8000, help="ACS rows sampled per year")
    p.add_argument("--mechanisms", nargs="+", default=list(SEVERITY))
    p.add_argument("--no-fair", action="store_true", help="skip the ExpGrad comparison")
    p.add_argument("--jobs", type=int, default=-1)
    p.add_argument("--data-dir", type=Path, default=Path("data"))
    p.add_argument("--out", type=Path, default=Path("results"))
    a = p.parse_args()
    a.data_dir.mkdir(exist_ok=True); a.out.mkdir(exist_ok=True)
    t0 = time.time()
    res = Parallel(n_jobs=a.jobs, verbose=5)(delayed(run_seed)(a, s) for s in range(a.seeds))
    out = pd.DataFrame([r for rows in res for r in rows])
    path = a.out / f"{a.dataset}_{a.mode}.csv"
    out.to_csv(path, index=False)
    print(f"wrote {path} ({len(out)} rows, {time.time() - t0:.0f}s)")


if __name__ == "__main__":
    main()
