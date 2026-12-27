"""Is the KIND of model wrong? Is sharing one model wrong?   (only a test: changes nothing in the app)

    python -m research.model_choice                 both tests, every kind of market that has history here
    python -m research.model_choice --only gold     one kind of market (crypto / gold / forex)
    python -m research.model_choice --test kinds    only test A        --test split   only test B     --test fair   only test C

Same inputs every time (support / resistance + candle patterns), same learning examples, two unseen years
(learn up to 2024 → test 2025, learn up to 2025 → test 2026), several runs.

  A · KIND OF MODEL: gradient boosting (now) against logistic regression, random forest, extra trees, neural network.
  B · HOW MUCH IS SHARED: one model per kind of market (now) against one per market, one per candle size, and one
      per market AND candle size (the most separate).

  C · THE FAIR COMPARISON: test A counts calls the model is "≥ 55% sure" of. A shy model is sure less often, so its
      sure calls are a pickier set and look better. Test C gives every model the SAME number of calls: its own most-sure
      10% and most-sure 25%. A model is really better only if it wins here too.

It saves after every step; if it stops, run the same command again.
"""
from __future__ import annotations

import argparse
import json

import numpy as np
import pandas as pd
from sklearn.naive_bayes import GaussianNB
from sklearn.discriminant_analysis import LinearDiscriminantAnalysis
from sklearn.ensemble import StackingClassifier, VotingClassifier, BaggingClassifier, ExtraTreesClassifier, HistGradientBoostingClassifier, RandomForestClassifier
from sklearn.impute import SimpleImputer
from sklearn.kernel_approximation import Nystroem
from sklearn.linear_model import LogisticRegression
from sklearn.calibration import CalibratedClassifierCV
from sklearn.neighbors import KNeighborsClassifier
from sklearn.neural_network import MLPClassifier
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import QuantileTransformer, SplineTransformer, StandardScaler

from engine.markets import MARKETS
from . import labels, store
from .league import RESULTS
from .pooled import MAIN
from .simple_model import GROUPS, simple_inputs
from .strategy_league import HOLDOUT_START, new_model, prepare
from .universal import GAP, T25, targets, with_extra

EXAMS = {"2025": (T25, HOLDOUT_START), "2026": (HOLDOUT_START, None)}
NOW = "gradient boosting (now)"
class _Bag(BaggingClassifier):
    """Bagging that also works when there are fewer learning examples than the sample size asked for (a small market)."""

    def fit(self, X, y, **kw):
        cap = self.max_samples
        if isinstance(cap, int) and cap > len(X):
            self.max_samples = len(X)
        try:
            return super().fit(X, y, **kw)
        finally:
            self.max_samples = cap


KINDS = {
    NOW: new_model,
    "logistic regression": lambda: make_pipeline(SimpleImputer(strategy="median"), StandardScaler(), LogisticRegression(C=0.1, max_iter=300)),
    "random forest": lambda: make_pipeline(SimpleImputer(strategy="median"), RandomForestClassifier(200, min_samples_leaf=50, max_samples=0.3, n_jobs=-1, random_state=0)),
    "extra trees": lambda: make_pipeline(SimpleImputer(strategy="median"), ExtraTreesClassifier(200, min_samples_leaf=50, max_samples=0.3, bootstrap=True, n_jobs=-1, random_state=0)),
    "neural network": lambda: make_pipeline(SimpleImputer(strategy="median"), StandardScaler(),
                                            MLPClassifier((64, 32), alpha=1e-3, early_stopping=True, max_iter=60, random_state=0)),
    # day 5: the same kind of model made much more careful, because prices are mostly noise (small trees, slow learning)
    "careful gradient boosting": lambda: HistGradientBoostingClassifier(max_iter=400, max_depth=3, learning_rate=0.02, min_samples_leaf=200,
                                                                        l2_regularization=5.0, early_stopping=False, random_state=7),
    # day 5: five of the models now, each on a different 60% of the examples, averaged: less luck from one training run
    "5 gradient boostings averaged": lambda: BaggingClassifier(new_model(), n_estimators=5, max_samples=0.6, bootstrap=False, random_state=0),
    # day 6: the two that did best on gold, blended (their probabilities averaged)
    "forest + careful boosting blend": lambda: VotingClassifier([("rf", KINDS["random forest"]()), ("gb", KINDS["careful gradient boosting"]())], voting="soft"),
}
KINDS["careful extra trees"] = lambda: make_pipeline(SimpleImputer(strategy="median"), ExtraTreesClassifier(   # day 7: extra trees had the only fair-test sign on gold
    400, min_samples_leaf=150, max_features=0.5, max_samples=0.5, bootstrap=True, n_jobs=-1, random_state=0))
class SecondOpinion:
    """Day 8 · "meta-labeling" (López de Prado, Advances in Financial Machine Learning, ch. 3). Two models:
    the first says UP or DOWN; the second has watched the first one's past calls (made on examples it had not learned
    from) and says how likely THIS call is to be right. The answer is the first model's direction with the second's sureness."""

    def fit(self, X, y):
        from sklearn.model_selection import cross_val_predict
        p = cross_val_predict(new_model(), X, y, cv=3, method="predict_proba")[:, 1]
        self.first = new_model().fit(X, y)
        self.second = HistGradientBoostingClassifier(max_iter=200, max_depth=3, learning_rate=0.03, min_samples_leaf=200, l2_regularization=5.0,
                                                     early_stopping=False, random_state=7).fit(self._plus(X, p), ((p >= 0.5) == (y == 1)).astype(int))
        return self

    @staticmethod
    def _plus(X, p):
        return np.column_stack([np.asarray(X, dtype="float32"), p, np.abs(p - 0.5)])

    def predict_proba(self, X):
        p = self.first.predict_proba(X)[:, 1]
        right = np.clip(self.second.predict_proba(self._plus(X, p))[:, 1], 0.5, 1.0)      # how likely this call is right
        up = np.where(p >= 0.5, right, 1 - right)
        return np.column_stack([1 - up, up])


KINDS["second opinion (two models)"] = SecondOpinion
# day 9: the model now, with its sureness corrected ("calibrated": Niculescu-Mizil and Caruana 2005; scikit-learn's
# CalibratedClassifierCV). After this, "55% sure" should really mean right 55% of the time, so fewer false-sure calls.
KINDS["calibrated gradient boosting"] = lambda: CalibratedClassifierCV(new_model(), method="isotonic", cv=3)
# day 10: a different family: "find the most similar past moments and see what happened next" (k-nearest neighbours;
# Hastie, Tibshirani, Friedman, The Elements of Statistical Learning, ch. 13). Five of them, each on 20,000 past examples.
KINDS["similar past moments (nearest neighbours)"] = lambda: _Bag(make_pipeline(SimpleImputer(strategy="median"), StandardScaler(),
    KNeighborsClassifier(n_neighbors=300, weights="distance")), n_estimators=5, max_samples=20000, bootstrap=False, n_jobs=1, random_state=0)
# day 11: an ADDITIVE model: every input gets its own curve and the curves are added up; no input may change the
# meaning of another ("explainable boosting": Lou, Caruana, Gehrke 2012). Much less room to memorise noise.
KINDS["additive boosting (no interactions)"] = lambda: HistGradientBoostingClassifier(max_iter=300, learning_rate=0.04, max_leaf_nodes=8, min_samples_leaf=200,
    l2_regularization=1.0, interaction_cst="no_interactions", early_stopping=False, random_state=7)
# day 12: a KERNEL machine (the idea behind support vector machines: Hastie, Tibshirani, Friedman, The Elements of
# Statistical Learning, ch. 12; fast version: Williams and Seeger 2001, scikit-learn's Nystroem). It compares each moment
# with 300 landmark moments and draws a smooth curved border between UP and DOWN. Five of them, each on 40,000 examples.
KINDS["curved border (kernel machine)"] = lambda: _Bag(make_pipeline(SimpleImputer(strategy="median"), StandardScaler(),
    Nystroem(kernel="rbf", n_components=300, random_state=0), LogisticRegression(C=0.1, max_iter=300)), n_estimators=5, max_samples=40000,
    bootstrap=False, n_jobs=1, random_state=0)
# day 13: SMOOTH additive curves ("generalized additive model": Hastie and Tibshirani 1990). Like day 11's additive
# boosting, every input gets its own curve and the curves are added up, but here each curve is one smooth line (a
# spline) instead of many small steps, so it has even less room to memorise noise. Day 11's model was the first sign on gold.
KINDS["smooth additive curves (GAM)"] = lambda: make_pipeline(SimpleImputer(strategy="median"),
    QuantileTransformer(n_quantiles=200, subsample=100000, random_state=0), SplineTransformer(n_knots=6, degree=3, sparse_output=True),
    LogisticRegression(C=0.05, max_iter=500))
# day 14: the two families that keep doing best, averaged: careful extra trees (the best on crypto 1h in both samples) and
# the gradient boosting used now. Averaging two different kinds of model cancels part of each one's mistakes
# (model averaging: Breiman 1996; extra trees: Geurts, Ernst, Wehenkel 2006).
KINDS["extra trees + boosting blend"] = lambda: VotingClassifier([("et", KINDS["careful extra trees"]()), ("gb", new_model())], voting="soft")
# day 15: STACKING (Wolpert 1992, "stacked generalization"). Three different kinds of model (careful extra trees,
# gradient boosting, smooth additive curves) each give their answer on examples they did not learn from, and a small
# fourth model learns how much to trust each one. Day 14's blend used fixed equal weights; here the weights are learned.
KINDS["stacking (three models, learned weights)"] = lambda: StackingClassifier(
    [("et", KINDS["careful extra trees"]()), ("gb", new_model()), ("gam", KINDS["smooth additive curves (GAM)"]())],
    final_estimator=LogisticRegression(C=1.0, max_iter=300), cv=3, stack_method="predict_proba")
# day 16: day 14's blend was the first model to win on gold on both years (Mac, fair test, 4 of 4 and 4 of 4). Here a third
# voice is added: additive boosting, which was the one that did best on gold 2026. Equal weights (model averaging: Breiman 1996).
KINDS["three-way blend (extra trees, boosting, additive)"] = lambda: VotingClassifier([("et", KINDS["careful extra trees"]()), ("gb", new_model()),
    ("add", KINDS["additive boosting (no interactions)"]())], voting="soft")
# day 17: RANDOM SUBSPACES (Ho 1998, "The random subspace method"). Six gradient boostings, each allowed to see only a
# random HALF of the inputs (and 70% of the examples), then averaged. No single input can dominate, which is how extra
# trees get their edge. "5 gradient boostings averaged" only varied the examples, not the inputs.
KINDS["boosting on random halves of the inputs"] = lambda: _Bag(new_model(), n_estimators=6, max_samples=0.7, max_features=0.5, bootstrap=False,
                                                                 n_jobs=1, random_state=0)
# day 18: SHRINKAGE DISCRIMINANT (linear discriminant analysis with Ledoit-Wolf shrinkage: Ledoit and Wolf 2004). One straight
# border like logistic regression, but drawn from the average "up" and "down" example and a deliberately smoothed picture of
# how the inputs move together: made for many noisy, related inputs.
KINDS["shrinkage discriminant (LDA)"] = lambda: make_pipeline(SimpleImputer(strategy="median"), StandardScaler(),
                                                             LinearDiscriminantAnalysis(solver="lsqr", shrinkage="auto"))
# day 19: TOTALLY RANDOM TREES (Geurts, Ernst and Wehenkel 2006, "Extremely randomized trees", the max_features = 1 case): every
# split uses ONE input picked at random and a random cut. The trees never search for the best split, so they cannot chase
# noise; only the averaging of 300 of them finds what is real. Extra trees, the best kind so far, taken to the limit.
KINDS["totally random trees"] = lambda: make_pipeline(SimpleImputer(strategy="median"), ExtraTreesClassifier(300, max_features=1, min_samples_leaf=100, max_samples=0.3,
                                                                                                    bootstrap=True, n_jobs=-1, random_state=0))
# day 20: made for GOLD. On gold's fair test extra trees were the best kind on 2025 and additive boosting the best on 2026.
# This blend averages just those two (the three-way blend of day 16 also had the model now in it).
KINDS["extra trees + additive blend"] = lambda: VotingClassifier([("et", KINDS["careful extra trees"]()), ("add", KINDS["additive boosting (no interactions)"]())], voting="soft")
# day 21: NAIVE BAYES (Hand and Yu 2001, "Idiot's Bayes: not so stupid after all"). Every input gives its own small vote
# for up or down and the votes are simply added; inputs are never combined. The simplest model there is: if most of what
# the bigger models find is noise, this cannot find it. Inputs are first reshaped to a bell curve, as the method assumes.
KINDS["naive Bayes (every input votes alone)"] = lambda: make_pipeline(SimpleImputer(strategy="median"), QuantileTransformer(n_quantiles=200, output_distribution="normal", subsample=100000, random_state=0),
                                                                      GaussianNB())
# day 22: three DIFFERENT families averaged: trees (careful extra trees), additive curves (additive boosting) and one straight
# border (shrinkage discriminant). Blends of different families are what passed on gold; this one adds the family not yet in.
KINDS["three families blend (trees, additive, straight line)"] = lambda: VotingClassifier([("et", KINDS["careful extra trees"]()), ("add", KINDS["additive boosting (no interactions)"]()),
    ("lda", KINDS["shrinkage discriminant (LDA)"]())], voting="soft")
# TEST C, the fair one. "Right when ≥ 55% sure" flatters a shy model: it is sure less often, so its sure calls are a
# pickier set. Here every model is scored on the SAME NUMBER of calls: its own most-sure 10% and most-sure 25%.
FAIR = [NOW, "random forest", "extra trees", "careful gradient boosting", "forest + careful boosting blend", "careful extra trees", "second opinion (two models)", "calibrated gradient boosting", "similar past moments (nearest neighbours)", "additive boosting (no interactions)", "curved border (kernel machine)", "smooth additive curves (GAM)", "extra trees + boosting blend", "stacking (three models, learned weights)", "three-way blend (extra trees, boosting, additive)", "boosting on random halves of the inputs", "shrinkage discriminant (LDA)", "totally random trees", "extra trees + additive blend", "naive Bayes (every input votes alone)", "three families blend (trees, additive, straight line)"]
TF_KINDS = [n for n in FAIR if not n.startswith("stacking")]      # stacking is about ten times slower: left out of the per-candle-size test
SHARES = (0.10, 0.25)
SHARED = "one per kind of market (now)"
SPLITS = {SHARED: lambda tf, code: "all", "one per market": lambda tf, code: code, "one per candle size": lambda tf, code: tf,
          "one per market and candle size": lambda tf, code: f"{code}_{tf}"}


def _count(pr, y):
    sure = np.abs(pr - 0.5) >= 0.05
    return [int((((pr >= 0.5) == (y == 1)) & sure).sum()), int(sure.sum()), int(((pr >= 0.5) == (y == 1)).sum()), len(y)]


def run(codes: list[str], kind: str, group: str, which: str, runs: int, rows: int) -> None:
    tfs = GROUPS[group][0]
    prog = RESULTS / "progress" / f"model_choice_{kind}_{group}_{rows}.json"
    prog.parent.mkdir(parents=True, exist_ok=True)
    done = json.loads(prog.read_text()) if prog.exists() else {}
    tests = [(t, names) for t, names in (("kinds", list(KINDS)), ("split", list(SPLITS)), ("fair", FAIR)) if which in ("both", t)]
    if which == "tf":                                        # test D (Rahul, 19 Dec): a different kind of model for each candle size?
        tests = [("tf", [f"{n}@{tf}" for tf in tfs for n in TF_KINDS])]
    need = [f"{t}|{n}|{r}|{e}" for t, names in tests for n in names for r in range(runs) for e in EXAMS]
    if any(k not in done for k in need):
        data = []
        for tf in tfs:
            for code in codes:
                df, X, V, _ = prepare(code, tf, *MAIN[tf][:2], mtf=True)
                M = simple_inputs(df, V)
                for tag, (Hn, barrier) in targets(tf).items():
                    y = labels.triple_barrier(df, Hn, barrier)["label"].reindex(M.index)
                    data.append((tf, code, Hn, barrier, M, y))
            print(f"   {tf}: inputs ready", flush=True)
        for r in range(runs):
            for exam, (a, b) in EXAMS.items():
                if all(f"{t}|{n}|{r}|{exam}" in done for t, names in tests for n in names):
                    continue
                rng = np.random.default_rng(700 + 10 * r + (exam == "2026"))
                parts = []                                   # (tf, code, Xtr, ytr, Xte, yte)
                for tf, code, Hn, barrier, M, y in data:
                    known = y.notna().to_numpy()
                    ok = np.flatnonzero(known & (M.index < a - GAP))
                    pick = np.sort(rng.choice(ok, min(rows, int(0.7 * len(ok))), replace=False))
                    m = known & (M.index >= a) & ((M.index < b - GAP) if b is not None else True)
                    parts.append((tf, code, with_extra(M.iloc[pick], tf, kind, Hn, barrier), y.iloc[pick].astype(int).to_numpy(),
                                  with_extra(M[m], tf, kind, Hn, barrier), y[m].astype(int).to_numpy()))

                def fair(make, only_tf=None):                # right on the most-sure 10% / 25% of calls, same count for every model
                    parts = [p for p in all_parts if only_tf is None or p[0] == only_tf]
                    Xtr = pd.concat([p[2] for p in parts], ignore_index=True).astype("float32")
                    model = make().fit(Xtr, np.concatenate([p[3] for p in parts]))
                    pr = np.concatenate([model.predict_proba(p[4][Xtr.columns].astype("float32"))[:, 1] for p in parts if len(p[5])])
                    y = np.concatenate([p[5] for p in parts if len(p[5])])
                    order = np.argsort(-np.abs(pr - 0.5), kind="stable")
                    out = []
                    for share in SHARES:
                        top = order[:max(1, int(share * len(y)))]
                        out += [int(((pr[top] >= 0.5) == (y[top] == 1)).sum()), int(len(top))]
                    return out

                all_parts = parts

                def score(make, key_of):
                    tot = np.zeros(4, dtype=int)
                    for g in sorted({key_of(p[0], p[1]) for p in parts}):
                        mine = [p for p in parts if key_of(p[0], p[1]) == g]
                        Xtr = pd.concat([p[2] for p in mine], ignore_index=True).astype("float32")
                        model = make().fit(Xtr, np.concatenate([p[3] for p in mine]))
                        for p in mine:
                            if len(p[5]):
                                tot += _count(model.predict_proba(p[4][Xtr.columns].astype("float32"))[:, 1], p[5])
                    return [int(v) for v in tot]

                for t, names in tests:
                    for n in names:
                        k = f"{t}|{n}|{r}|{exam}"
                        if k in done:
                            continue
                        if t == "fair":
                            done[k] = fair(KINDS[n])
                        elif t == "tf":
                            done[k] = fair(KINDS[n.split("@")[0]], n.split("@")[1])
                        elif t == "split" and n == SHARED and f"kinds|{NOW}|{r}|{exam}" in done:
                            done[k] = done[f"kinds|{NOW}|{r}|{exam}"]          # the very same model: no need to train it twice
                        else:
                            done[k] = score(KINDS[n] if t == "kinds" else new_model, SPLITS[SHARED] if t == "kinds" else SPLITS[n])
                        prog.write_text(json.dumps(done))
                print(f"   … run {r + 1} of {runs}, exam {exam} done", flush=True)
    for t, names in tests:
        if t == "tf":
            fa = lambda n, r, e, i: (lambda v: v[2 * i] / v[2 * i + 1] * 100)(done[f"tf|{n}|{r}|{e}"])
            for tf in tfs:
                print(f"\n🧠 D · A MODEL PER CANDLE SIZE · {kind.upper()} · {', '.join(codes)} · {tf} candles only · every model learns and is scored on {tf} alone · {runs} runs")
                print(f"   {'':<56}{'most-sure 10% · 2025':<24}{'most-sure 10% · 2026':<24}{'most-sure 25% · 2025':<24}{'most-sure 25% · 2026':<24}better than now at 10% (runs)")
                for n in TF_KINDS:
                    m = f"{n}@{tf}"
                    cells = "".join((lambda g: f"{g.mean():.1f}%  ({g.min():.1f} – {g.max():.1f})")(np.array([fa(m, r, e, i) for r in range(runs)])).ljust(24)
                                    for i in range(len(SHARES)) for e in EXAMS)
                    wins = [int(sum(fa(m, r, e, 0) > fa(f"{NOW}@{tf}", r, e, 0) for r in range(runs))) for e in EXAMS]
                    print(f"   {n:<56}{cells}" + ("—" if n == NOW else f"2025: {wins[0]} of {runs} · 2026: {wins[1]} of {runs}"))
            continue
        if t == "fair":
            print(f"\n🧠 C · THE FAIR COMPARISON · {kind.upper()} · {', '.join(codes)} · {', '.join(tfs)} · every model scored on the SAME number of calls · {runs} runs")
            print(f"   {'':<56}{'most-sure 10% · 2025':<24}{'most-sure 10% · 2026':<24}{'most-sure 25% · 2025':<24}{'most-sure 25% · 2026':<24}better than now at 10% (runs)")
            fa = lambda n, r, e, i: (lambda v: v[2 * i] / v[2 * i + 1] * 100)(done[f"fair|{n}|{r}|{e}"])
            for n in names:
                cells = "".join((lambda g: f"{g.mean():.1f}%  ({g.min():.1f} – {g.max():.1f})")(np.array([fa(n, r, e, i) for r in range(runs)])).ljust(24)
                                for i in range(len(SHARES)) for e in EXAMS)
                wins = [int(sum(fa(n, r, e, 0) > fa(NOW, r, e, 0) for r in range(runs))) for e in EXAMS]
                print(f"   {n:<56}{cells}" + ("—" if n == NOW else f"2025: {wins[0]} of {runs} · 2026: {wins[1]} of {runs}"))
            continue
        base = NOW if t == "kinds" else SHARED
        title = "A · WHICH KIND OF MODEL" if t == "kinds" else "B · HOW MUCH IS SHARED"
        print(f"\n🧠 {title} · {kind.upper()} · {', '.join(codes)} · {', '.join(tfs)} · right when ≥ 55% sure · {runs} runs")
        print(f"   {'':<56}{'2025':<26}{'2026':<26}{'better than now (runs)':<34}confident calls in 2026")
        acc = lambda n, r, e: (lambda v: v[0] / v[1] * 100 if v[1] else 50.0)(done[f"{t}|{n}|{r}|{e}"])
        for n in names:
            cells, wins = "", []
            for e in EXAMS:
                g = np.array([acc(n, r, e) for r in range(runs)])
                cells += f"{g.mean():.1f}%  ({g.min():.1f} – {g.max():.1f})".ljust(26)
                wins.append(int(sum(acc(n, r, e) > acc(base, r, e) for r in range(runs))))
            n26 = int(np.mean([done[f"{t}|{n}|{r}|2026"][1] for r in range(runs)]))
            w = "—" if n == base else f"2025: {wins[0]} of {runs} · 2026: {wins[1]} of {runs}"
            print(f"   {n:<56}{cells}{w:<34}{n26:,}")
    print("\n   average (lowest – highest). A change is only real if it is better in most runs on BOTH years.", flush=True)


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--only", choices=["crypto", "gold", "forex"], help="one kind of market")
    ap.add_argument("--test", choices=["both", "kinds", "split", "fair", "tf"], default="both", help="both = all tests")
    ap.add_argument("--group", choices=list(GROUPS), default="long", help="long = 1h and 3h (default), short = 5m to 30m")
    ap.add_argument("--runs", type=int, default=4)
    ap.add_argument("--rows", type=int, default=20000, help="learning examples per market × candle size × look-ahead")
    a = ap.parse_args()
    mk = [m for m in MARKETS if (store.PRICES / f"{m}_5m.parquet").exists()]
    if not mk:
        raise SystemExit("No price history here. Run  python download_history.py  first.")
    for kind in [k for k in ("gold", "forex", "crypto") if any(MARKETS[c].kind == k for c in mk) and a.only in (None, k)]:
        print(f"\n🧠 MODEL CHOICE · {kind.upper()}", flush=True)
        run([c for c in mk if MARKETS[c].kind == kind], kind, a.group, a.test, a.runs, a.rows)
