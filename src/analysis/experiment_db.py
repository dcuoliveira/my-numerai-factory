"""
One queryable index of every numbered study: what it asked, and where it got to.

    python3 -m src.analysis.experiment_db              # refresh, then print
    python3 -m src.analysis.experiment_db --sql "..."  # ad-hoc query
    python3 -m src.analysis.experiment_db --arms E09   # per-arm detail

Writes results/experiments.db, a SQLite file. That path is under a gitignored
directory ON PURPOSE -- see "what is stored where" below.

------------------------------------------------------------------------------
Why a database when experiments/EXPERIMENTS.md already exists
------------------------------------------------------------------------------

They answer different questions and neither replaces the other.

EXPERIMENTS.md is the durable record: it is tracked, diffable, and holds the
findings a study produced, written by hand once the study is over. It is what
you read in two years.

This is the operational view: which of nine studies is running RIGHT NOW, which
arm of twelve it is on, which arms already have artifacts, what they scored, and
how long each took. Those change by the minute and none of them belongs in a
markdown table that a human has to remember to update.

------------------------------------------------------------------------------
What is stored where, and why status is never stored
------------------------------------------------------------------------------

    STUDIES (this file)   the INTENT: id, title, the idea in a sentence, the
                          runner, which prefixes and model trees it writes.
                          Tracked in git, edited by hand, changes rarely.

    results/experiments.db   everything else, DERIVED on every run from
                          results/metrics/ and the process table. Gitignored,
                          disposable, rebuilt in under a second.

The split is the whole design. A tracker whose status is hand-maintained is
wrong the first time someone forgets to update it, and then it is worse than
nothing because it looks authoritative. So `refresh()` recomputes every status
field from the filesystem before any query runs, and the default command
refreshes first. There is deliberately no "mark this done" verb.

This mirrors what src/live/registry.py already does for the deployed slots: the
.py is the source of truth, the generated json is a cache that may go stale, and
the fix for staleness is to regenerate rather than to edit.
"""

import argparse
import json
import math
import os
import sqlite3
import time

DB_PATH = os.path.join("results", "experiments.db")
METRICS_ROOT = os.path.join("results", "metrics", "crypto")

# --------------------------------------------------------------------------- #
# The intent. One entry per numbered study, added BEFORE it launches.
# --------------------------------------------------------------------------- #
#
# `prefix` is the reference handle from experiments/EXPERIMENTS.md: every
# artifact a study writes starts with it, which is what makes a study
# retrievable in one glob years later. `scout_prefix` is the downsampled
# wiring-check twin -- kept separate because a scout arm moves the split
# boundary and must never be counted as a result.
#
STUDIES = {
    "E181": {
        "title": "Sklearn-initialised Torch MLP hidden states + fixed-effect glmnet ridge",
        "idea": "Seven architectures and seven state-processing/readout variants on allfeat_pp minus tenc plus x29; exact unpenalised asset dummies, fresh nested fits, three seeds, development only.",
        "runner": "experiments/e181_mlp_hidden_ridge.py",
        "prefix": "e181_", "scout_prefix": None,
        "models": ["ridge_glmnet"], "expected_arms": 49,
    },
    "E173": {
        "title": "Matched spot volume surprise, breadth and liquidity ablation",
        "idea": "Fixed raw22 baseline, A0-A5, nine/four venues common coverage and separate Yahoo liquidity; chronological paired Numerai CORR and Spearman.",
        "runner": "experiments/e173_spot_volume_comparison.py",
        "prefix": "e173_", "scout_prefix": None,
        "models": ["ridge", "lgb_ktz", "mlp_ktz"], "expected_arms": 15,
    },
    "E01": {
        "title": "LightGBM feature blocks on the 60-day target",
        "idea": "Does any feature block beat raw when the label is the 60-day "
                "return instead of the 20-day one? Same 23 arms, same pinned "
                "booster, same cadence -- the label is the only thing varying.",
        "runner": "experiments/e01_blocks60_lgb_reg_crypto.sh",
        "prefix": "e01_", "scout_prefix": None,
        "models": ["lgb"], "expected_arms": 23,
    },
    "E02": {
        "title": "Group blend vs group concat, on LightGBM",
        "idea": "The ridge group-blend study re-asked of a model class whose "
                "answer should differ: fit each feature group as its own model "
                "and rank-average, or fit one model on the union?",
        "runner": "experiments/e02_group_blends_lgb_reg_crypto.sh",
        "prefix": "e02_", "scout_prefix": None,
        "models": ["lgb"], "expected_arms": 12,
    },
    "E03": {
        "title": "Group blend vs concat at leaf 50, with the one-hot block",
        "idea": "E02 again at a leaf size small enough that LightGBM can "
                "actually split on a one-hot column -- at leaf 313 it discards "
                "all 740 before training.",
        "runner": "experiments/e03_group_blends_onehot_lgb_reg_crypto.sh",
        "prefix": "e03_", "scout_prefix": None,
        "models": ["lgb"], "expected_arms": 12,
    },
    "E04": {
        "title": "Autoencoder codes as extra features, on LightGBM",
        "idea": "Do 8 bottleneck autoencoder codes add anything to the raw 22? "
                "One model, one thing varying -- the extra columns.",
        "runner": "experiments/e04_autoencoder_lgb_reg_crypto.sh",
        "prefix": "e04_", "scout_prefix": None,
        "models": ["lgb"], "expected_arms": 3,
    },
    "E05": {
        "title": "Cumulative feature lags, all 22 features",
        "idea": "Raw 22 plus every lag 1..p of all of them. A tree can split on "
                "both columns directly, so if lags help a booster it is for more "
                "history to condition on, not the representational fix ridge got.",
        "runner": "experiments/e05_cumlags_lgb_reg_crypto.sh",
        "prefix": "e05_", "scout_prefix": None,
        "models": ["lgb"], "expected_arms": 11,
    },
    "E06": {
        "title": "Cumulative lags, volatility group only",
        "idea": "E05 narrowed to the volatility group and its lags, to separate "
                "'lags help' from 'more columns help'. Same runner, SCOPE=volatility.",
        "runner": "experiments/e05_cumlags_lgb_reg_crypto.sh",
        "prefix": "e06_", "scout_prefix": None,
        "models": ["lgb"], "expected_arms": 11,
    },
    "E07": {
        "title": "A feedforward net against the deployed ridge, both tasks",
        "idea": "First non-linear, non-tree function class on the board. sklearn "
                "MLP on raw 22 at the CURUPIRA cadence, as regression against "
                "CURUPIRA_02's backtest run and as classification against its "
                "clf twin. The estimator is the only thing varying.",
        "runner": "experiments/e07_mlp_crypto.sh",
        "prefix": "e07_", "scout_prefix": "e07scout_",
        "models": ["mlp"], "expected_arms": 2,
    },
    "E08": {
        "title": "The MLP on the four one-hot datasets the book runs on",
        "idea": "Can an MLP use the 740 one-hot ticker dummies? Ridge cannot "
                "form a per-ticker interaction from them and LightGBM discards "
                "them outright -- fe_lgb_reg_onehot came back BYTE-IDENTICAL to "
                "raw -- but a dense first layer over a one-hot IS an embedding "
                "lookup. Scoped down from 12 datasets to 4 because E15 covered "
                "the rest; these are the last of the 9 the submitted book trains "
                "on. Was blocked on a scaler bug that sent rare dummies to "
                "z = 197; ScaleContinuousOnly fixed it (197.48 -> 2.29).",
        "runner": "experiments/e08_mlp_onehot_crypto.sh",
        "prefix": "e08_", "scout_prefix": "e08scout_",
        "models": ["mlp", "torch_mlp"], "expected_arms": 8,
    },
    "E09": {
        "title": "Does a torch MLP reproduce the sklearn one?",
        "idea": "Same architecture, same grid, same folds, different framework. "
                "A NULL is the success condition -- the two already agree at unit "
                "level, so this asks whether that survives the walk-forward.",
        "runner": "experiments/e09_torch_mlp_crypto.sh",
        "prefix": "e09_", "scout_prefix": "e09scout_",
        "models": ["mlp", "torch_mlp"], "expected_arms": 2,
    },
    "E10": {
        "title": "Walk-forward stacking: a fitted meta-learner over member predictions",
        "idea": "Every blend on the board is a FIXED rank average. This asks "
                "whether a meta-learner fitted on the members' out-of-sample "
                "predictions does better -- ridge for a signed linear combiner, "
                "MLP for a non-linear one, over single-class and multi-class "
                "member sets, against 1/N and constrained NNLS on the same "
                "members and the same dates. Each meta is tuned under BOTH inner "
                "CVs -- the book's purged chronological split and Wolpert's "
                "original shuffled k-fold (`_kf` arms) -- to price the purge.",
        "runner": "experiments/e10_stack_crypto.sh",
        "prefix": "e10_", "scout_prefix": "e10scout_",
        # 4 base + 3 sets x (2 metas x 2 inner-CVs + 2 controls) = 4 + 18. Only
        # the within-class sets (stackR, stackM) are run so far; stackX and the
        # kfold arms on stackX remain unrun, so the derived count sits below this.
        "models": ["ridge", "mlp"], "expected_arms": 22,
    },
    "E23": {
        "title": "Cross-class 1/N blends: does diversity buy what fitting could not?",
        "idea": "E10 showed a FITTED meta beats nothing when members are 0.86 "
                "correlated. The tabular book is one block (ridge/mlp/lgb/glmnet "
                "0.72-0.92); the torch LSTM is the only orthogonal thing on the "
                "board (0.35-0.41). So this asks the cheap question first: with "
                "NO fitting at all, how much does a plain 1/N rank average gain "
                "from adding a decorrelated member? Controls WITHOUT the LSTM "
                "isolate diversity from mere member count.",
        "runner": "experiments/e23_diverse_blend_crypto.sh",
        "prefix": "e23_", "scout_prefix": None,
        "models": ["ridge_glmnet"], "expected_arms": 4,
    },
    "E25": {
        "title": "Weighted and selection combiners over a diverse pool",
        "idea": "E10: fitting beats nothing when members are homogeneous. E23: a "
                "fixed 1/N cannot exploit a weak-but-orthogonal member because it "
                "cannot downweight anything. This is the untested cell -- eight "
                "walk-forward weighting/selection schemes over the SAME pool E23 "
                "blended, each against E23's 1/N on the identical members and "
                "dates. A tabular-only pool repeats every scheme without the "
                "orthogonal member, so a gain can be attributed to handling it.",
        "runner": "experiments/e25_weighted_combiners_crypto.sh",
        "prefix": "e25_", "scout_prefix": None,
        "models": ["ridge_glmnet"], "expected_arms": 16,
    },
    "E11": {
        "title": "Does a learned ticker embedding earn its place in the MLP?",
        "idea": "Two torch MLP arms on raw 22 differing only in whether the "
                "network sees which symbol a row is. The embedding is built the "
                "way prediction/nn/model.py builds the LSTM's -- one row per "
                "training symbol plus a zeroed padding row for unseen codes -- "
                "so the two models cannot disagree about what a symbol embedding "
                "is. Priors are against: 36% of a block's 460 symbols have under "
                "60 rows, and at embed_dim 32 the table is 4x the dense stack.",
        "runner": "experiments/e11_symbol_embedding_crypto.sh",
        "prefix": "e11_", "scout_prefix": "e11scout_",
        "models": ["torch_mlp", "torch_mlp_emb"], "expected_arms": 2,
    },
    "E12": {
        "title": "How wide should the ticker embedding be?",
        "idea": "Six torch MLP arms on raw 22 differing only in embedding width "
                "-- none, 4, 8, 16, 32, 64 -- each PINNED with --model-options "
                "while alpha, architecture, learning rate and batch size are "
                "still searched. E11 put the width in the grid and let one "
                "search pick; this asks it as six models, which gives a curve, "
                "five paired deltas and an answer to whether it degrades "
                "gracefully. The control has no embedding module at all, not a "
                "zero-width one.",
        "runner": "experiments/e12_embed_dim_crypto.sh",
        "prefix": "e12_", "scout_prefix": "e12scout_",
        "models": ["torch_mlp", "torch_mlp_emb"], "expected_arms": 6,
    },
    "E13": {
        "title": "Do autoregressive and distributed lags help the MLP?",
        "idea": "Four arms on one PINNED MLP -- the config e07_mlpreg_raw "
                "actually chose -- differing only in columns: contemporaneous "
                "only, + lags of the TARGET (AR), + lags of every FEATURE (DL), "
                "+ both (ADL). AR and DL are split so a move in ADL says which "
                "half caused it. A target lag under 20 periods is lookahead "
                "because the label is a 20-day forward return; build_adl refuses "
                "one. DL was already tried on lgb and did not help (E05 best "
                "depth ZERO, E06 t = -2.18..-2.30); the AR half is what is new.",
        "runner": "experiments/e13_adl_mlp_crypto.sh",
        "prefix": "e13_", "scout_prefix": "e13scout_",
        "models": ["mlp"], "expected_arms": 4,
    },
    "E14": {
        "title": "E13's ADL question again, each arm tuned for its own width",
        "idea": "E13 pinned a config chosen on 22 columns and applied it to 91, "
                "so its negative ADL result partly measured 'wrong shape' rather "
                "than 'lags do not help'. Here raw and adl each get a full "
                "50-draw search. Read WITH E13: pinning has no search noise but "
                "handicaps the wide arm, searching removes the handicap but adds "
                "noise E12 measured at 0.024 payout spread. Agreement between "
                "the two designs is worth more than either alone.",
        "runner": "experiments/e14_adl_searched_crypto.sh",
        "prefix": "e14_", "scout_prefix": "e14scout_",
        "models": ["mlp"], "expected_arms": 2,
    },
    "E15": {
        "title": "The MLP feature table -- 7 raw groups + 6 derived blocks, twice",
        "idea": "14 feature sets, each fitted by BOTH sklearn and torch, every "
                "arm fully searched: the 7 groups that partition the raw 22, "
                "plus tenc, spread, interact, fenccausal, rollsel and cumlag3. "
                "Two backends because E09 showed they agree on raw, so a block "
                "moving ONE and not the other is search noise -- a cheaper guard "
                "than any t-statistic against the failure E12 and E14 both hit, "
                "where a |t| > 2 traced to one bad draw. First study run wholly "
                "on the reverted 1e1 alpha grid.",
        "runner": "experiments/e15_mlp_feature_groups_crypto.sh",
        "prefix": "e15_", "scout_prefix": "e15scout_",
        "models": ["mlp", "torch_mlp"], "expected_arms": 28,
    },
    "E16": {
        "title": "Cumulative per-symbol differences on a lag ladder to one year",
        "idea": "Does handing the MLP DIFFERENCES rather than levels help? Six "
                "rungs -- 1 day, 5 week, 22 month, 66 quarter, 132 half-year, "
                "264 year -- each cumulative over those below it, in two "
                "variants: differences alone, and raw 22 plus differences. A "
                "ladder rather than every integer because 264 orders would add "
                "5,808 columns. The target difference is anchored at the "
                "20-period horizon: unanchored it correlates +0.2805 with the "
                "label, anchored -0.0114. Control is e15_mlp_raw, reused.",
        "runner": "experiments/e16_cumdiff_mlp_crypto.sh",
        "prefix": "e16_", "scout_prefix": "e16scout_",
        "models": ["mlp"], "expected_arms": 12,
    },
    # Was E17 until 2026-09-05: the id collided with the MLP hyperparameter-
    # sensitivity study below. Both were keyed "E17" in this dict and both write
    # the e17_ prefix, so the later (mlp) key silently overwrote this one -- this
    # study was absent from the tracker entirely, the exact failure the E30->E36
    # renumber fixed the same day. Renumbered to E37: E34/E35 are reserved for
    # E33's follow-ups and E36 is the renamed FARM grid. This study keeps the
    # e17_ prefix (e17_raw, e17_diff*, e17_lag*, e17_featdiff*, e17_rawdiff*,
    # e17_tgtdiff*); the mlp study narrows to e17_a32_ so study_of() routes
    # e17_a32_* there (longest prefix wins) and every other e17_* here. scan_arms
    # already separated them -- they write different model trees (ridge_glmnet vs
    # mlp) -- but study_of() could not, and now can.
    "E37": {
        "title": "Cumulative per-symbol differences to a year, on ridge_glmnet",
        "idea": "E16's question asked of the linear model, and asked as a BASIS "
                "question rather than a span one. Ladder 1,2,3,5,10,21,63,130,"
                "261 (261 dates = one calendar year here, measured from the "
                "panel at 261.0/yr), cumulative, as its own feature set and "
                "beside the raw 22. The span is already known null -- E05, E06, "
                "E13, E14 -- but span{f_t, f_t - f_t-k} == span{f_t, f_t-k}, so "
                "an unpenalised fit could not tell a difference set from a lag "
                "set and ridge can: ||b||^2 does not commute with a change of "
                "basis, and lag-1 autocorrelation of 0.82-0.99 means the "
                "lagged-level basis hands glmnet near-copies while the "
                "difference basis hands it near-orthogonal residuals. Levels 3, "
                "6 and 9 carry a featdiff/lag pair at identical span and feature "
                "count to isolate exactly that. Coverage is the caveat: an "
                "order-261 difference is real for only 61% of rows. The control "
                "is refitted on the CURRENT snapshot because w6r6_glmnet_reg is "
                "on 1,701 dates against today's 1,714.",
        "runner": "experiments/e17_cumdiff_glmnet_crypto.sh",
        # scout_prefix dropped (was e17scout_): a ridge study needs no scout, and
        # keeping it would re-collide with the mlp study, which owns e17scout_.
        "prefix": "e17_", "scout_prefix": None,
        "models": ["ridge_glmnet"], "expected_arms": 26,
    },
    "E18": {
        "title": "TabNet at library defaults, on every submitted slot's dataset",
        "idea": "First deep-tabular architecture on the board. dreamquark-ai's "
                "pytorch-tabnet, added to prediction/models.py as `tabnet` -- an "
                "attention-based net whose fitted model survives joblib, so it "
                "is deployable through the same refit path as every other MODELS "
                "entry, unlike the LSTM. One arm per DISTINCT training dataset a "
                "submitted slot fits on: raw, tenc, interact, fenccausal, "
                "cumlag3, tenc_onehot, allfeat, onehot_roll, allfeat_pp (9). "
                "Parameters are PINNED to the library defaults (n_d=n_a=8, "
                "n_steps=3, gamma=1.3, lambda_sparse=1e-3, lr=0.02, 100 epochs), "
                "so nothing is searched -- this is a viability probe, not a tuned "
                "model, on a panel that is small and noisy for a net this "
                "expressive. n_splits=2 not 5 because with fixed params the "
                "inner CV only produces an unused score; the per-period result "
                "is byte-identical either way (verified), so 2 halves the "
                "compute for free. No eval_set, to keep the fit leak-free.",
        "runner": "experiments/e18_tabnet_crypto.sh",
        "prefix": "e18_", "scout_prefix": "e18scout_",
        "models": ["tabnet"], "expected_arms": 9,
    },
    "E19": {
        "title": "TabPFN (tabular foundation model) at defaults, per submitted dataset",
        "idea": "E18's question asked of a tabular FOUNDATION model instead of a "
                "trained net. `tabpfn` (Prior-Labs TabPFN v2 regressor, added to "
                "prediction/models.py) solves each dataset by IN-CONTEXT learning "
                "-- no per-dataset training, no search, one forward pass -- so it "
                "is the cheapest arm to add and, on CPU, the most expensive to "
                "run: cost is O(context x query), so it wants a GPU. Each 39k-row "
                "block is subsampled to a few thousand context rows (a real "
                "fidelity/cost tradeoff, recorded in config), and the weights are "
                "the ungated v2 checkpoint vendored at models/tabpfn/ because the "
                "package's default download is gated + this box has no egress. "
                "Same 9 datasets as E18; the 5 narrow are the default set, the 4 "
                "wide (763-812 feat) exceed TabPFN's ~500-feature range and need "
                "feature reduction. Compare each arm to the deployed slot on the "
                "same dataset, paired Newey-West, as E18 does.",
        "runner": "experiments/e19_tabpfn_crypto.sh",
        "prefix": "e19_", "scout_prefix": "e19scout_",
        "models": ["tabpfn"], "expected_arms": 9,
    },
    "E20": {
        "title": "Exponential recency weighting on every submitted model's dataset",
        "idea": "Every fit in this project weights its training rows equally "
                "inside a rolling 130-date window -- a rectangular kernel with a "
                "hard edge. If the feature/target relationship drifts, recent "
                "dates should count for more, and GeneralisedRidge is the only "
                "estimator here that can express it, because W is one of its "
                "three free objects. Two arms per dataset -- uniform against "
                "w_scheme=exp_decay with half_life searched in DATES over "
                "32,45,65,90,130 -- structure pinned to identity and the same "
                "60-point alpha grid both sides, so W is the only difference. "
                "Nine datasets, being exactly the datasets behind the ten "
                "single-model slots; the other ten slots are blends of these, so "
                "a weighting that helps propagates for free. Floored at 32 dates "
                "because a 130-date block at a 21-date half-life keeps 59 "
                "effective dates, about 2.9 effective independent windows against "
                "6.5 uniform. Read a null as evidence about WEIGHTING, not "
                "staleness: refit-every is held at 130, and weighting the end of "
                "a block sharpens the fit for the START of the next one, which "
                "then goes stale for 130 more days. Numbered E20 because a "
                "concurrent session holds E18 (TabNet) and E19 (TabPFN).",
        "runner": "experiments/e20_expdecay_genridge_crypto.sh",
        "prefix": "e20_", "scout_prefix": "e20scout_",
        "models": ["gen_ridge"], "expected_arms": 18,
    },
    "E21": {
        "title": "Cluster regularisation on allfeat_pp -- shrink some blocks harder than others",
        "idea": "Every linear slot shrinks all 812 allfeat_pp columns with ONE "
                "alpha, and the repo already blames that: cumlagged_features "
                "states the mechanism as 'one alpha across the whole design "
                "matrix, so each added block raises the shrinkage every existing "
                "column receives', and CURUPIRA_04 on these 812 scores below the "
                "raw 22. GeneralisedRidge can give Delta's diagonal a per-block "
                "multiplier, so this tests three DIFFERENT mechanisms, not three "
                "doses of one. (a) level up: penalise a derived block harder than "
                "raw -- interactions 10x/100x, the 740 ticker dummies 10x/100x, "
                "all non-raw 10x. (b) level DOWN, which changes the alpha -> inf "
                "LIMIT: with raw nearly free the penalised blocks vanish and the "
                "model converges to the fit on raw alone rather than to a "
                "constant -- measured on a real block, flat ridge's prediction sd "
                "falls 1.03e-2 -> 1.64e-6 over alpha 1e2..1e6 while raw:p1e-6 "
                "plateaus at 3.3e-2. (c) dispersion not level: fuse within "
                "clusters, which is separately identified because rho never "
                "touches the group-mean direction. The blocks partition exactly: "
                "raw 22, spread 11, interact 14, rollsel 24, tenc 1, onehot 740.",
        "runner": "experiments/e21_cluster_reg_crypto.sh",
        "prefix": "e21_", "scout_prefix": "e21scout_",
        "models": ["gen_ridge"], "expected_arms": 11,
    },
    "E22": {
        "title": "The one-hot block: the penalty, the key (symbol vs ucid), the granularity",
        "idea": "E21 found penalising the 740 ticker dummies 10x to be a no-op "
                "(+0.000184, t +0.31, rho 0.998 with the control). This asks the "
                "three questions that leaves open, one change at a time. (1) THE "
                "PENALTY: 10x, one shared alpha, or NOT PENALISED -- an "
                "unpenalised dummy block is a SYMBOL FIXED EFFECTS "
                "specification, which nothing in this project has ever fitted. "
                "(2) THE KEY: the ticker is not a stable identity -- 30 tickers "
                "are reused by different coins (ACT covers three on disjoint "
                "date ranges) and 3 coins were renamed (GRAM->TON), so 12,606 "
                "rows (2.48%) sit on a ticker whose meaning changed. `ucid` is "
                "the stable coin id, shipped in the original dataset, and "
                "NOTHING in src/ had ever referenced it; keying on it gives 750 "
                "columns against 746. (3) THE GRANULARITY: three low/mid/large "
                "market-cap buckets instead of 746 identities, asking whether "
                "the persistence credited to the dummies is really a size "
                "effect. Plus arms where the one-hot REPLACES the raw 22 rather "
                "than joining it. Unpenalised is spelled p1e-6 because a literal "
                "p0 makes the solve singular.",
        "runner": "experiments/e22_onehot_reg_crypto.sh",
        "prefix": "e22_", "scout_prefix": "e22scout_",
        "models": ["gen_ridge"], "expected_arms": 13,
    },
    "E24": {
        "title": "Can TabPFN be pushed past its E19 default? Three Tier-1 levers",
        "idea": "E19 ran TabPFN handicapped (context 4096 ~= 10% of each block, "
                "n_estimators 4). This asks whether three cheap levers close the "
                "gap to the deployed book, each an arm differing from the E19 "
                "regressor baseline in ONE thing: (1) FULL STRENGTH -- context "
                "8192, n_estimators 'auto', memory_saving_mode auto to fit 8 GB; "
                "(2) CLASSIFIER HEAD -- TabPFNClassifier on the 5 target bins "
                "returning E[y|x], same context/estimators so only the head "
                "differs (added as model `tabpfn_clf`); (3) TEMPERATURE -- "
                "softmax_temperature swept {0.5,0.75,1.25} on fenccausal, "
                "full-strength. GPU only (deepfive); runs serialise on one card. "
                "Each arm compared to its E19 baseline and to the deployed slot "
                "on the same dataset, paired NW lag 20. The prize is Win B: a "
                "full-strength TabPFN that wins the neural-member swap "
                "SACI_03+TabPFN > SACI_03+IA_01 and so beats CU_SA_IA_BO_01.",
        "runner": "experiments/e24_tabpfn_tuning_crypto.sh",
        "prefix": "e24_", "scout_prefix": None,
        "models": ["tabpfn", "tabpfn_clf"], "expected_arms": 11,
    },
    "E26": {
        "title": "Sign-constrained GRR on allfeat_pp -- all betas positive, all betas negative",
        "idea": "A sign constraint is the one GRR knob that does not change the "
                "penalty: it leaves the objective alone and shrinks the FEASIBLE "
                "SET, turning the closed form into a box-constrained QP solved "
                "by coordinate descent with optimality judged on the KKT "
                "conditions. Three arms on allfeat_pp -- free, all 812 betas "
                ">= 0, all 812 <= 0 -- each fully searched. Both constraints "
                "BIND, measured before launch: the unconstrained fit is roughly "
                "half each sign at every alpha (206/188 at 0.01, 176/218 at 1, "
                "180/214 at 24.5) and 139-217 of 394 live coordinates sit on a "
                "bound, so neither arm is the no-op that sank an earlier design. "
                "The all-negative arm is NOT the mirror of the positive one: the "
                "objective is not symmetric in b and the intercept is free, so "
                "it keeps the naturally negative loadings and scored +0.3614 "
                "in-sample against +0.3364. Alpha is floored at 1e-2 in EVERY "
                "arm because a constrained solve at the 1e-4 default does not "
                "reach optimality in 2000 sweeps, which would truncate the grid "
                "for the treatments only and confound the comparison. Numbered "
                "E26 because a concurrent session took E23, E24 and E25.",
        "runner": "experiments/e26_sign_constraint_crypto.sh",
        "prefix": "e26_", "scout_prefix": "e26scout_",
        "models": ["gen_ridge"], "expected_arms": 3,
    },
    "E27": {
        "title": "FARM forecast combination vs the simple average",
        "idea": "Replicates Lee & Lee (2025), 'Solving the Forecast Combination "
                "Puzzle', on the book. FARM treats the simple average f_bar as a "
                "common factor and regresses its own error on the members' "
                "idiosyncratic deviations d_i = f_i - f_bar, adding back what is "
                "predictable (FARM1); FARM2/FARM3 first strip r <= 2 PCA / "
                "supervised-PCA factors. It is the one combiner family that does "
                "not merely reweight -- it can move a rank relative to the "
                "average -- so it earns a clean paired test even though E10, E23 "
                "and E25 all found fitted combiners lose to 1/N here. Two pools "
                "of the five named forecasters (most-decorrelated glmnet/lgb/mlp "
                "+ the E26 sign-constrained GRRs; and each family's best-CORR run "
                "+ the same GRRs), 12 arms each: equal (the 1/N baseline every arm "
                "is paired against), farm1/2/3 x {ridge, l2boost, postalasso}, and "
                "the paper's GR and DS reference combiners. The prior is that FARM "
                "cuts the paper's squared-error loss but not numerai_corr, because "
                "minimising MSE compresses the cross-sectional spread the ranking "
                "is paid for -- so it is run as a MEASURED null. See "
                "src/prediction/farm.py; highN (the paper's high-dimensional "
                "regime, ~134 members) is an opt-in POOLS extension.",
        "runner": "experiments/e27_farm_combination_crypto.sh",
        "prefix": "e27_", "scout_prefix": None,
        "models": ["ridge_glmnet"], "expected_arms": 24,
    },
    "E17": {
        "title": "MLP hyperparameter sensitivity (Kalfa-Timmermann-van der Zwan)",
        "idea": "The 'Overhyped?' framework applied to the sklearn MLP: one "
                "pinned walk-forward per cell of a 5x2x4x4 factorial "
                "(architecture x activation x learning rate x alpha, 240 cells), "
                "then the paper's four readings -- marginal distributions, "
                "functional-ANOVA importance (which HPs are worth tuning), good "
                "and bad corner cases (values that fix performance regardless of "
                "the rest), and an lr/alpha prior. Maps the whole HP surface "
                "once so the grid can be set from evidence, not one pinned draw.",
        "runner": "experiments/e17_hyperparam_sensitivity_crypto.sh",
        # Prefix narrowed e17_ -> e17_a32_ so study_of() splits this study from
        # the cumdiff E37 study, which keeps e17_ (see the E37 note above). All
        # 160 arms are e17_a32_<arch>_<act>_lr*_al*; none of E37's runs match it.
        # scout_prefix dropped (was e17scout_): the sensitivity scout left no
        # metrics, and e17scout_ is not under the narrowed e17_a32_ handle.
        "prefix": "e17_a32_", "scout_prefix": None,
        "models": ["mlp"], "expected_arms": 160,  # 5 archs x 2 acts x 4 lr x 4 alpha (tanh dropped in review)
    },
    "E29": {
        "title": "Per-subset from-scratch tuning + FARM over the full pool",
        "idea": "The widest dataset partitions into 7 feature SUBSETS (raw, tenc, "
                "onehot, rollsel, spread, interact, fenccausal), each shipped as "
                "raw + one block. Tune every family (ridge_glmnet, mlp, lgb) "
                "FROM SCRATCH in a pseudo-OOS manner (rolling walk-forward, "
                "train=refit=130, embargo 20, inner 5-fold purged CV, 50-draw "
                "random search, seed 42) on each subset -- but only the 3 cells a "
                "strict config scan found untuned: ridge_glmnet x rollsel, "
                "mlp x onehot, lgb x onehot (the rest already have a search). Add "
                "3 GRR base arms on crypto/v2.0-onehot: all-betas>=0, all<=0, and "
                "onehot-block-unpenalised (p1e-6, symbol fixed effects). Then run "
                "FARM (equal, farm1/2/3 x {ridge,l2boost,postalasso}, gr, ds) over "
                "the best searched run per (family, subset) plus the 3 GRRs = 24 "
                "base models -- a genuine high-dimensional pool, the regime the "
                "Lee-Lee paper targets, against the E27 finding that 1/N wins.",
        "runner": "experiments/e28_subset_tuning_farm_crypto.sh",
        # Runs carry the e28_ prefix and the runner keeps its e28 filename: this
        # study was launched as "E28", but a concurrent session independently took
        # the E28 id for an unrelated mlp_ktz study, so it is filed here as E29 to
        # break the dict-key collision. The counter filters by model tree
        # (this study's ridge_glmnet/mlp/lgb/gen_ridge vs their mlp_ktz), so the
        # shared e28_ prefix does not cross-count. Renaming the live e28_* fits
        # mid-flight would waste the ~12h mlp/onehot search.
        "prefix": "e28_", "scout_prefix": None,
        "models": ["ridge_glmnet", "mlp", "lgb", "gen_ridge"], "expected_arms": 18,
    },
    "E28": {
        "title": "One MLP tune per book dataset, with the E17 priors (mlp_ktz)",
        "idea": "For each of the 9 datasets the deployed book trains on, ONE "
                "from-scratch hyperparameter search of mlp_ktz -- the E17 "
                "sensitivity priors compiled into a grid: a DENSE learning-rate "
                "sweep (the one knob worth tuning), architecture as a coarse "
                "shallow/deep gate (4-5 layers collapse), alpha near-pinned (the "
                "least important axis, whose CV optimum diverges from OOS). Tests "
                "whether an evidence-primed, lr-focused tune matches or beats the "
                "earlier broad-grid MLP with less budget and no alpha wandering.",
        "runner": "experiments/e28_mlp_ktz_tune_crypto.sh",
        "prefix": "e28_", "scout_prefix": "e28scout_",
        "models": ["mlp_ktz"], "expected_arms": 9,
    },
    "E30": {
        "title": "lgb_ktz grid ENSEMBLE per book dataset (fit all, rank-average)",
        "idea": "For each of the 9 datasets the book trains on, fit EVERY cell of "
                "the lgb_ktz good-corner grid (54 = nl{2,4,8} x lr{.001,.003,.01} "
                "x cs{.05,.10,.20} x ne{2k,4k}, L=lr*n_est<=40) as pinned "
                "walk-forwards and rank-average their OOS predictions instead of "
                "letting the search SELECT one -- the lgb member of the E30(lgb) / "
                "E31(mlp) / E32(catboost) grid-ensemble family, paired against the "
                "E29 search-and-pick per dataset. The 54 cells/dataset "
                "(e30_<ds>_nl*) are INTERMEDIATES in the lgb tree: their forecasts "
                "are reclaimed the moment the ensemble is built, and their cell "
                "metrics json after the report has read per_period for the oracle "
                "-- so the 9 counted arms are the deployable rank-average "
                "ensembles e30_<ds>_ens, not the 495 raw cells. Finding: "
                "indistinguishable from E29 -- no dataset clears |t|>=2; ENS edges "
                "the pick on level on the 5 richer feature sets, loses on the 4 "
                "leaner, always inside noise and always below the oracle best "
                "cell. fenccausal has the steadiest curve (top sharpe, lowest dd).",
        "runner": "experiments/e30_ktz_gridensemble_lgb_reg_crypto.sh",
        "prefix": "e30_", "scout_prefix": None,
        "models": ["lgb"], "expected_arms": 9,
    },
    # Was E30 until 2026-09-05: the id collided with the lgb grid-ensemble above
    # (documented E30 in EXPERIMENTS.md and cross-referenced as "E30 (lgb)" by
    # E31/E32). Renumbered to E36 -- NOT E34/E35, which E33's writeup reserves for
    # the coming mlp tune/ensemble. Prefix narrowed e30_ -> e30_farm_ so study_of()
    # routes e30_farm_* here (longest prefix wins) and every other e30_* to E30.
    "E36": {
        "title": "FARM over the full (model x feature-group) grid",
        "idea": "The (model x feature-group) singles grid is already ~complete: "
                "every one of the 7 semantic raw-groups and the derived blocks "
                "(tenc/spread/interact/fenccausal/rollsel) has a from-scratch "
                "search for all three families (grp_* studies, E14 lgb, E15 mlp, "
                "E29 glmnet-rollsel). What was missing is a FARM combination over "
                "that FULL grid -- E29's FARM used only the 7 TOP-LEVEL blocks, "
                "never the 7 raw-groups. This runs FARM (equal, farm1/2/3 x "
                "{ridge,l2boost,postalasso}, gr, ds) over the best searched run "
                "per (family x 12 non-onehot feature-groups) = 36 base models "
                "plus the 3 E29 GRR arms = 39, reusing the existing tuned runs. "
                "Onehot is excluded (its expensive pairs were scoped out; its "
                "singles live in E29). Tests whether a 39-member high-dimensional "
                "pool -- the paper's regime -- lets any fitted combiner beat 1/N.",
        "runner": "experiments/e30_gridfarm_crypto.sh",
        "prefix": "e30_farm_", "scout_prefix": None,
        "models": ["ridge_glmnet"], "expected_arms": 12,
    },
    "E33": {
        "title": "MLP sensitivity v2 -- width + alpha opened, on 3 datasets",
        "idea": "E17's Kalfa-Timmermann-van der Zwan sweep re-run with the two "
                "axes IA_01 proved matter now OPENED: the first hidden layer is "
                "unfrozen (width 32/64/128/256) and alpha reaches 100 (E17 stopped "
                "at 0.1). IA_01 -- the best MLP slot, an sklearn mlp on fenccausal "
                "-- selects width 64-128 and alpha 8-10, both OUTSIDE E17's grid, "
                "so E17 could not have found it. 12 arch x 2 act x 4 lr x 6 alpha "
                "= 576 cells on each of raw(22)/fenccausal(44)/tenc_onehot(763) = "
                "1728 pinned walk-forwards, analysed PER DATASET (different scales) "
                "for new priors that feed the E34 tune and E35 ensemble.",
        "runner": "experiments/e33_hyperparam_sensitivity_v2_crypto.sh",
        "prefix": "e33_", "scout_prefix": "e33scout_",
        # Findings written; the 1,728 cells were always intermediates for the
        # E34 priors and the E35 ensemble, never an ensembling pool of their
        # own (E46 says so explicitly). per_period + metrics + hyperparams keep
        # the study fully reportable at 79 MB.
        "forecasts": "reclaim",
        "models": ["mlp"], "expected_arms": 1728,
    },
    "E31": {
        "title": "mlp_ktz grid ENSEMBLE per book dataset (fit all, rank-average)",
        "idea": "For each of the 9 datasets the book trains on, fit EVERY cell "
                "of the mlp_ktz grid (120 = the E17 priors: 20 lr x 3 arch x 2 "
                "alpha x identity) and rank-average their OOS predictions instead "
                "of letting inner CV SELECT one. E28 showed a single searched "
                "mlp_ktz loses to the book, whose strength is blending; this "
                "asks whether ensembling a model's own hyperparameter grid -- the "
                "same rank-average operator the deployed CURUPIRA_SACI/CU_SA "
                "blends use -- recovers the gap. Paired against the E28 pick per "
                "dataset (ensemble vs select, same data/cadence/seed). Runs at "
                "--n-iter 1 --n-splits 2: selection is removed, not searched.",
        "runner": "experiments/e31_mlp_ktz_ensemble_crypto.sh",
        "prefix": "e31_", "scout_prefix": "e31scout_",
        "models": ["mlp_ktz_ens"], "expected_arms": 9,
    },
    "E32": {
        "title": "catboost_ktz grid ENSEMBLE vs SEARCH per book dataset",
        "idea": "The CatBoost member of the E30 (lgb) / E31 (mlp) family: "
                "ensemble the ktz grid instead of searching it. Two arms per "
                "dataset over ONE 12-cell CatBoost KTZ grid (depth{2,4} x "
                "lr{.005,.01,.02} x rsm{.1,.2}; iterations 2000, l2_leaf_reg 10, "
                "min_data_in_leaf 100 pinned -- the E27 booster priors on "
                "CatBoost's names, compact so the ensemble can fit ALL of it): "
                "catboost_ktz_ens fits all 12 cells and rank-averages them (one "
                "deployable CatBoostGridEnsemble, --n-splits 2 so the unused inner "
                "CV costs one fold), against catboost_ktz which SEARCHES the same "
                "12 and keeps the CV-best (--n-iter 12, exhaustive). Both wrappers "
                "read the grid from CatBoostGridEnsemble, so ensemble-of-12 vs "
                "pick-1-of-12 is exact. Headline is the paired ENS - SEL delta "
                "(NW lag 20); each ENS arm is also ranked against its deployed "
                "slot. Prior: averaging buys RISK (sharpe, drawdown) over LEVEL.",
        "runner": "experiments/e32_catboost_ktz_ensemble_crypto.sh",
        "prefix": "e32_", "scout_prefix": "e32scout_",
        # Two model trees, both unique to this study, so the derived arm counter
        # cannot cross-count with any other study regardless of id collisions.
        "models": ["catboost_ktz_ens", "catboost_ktz"], "expected_arms": 18,
    },
    "E34": {
        "title": "One MLP tune per book dataset with the E33 priors (mlp_ktz2)",
        "idea": "E28 redone on the E33 re-sweep priors instead of E17's. The one "
                "change that matters: alpha {1,10} (~100x E17's 0.1 ceiling, the "
                "bug that kept IA_01's region out of the box), activation un-pinned "
                "to {identity,relu} (relu holds the peak), lr low peak 1e-3, width "
                "32-128 (weak axis), depth 1-2. From-scratch search of mlp_ktz2 on "
                "each of the 9 book datasets. Paired vs the E28 (old-prior) pick "
                "and against the book -- does the corrected box reach IA_01?",
        "runner": "experiments/e34_mlp_ktz2_tune_crypto.sh",
        "prefix": "e34_", "scout_prefix": "e34scout_",
        "models": ["mlp_ktz2"], "expected_arms": 9,
    },
    "E35": {
        "title": "Ensemble the mlp_ktz2 (E33-reprior) grid per book dataset",
        "idea": "E31 redone on the E33 priors: fit all 120 cells of the mlp_ktz2 "
                "grid (alpha {1,10}, {identity,relu}, lr 1e-4..1e-2, width 32-128, "
                "depth 1-2) and rank-average, vs the E34 search-and-pick over the "
                "same grid. The ensemble-vs-pick question (E28/E31) re-asked on the "
                "corrected box that now contains IA_01's region. Runs at --n-iter 1 "
                "--n-splits 2; paired vs E34 per dataset and against the book.",
        "runner": "experiments/e35_mlp_ktz2_ensemble_crypto.sh",
        "prefix": "e35_", "scout_prefix": "e35scout_",
        "models": ["mlp_ktz2_ens"], "expected_arms": 9,
    },
    "E38": {
        "title": "TimesFM zero-shot univariate forecast of each symbol's target",
        "idea": "First TIME-SERIES foundation model on the board, and the first "
                "univariate/per-symbol one. The ORIGINAL TimesFM 1.0 (200M, Das "
                "et al. 2023), loaded from the google/timesfm-1.0-200m-pytorch "
                "checkpoint via the v1.2.6 torch backend (no JAX), zero-shot: no "
                "training at all. One symbol at a time, it forecasts that coin's "
                "own target_binned_return_20 history and the forecast is the "
                "signal. Leak wall at the 20-period embargo -- context is only "
                "the symbol's targets resolved by t (dates <= t-20 on the global "
                "grid); forecast horizon 20, signal = mean of the horizon. A "
                "foundation-model cousin of the E13 AR study (mostly null), so a "
                "WEAK signal is the expected outcome. Bespoke inference (TimesFM "
                "is a sequence forecaster, outside the row-wise MODELS pipeline): "
                "src/analysis/timesfm_zeroshot.py on the GPU, scored by "
                "timesfm_score.py. Scored on tabpfn/e19_fenccausal's 510 dates.",
        "runner": "src/analysis/timesfm_zeroshot.py",
        "prefix": "e38_", "scout_prefix": None,
        "models": ["timesfm"], "expected_arms": 1,
    },
    "E39": {
        "title": "The tabular reframing of E38: TabPFN zero-shot on ALL features",
        "idea": "E38's direct counterpart. Same prediction problem, same window, "
                "but reframed from a univariate time series to a TABULAR one and "
                "given to TabPFN instead of TimesFM, zero-shot: each row is its "
                "full feature vector, and the foundation model predicts the "
                "target in-context from past resolved rows. Uses ALL the "
                "features -- allfeat_pp, the 812-column union of every engineered "
                "block (raw+tenc+onehot+rollsel+spread+interact) -- at context "
                "2048 (better than E19's memory-constrained 1024). Isolates the "
                "FRAMING: TimesFM on the target's own history (E38) got CORR "
                "0.012, statistically zero; this asks what the SAME kind of "
                "zero-shot foundation model extracts once the price history is "
                "presented as tabular features instead. e19_allfeat_pp already "
                "showed ~0.124 at context 1024; this is the deliberate, "
                "better-contexted arm framed against E38.",
        "runner": "run_forecast (tabpfn on crypto/v2.0-tenc-onehot-rollsel-spread-interact)",
        "prefix": "e39_", "scout_prefix": None,
        "models": ["tabpfn"], "expected_arms": 1,
    },
    "E40": {
        "title": "TEMPO zero-shot univariate forecast of each symbol's target",
        "idea": "The controlled model-swap sibling of E38: same per-symbol, "
                "univariate, leak-free zero-shot design, TEMPO in place of "
                "TimesFM, so E38-vs-E40 isolates the MODEL. TEMPO (Cao et al., "
                "ICLR 2024, arXiv:2310.04948) is a GPT-2-backbone (~80M) "
                "generative time-series foundation model that STL-decomposes each "
                "series into trend/seasonal/residual, RevIN-normalises, "
                "patch-tokenises and reads a soft prompt pool -- all inside "
                "predict(). Pretrained zero-shot weights Melady/TEMPO "
                "TEMPO-80M_v1.pth (HuggingFace), loaded via the v-latest pip "
                "package `timeagi` in an isolated /scratch venv reusing base "
                "torch 2.7 (--no-deps to dodge its torch==1.13 pin). One symbol "
                "at a time, context = the coin's own target_binned_return_20 up "
                "to the 20-period leak wall (dates <= t-20), seq_len 336, "
                "forecast horizon 20, signal = mean of the horizon. Bespoke "
                "inference (src/analysis/tempo_zeroshot.py), scored by "
                "timesfm_score.py --model tempo on tabpfn/e19_fenccausal's 510 "
                "dates. Like E38, a WEAK signal is the expected outcome -- the "
                "edge here is cross-sectional (E39), not autoregressive.",
        "runner": "src/analysis/tempo_zeroshot.py",
        "prefix": "e40_", "scout_prefix": None,
        "models": ["tempo"], "expected_arms": 1,
    },
    "E41": {
        "title": "Fine-tuned TEMPO -- does adapting the weights lift E40's null?",
        "idea": "E40 (TEMPO zero-shot) scored CORR -0.017, null. E41 fine-tunes "
                "TEMPO on the crypto panel and re-evaluates on the SAME 510 scored "
                "dates, so E40-vs-E41 isolates fine-tuning. Parameter-efficient "
                "(GPT-2 frozen; only LoRA + heads + RevIN affine train), warm-started "
                "from Melady/TEMPO and fine-tuned in-memory (never reconstructed -- "
                "the .pth loads strict=False). Training windows are (336->20) slices "
                "over each symbol's resolved target series with horizon-end <= the "
                "leak cutoff 2024-06-27 (min scored date - 20 embargo); loss is MSE "
                "on the first 20 output steps. A 2x2 matrix: scheme {single global, "
                "walk-forward refit-every 130} x selection {validation MSE, validation "
                "cross-sectional CORR}. Eval half reuses E40's build_tasks/"
                "forecast_signal verbatim; scored by timesfm_score.py --model tempo. "
                "Prior: fine-tuning cannot reach the cross-sectional edge (E39), so a "
                "null across arms is the likely, still-informative outcome.",
        "runner": "src/analysis/tempo_finetune.py",
        "prefix": "e41_", "scout_prefix": None,
        "models": ["tempo"], "expected_arms": 4,
    },
    "E42": {
        "title": "torch MLP training-loss study, config PINNED (learning dynamics)",
        "idea": "Does a different training OBJECTIVE change what the torch MLP "
                "learns and how stably? 6 losses -- mse(control), corr, bmc vs the "
                "sparse real meta model (benchmark) and vs the full-coverage "
                "meta_proxy, sharpe, calmar -- on raw + fenccausal, ALL at one "
                "pinned config so only the loss varies. Evaluated on the board AND "
                "on learning dynamics (per-epoch curve, epochs-to-converge, "
                "pred_std collapse, train/val gap) via loss_dynamics.py. bmc-bench "
                "vs bmc-proxy IS the 'optimise on MMC-only vs estimate with BMC' "
                "contrast (on crypto the benchmark==meta model, so the proxy is "
                "the only full-coverage reference).",
        "runner": "experiments/e42_torch_mlp_loss_dynamics_crypto.sh",
        "prefix": "e42_", "scout_prefix": "e42scout_",
        "models": ["torch_mlp_loss"], "expected_arms": 12,
    },
    "E43": {
        "title": "torch MLP training-loss study, config SEARCHED (best payout)",
        "idea": "E42's companion: the same 6 loss arms x raw/fenccausal, but each "
                "loss runs a full search over the torch_mlp grid and finds its own "
                "config -- the best-achievable-per-loss read where E42 holds the "
                "config fixed to isolate the loss's effect on learning. Paired NW "
                "vs the mse control, ranked against the book.",
        "runner": "experiments/e43_torch_mlp_loss_search_crypto.sh",
        "prefix": "e43_", "scout_prefix": "e43scout_",
        "models": ["torch_mlp_loss"], "expected_arms": 12,
    },
    "E44": {
        "title": "Fine-tuned TabPFN on fenccausal -- can adapting the weights beat E19?",
        "idea": "The tabular counterpart of E41, on the framing that WORKS. E19 ran "
                "TabPFN zero-shot (in-context, frozen weights) on crypto/"
                "v2.0-fenccausal (44 feat) and scored CORR 0.145 -- the strongest "
                "foundation-model arm on the board. E44 FINE-TUNES the TabPFN v2 "
                "transformer (tabpfn 8.5.0 finetuning API: get_preprocessed_datasets "
                "+ fit_from_preprocessed) on the 345,496 fenccausal rows on/before "
                "the leak cutoff 2024-06-27 (min scored date - 20 embargo), saves the "
                "adapted checkpoint, then re-runs the EXACT E19 walk-forward (rolling "
                "130/130, embargo 20, seed 42, n_estimators 4, ctx 4096) with "
                "model_path pointed at the fine-tuned .ckpt. So E19-vs-E44 isolates "
                "fine-tuning, holding data/cadence/context fixed. Unlike E41 "
                "(univariate, where fine-tuning could not reach the cross-sectional "
                "edge), here the framing already works, so a genuine lift over 0.145 "
                "is plausible. Scored on tabpfn/e19_fenccausal's 510 dates; paired NW "
                "vs E19.",
        "runner": "src/analysis/tabpfn_finetune.py",
        "prefix": "e44_", "scout_prefix": None,
        "models": ["tabpfn"], "expected_arms": 1,
    },
    "E45": {
        "title": "Fine-tune TabPFN with a METRIC-ALIGNED objective (CORR, MMC)",
        "idea": "E44 fine-tuned TabPFN with the library CRPS+MSE loss and it HURT "
                "(CORR 0.145 -> 0.118, t -3.02) -- part of the damage was objective "
                "mismatch: MSE compresses the cross-sectional spread the ranking "
                "pays for. E45 tests whether fine-tuning toward the PAYABLE metric "
                "instead recovers or beats E19. tabpfn 8.5.0's public API only ships "
                "CRPS/MSE, so this uses a CUSTOM differentiable fine-tune loop "
                "(fit_from_preprocessed context -> differentiable bar-distribution "
                "mean on the query -> loss) with two arms: (corr) minimise the "
                "negative per-date cross-sectional correlation of the query preds "
                "vs target; (mmc) minimise negative MMC = contribution over the "
                "meta model, computed ONLY on query rows where the meta model is "
                "available (~33% coverage), meta merged from historical_meta_models "
                "on (ucid,date). Same leak-safe pre-2024-06-27 pool as E44, same "
                "save->model_path round-trip, same E19 walk-forward eval. Paired NW "
                "vs E19 (zero-shot) and vs E44 (MSE fine-tune). If a correct "
                "objective still loses, prior-corruption (not just loss) is the "
                "cause; if it wins, the E44 loss was the problem.",
        "runner": "src/analysis/tabpfn_finetune_metric.py",
        "prefix": "e45_", "scout_prefix": None,
        "models": ["tabpfn"], "expected_arms": 2,
    },
    "E46": {
        "title": "FARM over the from-scratch ktz SEARCH-PICK models "
                 "(lgb E29 + catboost E32-sel + mlp E34), per-family and pooled, vs 1/N",
        "idea": "Combine the 27 best-tuned (model x dataset) forecasters -- the "
                "config each family's from-scratch KTZ-prior search actually PICKED "
                "per dataset -- with the Lee-Lee FARM combiner, and ask whether a "
                "fitted factor-adjusted combination beats the plain 1/N rank-average "
                "of the same 27. (An earlier plan FARMed the raw HP grid CELLS, but "
                "E30/E32 reclaim those forecasts and the surviving mlp E33 sweep is "
                "junk-heavy; the search-PICK models are the clean pool -- one tuned "
                "model per (family,dataset), all already on disk.) POOL: lgb "
                "lgb_ktz/e29_<ds> (60-draw search), catboost catboost_ktz/e32_sel_<ds> "
                "(exhaustive 12-cell search), mlp mlp_ktz2/e34_<ds> (80-draw search on "
                "the E33-reprior WIDER grid), over the 9 book datasets = 27 base "
                "forecasters. FARM -- equal (the 1/N baseline every arm is measured "
                "against), farm1/2/3 x {ridge,l2boost,postalasso}, gr, ds -- over four "
                "pools: per-family (lgb 9, cat 9, mlp 9) and the pooled union (all "
                "27, the cross-model/cross-dataset regime the book blends over). "
                "Paired NW lag 20 vs each pool's own 1/N; each pool's best arm also "
                "ranked against the deployed book. Prior from E27/E29/E36: 1/N wins "
                "on this panel, so a fitted combiner clearing |t|>=2 would be the "
                "surprise. Raw scores, ratios not NMR.",
        "runner": "experiments/e46_ktz_searchpick_farm_crypto.sh",
        "prefix": "e46_", "scout_prefix": None,
        "models": ["ktz_farm"], "expected_arms": 48,
    },
    "E47": {
        "title": "Deploy the E33 winner: a live pinned MLP (IA_02) + two blends",
        "idea": "Not a sweep -- a DEPLOYMENT. E33's top fenccausal cell (128,64 / "
                "relu / lr 1e-3 / ALPHA 10, the regularisation E17's 0.1 ceiling "
                "could not reach) is wired live as the pinned MLP component IA_02 "
                "(src/live/registry.py, fit_override.fixed_params, NOT_SUBMITTED), "
                "and two slot-blends are built on it and priced as REAL per-period "
                "rank-averages of their members' finished forecasts (the deployable "
                "number, not the screened payout-series proxy): CU_SA_IA_BO_02 = "
                "IA_02 + CURUPIRA_05_60 + CU_SA_IA_BO_01 (a version bump of "
                "CU_SA_IA_BO_01 -- same Curupira+Saci+Iara footprint, a 2nd neural "
                "leg), and CU_CA_IA_01 = IA_02 + IAUARETE_01 + CURUPIRA_05_60 "
                "(Curupira + Caipora/CatBoost + Iara). Priced over 470 periods vs "
                "each blend's best member: CU_SA_IA_BO_02 matches CU_SA_IA_BO_01 on "
                "payout (0.10635 vs 0.10712) but improves every risk metric "
                "(c.sharpe 2.03 vs 1.92, dd(pay) 1.02 vs 1.16, burn 30 vs 38); "
                "CU_CA_IA_01 OUT-LEVELS all three members (0.10422 vs ~0.095) at "
                "c.sharpe 2.05 -- its mlp/catboost/ridge legs are genuinely diverse. "
                "The two e47_ runs are the slots' backtest_run; the account slots "
                "cu_sa_ia_bo_02 and cu_ca_ia_01 exist, so the next open round "
                "submits them.",
        "runner": "experiments/e47_deploy_mlp_blends_crypto.sh",
        "prefix": "e47_", "scout_prefix": None,
        "models": ["lgb", "ridge_glmnet"], "expected_arms": 2,
    },
    "E48": {
        "title": "Random-forest hyperparameter sensitivity (Kalfa-Timmermann-van der Zwan)",
        "idea": "The 'Overhyped?' framework E17 ran on the MLP and E27/E29 on "
                "LightGBM, now on a BAGGED FOREST -- a model class the book has "
                "never tried. One pinned walk-forward per cell of a 3x4x4x4 "
                "factorial (n_estimators {100,300,1000} x max_depth {3,6,12,None} "
                "x max_features {0.1,0.3,0.6,1.0} x min_samples_leaf "
                "{1,10,100,1000} = 192 cells) on the raw 22 of crypto/v2.0, then "
                "the paper's four readings -- marginal distributions, "
                "functional-ANOVA importance, good/bad corners, priors. A forest "
                "is bagging not boosting, so there is NO learning-rate axis: "
                "max_features carries the Numerai colsample idiom (the most "
                "distinctive setting) and min_samples_leaf the heavy-leaf idiom, "
                "while n_estimators + max_depth stand in for the boosters' lr + "
                "num_leaves. The two-way claim tested is max_features x "
                "min_samples_leaf (do the two idioms interact?), the forest "
                "analogue of the paper's lr x alpha. bootstrap and max_samples "
                "are pinned at the forest default (row subsampling is the "
                "least-evidenced idiom); n_splits 2 since the pinned cells only "
                "record an unused cv_score. Maps the forest surface once so a "
                "future rf_ktz grid can be set from evidence, not sklearn "
                "defaults. Read with src.analysis.hyperparam_sensitivity_rf.",
        "runner": "experiments/e48_rf_hyperparam_sensitivity_crypto.sh",
        "prefix": "e48_", "scout_prefix": None,
        "models": ["rf"], "expected_arms": 192,
    },
    "E49": {
        "title": "LightGBM hyperparameter sensitivity (Kalfa-Timmermann-van der Zwan)",
        "idea": "The 'Overhyped?' framework on the BOOSTER -- the lgb sibling of "
                "E17 (mlp) and E48 (rf). A 4-axis num_leaves x learning_rate x "
                "n_estimators x colsample factorial, 315 cells plus the "
                "ktz_bridge_canonical arm the runner writes last, then the "
                "paper's readings via src.analysis.hyper_sensitivity. "
                "REGISTERED RETROSPECTIVELY: the sweep ran under the id E27, "
                "which a concurrent session had already given to the FARM "
                "combination study, so its 316 arms belonged to no entry here "
                "and were invisible to this index -- the largest un-indexed "
                "artifact set in the repo, and one a disk cleanup would have "
                "read as orphaned. Its artifacts keep the ktz_ handle rather "
                "than an e49_ one: the handle predates the numbering, "
                "hyper_sensitivity is invoked as --prefix ktz_, and "
                "results/reports/crypto/ktz_top10_vs_stacked.html is already "
                "published under it. Findings were never written; until they "
                "are, this study's forecasts are not reclaimable.",
        "runner": "experiments/e27_hyperparam_sensitivity_crypto.sh",
        "prefix": "ktz_", "scout_prefix": None,
        "models": ["lgb"], "expected_arms": 316,
    },
    "E50": {
        "title": "One LightGBM tune per book dataset, with the E49 priors (lgb_ktz)",
        "idea": "The lgb twin of E28: one from-scratch tune per submitted-model "
                "dataset, with the E49 sensitivity priors compiled into the "
                "search grid. REGISTERED RETROSPECTIVELY -- the runner declares "
                "EXPERIMENT=E29, but STUDIES' E29 is the subset-tuning/FARM "
                "study whose runner is a different file, so these 9 arms "
                "resolved to no entry. That mattered more than the count "
                "suggests: e29_tenc_onehot is SACI_06's backtest_run in "
                "src/live/registry.py, so an un-indexed run was backing a "
                "deployed slot. Prefix e29_ in the lgb_ktz tree, which is what "
                "separates it from E29's e28_* runs elsewhere.",
        "runner": "experiments/e29_lgb_ktz_tune_crypto.sh",
        "prefix": "e29_", "scout_prefix": None,
        "models": ["lgb_ktz"], "expected_arms": 9,
    },
    "E51": {
        "title": "RF tune from scratch with the E48 priors (rf_ktz)",
        "idea": "The rf sibling of E28 (mlp_ktz) / E50 (lgb_ktz): a from-scratch "
                "RandomizedSearchCV of rf_ktz -- the E48 sensitivity priors "
                "compiled into a search grid -- on the raw 22 (crypto/v2.0) and "
                "on fenccausal (44), the feature set the book's best neural slot "
                "uses. The grid encodes E48's four findings: n_estimators PINNED "
                "at 100 (fANOVA red herring, share 0.0002), max_depth a shallow "
                "gate {3,4,6} (shallow won monotonically), max_features a "
                "dense-low sweep {0.05..0.30} (the colsample idiom; 0.6/1.0 "
                "dropped, 0/48 good-cell support at 1.0), and min_samples_leaf "
                "heavy {300,1000,2000,4000} with the ceiling OPENED past E48's "
                "binding max of 1000 (its marginal was monotone to the grid edge "
                "-- the E07/E17 alpha-ceiling trap, so open it). 60-cell grid, "
                "every cell in E48's good region; searched at --n-iter 40, the "
                "CURUPIRA cadence (rolling 130/130, embargo 20, n_splits 5, seed "
                "42). Produces a deployable RF; paired vs the book is the next "
                "step. Best E48 cell reached CORR 0.1561 ~ the top MLP slot.",
        "runner": "experiments/e51_rf_ktz_tune_crypto.sh",
        "prefix": "e51_", "scout_prefix": "e51scout_",
        "models": ["rf_ktz"], "expected_arms": 2,
    },
    "E52": {
        "title": "One rf_ktz tune per book dataset, with the E48 priors",
        "idea": "The rf sibling of E28 (mlp_ktz) and E50 (lgb_ktz), and the "
                "multi-dataset scale-up of E51 (raw+fenc only): a from-scratch "
                "RandomizedSearchCV of rf_ktz -- the E48 sensitivity priors as a "
                "60-cell grid -- on ALL NINE datasets the deployed book trains on "
                "(raw22, tenc23, interact36, fenccausal44, cumlag3-88, "
                "tenc_onehot763, onehot_rollsel786, allfeat788, allfeatpp812), "
                "so every book slot gets an RF counterpart tuned on its own "
                "feature set. Grid: n_estimators pinned 100 (E48 red herring), "
                "max_depth {3,4,6}, max_features {0.05..0.30}, min_samples_leaf "
                "{300,1000,2000,4000} (E48 ceiling opened). --n-iter 40, 5-fold "
                "CV, CURUPIRA cadence (rolling 130/130, embargo 20, seed 42). "
                "SERIAL search x n_jobs (one joblib level -- E51's fenc arm hung "
                "on the nested search-jobs>1 x n_jobs>1 loky path), parallelised "
                "at the DATASET level. The pool a paired-vs-book comparison and "
                "any RF blend draws from. E51's raw arm scored CORR 0.154 / "
                "payout 0.080; the search picks leaf 300 (lighter than E48's OOS "
                "marginal of 1000 -- a CV/OOS nuance).",
        "runner": "experiments/e52_rf_ktz_tune_crypto.sh",
        "prefix": "e52_", "scout_prefix": "e52scout_",
        "models": ["rf_ktz"], "expected_arms": 9,
    },
    "E53": {
        "title": "Gaussian Process viability test -- full book, reg + clf",
        "idea": "First Gaussian Process on the board, and the gate before the "
                "expensive E54 KTZ sweep. One gp arm per (dataset x task) across "
                "ALL NINE book datasets (raw22, tenc23, interact36, fenccausal44, "
                "cumlag3-88, tenc_onehot763, onehot_rollsel786, allfeat788, "
                "allfeatpp812) x {regression (posterior mean on the 5-binned "
                "target), classification (GPC positive-class probability, target "
                "binarised at 0.5)} = 18 arms. A subsampled EXACT GP "
                "(src/prediction/gp.py): the training rows are capped (reg 6000, "
                "clf 1500) via --model-options because a GP is O(n^3) and a "
                "130-date block is ~40k rows; the kernel is frozen and the outer "
                "search tunes family + length-scale (+ alpha for reg). Light "
                "--n-iter 12 at the deployable cadence (rolling 130/130, embargo "
                "20, n_splits 5, seed 42); SERIAL search x arm-level pool (E52's "
                "anti-loky-hang pattern). Answers, before any sweep budget is "
                "spent: does the wrapper run end to end on both tasks, and is reg "
                "or clf the task worth carrying into E54/E55. A viability probe, "
                "like E18 (TabNet) -- not a tuned model.",
        "runner": "experiments/e53_gp_test_crypto.sh",
        "prefix": "e53_", "scout_prefix": "e53scout_",
        "models": ["gp"], "expected_arms": 18,
    },
    "E54": {
        "title": "Gaussian Process hyperparameter sensitivity (Kalfa-Timmermann-van der Zwan)",
        "idea": "The 'Overhyped?' framework E17 ran on the MLP, E27/E49 on the "
                "boosters and E48 on the random forest, now on a GAUSSIAN PROCESS "
                "-- the first kernel model on the board. One pinned walk-forward "
                "per cell of a 4x2x3x4 factorial: kernel {Matern-1/2,-3/2,-5/2, "
                "RBF} x {isotropic, ARD} x length_scale {0.25,1.0,4.0} (features "
                "are [0,1]-scaled) x alpha {1e-3,1e-2,1e-1,1.0} = 96 cells on the "
                "raw 22 of crypto/v2.0, then marginals, fANOVA, corners and priors "
                "via src.analysis.hyperparam_sensitivity_gp. The kernel is FROZEN "
                "(optimizer=None) so a pinned cell measures the pinned value, not "
                "the marginal-likelihood basin. subsample 6000 and normalize_y "
                "True are pinned (a subsample fidelity ladder is a separate probe); "
                "n_splits 2 since the pinned inner CV only records an unused score; "
                "regression only (GPC has no alpha). Two-way claim: length_scale x "
                "alpha -- function smoothness vs observation noise, the GP analogue "
                "of the paper's lr x alpha and of E48's max_features x "
                "min_samples_leaf. Maps the surface once so a gp_ktz grid can be "
                "set from evidence; the length-scale and alpha priors ALSO become "
                "the GP's own kernel prior (E55).",
        "runner": "experiments/e54_gp_hyperparam_sensitivity_crypto.sh",
        "prefix": "e54_", "scout_prefix": "e54scout_",
        "models": ["gp"], "expected_arms": 96,
    },
    "E55": {
        "title": "Factor-momentum stake timing across the submitted book",
        "idea": "Gupta-Kelly 'Factor Momentum Everywhere' applied to STAKE SIZING: "
                "each of the 24 submitted models is a factor, its per-period payout "
                "is its return, and the bet is to tilt stake toward models that did "
                "well on recently RESOLVED rounds, walk-forward. Two practical "
                "constraints make it a real test not a paper one: the 20-day "
                "DECISION LAG (signal .shift(20), decide on resolved payouts only) "
                "AND the WITHDRAW-DELAY LADDER (a stake change glides in over ~20 "
                "rounds because decreases bleed out as rungs resolve; realised "
                "weight = trailing-20 mean of the target, not the target) -- the "
                "friction dynamic_stake.py ignored. Plus the 0.1-NMR/round floor "
                "(the_arkivist 2026-09-08) via long-only + optional weight floor. "
                "Equal-capital (weights sum to 1), z-tilt allocation, sweep "
                "rolling lookbacks {20,40,60,90,120,180,250} and EWMA halflives "
                "{10,20,40,80,120}. Baselines: static equal weight, and full-stack-"
                "on-the-causal-best (topk=1, ladder-timed). Select-on-train / "
                "report-on-held-out, paired NW lag 20, turnover measured. Panel is "
                "the book's per-period payout (pseudo-OOS, ratios not NMR, as E42). "
                "FINDING: on the held-out third momentum BEATS equal weight across "
                "every lookback (t +2.2..+4.1) and best-single is strongest "
                "(+0.0092, t+3.95), lookback-insensitive, EWMA~=rolling, turnover "
                "tiny (0.004-0.04, ladder-smoothed) -- but the edge is regime-"
                "concentrated (full-window t only 0.5-1.8), so promising on the "
                "recent regime, not established across history.",
        "runner": "src/analysis/factor_momentum_stake.py",
        "prefix": "e55_", "scout_prefix": None,
        "models": [], "expected_arms": 0,
    },
    "E56": {
        "title": "Chronos-2 with the feature cross-section as covariates",
        "idea": "The missing cell of the foundation-model arc. Univariate "
                "time-series FMs got ~0 (TimesFM E38 +0.012, TEMPO E40 -0.017) "
                "because they saw only the target's own history; the tabular FM on "
                "the feature cross-section worked (TabPFN E19 CORR 0.145). Chronos-2 "
                "(amazon/chronos-2, ~120M, arXiv:2510.15821) is the first "
                "time-series FM that ingests EXOGENOUS COVARIATES (its 'group "
                "attention' does in-context learning across a target + its "
                "covariates AND across related series). E56 feeds the 44 fenccausal "
                "features as covariates so a time-series FM can finally use the "
                "cross-section. Per scored era T: one Chronos2Pipeline.predict_df "
                "panel call over ALL symbols (group attention shares cross-series "
                "info) -- context = every symbol's (target+features) up to the "
                "20-period leak wall T-20; features for eras T-19..T are passed as "
                "KNOWN-FUTURE covariates (features at date t are observed at t; only "
                "the 20-day-forward TARGET is embargoed), so the current "
                "cross-section conditions the forecast; prediction_length 20, the "
                "era-T median is the signal. Zero-shot, /scratch venv reusing base "
                "cu118 torch. Scored on tabpfn/e19_fenccausal's 510 dates; paired NW "
                "vs E38/E40 (does covariate support beat univariate?) and vs E19 "
                "(does a TS-FM with covariates reach the tabular edge?). Caveat: "
                "Chronos-2 covariates are TIME-ALIGNED per-series features, a weaker "
                "match to the purely cross-sectional edge -- the measured risk of "
                "the idea. Numbered E56 because E54's text earmarks E55 for a GP "
                "kernel-prior study.",
        "runner": "src/analysis/chronos2_covariates.py",
        "prefix": "e56_", "scout_prefix": None,
        "models": ["chronos2"], "expected_arms": 1,
    },
    "E57": {
        "title": "rf_ktz 60-day tune of E52's top-5-MMC datasets",
        "idea": "The 60-day twin of E52's best arms. E52 tuned rf_ktz from scratch "
                "on all 9 book datasets on target_binned_return_20 and ranked them "
                "by MMC (what a slot pays over the meta model); E57 re-tunes the "
                "FIVE highest-MMC datasets -- allfeat(788), fenccausal(44), "
                "tenc_onehot(763), allfeatpp(812), interact(36) -- on the 60-day "
                "label instead. The ONLY change from E52 is the target: same "
                "rf_ktz grid (E48 priors), same 40-draw from-scratch search, same "
                "rolling 130/130 / n_splits 5 / seed 42, run on the SAME sklearn "
                "0.24 (.e48venv) so only the label differs. --embargo auto derives "
                "60 from the horizon; 60-day runs score ~470 periods. Asks whether "
                "RF's 20-day MMC strength carries to the 60-day label and reaches "
                "the 60-day book (SACI_03 MMC 0.0788 / payout 0.0930, "
                "CURUPIRA_05_60 MMC 0.0804 / payout 0.0922).",
        "runner": "experiments/e57_rf_ktz_60d_tune_crypto.sh",
        "prefix": "e57_", "scout_prefix": "e57scout_",
        "models": ["rf_ktz"], "expected_arms": 5,
    },
    "E58": {
        "title": "lgb_ktz 60-day tune of E29's top-5-MMC datasets",
        "idea": "The LightGBM sibling of E57 and the 60-day twin of E29's best "
                "arms. E29 tuned lgb_ktz from scratch on all 9 book datasets on "
                "target_binned_return_20 and ranked them by MMC (what a slot pays "
                "over the meta model); E58 re-tunes the FIVE highest-MMC datasets "
                "-- tenc_onehot(763), allfeat(788), interact(36), allfeatpp(812), "
                "fenccausal(44), the SAME five the rf tune (E57) picked -- on the "
                "60-day label instead. The ONLY change from E29 is the target: "
                "same lgb_ktz grid (E27 priors, L=lr*n_est<=40), same 60-draw "
                "from-scratch RandomizedSearchCV, same rolling 6month/6month / "
                "n_splits 5 / seed 42 / default python3, so only the label "
                "differs. --embargo auto derives 60 from the horizon; 60-day runs "
                "score ~470 periods. Excludes the leaky non-causal global encoding "
                "(fencglobal, ~0.14 MMC an artefact) and all blend/ensemble arms "
                "(no hyperparameters to tune). Asks whether LightGBM's 20-day MMC "
                "strength carries to the 60-day label and reaches the 60-day book "
                "(SACI_03 MMC 0.0788 / payout 0.0930, CURUPIRA_05_60 MMC 0.0804 / "
                "payout 0.0922); secondary paired read vs E01's 60d m50 pins.",
        "runner": "experiments/e58_lgb_ktz_60d_tune_crypto.sh",
        "prefix": "e58_", "scout_prefix": "e58scout_",
        "models": ["lgb_ktz"], "expected_arms": 5,
    },
    "E59": {
        "title": "catboost_ktz 60-day tune of E32's top-5-MMC datasets",
        "idea": "The CatBoost sibling of E57 (rf) and E58 (lgb): the 60-day twin "
                "of E32's best catboost picks. E32 tuned catboost_ktz from scratch "
                "on all 9 book datasets on target_binned_return_20 and ranked them "
                "by MMC (what a slot pays over the meta model); E59 re-tunes the "
                "FIVE highest-MMC by CATBOOST's own ranking -- fenccausal(44), "
                "allfeatpp(812), tenc(23), allfeat(788), tenc_onehot(763) -- on "
                "the 60-day label instead. (The five differ from the rf/lgb tunes' "
                "set because each family's per-dataset MMC ordering differs; "
                "catboost keeps tenc where they take interact.) The ONLY intended "
                "change from E32's sel arms is the target: same 12-cell KTZ grid "
                "(depth{2,4} x lr{.005,.01,.02} x rsm{.1,.2}; iterations 2000, "
                "l2_leaf_reg 10, min_data_in_leaf 100 pinned), same exhaustive "
                "--n-iter 12 search, same rolling 130/130 / n_splits 5 / seed 42. "
                "--embargo auto derives 60 from the horizon (forced by the label, "
                "not chosen), which thins the inner CV to ~2 usable folds; 60-day "
                "runs score ~470 periods. CORR is NOT comparable to the 20-day E32 "
                "arms -- read against the 60-day book (SACI_03 MMC 0.0788 / payout "
                "0.0930, CURUPIRA_05_60 MMC 0.0804 / payout 0.0922). Asks whether "
                "catboost's 20-day MMC strength carries to the 60-day label.",
        "runner": "experiments/e59_catboost_ktz_tune_t60_crypto.sh",
        "prefix": "e59_", "scout_prefix": "e59scout_",
        "models": ["catboost_ktz"], "expected_arms": 5,
    },
    "E60": {
        "title": "MLP fit-60 / score-20: the best-MMC MLP setups re-tuned on 60d",
        "idea": "The MLP sibling of E57(rf)/E58(lgb)/E59(catboost), with one "
                "deliberate difference: those FIT AND SCORE on the 60-day label; "
                "E60 FITS on 60d but SCORES on the payable 20-day one (the inverse "
                "of SACI_03, which fits 20 and scores 60). The five MLP setups that "
                "led MMC per feature set are re-tuned FROM SCRATCH -- a fresh search, "
                "not the pinned 20-day config: mlp/fenccausal(44), "
                "mlp/tenc-onehot(763), torch_mlp/tenc(23), mlp/raw(22), and "
                "mlp_ktz2/fenccausal (the E33-reprior wider grid). Each fits "
                "target_binned_return_60 at embargo 60 (forced by the horizon, ~470 "
                "periods, ~8 effective windows -> NW lag 60), then its predictions "
                "are RE-SCORED against target_binned_return_20 via "
                "src/analysis/cross_target.py -- the same meta model every deployed "
                "slot is graded on. Deliverable is the 20-day MMC/payout vs each "
                "dataset's fit-20 MLP already on disk (fenccausal 0.0825, "
                "tenc-onehot 0.0781, tenc 0.0775, raw 0.0746): does training on the "
                "smoother 60-day signal pay better on the 20-day label? The runner "
                "also reports native 60d metrics, comparable to E57-59's 60d board.",
        "runner": "experiments/e60_mlp_fit60_score20_crypto.sh",
        "prefix": "e60_", "scout_prefix": "e60scout_",
        "models": ["mlp", "torch_mlp", "mlp_ktz2"], "expected_arms": 5,
    },
    "E61": {
        "title": "Multi-symbol multivariate (SUR-style) ridge vs the stacked ridge",
        "idea": "The deployed linear slots fit ONE shared beta on the STACKED "
                "panel -- every (symbol,date) row an independent observation, "
                "errors i.i.d. That is ridge_glmnet, pooled panel ridge. `sur_ridge` "
                "(src/prediction/sur_ridge.py) keeps the shared beta but partials "
                "out k common CROSS-SYMBOL factors from the residuals -- the "
                "feasible-GLS adjustment under a factor covariance, the "
                "Seemingly-Unrelated-Regressions idea -- so it exploits that coins' "
                "errors co-move within a date. n_factors=0 is an EXACT stacked-ridge "
                "control, so the whole value is the searched k>0. The symbol of each "
                "row is routed to fit() (WANTS_SYMBOL) alongside the date; neither "
                "is needed at predict, which stays x'beta. Two models x two tasks x "
                "9 book datasets = 36 from-scratch tunes on ONE protocol (rolling "
                "130/130, embargo 20, 5 folds, 50 draws, seed 42): sur_ridge and "
                "ridge_glmnet, regression and classification, on raw/tenc/interact/"
                "fenccausal/cumlag3/tenc_onehot/onehot_rollsel/allfeat/allfeatpp, so "
                "every sur_ridge arm pairs against its matched stacked ridge and reg "
                "pairs against clf. A result is sur_ridge beating ridge_glmnet on "
                "numerai_corr at paired |t|>=2; the prior (E27/E30) is a null -- "
                "modelling the error covariance sharpens beta in MSE but need not "
                "move rank corr. The n_factors the search KEEPS is the diagnostic.",
        "runner": "experiments/e61_sur_ridge_crypto.sh",
        "prefix": "e61_",
        "models": ["sur_ridge", "ridge_glmnet"], "expected_arms": 36,
    },
    "E62": {
        "title": "SUR cross-symbol factor-GLS on trees (lgb/rf/catboost) vs stacked",
        "idea": "E61 (sur_ridge) generalised to the tree families. A tree has no "
                "coefficients to partial, so SurAugment (src/prediction/sur_ridge.py) "
                "adds the k common CROSS-SYMBOL factor scores as EXTRA FEATURES at "
                "fit (the tree explains away common shocks in-sample) and predicts "
                "with them ZEROED -- future factor scores are unknowable, as sur_ridge "
                "predicts x'beta without F. n_factors=0 is an EXACT plain-tree control; "
                "factors come from a cheap stage-1 ridge's residuals so every family "
                "shares one model-agnostic common-shock. 108 arms = 3 families x 2 "
                "tasks x 9 book datasets x {sur, stacked}, matched protocol (rolling "
                "130/130, embargo 20, 5 folds, 50 draws, seed 42): sur_lgb vs lgb_ktz, "
                "sur_rf vs rf_ktz, sur_catboost vs catboost_ktz(reg)/catboost(clf) "
                "(catboost_ktz is reg-only). A result is sur beating stacked on "
                "numerai_corr at paired |t|>=2; prior (E61 null, E27/E30) is that the "
                "factor is picked in CV but dies out-of-sample. n_factors kept is the "
                "diagnostic. Symbol+date routed to fit() via WANTS_SYMBOL/WANTS_PERIOD.",
        "runner": "experiments/e62_sur_trees_crypto.sh",
        "prefix": "e62_",
        "models": ["sur_lgb", "sur_rf", "sur_catboost", "lgb_ktz", "rf_ktz",
                   "catboost_ktz", "catboost"], "expected_arms": 108,
    },
    "E63": {
        "title": "Literature crypto momentum features vs the raw 22",
        "idea": "The 22 shipped features are rank-binned and hide the price path. "
                "build_momentum rebuilds 17 momentum features from spot prices -- "
                "from the crypto momentum literature (Liu&Tsyvinski 2021, Grobys&"
                "Sapkota 2019, Tzouvanas 2019, Li 2021, Liu&Tsyvinski&Wu 2022, "
                "Begusic 2019) plus Tzotchev 2018 robust trend-following (bounded "
                "vol-adjusted trend t-stat 2N(sqrt(T)mean/std)-1 at six crypto "
                "horizons 7/14/30/60/120/240d + their composite sum) -- puts them "
                "on Numerai's exact {0,.25,.5,.75,1} "
                "scale (src/data_mani/binning.py) and merges them POINT-IN-TIME "
                "(row D uses spot closes <= D-1, the last completed bar known at "
                "submission; attach_signals_asof), producing data/crypto/v2.0-litmom. "
                "6 arms, matched protocol (rolling 130/130, embargo 20, 5 folds, "
                "50 draws, seed 42): {lgb, ridge_glmnet} x {base v2.0, mom "
                "v2.0-litmom, momonly ^feature_mom_}. A result is base+mom beating "
                "matched base on numerai_corr at paired |t|>=2 -- the momentum "
                "block adds ranking info the binned features lack. momonly is the "
                "standalone diagnostic, not expected to beat base.",
        "runner": "experiments/e63_momentum_features_crypto.sh",
        "prefix": "e63_", "scout_prefix": None,
        "models": ["lgb", "ridge_glmnet"], "expected_arms": 6,
    },
    "E64": {
        "title": "KTZ-prior model bake-off: litmom vs base across 5 model classes",
        "idea": "E63 asked 'does litmom help?' for two models; E64 widens it to "
                "five function classes, each TUNED FROM SCRATCH under its KTZ "
                "(Kalfa-Timmermann-van der Zwan) priors: a linear model (ridge -- "
                "no ktz variant, its fixed log-alpha grid IS the evidenced search, "
                "the linear control), two boosters (lgb_ktz E27, catboost_ktz "
                "E29/E32), a bagged forest (rf_ktz E48) and a feedforward net "
                "(mlp_ktz E17). 10 arms = 5 models x {base crypto/v2.0 (22f), "
                "litmom crypto/v2.0-litmom (22+17 momentum)}, matched cadence "
                "(rolling 130/130, embargo auto=20, 5 folds, val_frac 0.3, seed "
                "42, target_binned_return_20, metric corr). n_iter per model at "
                "each grid's evidenced budget {ridge 50, lgb_ktz 50, catboost_ktz "
                "12, rf_ktz 40, mlp_ktz 80}, identical across a model's two arms. "
                "A result is litmom beating matched base on numerai_corr at paired "
                "Newey-West |t|>=2 (lag 20); the clean finding is CONSISTENCY "
                "across function classes. A null across all five, with intervals, "
                "is equally a finding (E63 EDA put the incremental IC at ~0.015).",
        "runner": "experiments/e64_ktz_litmom_bakeoff_crypto.sh",
        "prefix": "e64_", "scout_prefix": "e64scout_",
        "models": ["ridge", "lgb_ktz", "catboost_ktz", "rf_ktz", "mlp_ktz"],
        "expected_arms": 10,
    },
    "E65": {
        "title": "E64 re-run on the updated litmom (22+17) at uniform n_iter=50",
        "idea": "E64 re-run, two things changed. (1) litmom grew: E64 ran on "
                "crypto/v2.0-litmom = 22 base + 10 momentum (32 cols); it was "
                "rebuilt to 22 + 17 (39 cols) -- the original 10 plus a 7-feature "
                "trend block (feature_mom_trend_7d/14d/30d/60d/120d/240d and "
                "feature_mom_trend_robust, the Tzotchev robust trend). (2) the "
                "search budget is now UNIFORM n_iter=50 for every model (E64 used "
                "per-model 50/50/12/40/80); catboost_ktz's 12-cell grid clamps 50 "
                "-> 12 (a full sweep). 10 arms = 5 models x {base crypto/v2.0 "
                "(22f), litmom crypto/v2.0-litmom (39f)}, same cadence as E64 "
                "(rolling 130/130, embargo auto=20, 5 folds, val_frac 0.3, seed "
                "42, target_binned_return_20, metric corr). base arms re-run at 50 "
                "so the within-model pairing is exact. Result = litmom beats "
                "matched base on numerai_corr at paired |t|>=2; also read E65 vs "
                "E64 -- did the trend block change any model's verdict? E64 (22+10) "
                "was a null across all 5 at |t|<2.",
        "runner": "experiments/e65_ktz_litmom_v2_bakeoff_crypto.sh",
        "prefix": "e65_", "scout_prefix": "e65scout_",
        "models": ["ridge", "lgb_ktz", "catboost_ktz", "rf_ktz", "mlp_ktz"],
        "expected_arms": 10,
    },
    "E66": {
        "title": "Swap the base momentum proxies for the literature momentum block",
        "idea": "E64/E65 found ADDING litmom to the full 22 is null-to-negative "
                "on numerai_corr because the new momentum features are redundant "
                "with the base's OWN momentum proxies -- feature_momentum, RSI, "
                "Sharpe, Bollinger (each 20d/60d; the new features load 0.5-0.81 "
                "on them). E66 asks the SUBSTITUTION question: drop those 8 base "
                "momentum proxies and REPLACE them with the 17 literature momentum "
                "features. 10 arms = 5 models x {base crypto/v2.0 (raw 22), swap "
                "(v2.0-litmom minus the 8 proxies via --feature-exclude = 14 "
                "non-momentum base + 17 mom = 31f)}, uniform n_iter=50, same "
                "cadence (rolling 130/130, embargo auto=20, 5 folds, val_frac 0.3, "
                "seed 42, target_binned_return_20, metric corr). A result = swap "
                "beats the raw-22 base at paired Newey-West |t|>=2 (lag 20) -- the "
                "literature block does the momentum job better than the crude "
                "proxies. Confounds remove-native with add-literature (inherent to "
                "a swap); prior is null-or-worse (E63 EDA, E65 null-to-negative).",
        "runner": "experiments/e66_momswap_litmom_crypto.sh",
        "prefix": "e66_", "scout_prefix": "e66scout_",
        "models": ["ridge", "lgb_ktz", "catboost_ktz", "rf_ktz", "mlp_ktz"],
        "expected_arms": 10,
    },
    "E67": {
        "title": "Old momentum proxies vs new literature momentum, momentum-only, from scratch",
        "idea": "The clean head-to-head E64-E66 kept confounded by the rest of the "
                "panel. E67 strips everything else away and races the two momentum "
                "blocks ALONE, each tuned from scratch: old = the 8 base momentum "
                "proxies (feature_momentum, RSI, Sharpe, Bollinger; each 20d/60d); "
                "new = the 17 literature momentum features (feature_mom_*). Both "
                "selected from crypto/v2.0-litmom via --feature-include (a regex), "
                "so the two arms share rows/dates/cadence/seed and differ ONLY in "
                "the momentum representation -- NO other features. 10 arms = 5 "
                "models x {old (8f), new (17f)}, uniform n_iter=50, same cadence "
                "(rolling 130/130, embargo auto=20, 5 folds, val_frac 0.3, seed 42, "
                "target_binned_return_20, metric corr). Result = new beats old at "
                "paired Newey-West |t|>=2 (lag 20). Levels are toy (8-17 feat) and "
                "NOT comparable to the deployed book -- read the DELTA only.",
        "runner": "experiments/e67_old_vs_new_momentum_crypto.sh",
        "prefix": "e67_", "scout_prefix": "e67scout_",
        "models": ["ridge", "lgb_ktz", "catboost_ktz", "rf_ktz", "mlp_ktz"],
        "expected_arms": 10,
    },
    "E68": {
        "title": "Cross-sectional momentum-regime block on v2.0-momswap",
        "idea": "Does a market-REGIME descriptor of momentum help on top of the "
                "momswap set (14 base + 17 momentum, 31f)? build_xsmom collapses "
                "the raw (un-binned) momentum cross-section into 3 day-level "
                "numbers per date -- the cross-sectional MEAN, VARIANCE and SKEW of "
                "the momentum distribution across coins (per-signal moment of each "
                "of the 17 raw signals -> causal percentile -> average -> causal "
                "percentile), broadcast POINT-IN-TIME (D-1) as feature_xsmom_"
                "{mean,var,skew} -> crypto/v2.0-momswap-xsmom (34f). Because they "
                "are IDENTICAL across the cross-section on a date they carry ~zero "
                "standalone within-era numerai_corr and are INERT for a linear "
                "model (ridge is the negative control -- a day-constant cannot move "
                "a within-date rank); only trees/MLP can use them via regime "
                "gating/interactions. 10 arms = 5 models x {base v2.0-momswap, "
                "xsmom v2.0-momswap-xsmom}, tuned from scratch, uniform n_iter=50, "
                "same cadence (rolling 130/130, embargo auto=20, 5 folds, seed 42, "
                "target_binned_return_20). A result = xsmom beats base at paired "
                "|t|>=2 on a tree/MLP; prior is a null (regime features are hard to "
                "make pay on ~26 effective windows).",
        "runner": "experiments/e68_xsmom_momswap_crypto.sh",
        "prefix": "e68_", "scout_prefix": "e68scout_",
        "models": ["ridge", "lgb_ktz", "catboost_ktz", "rf_ktz", "mlp_ktz"],
        "expected_arms": 10,
    },
    "E69": {
        "title": "Macro / cross-asset information set on v2.0-momswap",
        "idea": "The E68 sibling with a different information set: E68 added a "
                "cross-sectional momentum REGIME block, E69 adds EXTERNAL MACRO "
                "state. On top of v2.0-momswap (31f), add the 18 shared macro / "
                "cross-asset features (feature_macro_*: gold & silver returns "
                "20d/60d, S&P returns 5d/20d/60d, DXY dollar-index momentum "
                "5d/20d/60d, US Treasury yields y1/y2/y5/y10/y30, curve slopes "
                "1s10s/2s10s/5s30s; build_macro.py -> "
                "crypto/v2.0-momswap-macro, 49f), causal-percentile normalised "
                "across time and broadcast point-in-time (D-1). Like xsmom, macro "
                "is IDENTICAL across the cross-section on a date -> ~zero standalone "
                "within-era numerai_corr and INERT for ridge (the negative "
                "control); only trees/MLP can use it via regime gating / "
                "interactions. 10 arms = 5 models x {base v2.0-momswap, macro "
                "v2.0-momswap-macro}, tuned from scratch, uniform n_iter=50, same "
                "cadence (rolling 130/130, embargo auto=20, 5 folds, seed 42, "
                "target_binned_return_20). A result = macro beats base at paired "
                "|t|>=2 on a tree/MLP; prior is a null (the macro block's own note "
                "reports ~zero standalone IC, help only via interactions).",
        "runner": "experiments/e69_macro_momswap_crypto.sh",
        "prefix": "e69_", "scout_prefix": "e69scout_",
        "models": ["ridge", "lgb_ktz", "catboost_ktz", "rf_ktz", "mlp_ktz"],
        "expected_arms": 10,
    },
    "E70": {
        "title": "Engineered allfeat-style block on v2.0-momswap-macro",
        "idea": "Does the allfeat_pp recipe help on top of momswap-macro? "
                "build_momswap_eng.py adds, retargeted to the swapped set (which "
                "dropped RSI/base-momentum): tenc (1, causal lag-20 symbol "
                "target-encoding), onehot (752 symbol dummies), rollsel (87, "
                "rolling means {5,20,60} of the 17 momentum + 10 macro-return + 2 "
                "volatility; RSI absent so dropped), spread (12, term-structure "
                "differences within each momentum/macro family), interact (24 = "
                "accel + adapted products with feature_mom_ret_28d standing in for "
                "the removed feature_momentum, PLUS 12 momentum x macro-momentum "
                "products = crypto trend gated by the macro regime) -> "
                "crypto/v2.0-momswap-macro-eng (925f). 10 arms = 5 models x {base "
                "v2.0-momswap-macro (49f), eng (925f)}, from scratch, uniform "
                "n_iter=50, same cadence. Onehot/tenc give symbol identity, "
                "momXmacro gives regime gating -- both work via INTERACTIONS "
                "(trees/MLP), less a linear model. A result = eng beats base at "
                "paired |t|>=2; prior is a null (11 feature blocks tried on this "
                "panel, none clears the raw set at |t|>=2).",
        "runner": "experiments/e70_eng_momswap_macro_crypto.sh",
        "prefix": "e70_", "scout_prefix": "e70scout_",
        "models": ["ridge", "lgb_ktz", "catboost_ktz", "rf_ktz", "mlp_ktz"],
        "expected_arms": 10,
    },
    "E71": {
        "title": "Interactions-only block on v2.0-momswap-macro (the E70 follow-up)",
        "idea": "E70 dumped the full 925f allfeat block and it was null-to-negative "
                "-- the 752 onehot dummies crushed ridge/MLP on CORR (-0.053/-0.040 "
                "at |t|>2), the boosters showed only a slight non-significant +MMC "
                "(~0.006, t<1). E71 strips it to JUST the 24-column interact block "
                "(build_momswap_eng.py --blocks interact -> "
                "crypto/v2.0-momswap-macro-xinteractions, 73f): 6 accel + 6 adapted "
                "products (feature_mom_ret_28d stands in for the removed "
                "feature_momentum) + 12 momentum x macro-momentum products (crypto "
                "momentum GATED by the macro regime, a per-symbol cross term that "
                "CAN move a within-date rank, so ridge is no longer a pure negative "
                "control). 10 arms = 5 models x {base v2.0-momswap-macro (49f), xint "
                "(73f)}, from scratch, uniform n_iter=50, same cadence. A result = "
                "xint beats base at paired |t|>=2; tests whether the boosters' E70 "
                "hint firms up once the dummy noise is removed. Prior: small effect "
                "at most, likely a tighter null.",
        "runner": "experiments/e71_xinteractions_momswap_macro_crypto.sh",
        "prefix": "e71_", "scout_prefix": "e71scout_",
        "models": ["ridge", "lgb_ktz", "catboost_ktz", "rf_ktz", "mlp_ktz"],
        "expected_arms": 10,
    },
    "E72": {
        "title": "Carver trend-following stack vs the raw 22",
        "idea": "Bottom-line test of the whole engineering stack against the "
                "original raw 22. crypto/v2.0-momswap-macro-carver (64f) = the "
                "momentum swap (14 non-momentum base + 17 literature momentum) + 18 "
                "macro/cross-asset (incl. DXY momentum) + 15 Robert Carver-style "
                "TREND-FOLLOWING features (feature_tf_*: EWMAC crossovers "
                "2_8/4_16/8_32/16_64/32_128, breakouts 20/40/80/160, Bollinger-z "
                "20/40/80, Clenow 60/90, new-high-20-in-5). E72 pairs it against "
                "crypto/v2.0 (raw 22, the base). 10 arms = 5 models x {base v2.0, "
                "carver}, from scratch, uniform n_iter=50, same cadence (rolling "
                "130/130, embargo auto=20, 5 folds, seed 42, target_binned_return_20). "
                "Whole-stack comparison (many blocks differ at once, incl. the raw "
                "momentum proxies being replaced) -- the deployment question 'is the "
                "engineered 64 better than the raw 22', not a single-block ablation. "
                "A result = carver beats raw at paired |t|>=2; prior is a null "
                "(no engineered block has beaten the raw 22 on this panel at |t|>=2).",
        "runner": "experiments/e72_carver_vs_raw_crypto.sh",
        "prefix": "e72_", "scout_prefix": "e72scout_",
        "models": ["ridge", "lgb_ktz", "catboost_ktz", "rf_ktz", "mlp_ktz"],
        "expected_arms": 10,
    },
    "E73": {
        "title": "litmom with base masked on momentum-missing rows (mommask), 3-way",
        "idea": "crypto/v2.0-litmom-mommask = litmom (39f) with the 22 BASE features "
                "set to neutral 0.5 in ~17% of cells, CONCENTRATED on rows where the "
                "momentum block is missing (P(base masked | momentum missing)=0.996 "
                "vs 0.263 when present; ~11 of 22 base features masked per masked "
                "row); the 17 momentum columns are identical to litmom. So on the "
                "~22% no-spot rows that already lean entirely on the base block, "
                "about half the base is also hidden. Masking only removes info (0.5 "
                "neutral) so it is leakage-safe. E73 runs 5 models on mommask, from "
                "scratch, uniform n_iter=50 at EXACTLY E65's protocol (rolling "
                "130/130, embargo auto=20, 5 folds, seed 42, target_binned_return_20), "
                "then compares THREE-WAY against v2.0 (e65_*_base) and litmom "
                "(e65_*_litmom), reused from E65 -- so only the 5 mommask arms run. "
                "Prior: masking base info should not help numerai_corr; a null-or-"
                "worse (esp. vs litmom) is expected, and a significant drop quantifies "
                "how much the base block carries the no-spot names.",
        "runner": "experiments/e73_litmom_mommask_crypto.sh",
        "prefix": "e73_", "scout_prefix": "e73scout_",
        "models": ["ridge", "lgb_ktz", "catboost_ktz", "rf_ktz", "mlp_ktz"],
        "expected_arms": 5,
    },
    "E74": {
        "title": "Realised-volatility estimator block vs the raw 22",
        "idea": "Does a proper volatility block help on top of the base's two crude "
                "volatility features? crypto/v2.0-vol (44f) = the raw 22 + 22 "
                "realised-volatility estimators (feature_vol_*) computed from spot "
                "OHLCV over a hyperparameter grid: four estimators x their lookback -- "
                "squared-returns realised variance (feature_vol_sqret_{5,10,20,40,60,"
                "120}d), EWMA/RiskMetrics variance (feature_vol_ewma_lam{90,94,97,99}), "
                "Parkinson high/low range (feature_vol_park_{5,10,20,40,60,120}d), and "
                "Yang-Zhang full-OHLC (feature_vol_yz_{5,10,20,40,60,120}d, the only "
                "classical estimator robust to drift and opening gaps). All per-symbol, "
                "computed raw from spot, attached as-of <= D-1, then rank-binned per "
                "date (build_vol.py -> volatility_features.py, the first feature module "
                "that reads OHLC not close alone). Coverage ~82-89% of panel rows (the "
                "no-spot memecoins are neutral-filled). E74 pairs it against crypto/v2.0 "
                "(raw 22, base). 10 arms = 5 models x {base v2.0 (22f), vol v2.0-vol "
                "(44f)}, from scratch, uniform n_iter=50, same cadence (rolling 130/130, "
                "embargo auto=20, 5 folds, seed 42, target_binned_return_20). Isolate "
                "the block alone with --feature-include '^feature_vol_'. A result = vol "
                "beats raw at paired |t|>=2; prior is a null (no engineered block has "
                "beaten the raw 22 on this panel at |t|>=2), and the base already "
                "carries feature_volatility_{20,60}d, so the block must add over those.",
        "runner": "experiments/e74_vol_vs_raw_crypto.sh",
        "prefix": "e74_", "scout_prefix": "e74scout_",
        "models": ["ridge", "lgb_ktz", "catboost_ktz", "rf_ktz", "mlp_ktz"],
        "expected_arms": 10,
    },
    "E75": {
        "title": "momswap-macro mommask, 3-way vs momswap-macro + v2.0",
        "idea": "The momswap-macro analog of E73's mommask (E74 was already taken by "
                "the vol study, so this is E75). crypto/v2.0-momswap-macro-mommask "
                "(49f) = momswap-macro with features set to neutral 0.5 concentrated "
                "on momentum-missing rows (P(base masked|mom missing)=0.961) -- unlike "
                "E73 it masks ALL groups: base ~17%, momentum ~10%, macro ~34% of "
                "cells (real->0.5, info removed; 5.27M extra neutral cells), leakage-"
                "safe. 5 models on mommask, from scratch, n_iter=50 at the shared "
                "protocol (rolling 130/130, embargo auto=20, 5 folds, seed 42, "
                "target_20), compared 3-way vs momswap-macro (e70_*_base) and v2.0 "
                "(e72_*_base), reused. Prior: masking info should not help; null-or-"
                "worse. Shared mommask_core.sh via the e75 wrapper.",
        "runner": "experiments/e75_momswap_macro_mommask_crypto.sh",
        "prefix": "e75_", "scout_prefix": "e75scout_",
        "models": ["ridge", "lgb_ktz", "catboost_ktz", "rf_ktz", "mlp_ktz"],
        "expected_arms": 5,
    },
    "E76": {
        "title": "xinteractions mommask, 3-way vs xinteractions + v2.0",
        "idea": "The xinteractions analog. crypto/v2.0-momswap-macro-xinteractions-"
                "mommask (219f) = the 219-feature xinteractions set (momswap-macro + "
                "170 macro-mom x crypto-mom products) with features masked to neutral "
                "0.5 concentrated on momentum-missing rows. 5 models from scratch, "
                "n_iter=50 at the shared protocol, compared 3-way vs xinteractions "
                "(e71_*_xint) and v2.0 (e72_*_base), reused. e71_ridge_xint was "
                "missing from E71 and is run separately to complete the ridge cell. "
                "Prior: null-or-worse. Shared mommask_core.sh via e76.",
        "runner": "experiments/e76_xinteractions_mommask_crypto.sh",
        "prefix": "e76_", "scout_prefix": "e76scout_",
        "models": ["ridge", "lgb_ktz", "catboost_ktz", "rf_ktz", "mlp_ktz"],
        "expected_arms": 5,
    },
    "E77": {
        "title": "carver mommask, 3-way vs carver + v2.0",
        "idea": "The carver analog. crypto/v2.0-momswap-macro-carver-mommask (64f) = "
                "the carver set (momswap-macro + 15 Carver/Clenow trend-following "
                "features) with features masked to neutral 0.5 concentrated on "
                "momentum-missing rows. 5 models from scratch, n_iter=50 at the "
                "shared protocol, compared 3-way vs carver (e72_*_carver) and v2.0 "
                "(e72_*_base), reused. Prior: null-or-worse. Shared mommask_core.sh "
                "via e77.",
        "runner": "experiments/e77_carver_mommask_crypto.sh",
        "prefix": "e77_", "scout_prefix": "e77scout_",
        "models": ["ridge", "lgb_ktz", "catboost_ktz", "rf_ktz", "mlp_ktz"],
        "expected_arms": 5,
    },
    "E78": {
        "title": "vol mommask, 3-way vs vol + v2.0",
        "idea": "The volatility analog of the mommask sweep (E73/E75/E76/E77), keyed "
                "on the vol block instead of momentum. crypto/v2.0-vol-mommask (44f) = "
                "the vol set (raw 22 + 22 feature_vol_ realised-volatility estimators) "
                "with the WHOLE row set to neutral 0.5 wherever any of the 22 vol "
                "features is missing -- build_mommask --gate created --require all "
                "--neutralize all, the same recipe as the others but gating on "
                "feature_vol_. 90,164/514,696 rows gated (17.5%): the no-spot names "
                "plus rows with <120d history (the longest vol window; that is why it "
                "gates less than litmom-mommask's 34.4%, whose feature_mom_ret_12_1 "
                "needs 360d). Masking only removes information (real->0.5), so it is "
                "leakage-safe. 5 models from scratch, n_iter=50 at the shared protocol "
                "(rolling 130/130, embargo auto=20, 5 folds, val_frac 0.3, seed 42, "
                "target_binned_return_20), compared 3-way vs vol (e74_*_vol) and v2.0 "
                "(e72_*_base), reused -- so only the 5 mommask arms run (E74 must be on "
                "disk for the vol cells). Shared mommask_core.sh via e78. Prior: "
                "masking information should not help numerai_corr; null-or-worse, and a "
                "drop quantifies how much the vol block carries the no-spot/young names.",
        "runner": "experiments/e78_vol_mommask_crypto.sh",
        "prefix": "e78_", "scout_prefix": "e78scout_",
        "models": ["ridge", "lgb_ktz", "catboost_ktz", "rf_ktz", "mlp_ktz"],
        "expected_arms": 5,
    },
    "E79": {
        "title": "xinteractions un-gated (fillmask==raw 219f), 3-way vs mommask + v2.0",
        "idea": "The one non-redundant fillmask. build_mommask --mode fill replaces "
                "ONLY the missing (NaN) cells with 0.5 and keeps present values -- "
                "which is EXACTLY what the loader (fill_missing_features, 0.5) already "
                "does, so a fillmask dataset is byte-identical AS LOADED to its raw "
                "parent (verified for all 5). Four fillmask datasets therefore "
                "reproduce E65/E70/E72/E74 exactly and are NOT re-run. xinteractions "
                "is the exception: crypto/v2.0-momswap-macro-xinteractions was rebuilt "
                "73f->219f AFTER E71 ran at 73f, so no un-gated 219f run exists (E76 "
                "ran the 219f GATED block but reused the 73f e71_*_xint as 'parent', a "
                "feature-count mismatch). E79 runs the 5 models from scratch on "
                "crypto/v2.0-momswap-macro-xinteractions-fillmask (219f, == raw 219f "
                "as loaded), n_iter=50 at the shared protocol, and reports a clean "
                "3-way: v2.0 (e72_*_base) / mommask (e76_*_mommask, gated) / fillmask "
                "(this, un-gated). Answers whether cell-level fill beats whole-row "
                "gating on the 219f interactions block, and supplies the proper "
                "un-gated 219f baseline. Shared mommask_core.sh via e79 (VARIANT=fillmask).",
        "runner": "experiments/e79_xinteractions_fillmask_crypto.sh",
        "prefix": "e79_", "scout_prefix": "e79scout_",
        "models": ["ridge", "lgb_ktz", "catboost_ktz", "rf_ktz", "mlp_ktz"],
        "expected_arms": 5,
    },
    "E80": {
        "title": "inflation-expectations (breakeven) macro block vs v2.0 + momswap-macro",
        "idea": "The direct sibling of E69 (macro), keyed on inflation. "
                "crypto/v2.0-momswap-macro-infl (61f) = momswap-macro (49f) + 12 "
                "breakeven-inflation (BEI) features: market-implied inflation "
                "expectations at 5y/10y/30y/5y5y-forward plus their 20d and 60d "
                "changes. feature_macro_ prefix, DAY-LEVEL broadcast (median 1 "
                "distinct value/date, 0 NaN, causal trailing percentile + as-of "
                "attach) -- so like E69's macro it is INERT for ridge on a within-date "
                "rank metric (negative control) and can only help via tree/MLP "
                "interactions. 5 models from scratch, n_iter=50 at the shared protocol "
                "(rolling 130/130, embargo auto=20, 5 folds, val_frac 0.3, seed 42, "
                "target_binned_return_20), reported 3-way: vs raw v2.0 (e72_*_base, "
                "the requested baseline) and vs momswap-macro (e70_*_base, to isolate "
                "the 12 BEI features' marginal value), both reused. Shared "
                "mommask_core.sh via e80 (VARIANT=infl). Prior: ~zero standalone "
                "within-era IC; null-or-marginal like every macro/engineered block.",
        "runner": "experiments/e80_infl_momswap_macro_crypto.sh",
        "prefix": "e80_", "scout_prefix": "e80scout_",
        "models": ["ridge", "lgb_ktz", "catboost_ktz", "rf_ktz", "mlp_ktz"],
        "expected_arms": 5,
    },
    "E81": {
        "title": "inflation block on raw baseline: raw+12 BEI (34f) vs raw v2.0",
        "idea": "crypto/v2.0-infl (rebuilt 2026-09-29) = raw 22 + 12 breakeven-"
                "inflation features (feature_macro_bei_* levels + 20d/60d changes) = "
                "34f, a clean SUPERSET of raw. The clean isolation of inflation's "
                "marginal value on the DEPLOYED baseline -- the better-controlled "
                "sibling of E80, which buried the same 12 BEI feats in the 61f "
                "momswap-macro stack. The 12 BEI columns are DAY-LEVEL (inert for "
                "ridge on the within-date rank metric) but the raw 22 restore the "
                "cross-section (289 distinct feature-vectors/date, NOT degenerate); so "
                "ridge ~ raw and only trees/MLP can use inflation as a regime tilt. "
                "(An earlier build of this dataset was inflation-ONLY/12f and "
                "within-date degenerate; it was rebuilt to append onto raw before this "
                "ran.) 5 models from scratch, n_iter=50 at the shared protocol, "
                "reported 3-way vs raw v2.0 (e72_*_base, requested baseline) and "
                "momswap-macro-infl (e80_*_infl), both reused. Shared mommask_core.sh "
                "via e81 (VARIANT=inflraw). Prior: null, like every macro/inflation "
                "block on this within-date metric.",
        "runner": "experiments/e81_inflonly_vs_raw_crypto.sh",
        "prefix": "e81_", "scout_prefix": "e81scout_",
        "models": ["ridge", "lgb_ktz", "catboost_ktz", "rf_ktz", "mlp_ktz"],
        "expected_arms": 5,
    },
    "E82": {
        "title": "kitchen-sink combo (raw+vol+infl+carver+ix, 753f) vs raw v2.0",
        "idea": "Does stacking every individually-null engineered block finally beat "
                "raw? crypto/v2.0-vol-infl-carver-ix-fillmask (753f), a clean superset "
                "of raw: raw 22 + feature_vol_ 22 (E74) + feature_macro_bei_ 12 "
                "(inflation, E80/E81) + feature_tf_ 15 (Carver, E72) + feature_ix_ 682 "
                "(interactions -- dominates the count). fillmask = missing cells "
                "pre-filled to 0.5 (== the loader's own fill; no non-fillmask twin, so "
                "this is the canonical form as loaded). NOT within-date degenerate (300 "
                "distinct feature-vectors/date). 5 models from scratch, n_iter=50 at the "
                "shared protocol, reported 3-way vs raw v2.0 (e72_*_base, the requested "
                "baseline) and momswap-macro (e70_*_base, a mid-size engineered stack "
                "for reference -- not nested), both reused. Shared mommask_core.sh via "
                "e82 (VARIANT=combo). Prior (E70 925f eng, E71/E79 219f xint): a huge "
                "interaction count DROWNS ridge (t<-2.7) and hurts MLP while trees stay "
                "~flat; unlikely to beat raw.",
        "runner": "experiments/e82_vol_infl_carver_ix_combo_crypto.sh",
        "prefix": "e82_", "scout_prefix": "e82scout_",
        "models": ["ridge", "lgb_ktz", "catboost_ktz", "rf_ktz", "mlp_ktz"],
        "expected_arms": 5,
    },
    "E83": {
        "title": "Frozen TabPFN backbone + a trained 5-class head (E[y|x] readout)",
        "idea": "The GENTLE adaptation E44/E45 lacked. Full fine-tuning corrupted "
                "TabPFN's meta-learned prior and HURT (E44 CRPS+MSE −0.027 t−3.02; "
                "E45 CORR/MMC also worse). Here the backbone is FROZEN (vendored "
                "checkpoint untouched) and only a NEW head trains: a Linear over the "
                "softmax'd bar-distribution (~5000 bins) → 5 classes for the target "
                "bins {0,.25,.5,.75,1} → softmax → E[y|x]. The signal is the "
                "CONTINUOUS bounded expectation, NOT a hard label (numerai_corr is "
                "rank-based; a hard 5-level output would tie ~245 coins/era and "
                "destroy rank resolution — 'discrete' lives in the head + CE loss, "
                "not the emitted number). Head trained with cross-entropy on the "
                "leak-safe pre-2024-06-27 pool. Eval = per-date walk-forward "
                "(context = 130 dates before T−20, subsample 4096); ONE forward per "
                "date yields BOTH e83_head (head E[y|x]) and e83_head_base (raw "
                "bar-dist mean = matched n_est=1 zero-shot, validated ≈ E19). "
                "Pairing head vs base isolates the HEAD exactly; also vs E19. "
                "src/analysis/tabpfn_head.py. Numbered E83 because a concurrent "
                "session took E82 (combo).",
        "runner": "src/analysis/tabpfn_head.py",
        "prefix": "e83_", "scout_prefix": None,
        "models": ["tabpfn_head"], "expected_arms": 2,
    },
    "E84": {
        "title": "TabPFN zero-shot AND frozen+head on each of CU_SA_IA_BO_01's 8 feature-sets",
        "idea": "E19/E83 established TabPFN zero-shot beats fine-tuning and beats a "
                "trained head -- but only ON fenccausal. This sweeps the 8 "
                "feature-sets that compose the deployed slot CU_SA_IA_BO_01 (raw, "
                "fenccausal, allfeat_pp, and the 5 ridge-quintet BLOCKS onehot / "
                "tenc / interact / size / price, the last five as feature-include "
                "regexes) and, for each, runs (a) TabPFN zero-shot at E19's config "
                "(n_est 4, ctx 4096, rolling 130/130, embargo 20, seed 42) and (b) "
                "the E83 frozen-backbone + trained 5-class head (which also emits "
                "its matched n_est=1 zero-shot base). Answers: which feature-set is "
                "best for TabPFN zero-shot, and does the head EVER beat its base on "
                "any block (E83 found it neutral on fenccausal). raw/fenccausal/"
                "allfeat_pp zero-shot reuse E19's e19_raw/e19_fenccausal/"
                "e19_allfeat_pp; 5 new zero-shot + 8 head runs. e84_zs_* (run_forecast) "
                "+ e84_head_* (tabpfn_head).",
        "runner": "/home/danielco/e84_chain.sh",
        "prefix": "e84_", "scout_prefix": None,
        "models": ["tabpfn", "tabpfn_head"], "expected_arms": 21,
    },
    "E85": {
        "title": "combo + causal per-symbol means (1506f) vs combo (753f) + v2.0",
        "idea": "Does a CAUSAL per-symbol expanding-mean twin of every kitchen-sink "
                "feature help over the kitchen sink? crypto/v2.0-vol-infl-carver-ix-"
                "fillmask-fenccausal (1506f), a clean superset of the E82 combo (753f): "
                "it appends a _symmean column for EVERY combo feature (raw 22->44, "
                "feature_vol_ 22->44, feature_macro_bei_ 12->24, feature_tf_ 15->30, "
                "feature_ix_ 682->1364). Each _symmean is the mean of that symbol's OWN "
                "PAST values (a row never enters its own encoding), leak-safe by "
                "construction -- the fenccausal idea behind IA_01 (best MLP slot), here "
                "on the whole 753f stack instead of the raw 22. Biggest feature set run "
                "to date (1506f). 5 models from scratch, n_iter=50 at the shared "
                "protocol, reported 3-way vs combo (e82_*_combo, the requested baseline) "
                "and v2.0 (e72_*_base), both reused. Shared mommask_core.sh via e85 "
                "(VARIANT=fenc). Numbered E85 -- a concurrent session took E83/E84 "
                "(TabPFN) mid-work (id-collision hazard, cf. E74). Prior: the combo "
                "already trailed raw (interactions drown signal), so 1506f is unlikely "
                "to beat the combo; watch the mlp arm, since fenccausal is the one block "
                "that has genuinely helped an MLP.",
        "runner": "experiments/e85_combo_fenccausal_crypto.sh",
        "prefix": "e85_", "scout_prefix": "e85scout_",
        "models": ["ridge", "lgb_ktz", "catboost_ktz", "rf_ktz", "mlp_ktz"],
        "expected_arms": 5,
    },
    "E86": {
        "title": "diverse-primitives bake-off: 7 raw groups x 5 models from scratch, rank + ensembles",
        "idea": "Tune every model class FROM SCRATCH on each primitive feature GROUP "
                "of the raw 22, rank the (model x group) cells, and screen ensembles. "
                "The user's g1_diverse_primitives.json never reached disk, so the "
                "groups are the raw-22 primitive families that partition the 22 "
                "exactly: momentum(2), volatility(4=volatility+bollinger), rsi(2), "
                "sharpe(2), volume(4), size(4=market_cap), price_ma(4=close_). Each is "
                "a --feature-include regex on crypto/v2.0 (one dataset -> one clean "
                "common window). 7 groups x 5 models (ridge, lgb_ktz, catboost_ktz, "
                "rf_ktz, mlp_ktz) = 35 from-scratch runs at the shared protocol "
                "(rolling 130/130, embargo auto=20, 5-fold, val_frac 0.3, seed 42, "
                "n_iter 50, target_binned_return_20). Each cell paired (NW lag 20) vs "
                "the FULL raw 22 (e72_*_base, reused) to show how much of raw's signal "
                "the group carries; ensemble screen over the 35 e86_* arms + book via "
                "report_html afterwards. Groups run concurrently (~2.5h). runner "
                "e86_group_bakeoff_crypto.sh. Prior: no single group should match full "
                "raw; the open question is which model best exploits which primitive "
                "and whether a cross-group/model blend beats the single best.",
        "runner": "experiments/e86_group_bakeoff_crypto.sh",
        "prefix": "e86_", "scout_prefix": "e86scout_",
        "models": ["ridge", "lgb_ktz", "catboost_ktz", "rf_ktz", "mlp_ktz"],
        "expected_arms": 35,
    },
    "E87": {
        "title": "SPONGE-cluster bake-off: 10 signed-spectral clusters x 5 models, rank + ensembles",
        "idea": "The E86 idea on the 753f combo, with DATA-DRIVEN feature groups. "
                "Tune every model class from scratch on each of the 10 SPONGE "
                "signed-spectral clusters (Cucuringu et al. AISTATS 2019; signed "
                "Pearson affinity, k=10 by silhouette) of crypto/v2.0-vol-infl-carver-"
                "ix-fillmask (753f), from the user's "
                "data/.../sponge_feature_groups.json. Clusters partition all 753 feats "
                "(sizes 330/176/132/45/24/22/12/4/4/4); each selected via a "
                "--feature-include anchored alternation of its exact feature names. 10 "
                "clusters x 5 models (ridge, lgb_ktz, catboost_ktz, rf_ktz, mlp_ktz) = "
                "50 from-scratch runs at the shared protocol (rolling 130/130, embargo "
                "auto=20, 5-fold, seed 42, n_iter 50, target_20). Each cell paired (NW "
                "lag 20) vs the FULL combo (e82_*_combo); ensemble screen over the 50 "
                "e87_* cells + book via report_html afterwards. Clusters run "
                "concurrently (CLUSTER_JOBS=5), ~5-6h. Prior: no single cluster beats "
                "the full combo (which itself trails raw); the questions are which "
                "model best exploits which signed-cluster and whether a cross-cluster "
                "blend diversifies. runner experiments/e87_sponge_bakeoff.py.",
        "runner": "experiments/e87_sponge_bakeoff.py",
        "prefix": "e87_", "scout_prefix": "e87scout_",
        "models": ["ridge", "lgb_ktz", "catboost_ktz", "rf_ktz", "mlp_ktz"],
        "expected_arms": 50,
    },
    "E88": {
        "title": "SPONGE-cluster bake-off on the 1506f causal-combo: 25 clusters x 5 models, rank + ensembles",
        "idea": "The E87 idea on the BIGGER causal-combo. Tune every model class "
                "from scratch on each of the 25 SPONGE signed-spectral clusters "
                "(Cucuringu et al. AISTATS 2019; signed Pearson affinity, k=25 by "
                "silhouette) of crypto/v2.0-vol-infl-carver-ix-fillmask-fenccausal "
                "(1506f), from the user's data/.../sponge_feature_groups.json. This "
                "is the 1506f twin of E87 (753f, 10 clusters, WITHOUT the causal "
                "per-symbol means): the feature universe here adds a leak-safe "
                "causal expanding per-symbol mean (_symmean) for every combo "
                "feature -- the fenccausal idea behind IA_01, the best MLP slot -- "
                "so each cluster mixes a primitive with its own symbol-level twin. "
                "The 25 clusters partition all 1506 feats EXACTLY (0 missing, 0 "
                "overlap; sizes 330/308/198/165/119/66/48/46/45/44/23/22/22/22/16/"
                "8/8/4/3/3/2/1/1/1/1), each selected via a --feature-include "
                "anchored alternation of its exact feature names. 7 of the 25 -- "
                "the pure day-level break-even-inflation clusters (sponge_02/03/06/"
                "14/19/21/24, 12 raw feature_macro_bei_* feats) -- are EXCLUDED "
                "from the fitted roster because a BEI series is one macro value per "
                "date broadcast to every coin, so those clusters are CONSTANT "
                "within each date and the within-date numerai_corr is undefined "
                "(ridge/lgb/catboost/rf cannot score a candidate; mlp fits only "
                "init noise ~0). The runner detects this data-drivenly (within-date "
                "nunique on a ~30-date sample) and NAMES the exclusion in the "
                "report; it reproduces the scout failures exactly and matches the "
                "E80/E81 BEI-inert prior. Leaves 18 active clusters x 5 models "
                "(ridge, lgb_ktz, catboost_ktz, rf_ktz, mlp_ktz) = 90 from-scratch "
                "runs at the shared protocol (rolling 130/130, embargo auto=20, "
                "5-fold, val_frac 0.3, seed 42, n_iter 50, target_20) -- identical "
                "to E85/E86/E87 so every cell is comparable to the book. Each cell "
                "paired (NW lag 20) vs the FULL 1506f combo (e85_*_fenc, reused); "
                "ensemble screen over the 90 e88_* cells + book via report_html "
                "afterwards. Clusters run concurrently (CLUSTER_JOBS=5). runner "
                "experiments/e88_sponge_fenccausal_bakeoff_crypto.py. Prior: no "
                "single cluster beats the full combo (which itself trails raw); the "
                "questions are which model best exploits which signed cluster and "
                "whether a cross-cluster/model blend diversifies.",
        "runner": "experiments/e88_sponge_fenccausal_bakeoff_crypto.py",
        "prefix": "e88_", "scout_prefix": "e88scout_",
        "models": ["ridge", "lgb_ktz", "catboost_ktz", "rf_ktz", "mlp_ktz"],
        "expected_arms": 90,
    },
    "E89": {
        "title": "SPONGE-cluster bake-off on the 1526f fenccausal-pairs combo: 25 clusters x 5 models",
        "idea": "The E87 bake-off on the biggest dataset: crypto/v2.0-vol-infl-carver-"
                "ix-fillmask-fenccausal-pairs (1526f = the 1506f fenccausal combo + 20 "
                "pair features), with 25 SPONGE signed-spectral clusters from its own "
                "sponge_feature_groups.json (k=25, partitioning all 1526; sizes "
                "406/220/216/182/154/.../1). Sibling of E87 (753f, 10 clusters) and the "
                "concurrent E88 (1506f fenccausal, no pairs, 18 clusters). 25 clusters "
                "x 5 models = 125 from-scratch runs at the shared protocol (rolling "
                "130/130, embargo auto=20, 5-fold, seed 42, n_iter 50, target_20), each "
                "selected via a --feature-include anchored alternation of its exact "
                "feature names. Each cell paired (NW lag 20) vs raw v2.0 (e72_*_base, "
                "the deployed baseline -- no full-1526f run exists, so raw is the "
                "anchor); ensemble screen over the 125 e89_* cells + book afterwards. "
                "Reuses the env-driven core e87_sponge_bakeoff.py via the e89 wrapper; "
                "CLUSTER_JOBS=4 to coexist with E87. Prior: no single cluster beats raw "
                "(the full stack already trails raw per E82/E85).",
        "runner": "experiments/e89_sponge_bakeoff_fenccausal_pairs.sh",
        "prefix": "e89_", "scout_prefix": "e89scout_",
        "models": ["ridge", "lgb_ktz", "catboost_ktz", "rf_ktz", "mlp_ktz"],
        "expected_arms": 125,
    },
    "E90": {
        "title": "reversal block vs raw v2.0: crypto/v2.0-rev (36f) vs v2.0 (22f)",
        "idea": "Classic block-vs-raw test on a reversal/mean-reversion block. "
                "crypto/v2.0-rev = raw 22 + 14 feature_rev_ features: short-term "
                "reversal (str_1/7/14d), MAX/lottery effect (max1/max5_28d), "
                "idiosyncratic vol (ivol_28d), return skew (skew_28d), Amihud "
                "illiquidity (amihud_28d), and mean-reversion oscillators (rsi_14d, "
                "bbz_20d, stoch_14d, cci_20d, dist_ma_20/50d). Clean superset of raw, "
                "all per-symbol (cross-sectional, not day-level -> scoreable). 5 models "
                "from scratch, n_iter=50 at the shared protocol, reported 3-way vs raw "
                "v2.0 (e72_*_base, the requested comparison) and vs the vol block "
                "(e74_*_vol, raw+22 vol estimators) as a free secondary -- does "
                "reversal beat the leading prior raw add-on (vol was +0.0053 CORR on "
                "catboost, ns)? Reuses the generic 3-way runner mommask_core.sh with "
                "VARIANT=rev. Prior: reversal signals overlap the raw rsi/bollinger, so "
                "null-or-marginal like every block tested; the question is whether "
                "short-horizon reversal adds anything the raw 22 lack.",
        "runner": "experiments/e90_rev_vs_raw_crypto.sh",
        "prefix": "e90_", "scout_prefix": "e90scout_",
        "models": ["ridge", "lgb_ktz", "catboost_ktz", "rf_ktz", "mlp_ktz"],
        "expected_arms": 5,
    },
    "E91": {
        "title": "cointegration block vs raw v2.0: crypto/v2.0-coint-fillmask (26f) vs v2.0 (22f)",
        "idea": "Block-vs-raw test on a cointegration / error-correction (stat-arb) "
                "block. crypto/v2.0-coint-fillmask = raw 22 + 4 feature_coint_ "
                "features: residual z-score at 60d/120d (distance from the "
                "cointegrating relationship), mean-reversion half-life (120d), and the "
                "ADF stationarity stat (120d). fillmask = missing cells pre-filled to "
                "0.5 (== the loader's own fill, so as-loaded == a raw-coint dataset). "
                "Clean superset of raw, per-symbol/binned (~5 values/date -> scoreable, "
                "not day-level degenerate). 5 models from scratch, n_iter=50 at the "
                "shared protocol, reported 3-way vs raw v2.0 (e72_*_base, the requested "
                "comparison) and vs the vol block (e74_*_vol, the leading prior raw "
                "add-on -- same secondary as E90, so reversal and cointegration are "
                "comparable). Reuses mommask_core.sh with VARIANT=coint. Prior: "
                "null-or-marginal like every block; the question is whether a mean-"
                "reversion/stat-arb signal adds what momentum/vol/reversal did not.",
        "runner": "experiments/e91_coint_vs_raw_crypto.sh",
        "prefix": "e91_", "scout_prefix": "e91scout_",
        "models": ["ridge", "lgb_ktz", "catboost_ktz", "rf_ktz", "mlp_ktz"],
        "expected_arms": 5,
    },
    "E92": {
        "title": "BTC-beta block vs raw: crypto/v2.0-beta (raw 22 + 3 BTC-beta) vs v2.0, 5 models from scratch",
        "idea": "Does a coin's rolling market beta to BTC help the raw panel? "
                "crypto/v2.0-beta is a STRICT SUPERSET of crypto/v2.0 -- the raw 22 "
                "plus exactly 3 new features, feature_beta_btc_30d/_60d/_90d (each "
                "coin's rolling beta to Bitcoin over 30/60/90 days). So this is a "
                "clean leave-the-rest-fixed ablation of the BTC-beta block: the only "
                "difference between an e92_<m>_beta arm and its reused raw baseline "
                "e72_<m>_base is those 3 columns. 5 models (ridge, lgb_ktz, "
                "catboost_ktz, rf_ktz, mlp_ktz) tuned FROM SCRATCH on v2.0-beta at "
                "the shared protocol (rolling 130/130, embargo auto=20, 5-fold, "
                "val_frac 0.3, seed 42, n_iter 50, target_binned_return_20, era 1) "
                "-- identical to e72_*_base, so each cell pairs validly (NW lag 20) "
                "against its raw twin and is comparable to the book. The raw side is "
                "REUSED (e72_*_base), not re-run; only the 5 beta arms are fit (~1-3h, "
                "25-feature sets are cheap). runner "
                "experiments/e92_beta_vs_raw_crypto.sh. Prior: BTC-beta is a "
                "market/regime signal with ~zero standalone within-date IC (like the "
                "macro/inflation blocks E69/E80/E81), so expect null-to-marginal on "
                "ridge and a possible small tree/MLP interaction lift at best.",
        "runner": "experiments/e92_beta_vs_raw_crypto.sh",
        "prefix": "e92_", "scout_prefix": "e92scout_",
        "models": ["ridge", "lgb_ktz", "catboost_ktz", "rf_ktz", "mlp_ktz"],
        "expected_arms": 5,
    },
    "E93": {
        "title": "betting-against-beta (short-constraint) block vs raw: crypto/v2.0-bab (31f) vs v2.0",
        "idea": "Operationalizes the Miller/Hong-Sraer 'speculative betas' anomaly for "
                "a short-constrained crypto market. crypto/v2.0-bab = raw 22 + 9 BAB "
                "features (3 windows 30/60/90d x {beta_btc, beta x Amihud-illiquidity, "
                "beta x realised-vol}). The interactions are the short-constraint / "
                "disagreement conditioning: high-beta coins that are ALSO hard-to-short "
                "(illiquid) and high-disagreement (high vol) are overpriced by optimists "
                "-> expected LOW forward return. Products formed from per-date centered "
                "percentiles (robust to Amihud skew), then binned; per-symbol, "
                "point-in-time (lag 1), clean superset of raw. Distinct from the "
                "concurrent E92 (crypto/v2.0-beta, 25f, beta-only) -- E93 carries the "
                "short-constraint INTERACTIONS, the novel content. 5 models from "
                "scratch, n_iter=50 at the shared protocol, reported 3-way vs raw v2.0 "
                "(e72_*_base, requested) and vs the vol block (e74_*_vol, same secondary "
                "as E90/E91). Reuses mommask_core.sh with VARIANT=bab. Prior: beta and "
                "its interactions are collinear with the raw volatility/volume/"
                "market_cap, so the honest risk is redundancy; the test is whether the "
                "short-constraint interaction carries INCREMENTAL signal, and whether "
                "plain-beta IC is negative as the theory predicts. Builders "
                "bab_features.py + build_bab.py.",
        "runner": "experiments/e93_bab_vs_raw_crypto.sh",
        "prefix": "e93_", "scout_prefix": "e93scout_",
        "models": ["ridge", "lgb_ktz", "catboost_ktz", "rf_ktz", "mlp_ktz"],
        "expected_arms": 5,
    },
    "E94": {
        "title": "futures-basis & funding block vs raw: crypto/v2.0-basis-fillmask (32f) vs v2.0",
        "idea": "The FIRST genuinely new data class in this program -- perp funding + "
                "spot-futures basis, not a re-transform of the 22. "
                "crypto/v2.0-basis-fillmask = raw 22 + 10 features: feature_basis_pct, "
                "basis_ma_20d, basis_z_20d, basis_z_60d, basis_chg_5d/20d, "
                "feature_funding_rate, funding_ma_7d, funding_ma_30d, funding_z_30d. "
                "This is the DIRECT short-constraint / carry measure the E93 (BAB) "
                "post-mortem flagged as the real unlock: persistently positive funding "
                "= crowded longs / costly shorts, where high-beta overpricing should "
                "concentrate; a coin with no listed perp has no funding and is "
                "neutral-filled, and that absence is itself the hard-to-short signal. "
                "Per-symbol, binned (~5/date, not degenerate), point-in-time "
                "(fillmask = loader fill). 5 models from scratch, n_iter=50 at the "
                "shared protocol, reported 3-way vs raw v2.0 (e72_*_base, requested) "
                "and vs the vol block (e74_*_vol, same secondary as E90/E91/E93). "
                "Reuses mommask_core.sh with VARIANT=basis. Built on a user request to "
                "run whenever crypto/v2.0-basis-fillmask finished building. This is the "
                "experiment most likely to add over raw, since funding/basis is "
                "information the price-derived 22 do not contain.",
        "runner": "experiments/e94_basis_vs_raw_crypto.sh",
        "prefix": "e94_", "scout_prefix": "e94scout_",
        "models": ["ridge", "lgb_ktz", "catboost_ktz", "rf_ktz", "mlp_ktz"],
        "expected_arms": 5,
    },
    "E95": {
        "title": "coint+rev+basis stack vs raw: crypto/v2.0-coint-rev-basis-fillmask (50f) vs v2.0",
        "idea": "Does the COMBINED stat-arb / microstructure stack beat raw where "
                "each block alone did not? crypto/v2.0-coint-rev-basis-fillmask is a "
                "STRICT SUPERSET of crypto/v2.0 -- the raw 22 plus 28 features in "
                "four families: coint (4: ADF-120d, half-life-120d, residual-z at "
                "60d/120d -- cointegration / error-correction stat-arb), rev (14: "
                "short-term reversal -- rsi/stoch/cci/amihud/ivol/max1/max5/skew/"
                "str_{1,7,14}d/dist_ma_{20,50}d/bbz_20d), basis (6: futures-spot "
                "basis pct/ma/chg/z) and funding (4: perp funding rate/ma/z). "
                "fillmask = missing cells pre-filled to 0.5 (== the loader's own "
                "fill), so as loaded it is a clean raw+28 superset. The only "
                "difference between an e95_<m>_crb arm and its reused raw baseline "
                "e72_<m>_base is those 28 columns. This is the COMBINATION of the "
                "individually-tested blocks E91 (coint, +4), E94 (basis/funding) and "
                "E90 (reversal). 5 models (ridge, lgb_ktz, catboost_ktz, rf_ktz, "
                "mlp_ktz) tuned FROM SCRATCH at the shared protocol (rolling 130/130, "
                "embargo auto=20, 5-fold, val_frac 0.3, seed 42, n_iter 50, "
                "target_binned_return_20, era 1) -- identical to e72_*_base, so each "
                "cell pairs validly (NW lag 20) vs its raw twin and is comparable to "
                "the book. Raw side REUSED (e72_*_base), not re-run; 5 arms to fit. "
                "runner experiments/e95_coint_rev_basis_vs_raw_crypto.sh. Prior: each "
                "constituent block was null-or-marginal vs raw (E90/E91/E94); the "
                "open question is whether stacking the reversal + stat-arb + futures "
                "microstructure signals together clears the bar -- or, like the big "
                "engineered combos (E82/E85), a wide add-on just dilutes the raw "
                "panel (cf. the BTC-beta block E92, which HURT at |t|>2).",
        "runner": "experiments/e95_coint_rev_basis_vs_raw_crypto.sh",
        "prefix": "e95_", "scout_prefix": "e95scout_",
        "models": ["ridge", "lgb_ktz", "catboost_ktz", "rf_ktz", "mlp_ktz"],
        "expected_arms": 5,
    },
    "E96": {
        "title": "coint+rev+basis+mom+carver stack vs raw: crypto/v2.0-coint-rev-basis-mom-carver-fillmask (82f) vs v2.0",
        "idea": "The widest stat-arb + trend add-on: does E95's coint+rev+basis "
                "(50f) PLUS the momentum and Carver trend blocks beat raw? "
                "crypto/v2.0-coint-rev-basis-mom-carver-fillmask is a STRICT SUPERSET "
                "of crypto/v2.0 -- raw 22 + 60 features in six families: coint (4), "
                "rev (14, short-term reversal), basis (6, futures-spot), funding (4, "
                "perp), mom (17, literature momentum incl. Tzotchev robust trend; cf. "
                "E63/E66/E67) and tf (15, Carver/Clenow trend-following; cf. E72). "
                "fillmask == the loader's own 0.5 fill, so as loaded it is a clean "
                "raw+60 superset. The only difference between an e96_<m>_crbmc arm "
                "and its reused raw baseline e72_<m>_base is those 60 columns. 5 "
                "models (ridge, lgb_ktz, catboost_ktz, rf_ktz, mlp_ktz) tuned FROM "
                "SCRATCH at the shared protocol (rolling 130/130, embargo auto=20, "
                "5-fold, val_frac 0.3, seed 42, n_iter 50, target_binned_return_20, "
                "era 1) -- identical to e72_*_base, so each cell pairs validly (NW "
                "lag 20) vs its raw twin and is comparable to the book. Raw side "
                "REUSED (e72_*_base), not re-run; 5 arms to fit. runner "
                "experiments/e96_coint_rev_basis_mom_carver_vs_raw_crypto.sh. Prior: "
                "the individual blocks (coint E91, basis E94, reversal E90, momentum "
                "E66/E67, carver E72) were each null-or-marginal vs raw; a 60-column "
                "add-on is squarely in the width where ridge gets diluted (E82/E85) "
                "and E92/E95 found null-to-negative -- watch whether the momentum + "
                "trend blocks rescue it on the tree/MLP side or sink it further.",
        "runner": "experiments/e96_coint_rev_basis_mom_carver_vs_raw_crypto.sh",
        "prefix": "e96_", "scout_prefix": "e96scout_",
        "models": ["ridge", "lgb_ktz", "catboost_ktz", "rf_ktz", "mlp_ktz"],
        "expected_arms": 5,
    },
    "E97": {
        "title": "crbmc + CURATED interactions vs raw (and vs xfull E98): v2.0-crbmc-xcurated-fillmask (98f)",
        "idea": "Curated-vs-full interaction expansion on the crbmc combined-signal "
                "base. crypto/v2.0-crbmc-xcurated-fillmask (98f) = crbmc base (raw 22 + "
                "coint 4 + rev 14 + basis 6 + funding 4 + mom 17 + carver/tf 15 = 82) + "
                "16 CURATED pairwise interactions (feature_x2_). 5 models from scratch, "
                "n_iter=50 at the shared protocol, reported 3-way vs raw v2.0 "
                "(e72_*_base, requested) and vs crbmc-xfull (e98_*_xfull, 2856f) -- so "
                "curated (E97) and full (E98) each pair vs raw AND vs each other. "
                "Reuses mommask_core.sh VARIANT=xcur. The curated-vs-full cell may be "
                "blank at report time if E98 is unfinished; regenerate once both land. "
                "Prior: a curated interaction set should hold up where the full "
                "expansion (E98) drowns the linear/NN models.",
        "runner": "experiments/e97_crbmc_xcurated_crypto.sh",
        "prefix": "e97_", "scout_prefix": "e97scout_",
        "models": ["ridge", "lgb_ktz", "catboost_ktz", "rf_ktz", "mlp_ktz"],
        "expected_arms": 5,
    },
    "E98": {
        "title": "crbmc + FULL interactions vs raw (and vs xcurated E97): v2.0-crbmc-xfull-fillmask (2856f)",
        "idea": "The full-interaction twin of E97. crypto/v2.0-crbmc-xfull-fillmask "
                "(2856f) = crbmc base (82) + 2774 FULL pairwise interactions "
                "(feature_x2_). Biggest feature set run to date. 5 models from scratch, "
                "n_iter=50 at the shared protocol, reported 3-way vs raw v2.0 "
                "(e72_*_base) and vs crbmc-xcurated (e97_*_xcur, 98f). Reuses "
                "mommask_core.sh VARIANT=xfull; 5 arms sequential, budget ~8-10h. "
                "Prior: 2774 interaction columns should DROWN ridge/mlp (cf. E70 925f "
                "t<-2.7, E85 1506f) while trees stay ~flat; the E97<->E98 contrast "
                "measures whether curation beats brute-force expansion.",
        "runner": "experiments/e98_crbmc_xfull_crypto.sh",
        "prefix": "e98_", "scout_prefix": "e98scout_",
        "models": ["ridge", "lgb_ktz", "catboost_ktz", "rf_ktz", "mlp_ktz"],
        "expected_arms": 5,
    },
    "E99": {
        "title": "coint+rev+basis+macro stack vs raw: v2.0-coint-rev-basis-macro-fillmask (68f) vs v2.0",
        "idea": "Pools the per-symbol stat-arb/carry signals with the day-level macro "
                "regime block. crypto/v2.0-coint-rev-basis-macro-fillmask (68f, clean "
                "superset of raw) = raw 22 + coint 4 (error-correction) + rev 14 "
                "(reversal) + basis 6 + funding 4 (perp carry / short-constraint) + "
                "macro 18 (gold/silver/S&P/DXY/US-yield-curve, day-level). Ridge is "
                "inert on the 18 macro cols (constant within date) and uses only the "
                "per-symbol 28; trees/MLP can regime-gate on macro. 5 models from "
                "scratch, n_iter=50 at the shared protocol, reported 3-way vs raw v2.0 "
                "(e72_*_base, requested) and vs the vol block (e74_*_vol, same secondary "
                "as E90/E91/E93/E94). Reuses mommask_core.sh with VARIANT=crbm. Sibling "
                "of the concurrent E95 (coint+rev+basis) and E96 (coint+rev+basis+mom+"
                "carver) -- this swaps in macro+funding. Prior: the per-symbol blocks "
                "were individually null-to-negative (E90/E91/E94) and macro is "
                "regime-only, so expect null-to-marginal vs raw.",
        "runner": "experiments/e99_coint_rev_basis_macro_vs_raw_crypto.sh",
        "prefix": "e99_", "scout_prefix": "e99scout_",
        "models": ["ridge", "lgb_ktz", "catboost_ktz", "rf_ktz", "mlp_ktz"],
        "expected_arms": 5,
    },
    "E100": {
        "title": "crbmc interactions from RAW products vs BINNED products (E100 xraw vs E101 xbin) + raw",
        "idea": "A/B on interaction CONSTRUCTION. crypto/v2.0-crbmc-xraw-fillmask "
                "(1469f = crbmc base 82 + 1387 feature_x2_) forms each interaction as "
                "the product of the RAW (continuous, pre-bin) parent values, THEN "
                "rank-bins. Same 1469 columns as xbin (E101) but different values -- "
                "raw-product vs binned-product of a pair are only weakly/negatively "
                "correlated (-0.16..-0.49), since binning parents first discards the "
                "magnitude the product needs. 5 models from scratch, n_iter=50 at the "
                "shared protocol, reported 3-way vs crbmc-xbin (e101_*_xbin, the "
                "headline A/B) and vs raw v2.0 (e72_*_base). Reuses mommask_core.sh "
                "VARIANT=xraw; 1469f -> ~5h. The xraw<->xbin cell may be blank at report "
                "time if the twin is unfinished; regenerate once both land. Tests "
                "whether forming interactions before or after binning matters.",
        "runner": "experiments/e100_crbmc_xraw_crypto.sh",
        "prefix": "e100_", "scout_prefix": "e100scout_",
        "models": ["ridge", "lgb_ktz", "catboost_ktz", "rf_ktz", "mlp_ktz"],
        "expected_arms": 5,
    },
    "E101": {
        "title": "crbmc interactions from BINNED products vs RAW products (E101 xbin vs E100 xraw) + raw",
        "idea": "A/B twin of E100. crypto/v2.0-crbmc-xbin-fillmask (1469f) forms each "
                "interaction as the product of the already-BINNED {0,.25,.5,.75,1} "
                "parent values (a product of cross-sectional RANKS, magnitude "
                "discarded), THEN rank-bins. Same 1469 columns as xraw, different "
                "values (corr to xraw -0.16..-0.49). 5 models from scratch, n_iter=50 "
                "at the shared protocol, reported 3-way vs crbmc-xraw (e100_*_xraw) and "
                "vs raw v2.0 (e72_*_base). Reuses mommask_core.sh VARIANT=xbin; ~5h. "
                "Prior: both are large-interaction sets that should drown ridge/mlp "
                "(cf. E85/E98); the question is whether raw-product or rank-product "
                "interactions carry more usable signal for the trees.",
        "runner": "experiments/e101_crbmc_xbin_crypto.sh",
        "prefix": "e101_", "scout_prefix": "e101scout_",
        "models": ["ridge", "lgb_ktz", "catboost_ktz", "rf_ktz", "mlp_ktz"],
        "expected_arms": 5,
    },
    "E102": {
        "title": "LoRA fine-tune of TabPFN with a per-date cross-sectional CORR loss",
        "idea": "The one fine-tune cell E44/E45/E83 never hit on all three axes at "
                "once -- the rank-aware, cross-sectional, prior-preserving scheme. "
                "(a) RANK-ALIGNED: differentiable cross-sectional CORR loss (1 - "
                "pearson, the numerai_corr stand-in). (b) CROSS-SECTIONAL/listwise: "
                "each training episode is ONE date's full cross-section of coins "
                "(context = that coin-set's fenccausal history up to the T-20 leak "
                "wall, query = the date-T cross-section), so the loss is over the "
                "date's ranking, not pointwise rows. (c) PRIOR-PRESERVING: only LoRA "
                "adapters (r=8) on the attention q/k/v/out projections train -- "
                "294,912 params of 11.4M, backbone frozen -- vs E44/E45 full FT that "
                "corrupted the prior (-0.027 t-3.02) and E83's pointwise head "
                "(neutral). Readout = bar-dist mean (what eval uses); LoRA MERGED "
                "into the backbone and saved, so eval is the ORDINARY E19 "
                "walk-forward via model_path. src/analysis/tabpfn_lora.py, leak-safe "
                "(<=2024-06-27). Paired NW vs E19. Prior: likely neutral (zero-shot "
                "already reads the cross-section via pre-binned features; E83 head "
                "neutral; Chronos-2 group attention null) -- but the definitive test "
                "of objective-alignment. Numbered E102 (concurrent sessions reached "
                "E101).",
        "runner": "/home/danielco/e102_chain.sh",
        "prefix": "e102_", "scout_prefix": None,
        "models": ["tabpfn"], "expected_arms": 1,
    },
    "E103": {
        "title": "E102 LoRA fine-tune per Tier-1 (crypto-derived-structural) feature set",
        "idea": "E102's LoRA scheme (per-date cross-sectional CORR loss, r=8 adapters "
                "on q/k/v/out, backbone frozen, merged then evaluated as the ordinary "
                "E19 walk-forward) applied to each Tier-1 feature set -- the ones built "
                "by STRUCTURAL processing of the raw 22, no external data. Seven arms: "
                "raw v2.0 (22f), lag3 (44f), cumdiff3 (69f), ar (25f), interact (36f), "
                "tenc (23f), aetuned (30f); fenccausal (44f) is e102_lora itself, "
                "reused as the 8th screen member. Dropped: allfeat 812f (TabPFN "
                "stall/OOM hazard on 8GB, froze E84), e10stack 2f (degenerate), and the "
                "cumulative-lags family (cumlag2/3 OOM the 8GB cards at 66-88f; its "
                "theme is covered by lag3 + cumdiff3). Trained on "
                "deepfive (2x idle GPU, shared /home). THEN: (2) screen ensembles of "
                "the 8 LoRA arms for one that beats the top single arm; (3) screen "
                "ensembles of the winners with the submitted book + e102. Hypothesis: "
                "each single arm underperforms E19 zero-shot (as e102 did), but the "
                "LoRA objective decorrelates them, so a blend -- and a blend with the "
                "book -- may add a risk (drawdown/calmar) edge as the e102x book 4-way "
                "did, not a payout-level one. Leak-safe (<=2024-06-27), paired NW.",
        "runner": "/home/danielco/e103_chain.sh",
        "prefix": "e103_", "scout_prefix": None,
        "models": ["tabpfn"], "expected_arms": 7,
    },
    "E104": {
        "title": "Day-indexed minibatches vs row-shuffled minibatches, on the sklearn-init torch MLP",
        "idea": "Does it matter HOW a training window is cut into minibatches? One "
                "pinned model -- the from-scratch torch MLP with sklearn's exact "
                "initial weights that tracks mlp/e33_fenc_a64_32_16_identity_lre3_al100 "
                "(identity (64,32,16), alpha 100, lr 1e-3, fenccausal 44f, rolling "
                "130/130, embargo 20) -- and only the batch scheme varies. row "
                "(baseline) shuffles the ROWS and slices 1024; day3 shuffles the DAYS "
                "and a batch is every stock of 3 shuffled days (~900 rows, "
                "size-matched); day1 is one day per batch. A batch of whole days has "
                "no fixed row count (the panel holds 241..300 stocks a day), so two "
                "things are decided, not left to the arithmetic: the loss gives each "
                "DAY 1/k (a thin day is not out-voted; equals the row mean at equal "
                "counts), and the L2 term -- sklearn divides it by rows-in-batch, so "
                "alpha's strength would move with breadth -- is pinned to alpha/1024. "
                "Controls: rowfix (rows, penalty pinned) and day3lit/day1lit (days, "
                "penalty / actual rows) separate 'batches are days' from 'the penalty "
                "moved'; row900 and row300 (rows, at the day arms' batch size and so "
                "their step count, added once day1 came back constant on every seed) "
                "separate 'batches are days' from 'batches are smaller'. "
                "8 arms x 10 seeds (42..51) = 80 runs, because this arm is "
                "numerically degenerate (seeds range from a constant predictor to "
                "CORR 0.13) and one seed says nothing; the test is paired NW lag 20 "
                "on the SEED-MEAN per-period delta. Gate: row s42 reproduces "
                "torch_scratch/e33repl_scratch_SKINIT_* bit for bit. Prior: a null -- "
                "the seed spread should swamp the batch scheme at alpha 100. "
                "Second pass (E104_TAG=s100): row, row900 and day3 extended to 100 "
                "seeds (42..141, the same seeds in every arm) for boxplots of CORR, "
                "MMC and dd(pay) -- 270 more runs, so 80 + 270 = 350 on disk.",
        "runner": "experiments/e104_daybatch_torch_mlp_crypto.py",
        "prefix": "e104_", "scout_prefix": None,
        "models": ["torch_scratch"], "expected_arms": 350,
    },
    "E105": {
        "title": "Learning-rate schedulers on the day3 batch scheme (torch MLP, sklearn init)",
        "idea": "E104's day3 arm unchanged -- torch from scratch, sklearn-exact init, "
                "identity (64,32,16), alpha 100, a batch = every stock of 3 shuffled "
                "days, L2 pinned to alpha/1024 -- with ONLY the learning rate over "
                "training varied. const (1e-3 throughout) is the baseline and is gated "
                "bit for bit against e104_day3 on every seed. Seven of torch's own "
                "schedulers, each peaking at 1e-3 over a 60-epoch horizon (constant-lr "
                "training stops at ~59, so a schedule laid over the 200-epoch cap would "
                "barely have moved): StepLR x0.5/15, ExponentialLR 0.955, "
                "CosineAnnealingLR, 5-epoch warm-up + cosine, cosine warm restarts "
                "T_0 15, OneCycleLR, ReduceLROnPlateau x0.5 patience 3. Every schedule "
                "also lowers the AVERAGE rate, so two controls hold it constant at "
                "5e-4 and 2.5e-4 -- they separate the schedule's shape from 'less "
                "learning rate', as row900 separated batch composition from batch size "
                "in E104. 10 arms x 100 seeds (42..141, shared by every arm) = 1000 "
                "runs; the arm is numerically degenerate, so the distribution across "
                "seeds is the result. Paired by seed against const. Prior: a lower "
                "rate late in training slows the decay toward the origin, so more "
                "signal survives -- and the constant-lr controls should reproduce "
                "most of whatever a schedule does.",
        "runner": "experiments/e105_lr_schedulers_daybatch_crypto.py",
        "prefix": "e105_", "scout_prefix": None,
        "models": ["torch_scratch"], "expected_arms": 1000,
    },
    "E106": {
        "title": "Residualise the -CORR network on the meta model (no training)",
        "idea": "Take the from-scratch -CORR network's stitched held-out predictions "
                "(identity 64-32-16, alpha 0, epoch 500, 12 full-layout refits, seeds "
                "42/43) and, per day on the 547 meta days, move them off the meta model "
                "in the space MMC is computed in: r = gauss(rank(p)) - s * beta * "
                "gauss(rank(m)), beta = p.m/m.m, submitted as rank(r). s sweeps 0..1 in "
                "21 steps. The same-day meta model is published after the round closes, "
                "so residualising on it is an ORACLE; four deployable arms use the "
                "latest meta model at least 1/5/20/30 days old. Every arm is scored "
                "against the same-day meta model, paired against s = 0 of its seed (NW "
                "lag 20). Gate: s = 0 reproduces the source per-period CORR/MMC to "
                "1e-12. A result is a LAGGED arm whose payout gain clears |t| >= 2 on "
                "both seeds. 2 seeds x (1 + 5 variants x 20 strengths) = 202 runs.",
        "runner": "experiments/e106_meta_residualise_crypto.py",
        "prefix": "e106_", "scout_prefix": None,
        "models": ["torch_scratch"], "expected_arms": 202,
    },
    "E107": {
        "title": "Residualise every model on a 5-day-old meta model, s = 0.5 (no training)",
        "idea": "E106's deployable transform applied to every model at once: the walk-forward "
                "ridge on fenccausal, the from-scratch MSE and -CORR networks (seeds 42 and 43), "
                "and every slot in the registry scored on the 20-day label (SACI_03 and "
                "CURUPIRA_05_60 are 60-day and left out). Per day, rank(gauss(rank(p)) - 0.5 * "
                "beta * gauss(rank(m))), m = the latest meta model at least 5 days old, scored "
                "against the same-day meta model on the 470 days every model shares "
                "(2024-07-25..2026-05-13). Gate: s = 0 reproduces every source's stored "
                "per-period CORR and MMC. The question: do all models converge to the same "
                "residualised payout? Converge = the cross-model spread collapses and the share "
                "of model pairs whose paired payout difference clears |t| >= 2 falls to the "
                "level of two seeds of one network. If so, model choice is settled and the work "
                "moves to the residualisation / portfolio layer.",
        "runner": "experiments/e107_residualise_everything_crypto.py",
        "prefix": "e107_", "scout_prefix": None,
        "models": ["meta_resid"], "expected_arms": 38,
    },
    "E108": {
        "title": "all momentum/trend families in one dataset vs raw: v2.0-allmom-fillmask (57f) vs v2.0",
        "idea": "First dataset to hold EVERY momentum/trend family at once. "
                "crypto/v2.0-allmom-fillmask (57f), assembled with build_combo (union "
                "of already-built, already-binned blocks onto the raw v2.0 spine -- no "
                "recomputation, leak-safe): raw 22 (incl the 2 base feature_momentum_) "
                "+ feature_mom_ 17 (litmom: cumret horizons, 12-1, MAX, vol-scaled, "
                "Tzotchev robust trend) + feature_xsmom_ 3 (cross-sectional momentum "
                "mean/var/skew, day-level) + feature_tf_ 15 (Carver/Clenow trend: "
                "EWMAC, breakout, Bollinger-z, Clenow). Coverage: mom 64.9%, xsmom "
                "94.6%, tf 78.7% (rest neutral-filled). 5 models from scratch, "
                "n_iter=50 at the shared protocol, reported 3-way (CORR/MMC/payout/"
                "c.sharpe/calmar/n) vs raw v2.0 (e72_*_base, requested) and vs the vol "
                "block (e74_*_vol). Reuses mommask_core.sh VARIANT=allmom. Prior: "
                "momentum was null-to-negative vs raw (E64-E67); pooling every variant "
                "lets a tree pick among them, but the raw 22 already absorb most of it.",
        "runner": "experiments/e108_allmom_vs_raw_crypto.sh",
        "prefix": "e108_", "scout_prefix": "e108scout_",
        "models": ["ridge", "lgb_ktz", "catboost_ktz", "rf_ktz", "mlp_ktz"],
        "expected_arms": 5,
    },
    "E109": {
        "title": "foundation-model representations as features: allfeat_pp / fenccausal / raw, with vs without",
        "idea": "The 9 representations of experiments/features-foundation.md built CAUSALLY and merged as "
                "one 41-column feature_fm_ block onto three bases (crypto/v2.0-fmrep raw 22+41, "
                "crypto/v2.0-fenccausal-fmrep 44+41, crypto/v2.0-tenc-onehot-rollsel-spread-interact-fmrep "
                "allfeat_pp 812+41). TabPFN v2 on fenccausal: point preds, std/IQR/skew, 5 bin "
                "probabilities, estimator disagreement, 8 embedding PCs; TabPFN per block (tenc, interact, "
                "size, price, raw); 30/390-date context variants; TimesFM + Chronos-2 on each coin's log "
                "close <= D-1 (20-day q50/spread/skew) and 8 Chronos-2 embedding PCs. TabPFN context ends "
                "20 dates before each 20-date refresh block; embedding bases fitted on a burn-in that ends "
                "before the first training date; every column rank-binned per date. 3 bases x 5 models x "
                "{with, without}; without = same dataset with --feature-exclude '^feature_fm_'. 1,701-date "
                "spine to 2026-07-08, 510 scored periods. Not live-wired.",
        "runner": "experiments/e109_fmrep_crypto.sh",
        "prefix": "e109_", "scout_prefix": "e109scout_",
        "models": ["ridge", "lgb_ktz", "catboost_ktz", "rf_ktz", "mlp_ktz"],
        "expected_arms": 30,
    },
    "E110": {
        "title": "all-momentum dataset vs raw on the 60-day target (allmom60 vs raw60)",
        "idea": "The 60-day twin of E108. Two lanes, 5 models each tuned from scratch "
                "on target_binned_return_60 (embargo auto -> 60): raw60 on crypto/v2.0 "
                "(22f) -- the matched 60-day baseline, which did not exist for 4 of the "
                "5 model classes -- and allmom60 on crypto/v2.0-allmom-fillmask (57f = "
                "raw + feature_mom_ 17 + feature_xsmom_ 3 + feature_tf_ 15). Shared "
                "protocol otherwise (rolling 130/130, 5-fold, seed 42, n_iter 50). "
                "Report per model: raw60/allmom60 rows (CORR MMC payout c.sharpe "
                "calmar n, payout+calmar per period) and allmom60 vs raw60 paired (NW "
                "lag 20). 60-day numbers are NOT comparable to 20-day tables. Feeds "
                "E111 (meta residualisation + ensembles), which also rescores these "
                "forecasts on the payable 20-day label. Prior: momentum was null vs "
                "raw at 20d (E64-E67); slower signals like 12-1 / Carver trend might "
                "fit a 60-day horizon better.",
        "runner": "experiments/e110_allmom_t60_crypto.sh",
        "prefix": "e110_", "scout_prefix": "e110scout_",
        "models": ["ridge", "lgb_ktz", "catboost_ktz", "rf_ktz", "mlp_ktz"],
        "expected_arms": 10,
    },
    "E111": {
        "title": "meta residualisation + ensembles of the all-momentum models (20d and 60d)",
        "idea": "No training. E107's deployable meta residualisation (s=0.5, meta >= "
                "5 days old, imported from e107 so the arithmetic is identical; gate: "
                "s=0 reproduces the repo scorer to 1e-9) applied to the held-out "
                "forecasts of allmom20 (E108), raw20 (E72 base), allmom60 + raw60 "
                "(E110) and the book CU_SA_IA_BO_02; 60-day forecasts scored in-target "
                "AND on the payable 20-day label (joined from crypto/v2.0). Part B: "
                "every 2/3/4-member equal-weight rank-average of the 10 residualised "
                "allmom models (5 @20d + 5 @60d-on-20d), paired (NW lag 20) vs best "
                "member and vs the residualised book. Part C: residualised book + best "
                "ensemble at 10/20/30%. Report carries calmar. 20d-only validation "
                "(2026-10-21): residualisation lifts all (book +0.0082 t+4.7) but "
                "allmom trails raw after it too; no allmom ensemble beats its best "
                "member or the book.",
        "runner": "experiments/e111_allmom_resid_ensembles_crypto.py",
        "prefix": "e111_", "scout_prefix": None,
        "models": ["meta_resid"], "expected_arms": 21,
    },
    "E112": {
        "title": "symbol encodings on top of all-momentum: fenccausal / tenc / rolling means / all vs allmom",
        "idea": "Which of the three per-symbol encodings adds to "
                "crypto/v2.0-allmom-fillmask (57f, E108) when stacked on it? Four "
                "supersets, each differing from the base ONLY by the encoding: "
                "-fenccausal (114f, +57 feature_<f>_symmean = causal expanding mean "
                "of each feature over the symbol's strictly earlier dates, shrunk "
                "m=50), -tenc (58f, +feature_sym_tenc = mean of the symbol's own "
                "20d target over resolved dates <= t-20, shrunk m=50), -roll "
                "(228f, +171 feature_<f>_rm{5,20,60} = per-symbol trailing means "
                "incl today), -all (286f, all three). 4 datasets x 5 models "
                "(ridge, lgb_ktz, catboost_ktz, rf_ktz, mlp_ktz) from scratch at the "
                "shared protocol (rolling 130/130, embargo auto=20, 5-fold, val_frac "
                "0.3, seed 42, n_iter 50, target_binned_return_20) = 20 arms; base "
                "REUSED (e108_<m>_allmom), so each arm pairs (NW lag 20) vs its own "
                "model's allmom twin. Report carries calmar. Four lanes run "
                "concurrently via mommask_core.sh. Prior: fenccausal is what makes "
                "IA_01 work on the raw 22 (MLP); tenc and rolling means rarely moved "
                "trees on raw; the 286f stack risks ridge dilution (E82/E85).",
        "runner": "experiments/e112_allmom_encodings_crypto.sh",
        "prefix": "e112_", "scout_prefix": "e112scout_",
        "models": ["ridge", "lgb_ktz", "catboost_ktz", "rf_ktz", "mlp_ktz"],
        "expected_arms": 20,
    },
    "E113": {
        "title": "row ablation of E109's feature_fm_ block on the fenccausal ridge",
        "idea": "Which part of E109's 41-column foundation-model block makes the ridge worse "
                "(full block on fenccausal: payout -0.0170, t -2.35)? Ridge on "
                "crypto/v2.0-fenccausal-fmrep, the 44 base features always kept, ONE sub-block "
                "added per arm via --feature-exclude '^feature_fm_(?!<sub-block>)': row 1 "
                "TabPFN point predictions (3), rows 1-4 point + distribution + bin "
                "probabilities + disagreement (12), rows 2-4 alone (9, features-foundation.md's "
                "proposed first study), row 5 TabPFN embedding PCs (8), rows 6-7 per-block "
                "heads + context variants (7), rows 8-9 TimesFM/Chronos-2 on spot (14). 6 arms "
                "at the shared protocol, each paired (NW lag 20, 510 periods) vs e109_ridge_fenc "
                "(no block) and vs e109_ridge_fenc_fm (whole block), both REUSED.",
        "runner": "experiments/e113_fmrep_ablation_crypto.sh",
        "prefix": "e113_", "scout_prefix": "e113scout_",
        "models": ["ridge"],
        "expected_arms": 6,
    },    "E114": {
        "title": "60-day twins of the E112 picks + 3/4-member ensembles with the book",
        "idea": "Fits the three E112 picks on target_binned_return_60 (embargo auto -> 60) on "
                "the SAME datasets and protocol: lgb_ktz and catboost_ktz on "
                "crypto/v2.0-allmom-fillmask-tenc (58f), mlp_ktz on "
                "crypto/v2.0-allmom-fillmask-roll (228f) -> e114_<m>_{tenc,roll}60. Paired "
                "in-target vs E110's allmom60 twins. Then, PER MODEL, every 3- and 4-member "
                "equal-weight rank average of six items -- the model plain@20d, RESID@20d, "
                "plain@60d, RESID@60d (E107 transform, s = 0.5, meta >= 5 days old), "
                "CU_SA_IA_BO_02, CU_SA_IA_BO_MA_R_01 -- 35 combos x 3 models, scored on the "
                "payable 20-day label over one common window, paired (NW lag 20) vs each slot "
                "alone and vs the best member, with calmar.",
        "runner": "experiments/e114_selected_t60_ensembles_crypto.sh",
        "prefix": "e114_", "scout_prefix": None,
        "models": ["lgb_ktz", "catboost_ktz", "mlp_ktz"],
        "expected_arms": 3,
    },
    "E115": {
        "title": "ridge lambda chosen by prequential loss vs by time-series CV (fenccausal, monthly refit)",
        "idea": "Ridge on crypto/v2.0-fenccausal (44f), rolling 130, refit every 22 periods (one "
                "month), embargo 20, 510 scored periods. One FIXED alpha grid (51 log-spaced, "
                "1e-3..1e7, sklearn scale, bracketing the ~0.02..2e4 X'X spectrum); at every refit the ridge is fitted for every alpha "
                "(one SVD, src.prediction.lambda_selection) and two rules pick the column: "
                "PREQUENTIAL = argmin of each alpha's mean per-period loss over all its own "
                "out-of-sample forecasts resolved by that refit (position < train_end; 46 "
                "warm-up blocks from 2020-08 give it history), TSCV = argmin of mean held-out "
                "loss over 5 purged folds inside the training window (the pipeline's own "
                "rule; the tscv/corr arm reproduces hyper_params_search on the same grid, "
                "tested). Losses: corr (-numerai_corr), mse, and payout (-(0.1 corr + mmc) "
                "vs the REAL meta model, which starts 2024-05-07, so early payout picks "
                "stand on few periods; a block with none takes the corr pick) -> 6 arms "
                "from one pass, sharing every fit. Paired preq-tscv per loss and loss-vs-"
                "loss per rule (NW lag 20) on CORR/MMC/payout with calmar; ex-post "
                "fixed-alpha CORR and payout curves say whether lambda can matter.",
        "runner": "experiments/e115_ridge_prequential_crypto.py",
        "prefix": "e115_", "scout_prefix": "e115scout_",
        "models": ["ridge"],
        "expected_arms": 6,
    },
    "E116": {
        "title": "ridge refit cadence x lambda rule: every period / 1 / 3 / 6 months (fenccausal, live lag)",
        "idea": "E115 refit monthly and trailed the 6-monthly house ridge, but cadence, grid and "
                "rule all differed. Here grid (51 alphas 1e-3..1e7) and rule are fixed and ONLY "
                "the refit cadence moves: r1 (every period = every live round, the fastest a "
                "live round can refit since train.parquet gains one resolved date per round), "
                "r22, r65, r130 (registry.FIT's live cadence), for three E115 rules: tscv_corr, "
                "preq_payout, tscv_mse -> 12 arms. Embargo 21 (not 20) so training ends 22 "
                "periods before the predicted date, the live train/live gap; scored dates "
                "unchanged (510). Paired per arm vs r130, rules vs tscv_corr per cadence, "
                "embargo check r22 vs E115 (emb 20); NW lag 20, with calmar. Prior: the early "
                "raw-ridge cadence sweep's inverted U (monthly 0.127 < 6-monthly 0.153).",
        "runner": "experiments/e116_ridge_lambda_cadence_crypto.py",
        "prefix": "e116_", "scout_prefix": "e116scout_",
        "models": ["ridge"],
        "expected_arms": 12,
    },
    "E117": {
        "title": "Training window of the best single ridge, 1 week to 6 months",
        "idea": "How much history should each refit use? The payout-best single "
                "ridge of 360 clean runs -- ridge_glmnet on allfeat_pp minus the "
                "tenc column (w6r6_lobo_tenc, 811 features) -- with everything "
                "held except the rolling training window: 5 / 10 / 15 / 20 / 22 "
                "/ 65 / 130 periods (1, 2, 3, 4 weeks, 1, 3, 6 months; the panel "
                "is weekday-only at 5.01 periods/week). Lambda is SEARCHED FROM "
                "SCRATCH at every refit. The purged inner CV cannot fit inside a "
                "window of 22 periods or fewer, so those windows are tuned with "
                "the new --tune-window 130: the search runs on the 130 periods "
                "ending where the window ends, with rolling folds that each "
                "train on the window's own length, and the winner is refitted on "
                "the window alone. Every arm thus selects lambda on the same four "
                "validation slices. The glmnet path is built from the training "
                "window (alphas are lambda x N). 130 reproduces w6r6_lobo_tenc. "
                "Refit cadence stays 130: this is how-much-history, NOT "
                "freshness (E116's axis). A pinned-lambda first version was "
                "superseded before reporting.",
        "runner": "experiments/e117_train_window_crypto.sh",
        "prefix": "e117_", "scout_prefix": "e117scout_",
        "models": ["ridge_glmnet"], "expected_arms": 7,
    },
    "E119": {
        "title": "Training window of the best standalone MLP (IA_01), 1 week to 6 months",
        "idea": "E117's question asked of IA_01 -- mlp/a2_mlp_fenccausal, the payout-best of the "
                "2,515 20-day standalone MLP runs on the 510-day window (sklearn MLPRegressor, "
                "relu, early stopping off, crypto/v2.0-fenccausal, 44 features). Everything held "
                "-- data, the 50-draw random search with 5 inner splits, refit 130, embargo 20, "
                "seed 42 -- except the rolling training window: 5 / 10 / 15 / 20 / 22 / 65 / 130 "
                "periods. Hyperparameters SEARCHED FROM SCRATCH at every refit; windows below "
                "130 use --tune-window 130 (search on the 130 periods ending where the window "
                "ends, folds that train on the window's length, winner refitted on the window). "
                "The MLP grid is fixed, so nothing is rescaled to the window. 130 must reproduce "
                "a2_mlp_fenccausal. Cadence stays 130: how much history, not freshness.",
        "runner": "experiments/e119_ia01_train_window_crypto.sh",
        "prefix": "e119_", "scout_prefix": "e119scout_",
        "models": ["mlp"], "expected_arms": 7,
    },
    "E118": {
        "title": "34 causal model-representation blocks, one at a time, on the best ridge / LightGBM / CatBoost",
        "idea": "Each of 34 representation blocks drawn from the book's own models is added ALONE to the "
                "payout-best clean standalone run of three families, all on the 1,701-date spine, 510 "
                "scored periods: ridge_glmnet/w6r6_lobo_tenc (allfeat_pp minus tenc, 811f, 0.08779), "
                "lgb_ktz/e29_tenc_onehot (tenc_onehot, 763f, 0.08999), catboost_ktz/e109_catboost_ktz_fenc "
                "(fenccausal, 44f, 0.09303); baselines REUSED. Blocks (feature_xNN_): TabPFN on fenccausal -- "
                "x01 point, x02 distribution + bin probs, x03 estimator disagreement, x04 embedding PCs, x05 "
                "per-block heads + 30/390 contexts, x07 attention familiarity over context rows, x08 rank "
                "uncertainty, x09 forecast drift, x10 embedding neighbours, x11 residual learner (label = y - "
                "OOS ridge), x12 crowd (label = meta model), x13 60-day term structure, x14 predicted "
                "extremeness, x15 feature nowcasts, x16 self-context, x17 BTC-regime context, x18 pairwise "
                "ranking, x19 local drivers, x20 evidence age; x06 TimesFM/Chronos-2 on spot; and the book's "
                "models refit walk-forward from 2023-05 -- x22-25 random forest (MA_FENC: prediction, tree "
                "std, leaf PCs, leaf support), x26-27 CatBoost (IAUARETE_01: prediction, virtual-ensemble "
                "std), x28-30 LightGBM (SACI_04: prediction, stage profile, SHAP summary), x31-33 MLP (IA_01: "
                "prediction, hidden PCs, seed std), x34 CURUPIRA_05's 5 block ridges, x35 member spread. "
                "Every block causal and live-computable: TabPFN context = labelled rows ending 20 (60 for "
                "x13) dates before each 20-date refresh block; source models searched + refit every 130 "
                "inside their own 130-date window, embargo 20; spot as-of D-1; reductions fitted on past "
                "rows only; each column rank-binned per date. 3 x 34 = 102 block arms + 3 x00 arms (the base "
                "re-run on its -fmx dataset, the in-study 'without'); each block paired (NW lag 20) vs x00.",
        "runner": "experiments/e118_fmx_crypto.sh",
        "prefix": "e118_", "scout_prefix": "e118scout_",
        "models": ["ridge_glmnet", "lgb_ktz", "catboost_ktz"], "expected_arms": 105,
    },
    "E120": {
        "title": "Training window of the best standalone LightGBM (concat_trio), 1 week to 6 months",
        "idea": "The LightGBM twin of E117 (ridge) and the E119 MLP/CatBoost "
                "training-window studies. How much history should each refit "
                "use? The payout-best standalone LightGBM -- e03_concat_trio, "
                "the canonical pinned booster (num_leaves 255, 4327 trees, lr "
                "0.00257, colsample 0.07) on the group-CONCAT subset of "
                "crypto/v2.0-onehot (market-cap + momentum + volatility + "
                "per-symbol one-hot, 748 feat), 20-day payout 0.09074 -- with "
                "everything held except the rolling training window: 5 / 10 / 15 "
                "/ 20 / 22 / 65 / 130 periods (1,2,3,4 weeks, 1,3,6 months; the "
                "panel is weekday-only at 5.01 periods/week). The model is PINNED "
                "(--fixed-params), so unlike E117 there is NO lambda search and "
                "no --tune-window: every arm is the same booster refitted on that "
                "much history, cleanly paired to the w130 control (= "
                "e03_concat_trio). Refit cadence and tree count stay fixed -- this "
                "is how-much-history, NOT freshness (E116's axis) and NOT model "
                "capacity. Each window paired (NW lag 20) vs w130. Expect short "
                "windows to overfit 4327 trees on ~1 effective observation and "
                "lose, as E117 expected for ridge.",
        "runner": "experiments/e120_train_window_lgb_crypto.sh",
        "prefix": "e120_", "scout_prefix": "e120scout_",
        "models": ["lgb"], "expected_arms": 7,
    },
    "E121": {
        "title": "Training window of the best standalone CatBoost (IAUARETE_01), 1 week to 6 months",
        "idea": "The CatBoost twin of E117 (ridge), E119 (MLP IA_01) and E120 "
                "(LightGBM concat_trio): how much history should each refit use? "
                "The model is the payout- and MMC-best single catboost of E32, "
                "catboost_ktz on fenccausal (crypto/v2.0-fenccausal, 44 features "
                "= raw 22 + 22 causal per-symbol means), deployed as the component "
                "IAUARETE_01 (backtest run catboost_ktz/e32_sel_fenccausal). "
                "Everything is held -- data, features, 130-period refit cadence, "
                "embargo 20, seed, the 12-cell KTZ grid -- and ONLY the rolling "
                "training window moves: 5/10/15/20/22/65/130 periods (1/2/3/4 "
                "weeks, 1/3/6 months; weekday-only panel ~5.01 periods/week). The "
                "12-cell KTZ grid is SEARCHED exhaustively (--n-iter 12) at every "
                "refit. The purged inner CV cannot fit a window of 22 periods or "
                "fewer under embargo 20, so those arms use --tune-window 130 (the "
                "E117 mechanism): the search runs on the 130 periods ending where "
                "the window ends, with rolling folds that each train on the "
                "window's own length, and the winner is refitted on the window "
                "alone. Unlike ridge_glmnet there is no lambda-path-scaling issue "
                "-- the KTZ grid is static, so grid_from is ignored. Refit cadence "
                "stays 130: this is how-much-history, NOT freshness (E116's axis). "
                "w130 reproduces e32_sel_fenccausal / IAUARETE_01. Each window "
                "paired (NW lag 20) vs w130; expect short windows to overfit a "
                "2000-tree booster on ~1 effective observation and lose.",
        "runner": "experiments/e121_catboost_train_window_crypto.sh",
        "prefix": "e121_", "scout_prefix": "e121scout_",
        "models": ["catboost_ktz"], "expected_arms": 7,
    },
    "E122": {
        "title": "Training window of the best standalone RF (e57_tenc_onehot), 1 week to 6 months",
        "idea": "The rf sibling of E117 (ridge), E119 (MLP), E120 (lgb) and E121 "
                "(catboost): how much history should each refit use? The "
                "payout-best standalone random forest -- e57_tenc_onehot, rf_ktz "
                "(E48 priors) on crypto/v2.0-tenc-onehot (763f), the 60-DAY label "
                "(payout 0.0988 / MMC 0.0826 at the 130 window) -- with everything "
                "held (data, the 40-draw search, 5 inner folds, 130-period refit "
                "cadence, embargo auto=60, seed 42) and ONLY the rolling training "
                "window moving: 5/10/15/20/22/65/130 periods. --tune-window 130 "
                "for every window < 130 (a <70-period block cannot host its own "
                "purged folds at embargo 60; the search runs on 130 periods with "
                "folds that train on the window's length, then refits on the "
                "window alone), exactly as E117; w130 reproduces e57_tenc_onehot. "
                "All arms score the same ~470 periods, so each window is paired "
                "(NW lag 20) vs w130. Expect short windows to lose: 5 periods at a "
                "60-day target is under one effective observation, and the rf_ktz "
                "leaf floor {300..4000} exceeds a 5-period block's rows, pushing "
                "the search to its lightest leaves.",
        "runner": "experiments/e122_rf_window_crypto.sh",
        "prefix": "e122_", "scout_prefix": "e122scout_",
        "models": ["rf_ktz"], "expected_arms": 7,
    },
    "E123": {
        "title": "Training window of a FROM-SCRATCH-SEARCHED LightGBM (concat_trio feature set), 1 week to 6 months",
        "idea": "The from-scratch-search twin of E120, and the true LightGBM "
                "analogue of E117 (which searched ridge's lambda per window; E120 "
                "was the pinned simplification). Same base as E120 -- model class "
                "lgb, the group-CONCAT subset of crypto/v2.0-onehot (748 feat), "
                "130-period refit cadence, embargo 20, seed 42, windows 5/10/15/20/"
                "22/65/130 -- but the booster is SEARCHED afresh at every window "
                "instead of pinned to e03_concat_trio. The question E120 could not "
                "answer: when the model may get SIMPLER as its history shrinks, "
                "does a short window still lose, or does a re-tuned booster recover "
                "the payout that pinning the 4327-tree booster threw away? A "
                "--n-iter 60 --n-splits 5 random search of the plain lgb grid, "
                "which spans concat_trio on every axis (n_est 2000..30000, lr "
                "0.001..0.01, colsample 0.05..0.30, num_leaves 31..1023, and "
                "min_child_samples, whose range fit_grid rescales from the block "
                "every refit -- 20..780 at 130 periods, so concat_trio's 50 is "
                "inside). A 60-draw search need not land on the pin; whether it "
                "finds something as good is the question. Windows < 130 use --tune-window 130 "
                "(the E117 mechanism): the search runs on the 130 periods ending "
                "where the window ends, inner folds each train on the window's "
                "length, winner refitted on the window alone; w130 searches its own "
                "window. Each window paired (NW lag 20) vs the searched w130, and "
                "cross-paired against the pinned E120 arm at the same window "
                "(does searching beat pinning, window for window?) and against the "
                "deployed pinned concat_trio (e120_w130 = 0.09074).",
        "runner": "experiments/e123_train_window_lgb_search_crypto.sh",
        "prefix": "e123_", "scout_prefix": "e123scout_",
        "models": ["lgb"], "expected_arms": 7,
    },
    "E124": {
        "title": "E117's training-window ladder, fitted on the 60-day label, scored on the 20-day one",
        "idea": "Same model, data and windows as E117 -- ridge_glmnet on "
                "allfeat_pp minus tenc (811 features), rolling windows of 5 / 10 "
                "/ 15 / 20 / 22 / 65 / 130 periods, refit every 130, lambda "
                "searched from scratch at every refit, windows under 130 tuned on "
                "the 130 periods ending where the window ends -- but FITTED and "
                "TUNED on target_binned_return_60, with the embargo of 60 that "
                "label forces. The deliverable is the 20-day RE-SCORE: each "
                "arm's predictions graded on target_binned_return_20 by "
                "cross_target.score_on_payable_target against the same meta "
                "model and reference as every deployed slot, and consolidated "
                "with E117's seven fit-20 arms in one table on one common window. "
                "Costs of the label: two inner folds instead of four (exactly "
                "production's own 60-day search), the last ~40 dates lost, and "
                "paired t reported at Newey-West lag 20 and lag 60.",
        "runner": "experiments/e124_train_window_t60_crypto.sh",
        "prefix": "e124_", "scout_prefix": "e124scout_",
        "models": ["ridge_glmnet"], "expected_arms": 7,
    },
    "E125": {
        "title": "E119's training-window ladder for IA_01, fitted on the 60-day label, scored on the 20-day one",
        "idea": "The MLP twin of E124. Same model, data and windows as E119 -- mlp on "
                "crypto/v2.0-fenccausal (IA_01's setup, 44 features), rolling windows of "
                "5 / 10 / 15 / 20 / 22 / 65 / 130 periods, refit every 130, the 50-draw "
                "search run from scratch at every refit, windows under 130 tuned on the "
                "130 periods ending where the window ends -- but FITTED and TUNED on "
                "target_binned_return_60 with embargo 60. Deliverable: every arm "
                "RE-SCORED on target_binned_return_20 by "
                "cross_target.score_on_payable_target and consolidated with E119's seven "
                "fit-20 arms on the 470 dates they share, paired at Newey-West lag 20 and "
                "60. The arms run through E119's runner (E119_TARGET=60). e125_w130 must "
                "reproduce mlp/e60_mlp_fenccausal.",
        "runner": "experiments/e125_ia01_train_window_t60_crypto.sh",
        "prefix": "e125_", "scout_prefix": "e125scout_",
        "models": ["mlp"], "expected_arms": 7,
    },
    "E126": {
        "title": "E123's training-window ladder for the searched LightGBM, fitted on the 60-day label, scored on the 20-day one",
        "idea": "The LightGBM twin of E124 (ridge) and E125 (MLP), and the 60-day "
                "sibling of E123. Same model, data and windows as E123 -- lgb on the "
                "group-CONCAT subset of crypto/v2.0-onehot (748 feat), rolling windows "
                "of 5/10/15/20/22/65/130 periods, refit 130, a --n-iter 60 --n-splits 5 "
                "from-scratch search run at every refit, windows under 130 tuned on the "
                "130 periods ending where the window ends (--tune-window 130) -- but "
                "FITTED and TUNED on target_binned_return_60 with embargo 60 (--embargo "
                "auto). Crypto pays on the 20-day label, so the deliverable is every arm "
                "RE-SCORED on target_binned_return_20 by "
                "cross_target.score_on_payable_target and consolidated with E123's seven "
                "fit-20 arms in ONE table (src.analysis.e126_report: 7 windows x fit "
                "20/60 x raw / meta-residualised at the live strength 0.5 = 28 rows, "
                "plus the 378-pair prediction/payout correlation histogram), each window "
                "paired at Newey-West lag 20 on the dates the pair shares and against the "
                "deployed pinned concat_trio (0.09074) re-scored the same way. The "
                "question: does training the booster on the smoother 60-day horizon and "
                "deploying on the 20-day payable label beat training directly on 20, and "
                "does it depend on the window? A 60-day model's own metrics file scores "
                "it on the 60-day label and is never used.",
        "runner": "experiments/e126_train_window_lgb_search_t60_crypto.sh",
        "prefix": "e126_", "scout_prefix": "e126scout_",
        "models": ["lgb"], "expected_arms": 7,
    },
    "E127": {
        "title": "E121's CatBoost training-window ladder, fitted on the 60-day label, scored on the 20-day one",
        "idea": "The catboost twin of E124 (ridge), E125 (MLP) and E126 (lgb). "
                "Same model, data and windows as E121 -- catboost_ktz on "
                "crypto/v2.0-fenccausal (IAUARETE_01's setup, 44 features), rolling "
                "windows of 5/10/15/20/22/65/130 periods, refit every 130, the "
                "exhaustive 12-cell KTZ grid searched from scratch at every refit, "
                "windows under 130 tuned on the 130 periods ending where the window "
                "ends (--tune-window 130) -- but FITTED and TUNED on "
                "target_binned_return_60 with the embargo it forces (60, not 20). "
                "At embargo 60 a 130-period tuning block keeps only the LAST TWO of "
                "its five inner folds; production's own 60-day search "
                "(CURUPIRA_05_60: window 130, embargo 60) does the same, so it is "
                "kept for fidelity. Crypto pays on the 20-day label, so the "
                "deliverable is every arm RE-SCORED on target_binned_return_20 by "
                "cross_target.score_on_payable_target and consolidated with E121's "
                "seven fit-20 arms in ONE table (src.analysis.e127_report), each "
                "window paired at Newey-West lag 20 and 60 and against the deployed "
                "e121_w130 (IAUARETE_01) re-scored the same way. The arms run "
                "through E121's runner (TW_TARGET=60); the longest window relates "
                "to catboost_ktz/e59_fenccausal (catboost on 60d). A 60-day model's "
                "own metrics file scores it on the 60-day label and is never used.",
        "runner": "experiments/e127_catboost_train_window_t60_crypto.sh",
        "prefix": "e127_", "scout_prefix": "e127scout_",
        "models": ["catboost_ktz"], "expected_arms": 7,
    },
    "E128": {
        "title": "E122's RF training-window ladder fitted on the 20-day label; with E122, raw and meta-residualised, all scored on 20",
        "idea": "The fit-20 half E122 lacks. Same model, data and windows as E122 -- "
                "rf_ktz (E48 priors) on crypto/v2.0-tenc-onehot (763f), rolling "
                "windows of 5/10/15/20/22/65/130 periods, refit 130, the 40-draw "
                "search run from scratch at every refit, windows under 130 tuned on "
                "the 130 periods ending where the window ends (--tune-window 130) -- "
                "but FITTED and TUNED on target_binned_return_20 with embargo 20. "
                "The arms run through E122's runner (TW_TARGET=20). Deliverable: "
                "src.analysis.e128_report, the RF mirror of e124/e127_report -- 28 "
                "rows, 7 windows x {fit 20 (E128), fit 60 (E122)} x {raw, "
                "meta-residualised at the live strength 0.5 / 5-day lag, applied to "
                "the finished forecasts}, every row scored on "
                "target_binned_return_20 by cross_target.score_on_payable_target on "
                "the dates all share, paired at Newey-West lag 20 (and 60 for fit 60 "
                "vs fit 20), plus the 378 pairwise prediction and payout correlations "
                "tagged across-label / same-label window / raw-vs-resid twin.",
        "runner": "experiments/e128_rf_window_t20_crypto.sh",
        "prefix": "e128_", "scout_prefix": "e128scout_",
        "models": ["rf_ktz"], "expected_arms": 7,
    },
    "E129": {
        "title": "Causal leaf-value features of the 6-month RF (E128 w130) added to the 8 models inside CU_SA_IA_BO_MA_R_01 and CU_SA_IA_BO_02",
        "idea": "Does the structure of the 6-month random forest help the book's best slots? "
                "src/data_mani/build_rfleaf.py re-runs E128's w130 forest (rf_ktz, tenc-onehot, fit 20, "
                "rolling 130 / refit 130 / embargo 20, 40-draw purged search, seed 42) through the "
                "pipeline's own forecast() with the validation start moved back 8 blocks, and for every row "
                "summarises the 100 trees' leaf VALUES -- mean, std, q10/25/50/75/90 -- plus the forest's "
                "prediction residualised on the 5-day-lagged meta model: 8 feature_rfleaf_* columns, binned "
                "to {0,.25,.5,.75,1}, merged onto each member's dataset (crypto/v2.0[-...]-rfleaf). Causal: "
                "a row's leaves come from its own walk-forward block's forest, trained only on rows that had "
                "resolved; leaf IDS are not used because they mean something different in every refit. "
                "The 8 base models (IA_01, IA_02, SACI_04, MA_FENC, MA_ALLFEAT, CURUPIRA_04 each re-run on "
                "their exact recorded protocol as control and +rfleaf; CURUPIRA_05 and _05_60 gain a sixth, "
                "leaf-only ridge block) are reassembled into both slots by src.analysis.e129_report, whose "
                "assembler first reproduces the stored slot series. Paired Newey-West lag 20 on the 20-day "
                "payout; a result is |t| >= 2 for a slot or member.",
        "runner": "experiments/e129_rfleaf_members_crypto.sh",
        "prefix": "e129_", "scout_prefix": "e129scout_",
        "models": ["mlp", "lgb", "rf_ktz", "ridge_glmnet"], "expected_arms": 14,
    },
    "E130": {
        "title": "Causal leaf-value features of CatBoost (fenccausal + x29) and RF (allfeat) added to the best ridge and MLP",
        "idea": "Do two of the book's best tree models carry structure the best linear and neural models miss? "
                "src/data_mani/build_treeleaf.py re-runs catboost_ktz on fenccausal + E118's x29 block "
                "(e118_catboost_x29) and rf_ktz on allfeat (MA_ALLFEAT, e52_allfeat) through forecast() -- "
                "fit 20, rolling 130 / refit 130 / embargo 20, searched from scratch at every refit, seed 42 -- "
                "with the validation start moved back 2 blocks, and gives every row the distribution of its "
                "trees' leaf VALUES (mean, std, q10/25/50/75/90): 7 feature_lfcat_* + 7 feature_lfrf_* "
                "columns, rank-binned within date to {0,.25,.5,.75,1}, merged as crypto/v2.0-fenccausal-treeleaf "
                "and crypto/v2.0-tenc-onehot-rollsel-spread-interact-fmx-treeleaf. Causal as E129: a row's "
                "leaves come from its own walk-forward block's model, trained only on resolved rows. Arms, "
                "every one a 50-draw purged search from scratch: ridge_glmnet on allfeat_pp minus tenc + x29 "
                "(e118_ridge_x29's protocol) and mlp on fenccausal (IA_01's), each as control / +cat / +rf / "
                "+both, plus the mlp control and +both again at seed 43 for a noise floor. Paired Newey-West "
                "lag 20 against the same-seed in-study control; a result is |t| >= 2 on payout.",
        "runner": "experiments/e130_treeleaf_crypto.sh",
        "prefix": "e130_", "scout_prefix": "e130scout_",
        "models": ["ridge_glmnet", "mlp"], "expected_arms": 10,
    },
    "E131": {
        "title": "litmom-fillind vs v2.0: fixed-config model x feature-group factorial (ridge / lgb_ktz / mlp_ktz)",
        "idea": "Does crypto/v2.0-litmom-fillind (60f = 22 base + 17 feature_mom_ + 21 feature_isna_ "
                "indicators: 17 momentum, 4 base) add out-of-sample value over crypto/v2.0 (22f) on "
                "target_binned_return_20? Controlled factorial: each of the three families (ridge, "
                "lgb_ktz as the gbm, mlp_ktz) at ONE fixed previously-searched configuration, refit from "
                "scratch per chronological fold, across feature variants B0 (v2.0), B0C (candidate's base "
                "columns), B1 (+4 base indicators), M1 (+17 mom), M2 (+17 mom +17 mom indicators), FULL "
                "(60), ADDED_ONLY, plus leave-one-family-out and an alternative-fill control; identical "
                "aligned rows; walk-forward with a 22-date purge and an untouched final test block; "
                "5 seeds for the stochastic families; scored with numerai_tools numerai_corr; paired "
                "deltas with Newey-West/block-bootstrap CIs; custom contribution relative to B0; blends "
                "B0+ADDED_ONLY with CV-chosen weight evaluated once on the final block. Audits first: "
                "schema/alignment, base integrity, indicator correctness, point-in-time, missingness, "
                "config provenance. Report results/reports/crypto/e131_litmom_fillind/.",
        "runner": "experiments/e131_litmom_fillind_factorial.py",
        "prefix": "e131_", "scout_prefix": "e131scout_",
        "models": ["ridge", "lgb_ktz", "mlp_ktz"],
        "expected_arms": 0,
    },
    "E132": {
        "title": "feed-fillind datasets vs v2.0 with a neutral 0.5 for no-feature coins (ridge / lgb_ktz / mlp_ktz)",
        "idea": "Rerun of the E131 protocol on crypto/v2.0-litmom-feed-fillind (58f), "
                "-momswap-feed-fillind (48f) and -momswap-macro-carver-feed-fillind (96f): spot rebuilt on "
                "the extended file, coins with no price dropped. Every key stays scored: a dropped row "
                "takes a neutral prediction (per-date rank, then 0.5). B0F (raw v2.0 on the feed rows) "
                "separates the row handling from the features; P_DROP (look-ahead no-feed flag) sizes the "
                "survivorship channel; P_HIST controls tenure; equal-budget retunes and CV-chosen blends "
                "as in E131. Report results/reports/crypto/e132_feed_fillind/.",
        "runner": "experiments/e132_feed_fillind_factorial.py",
        "prefix": "e132_", "scout_prefix": "e132scout_",
        "models": ["ridge", "lgb_ktz", "mlp_ktz"],
        "expected_arms": 0,
    },
    "E133": {
        "title": "own-history features crypto/v2.0-histfe vs v2.0 (ridge / lgb_ktz / mlp_ktz)",
        "idea": "Numerai-style history features on the 22 shipped bins, per ucid and on calendar windows: "
                "own-history rank, MA differences, days since max, days since change (352 columns). "
                "Factorial B0 / SHORT / LONG / COMBO / TSC / FULL / ADDED_ONLY / families / P_HIST at the "
                "E131 fixed configs, 5 seeds, plus an equal-budget retune. Dev only: dates from 2026-02-20 "
                "are never read, so no verdict can pass the test-block bar. "
                "Report results/reports/crypto/e133_histfe/.",
        "runner": "experiments/e133_histfe_factorial.py",
        "prefix": "e133_", "scout_prefix": "e133scout_",
        "models": ["ridge", "lgb_ktz", "mlp_ktz"],
        "expected_arms": 0,
    },
    "E134": {
        "title": "feed-fillind datasets as live would use them: route each coin by what it has (ridge / lgb_ktz / mlp_ktz)",
        "idea": "No refit: E132's saved predictions, scored under the live rule. raw v2.0 ranks every coin; "
                "the richer model only reorders the coins that have its features, inside the rank slots "
                "those coins already hold, so a no-feed coin keeps its v2.0 rank. Tests L/S/C, each with "
                "and without missing-data indicators, against B0 on all keys, plus the same retuned. "
                "Sensitivity: pooled merge, and routing on observed share. Replaces E132's neutral 0.5. "
                "Report results/reports/crypto/e134_route/.",
        "runner": "experiments/e134_route_feature_sets.py",
        "prefix": "e134_", "scout_prefix": "e134scout_",
        "models": ["ridge", "lgb_ktz", "mlp_ktz"],
        "expected_arms": 0,
    },
    "E135": {
        "title": "own-history features crypto/v2.0-histfe as live would use them: route each coin by what it has (ridge / lgb_ktz / mlp_ktz)",
        "idea": "E134's rule and bar on E133's dataset. Covered now means the arm's own history features are "
                "observed that date, since histfe has no feed mask, only warm-up, which is known at the time. "
                "E133's dev predictions plus a new fit of the final block, the one E133 held back. "
                "Primary arm FULL, against B0 on all keys, plus horizon and family arms, the tenure control "
                "and the equal-budget retune. Report results/reports/crypto/e135_route_histfe/.",
        "runner": "experiments/e135_route_histfe.py",
        "prefix": "e135_", "scout_prefix": "e135scout_",
        "models": ["ridge", "lgb_ktz", "mlp_ktz"],
        "expected_arms": 0,
    },
    "E136": {
        "title": "crypto/v2.0-histfe: complete the feature-set evaluation procedure (ridge / lgb_ktz / mlp_ktz)",
        "idea": "Runs only what E133 and E135 left open and reuses their predictions: final block for ADDED_ONLY, "
                "dev-weighted blends scored on test, leave-one-family-out ablations, block + tenure against "
                "tenure, a causal warm-up placebo, and a point-in-time audit on the real panel. Consolidates "
                "dev and test into the procedure's HTML. Report results/reports/crypto/e136_histfe_evaluation/.",
        "runner": "experiments/e136_histfe_evaluation.py",
        "prefix": "e136_", "scout_prefix": "e136scout_",
        "models": ["ridge", "lgb_ktz", "mlp_ktz"],
        "expected_arms": 0,
    },
    "E137": {
        "title": "crypto/v2.0-fenccausal-binned vs v2.0: full feature-set evaluation procedure (ridge / lgb_ktz / mlp_ktz)",
        "idea": "Does the 22 causal per-symbol feature means, rank-binned per date onto Numerai's scale, add value "
                "over the 22 shipped features, and does binning cost anything against the continuous means the live "
                "IA slots use? 12 walk-forward blocks, 5 seeds, factorial of feature groups, ablations, tenure, "
                "a global-mean look-ahead placebo, retune, blends, routing, audit. Reuses E133/E135's B0. "
                "Run on lovelace. Report results/reports/crypto/e137_fenccausal_binned/.",
        "runner": "experiments/e137_fenccausal_binned_evaluation.py",
        "prefix": "e137_", "scout_prefix": "e137scout_",
        "models": ["ridge", "lgb_ktz", "mlp_ktz"],
        "expected_arms": 0,
    },
    "E138": {
        "title": "crypto/v2.0-carver-macro vs v2.0: full feature-set evaluation procedure (ridge / lgb_ktz / mlp_ktz)",
        "idea": "Do the 15 Carver/Clenow trend signals (recomputed from the current spot file, D-1, binned per date) and the "
                "18 shared macro features add value over ALL 22 shipped features, under the routed missing-value "
                "standard (no row dropped, no indicators, uncovered coins keep v2.0's rank)? 12 walk-forward blocks, "
                "5 seeds, block/family ablations, tenure, warm-up and no-feed look-ahead placebos, capped-grid retune, "
                "blends, R_SLOT/R_HALF routing, truncation audit. Reuses E133/E135's B0. "
                "Report results/reports/crypto/e138_carver_macro/.",
        "runner": "experiments/e138_carver_macro_evaluation.py",
        "prefix": "e138_", "scout_prefix": "e138scout_",
        "models": ["ridge", "lgb_ktz", "mlp_ktz"],
        "expected_arms": 0,
    },
    "E139": {
        "title": "crypto/v2.0-carver-macro-infl vs v2.0 and vs carver-macro: full feature-set evaluation (ridge / lgb_ktz / mlp_ktz)",
        "idea": 'Do 12 shared break-even inflation features (4 levels, 8 changes) add value on top of crypto/v2.0-carver-macro (E138), and is the 67f set better than v2.0? E138 protocol, routing and bar; reuses E138 FULL as parent CM and its P_WARM/P_NM. Run on dostoievski + tolstoi. Report results/reports/crypto/e139_carver_macro_infl/.',
        "runner": "experiments/e139_carver_macro_infl_evaluation.py",
        "prefix": "e139_", "scout_prefix": "e139scout_",
        "models": ["ridge", "lgb_ktz", "mlp_ktz"],
        "expected_arms": 0,
    },
    "E140": {
        "title": "crypto/v2.0-carver-macro-infl-xinteractions vs v2.0 and vs carver-macro-infl: full feature-set evaluation (ridge / lgb_ktz / mlp_ktz)",
        "idea": 'Do 270 binned raw-product interactions of the 15 trend signals with 18 signed macro momentum signals (10 returns, 8 break-even changes) add value on top of crypto/v2.0-carver-macro-infl (E139)? E138 protocol, routing and bar; reuses E139 FULL as parent CMI. Run on deepfour + deepsix. Report results/reports/crypto/e140_carver_macro_infl_xinteractions/.',
        "runner": "experiments/e140_carver_macro_infl_xinteractions_evaluation.py",
        "prefix": "e140_", "scout_prefix": "e140scout_",
        "models": ["ridge", "lgb_ktz", "mlp_ktz"],
        "expected_arms": 0,
    },
    "E141": {
        "title": "crypto/v2.0-macrobeta vs v2.0: rolling coin betas to macro/inflation factors, full feature-set evaluation (ridge / lgb_ktz / mlp_ktz)",
        "idea": "Do 32 causal rolling betas (60/120 macro business days) of each coin's log return on one-day changes of 16 macro/inflation factors (gold, silver, S&P, DXY, y1-y30, 3 slopes, 4 break-evens), rank-binned per date, add value over the 22 shipped features? Cross-sectional replacement for the date-constant macro/infl blocks that were inert or harmful in E138/E139. E138 protocol, routing on beta coverage, own P_WARM/P_NM. Report results/reports/crypto/e141_macrobeta/.",
        "runner": "experiments/e141_macrobeta_evaluation.py",
        "prefix": "e141_", "scout_prefix": "e141scout_",
        "models": ["ridge", "lgb_ktz", "mlp_ktz"],
        "expected_arms": 0,
    },
    "E142": {
        "title": "crypto/v2.0-future-trends vs v2.0: look-ahead positive control for the feature-set evaluation (ridge / lgb_ktz / mlp_ktz)",
        "idea": "Sanity check of the procedure: one column, each coin's spot return over the NEXT 20 calendar days, rank-binned "
                "per date. It knows the future, so FULL and ADDED_ONLY must beat B0 by far more than any honest block and be "
                "read as leakage. E138 protocol, routing on the column's coverage, no retune. "
                "Report results/reports/crypto/e142_future_trends/.",
        "runner": "experiments/e142_future_trends_evaluation.py",
        "prefix": "e142_", "scout_prefix": "e142scout_",
        "models": ["ridge", "lgb_ktz", "mlp_ktz"],
        "expected_arms": 0,
    },
    "E143": {
        "title": "crypto/v2.0-c2syn vs v2.0: Chronos-2-Synth pre-head representations of each coin's panel history, full feature-set evaluation (ridge / lgb_ktz / mlp_ktz)",
        "idea": "The v2.0 panel as one series per coin (label + 22 features on the panel-date grid), run zero-shot through "
                "autogluon/chronos-2-synth in two modes -- cov: label with the 22 features as covariates (group attention), "
                "ar: label alone -- keeping the encoder state the forecasting head reads for date D's step. Labels only from "
                "dates <= D-35 days; features after the wall enter as known-future covariates. 768-d states reduced to 16 PCs "
                "per mode on a past-only burn-in basis, rank-binned per date with Numerai's rule. E138 protocol, routing on "
                "the block's coverage, own P_WARM/P_NM. Report results/reports/crypto/e143_c2syn/.",
        "runner": "experiments/e143_c2syn_evaluation.py",
        "prefix": "e143_", "scout_prefix": "e143scout_",
        "models": ["ridge", "lgb_ktz", "mlp_ktz"],
        "expected_arms": 0,
    },
    "E144": {
        "title": "crypto/v2.0-c2ft vs v2.0: walk-forward LoRA fine-tuned Chronos-2-Synth pre-head representations, full feature-set evaluation (ridge / lgb_ktz / mlp_ktz)",
        "idea": "E143 with the model fine-tuned instead of zero-shot. One LoRA fine-tune pair (cov: label + 22 features as "
                "covariates; ar: label alone) per walk-forward block, on the panel cut at the block's first train date "
                "(labels >= 35 days older than any row it represents), early-stopped inside the cut; the block's train and "
                "test rows represented by its own models, PCA basis on its train rows, 16 PCs per mode, rank-binned. "
                "Features differ by block (blocks.parquet); blocks 0-1 have no model. Report results/reports/crypto/e144_c2ft/.",
        "runner": "experiments/e144_c2ft_evaluation.py",
        "prefix": "e144_", "scout_prefix": "e144scout_",
        "models": ["ridge", "lgb_ktz", "mlp_ktz"],
        "expected_arms": 0,
    },
    "E145": {
        "title": "crypto/v2.0-c2head vs v2.0: Chronos-2-Synth FORECAST-head features (zero-shot + walk-forward LoRA, cov/ar, deltas), full feature-set evaluation (ridge / lgb_ktz / mlp_ktz)",
        "idea": "Chronos-2-Synth's own 20-step quantile forecasts of a coin's label, not its hidden state. Per row: 256-step context, "
                "labels after D-35 blanked, 22 features through D as PAST-ONLY covariates; zero-shot and one LoRA fine-tune per "
                "block 2-11 (training windows built like inference rows). Five summaries per branch (median mean/terminal/slope, "
                "q90-q10, asymmetry) + COV-minus-AR deltas, within-date percentile rank (5-bin robustness copy). Rules frozen "
                "in experiments/e145_registration.md before any fit. Report results/reports/crypto/e145_c2head/.",
        "runner": "experiments/e145_c2head_evaluation.py",
        "prefix": "e145_", "scout_prefix": "e145scout_",
        "models": ["ridge", "lgb_ktz", "mlp_ktz"],
        "expected_arms": 0,
    },
    "E146": {
        "title": "crypto/v2.0-c2syn-c2ft-dims vs v2.0: all 3,072 binned hidden dimensions of the zero-shot and fine-tuned Chronos-2-Synth states, full feature-set evaluation (ridge / lgb_ktz / mlp_ktz)",
        "idea": "E143/E144 kept 16 PCs per state. This keeps every one of the 768 dimensions of all four encoder states "
                "(zero-shot cov / ar, per-block LoRA fine-tuned cov / ar), each rank-binned (zero-shot within date, fine-tuned "
                "within block x date), 22 + 3,072 = 3,094 features. Arms: FULL, ADDED_ONLY, one state at a time, zero-shot pair, "
                "fine-tuned pair, tenure / warm-up / look-ahead controls, v2.0 minus each shipped group, and the E143/E144 PC arms "
                "reused so dims vs PCs is paired. Fine-tuned dims differ by block (blocks.parquet). Report results/reports/crypto/e146_c2dims/.",
        "runner": "experiments/e146_c2dims_evaluation.py",
        "prefix": "e146_", "scout_prefix": "e146scout_",
        "models": ["ridge", "lgb_ktz", "mlp_ktz"],
        "expected_arms": 0,
    },
    "E147": {
        "title": "crypto/v2.0-c2syn-c2ft group-only importance: ridge and MLP tuned from scratch on ONE feature group at a time (6 shipped groups, 4 Chronos-2 PC groups, 4 Chronos-2 768-dim groups)",
        "idea": "Standalone importance, not marginal value: each of 14 groups (momentum, reversion, volume, volatility, price level, size; "
                "c2cov/c2ar/c2ftcov/c2ftar 16 PCs; the same four as 768 raw dims) is the ONLY input to a ridge and an MLP whose "
                "hyperparameters are picked per block on an inner split (MLP grid includes relu), plus ALL22 as the reference. "
                "Scored on all 468k keys and on the common rows where every state is observed. Report results/reports/crypto/e147_group_importance/.",
        "runner": "experiments/e147_group_importance.py",
        "prefix": "e147_", "scout_prefix": "e147scout_",
        "models": ["ridge", "mlp_ktz"],
        "expected_arms": 0,
    },
    "E148": {
        "title": "crypto/v2.0-c2resid: zero-shot Chronos-2 forecasts of the BTC+ETH beta-residual return path, with BTC / ETH / leave-one-out size-peer covariates, against a ridge on the same inputs, C2 on the raw and residual paths alone, and C2 with grouped size-bucket context",
        "idea": "Decompose any gain into residualising the input (res vs raw), adding peer/market information (cov vs res, grp vs res) and encoding with C2 (cov/grp vs a causal rolling ridge on the same windows). "
                "Six signals (ridge, residual momentum, C2 raw/res/cov/grp), each the forecast of the residual return over the target's span, scored standalone and added to v2.0 "
                "under the routed feature-set protocol. Report results/reports/crypto/e148_c2resid/.",
        "runner": "experiments/e148_c2resid_evaluation.py",
        "prefix": "e148_", "scout_prefix": "e148scout_",
        "models": ["ridge", "lgb_ktz", "mlp_ktz"],
        "expected_arms": 0,
    },
    "E149": {
        "title": "crypto/v2.0-vol-causal vs v2.0: the proposed realised-volatility block (22 levels + 132 own-history ranks, feature_vol_*), full feature-set evaluation (ridge / lgb_ktz / mlp_ktz)",
        "idea": "Candidate = feature_vol_* only; the shipped feature_volatility_20d/60d stay in the 22-feature base. Arms: FULL, ADDED_ONLY, levels vs ranks, one estimator family "
                "(sqret / ewma / park / yz), short vs long windows, F_SWAP (FULL minus the shipped volatility), tenure / warm-up / look-ahead controls, equal-budget retune. "
                "Routed R_SLOT on each arm's coverage. Report results/reports/crypto/e149_vol_causal/.",
        "runner": "experiments/e149_vol_causal_evaluation.py",
        "prefix": "e149_", "scout_prefix": "e149scout_",
        "models": ["ridge", "lgb_ktz", "mlp_ktz"],
        "expected_arms": 0,
    },
    "E150": {
        "title": "crypto/v2.0-vol-causal-macrovol: does coin volatility interact with macro volatility regimes? Matched covered-sample models, routed (ridge / lgb_ktz / mlp_ktz)",
        "idea": "578 feature_mvx_ columns: per source (gold, S&P 500, DXY, 10y yield, VIX level, VIX vol-of-vol) zc*zm, |zc-zm|, zc in high / low "
                "macro-vol regimes, plus coin-level macro cov/corr/beta/resvol/r2. B_COV, VC_COV and every candidate trained on ONE common covered "
                "mask, routed R_SLOT through B_ALL, compared routed against routed. Per-source, ALL, LOO, exposure splits, dev-selected PARSIM, "
                "scalar control, circular and future (look-ahead) placebos, regime split, equal-budget retune. "
                "Corrected observed-only development rerun completed: REJECT all-macro on ridge / LightGBM / identity MLP. "
                "Searched matched routed CORR deltas -0.01649 / -0.00881 / -0.03112 (NW t -4.09 / -2.46 / -4.87); "
                "no source qualifies for PARSIM. Separate hi/lo arms, no neutral-imputed candidate training. "
                "Retrospective GLD proxy and unverified vintages; no untouched-test claim. "
                "Report results/reports/crypto/e150_macrovol_observed_dev/E150_does_macrovol_help_REJECT_DEVELOPMENT.pdf.",
        "runner": "experiments/e150_macrovol_evaluation.py",
        "prefix": "e150_", "scout_prefix": "e150scout_",
        "models": ["ridge", "lgb_ktz", "mlp_ktz"],
        "expected_arms": 0,
    },


    "E151": {
        "title": "crypto/v2.0-volumealpha-causal: does point-in-time expected trading volume / liquidity add marginal value? (Trading Volume Alpha analogue; ridge / lgb_ktz / mlp_ktz, routed)",
        "idea": "Venue dollar volume (Binance archive incl. delisted + 8 CEX + Yahoo aggregator, separate source families), the paper's 8-column "
                "technical block (lagged MA 1/5/22/252 of return and log dollar volume), extensions, crypto fundamental analogues (Coin Metrics / "
                "DefiLlama by cmcId, revised), Binance OI/funding leverage, Dimson beta, age, point-in-time Snapshot votes + listings + expiry "
                "interactions, cross-asset volume x sensitivity, out-of-fold volume forecasts (ridge/LGB/MLP/32-16-8) and trading-cost proxies. "
                "Matched covered mask, R_SLOT routed through B_ALL, source ablations, P_HIST/P_WARM controls, dev-selected PARSIM. "
                "Volume-forecast skill is reported as an execution result unless it also moves CORR/MMC. Rules: experiments/e151_registration.md. "
                "Report results/reports/crypto/e151_volumealpha/.",
        "runner": "experiments/e151_volumealpha_evaluation.py",
        "prefix": "e151_", "scout_prefix": "e151scout_",
        "models": ["ridge", "lgb_ktz", "mlp_ktz"],
        "expected_arms": 0,
    },

}


STUDIES["E152"] = {
    "title": "Volume-alpha: strict-vintage admission plus user-authorized inferred-source completion, OOF volume models and routed evaluation",
    "idea": "Complementary to E151's retrospective-source experiment: admit only evidenced historical vintages, "
            "dated chain/contract mappings and contemporaneous USD conversion. Preserve every v2.0 column and row; "
            "separate paper technical predictors, extensions, fundamentals, announced events, cross-asset exposures, "
            "OOF ridge/GBM/MLP volume forecasts and cost scenarios. Matched covered-only return fits with B_ALL rank-slot "
            "routing, equal searches and five seeds. Forward test begins 2026-11-13, after dev-only selection freezes. "
            "The strict audit still distinguishes genuine vintages. On 2026-11-13 the user authorized alternative sources and inference: "
            "build_volumealpha_inferred uses Coinbase USD quotes, measured legacy FX, permanent CMC/contract candidates with a causal gate, "
            "D-2 observations and expanding OOF ridge/GBM/MLP. Reconstructed-source status is explicit; no return-alpha result claimed. "
            "Rules: experiments/e152_registration.md. Report results/reports/crypto/e152_volumealpha_causal/.",
    "runner": "experiments/e152_volumealpha_causal_evaluation.py",
    "prefix": "e152_", "scout_prefix": "e152scout_",
    "models": ["ridge", "lgb_ktz", "mlp_ktz"], "expected_arms": 0,
}


STUDIES["E153"] = {
    "title": "TabNet with a wide KTZ-style search (tabnet_ktz) on raw and fenccausal",
    "idea": "E18 pinned TabNet at library defaults and it lost to the deployed slot on every dataset; its "
            "write-up named tuning as the only lever. tabnet_ktz opens every pytorch-tabnet axis (width 8-64 "
            "with n_a tied to n_d, n_steps 2-7, gamma, GLU depth, lambda_sparse 1e-6..1e-1, BN momentum, "
            "sparsemax/entmax, lr 3e-4..5e-2, batch/ghost batch, epochs 30-150). Random search n_iter 60, "
            "3 folds, rolling 130/130, CPU. Read against e18_* and the deployed slot on the same dataset.",
    "runner": "experiments/e153_tabnet_ktz_crypto.sh",
    "prefix": "e153_", "scout_prefix": "e153scout_",
    "models": ["tabnet_ktz"], "expected_arms": 2,
}


# E154/E155: two independent zero-shot arms on the frozen Chronos-2-Synth checkpoint
# (autogluon/chronos-2-synth @ 3607918a, the E143-E148 revision). Same rounds (keys.parquet
# blocks 9-10 = validation, block 11 = test), same universe (the 300 panel symbols of each round),
# same scoring (e134.one numerai_corr, e131 contrib MMC, NW lag 20, block-20 bootstrap).
STUDIES["E154"] = {
    "title": "numerai_crypto_c2synth_zero_shot_return_rank -- Chronos-2-Synth zero-shot forecast of each token's daily log returns, summed over the target interval, ranked within round",
    "idea": "PREDECLARED: primary input = daily spot log returns (clipped to [-1,1]) through the round cutoff C-1. "
            "Forecast steps C..C+30; raw score = sum of the q50 (the head's median; no mean exists) over days C+3..C+30, "
            "the official interval close(C+2)->close(C+30) whose start is not yet known at C-1. Per-token groups, frozen fp32. "
            "Context in {64,128,256} days chosen on validation CORR only. Eligible = >=32 finite returns in the last 64 days. "
            "Baseline: 28-day historical momentum (sum of the last 28 log returns through C-1). Compared paired against B0 "
            "(lgb_ktz on v2.0, 5-seed rank average) and the staked slot CURUPIRA_05 (test rounds to 2026-07-08). "
            "Runner src/data_mani/c2synth_zeroshot.py --arm return_rank; output results/reports/crypto/e154_c2synth_return_rank/.",
    "runner": "src/data_mani/c2synth_zeroshot.py",
    "prefix": "e154_", "scout_prefix": "e154scout_",
    "models": ["chronos2"], "expected_arms": 0,
}

STUDIES["E155"] = {
    "title": "numerai_crypto_c2synth_zero_shot_bin_forecast -- Chronos-2-Synth zero-shot forecast of each token's own target_binned_return_20 label series, ranked within round",
    "idea": "PREDECLARED: series = official target_binned_return_20 labels indexed by their original date on a daily calendar "
            "(missing days NaN). A label for date d is available at round C only if d <= C - 32 days (close(d+30) realised by C-2 "
            "and Numerai's ~31-32 day serving lag). Forecast from the last available label date L through C, take the step at C "
            "(h = C - L days, skip if h > 64), keep the continuous q50. Context in {64,128,256} calendar days ending at L, chosen on "
            "validation only. Eligible = >=20 labels in the 64 days ending at L. Baselines (same availability): last available label, "
            "mean of the last five. Same comparators as E154. Blend rule (predeclared): if on validation the mean within-round rank "
            "correlation with E154 is < 0.5 AND the 50/50 rank average beats the better arm's validation CORR, score the blend on test. "
            "Runner src/data_mani/c2synth_zeroshot.py --arm bin_forecast; output results/reports/crypto/e155_c2synth_bin_forecast/.",
    "runner": "src/data_mani/c2synth_zeroshot.py",
    "prefix": "e155_", "scout_prefix": "e155scout_",
    "models": ["chronos2"], "expected_arms": 0,
}

STUDIES["E156"] = {
    "title": "Simulated addition of the two shipped raw volatility columns: v2.0-exrawvolfeat (20 features) vs full v2.0 (22)",
    "idea": "Predeclared full-universe add-back: remove feature_volatility_20d / feature_volatility_60d, "
            "then add each and both back. Same labels, rows, 130/22/130 development folds; ridge, LightGBM and "
            "identity MLP, matched seeds, fixed configs plus equal six-candidate searches on every arm and seed. "
            "Five stochastic seeds for both searched and fixed fits; no macro or reconstructed feed coverage masks. "
            "Positive FULL minus EXRAWVOL paired CORR/MMC means adding the shipped columns helps. "
            "Other volatility proxies such as Sharpe and Bollinger remain; conditional column value only. "
            "COMPLETED: adding both shipped volatility columns raises searched development CORR by "
            "+0.04768 / +0.02817 / +0.05487 (ridge / LightGBM / MLP; NW t +5.07 / +5.02 / +6.52). "
            "Positive mean CORR gains in all 11 blocks and every matched seed; MMC gains positive but t < 2. "
            "PROMISING on development, not untouched-test confirmed. Previously scored final block excluded. "
            "Report results/reports/crypto/e156_rawvol_addback/E156_does_adding_raw_volatility_help_PROMISING_DEVELOPMENT.pdf.",
    "runner": "experiments/e156_rawvol_addback.py",
    "prefix": "e156_", "scout_prefix": "e156scout_",
    "models": ["ridge", "lgb_ktz", "mlp_ktz"], "expected_arms": 0,
}




STUDIES["E158"] = {
    "title": "tabnet_ktz hyperparameter importance map (raw + fenccausal, 2 seeds)",
    "idea": "E153's grid and walk-forward, but every candidate's inner-CV CORR and MMC is kept "
            "(--save-cv-results -> results/tuning/crypto/tabnet_ktz/<run>_cv.csv) with a fresh draw per refit "
            "(--reseed-per-refit), n_iter 120, seeds 42/43. src.analysis.hparam_importance gives main-effect "
            "importance vs a permutation null, stability across refits, interactions, sensitivity curves and "
            "a suggested search space for later walk-forward studies. "
            "Report results/reports/crypto/e158_tabnet_ktz_hparams/.",
    "runner": "experiments/e158_tabnet_ktz_hparams_crypto.sh",
    "prefix": "e158_", "scout_prefix": "e158scout_",
    "models": ["tabnet_ktz"], "expected_arms": 4,
}

STUDIES["E159"] = {
    "title": "crypto/v2.0-volumealpha-causal vs v2.0: the 70-column volume-alpha block (E152 inferred build), routed feature-set evaluation (ridge / lgb_ktz / mlp_ktz)",
    "idea": "E149's routed protocol on E152's dataset: FULL, ADDED_ONLY, one arm per family (technical, liquidity, fundamentals, "
            "cross-asset, OOF volume forecasts, costs), raw vs model-derived, tenure / warm-up / look-ahead controls, equal-budget retune. "
            "Test = block 11 as in every feature-set study, not E152's forward test. Report results/reports/crypto/e159_volumealpha/.",
    "runner": "experiments/e159_volumealpha_evaluation.py",
    "prefix": "e159_", "scout_prefix": "e159scout_",
    "models": ["ridge", "lgb_ktz", "mlp_ktz"], "expected_arms": 0,
}































STUDIES["E183"] = {
    "title": "TabNet with epochs tied to model size (Timmermann-Vulicevic), raw + fenccausal, 2 seeds",
    "idea": "tabnet_ktz_tv: no max_epochs axis; each candidate trains E = floor(0.2*P^0.8)+10 epochs from the "
            "trainable parameter count P of the network its sampled settings build on the dataset's column count "
            "(src/prediction/tabnet_tv.py). Space capped at width 8-16, steps 2-5, GLU depth 1-2 (TV 136-906 "
            "epochs). E158's walk-forward and per-candidate capture (--save-cv-results, --reseed-per-refit), "
            "n_iter 40, seeds 42/43. Compares TV-length training with E153/E158's 30-150 epochs and feeds "
            "src.analysis.hparam_importance. Launched with a one-off src.cluster --extra-cores 10.",
    "runner": "experiments/e183_tabnet_tv_crypto.sh",
    "prefix": "e183_", "scout_prefix": "e183scout_",
    "models": ["tabnet_ktz_tv"], "expected_arms": 4,
}

STUDIES["E187"] = {
    "title": "tabnet_ktz_tv (TV epochs tied to size) on every dataset behind a deployed slot",
    "idea": "E183's model, space and walk-forward (n_iter 40, --save-cv-results, --reseed-per-refit), seed 42, "
            "one arm per deployed feature set: tenc, interact, cumlag3, onehot_roll, tenc_onehot, allfeat, "
            "allfeat_pp, allfeat_pp_fenc. raw and fenccausal reuse e183_*_s42. allfeat_pp_lag3 not run (no "
            "research dataset). Wide sets train 1,059-2,944 TV epochs.",
    "runner": "experiments/e187_tabnet_tv_deployed_crypto.sh",
    "prefix": "e187_", "scout_prefix": "e187scout_",
    "models": ["tabnet_ktz_tv"], "expected_arms": 8,
}

def study_of(run_name, model=None):
    """
    Which numbered study wrote this run, from its prefix and model tree.

    The prefix IS the study handle -- experiments/EXPERIMENTS.md's naming rule
    exists so that `e13_*` retrieves one study years later, and this is the
    lookup that rule buys. Longest prefix first, so `e13scout_` is never read as
    `e13_`.

    A prefix alone is not always enough. E28 and E29 both write `e28_*`: E29
    launched as "E28" and a concurrent session had taken the id. Their ARTIFACTS
    never collided, because scan_arms separates studies by model tree as well --
    E28 owns mlp_ktz, E29 owns ridge_glmnet/mlp/lgb/gen_ridge. This function was
    the one place that looked at the prefix alone, so it answered E29 for both
    and test_every_declared_study_resolves_its_own_prefix failed for E28.
    Passing `model` applies the rule scan_arms already used. Renaming one
    study's runs would have been the alternative and is not available: E29's
    sibling e29_tenc_onehot is SACI_06's backtest_run in src/live/registry.py,
    and a rename breaks a live pointer.

    :param run_name: e.g. "e14_adl", "w6r6_fixed_reg"
    :type run_name: str
    :param model: the model tree the run lives in, e.g. "mlp_ktz". Optional, but
        REQUIRED to disambiguate a shared prefix -- with model=None a shared
        prefix resolves to whichever study declares it first, which is a coin
        flip. Callers that have the tree should pass it.
    :type model: str or None
    :return: ("E14", False) for a full arm, ("E14", True) for a scout, or
             (None, False) for a run that belongs to no numbered study --
             every deployed slot's backtest, and everything predating E01
    :rtype: (str or None, bool)
    """
    candidates = []
    for study_id, spec in STUDIES.items():
        if model is not None and model not in spec["models"]:
            continue
        candidates.append((spec["prefix"], study_id, False))
        if spec.get("scout_prefix"):
            candidates.append((spec["scout_prefix"], study_id, True))
    for prefix, study_id, is_scout in sorted(candidates, key=lambda c: -len(c[0])):
        if run_name.startswith(prefix):
            return study_id, is_scout
    return None, False


SCHEMA = """
CREATE TABLE IF NOT EXISTS experiments (
    id            TEXT PRIMARY KEY,
    title         TEXT NOT NULL,
    idea          TEXT NOT NULL,
    runner        TEXT NOT NULL,
    prefix        TEXT NOT NULL,
    models        TEXT NOT NULL,
    expected_arms INTEGER
);
CREATE TABLE IF NOT EXISTS arms (
    experiment_id TEXT NOT NULL,
    run_name      TEXT NOT NULL,
    model         TEXT NOT NULL,
    kind          TEXT NOT NULL,      -- 'full' or 'scout'
    target        TEXT,
    n_features    INTEGER,
    n_periods     INTEGER,
    corr          REAL,
    mmc           REAL,
    payout        REAL,
    corr_sharpe   REAL,
    corr_max_dd   REAL,
    runtime_min   REAL,
    finished_at   TEXT,
    PRIMARY KEY (experiment_id, model, run_name)
);
CREATE TABLE IF NOT EXISTS refreshed (
    at            TEXT NOT NULL,
    running       TEXT               -- ids with a live runner process, comma separated
);
"""


def running_studies():
    """
    Which studies have a live runner process, read from /proc.

    Derived rather than recorded: a status field saying "running" outlives the
    process that justified it, and the first time that happens the whole table
    stops being trustworthy. pgrep is not used so this has no shell dependency.

    :return: study ids whose runner is currently executing
    :rtype: set of str
    """
    live = set()
    # Our own process tree is skipped. Without this the detector finds itself:
    # the shell that runs this module can carry the text of this file -- and so
    # every runner name in STUDIES -- in its own command line, and every study
    # reports as running. That is not hypothetical, it is what the first version
    # did.
    mine = {os.getpid()}
    parent = os.getppid()
    while parent > 1:
        mine.add(parent)
        try:
            with open("/proc/%d/stat" % parent) as handle:
                parent = int(handle.read().split(") ", 1)[1].split()[1])
        except (OSError, IOError, IndexError, ValueError):
            break

    for pid in os.listdir("/proc"):
        if not pid.isdigit() or int(pid) in mine:
            continue
        try:
            with open("/proc/%s/cmdline" % pid, "rb") as handle:
                raw = handle.read()
        except (OSError, IOError):
            continue                       # the process exited between listdir and open
        # cmdline is NUL-separated, so match whole ARGUMENTS rather than doing a
        # substring test on the joined string. `bash experiments/e09_*.sh` has the
        # path as its own argument; a shell whose single -c argument merely quotes
        # the name does not, and is correctly ignored.
        arguments = raw.decode("utf-8", "replace").split("\x00")
        for study_id, spec in STUDIES.items():
            name = os.path.basename(spec["runner"])
            if any(argument.endswith(name) for argument in arguments):
                if spec.get("proxy_kind"):
                    if "--kind" not in arguments:
                        continue
                    position = arguments.index("--kind")+1
                    if position >= len(arguments) or arguments[position] != spec["proxy_kind"]:
                        continue
                live.add(study_id)
    return live


def scan_arms(study_id, spec):
    """
    Every artifact this study has written, read off results/metrics/.

    :param study_id: e.g. "E09"
    :type study_id: str
    :param spec: the STUDIES entry
    :type spec: dict
    :return: rows ready for the arms table
    :rtype: list of tuple
    """
    if spec.get("artifact_root"):
        return scan_checkpoint_arms(study_id, spec)
    rows = []
    prefixes = [(spec["prefix"], "full")]
    if spec.get("scout_prefix"):
        prefixes.append((spec["scout_prefix"], "scout"))

    for model in spec["models"]:
        directory = os.path.join(METRICS_ROOT, model)
        if not os.path.isdir(directory):
            continue
        for filename in sorted(os.listdir(directory)):
            if not filename.endswith(".json") or filename.endswith(".seeds.json"):
                continue
            run = filename[:-5]
            # Longest prefix first: e09scout_ must not be read as e09_.
            kind = None
            for prefix, label in sorted(prefixes, key=lambda p: -len(p[0])):
                if run.startswith(prefix):
                    kind = label
                    break
            if kind is None:
                continue
            path = os.path.join(directory, filename)
            try:
                data = json.load(open(path))
            except (ValueError, IOError):
                continue
            config = data.get("config", {})
            corr = data.get("corr", {}).get("mean")
            mmc = data.get("mmc", {}).get("mean")
            payout = None
            if corr is not None and mmc is not None:
                # Rebuilt from the two means only for the INDEX. A real report
                # forms the payout series per period and summarises once -- see
                # CLAUDE.md. This column is for sorting a list, not for a claim.
                payout = 0.1 * corr + mmc
            rows.append((
                study_id, run, model, kind,
                config.get("target"), config.get("n_features"),
                data.get("n_periods"), corr, mmc, payout,
                data.get("corr", {}).get("sharpe"),
                data.get("corr", {}).get("max_drawdown"),
                data.get("runtime_minutes"),
                time.strftime("%Y-%m-%d %H:%M", time.localtime(os.path.getmtime(path))),
            ))
    return rows


def scan_checkpoint_arms(study_id, spec):
    """Index custom-study task checkpoints; scores appear only when summarized.

    No manually maintained status and no means inferred from incomplete folds.
    Feature count varies with training-active IDs, so leave it unspecified.
    """
    import csv
    import glob
    directory = os.path.join(os.path.dirname(os.path.dirname(os.path.dirname(__file__))), spec["artifact_root"])
    summary = {}
    try:
        with open(os.path.join(directory, "all_model_window_rows.csv")) as handle:
            summary = {row["tag"]: row for row in csv.DictReader(handle)}
    except (OSError, ValueError, KeyError):
        pass
    rows = []
    for path in sorted(glob.glob(os.path.join(directory, "fits", "*", "COMPLETE.json"))):
        try:
            with open(path) as handle:
                marker = json.load(handle)
            task = marker["task"]
            tag = task["tag"]
            model = task["model"]
            if model not in spec["models"]:
                continue
        except (OSError, ValueError, KeyError):
            continue
        level = summary.get(tag, {})
        def number(key):
            try:
                value = float(level[key])
                return value if math.isfinite(value) else None
            except (ValueError, TypeError, KeyError):
                return None
        rows.append((study_id, spec["prefix"]+tag, model, "full",
                     "target_binned_return_20", None, number("n_dates"),
                     number("corr"), number("mmc"), number("payout"),
                     number("corr_sharpe"), number("corr_maxdd"), None,
                     time.strftime("%Y-%m-%d %H:%M", time.localtime(os.path.getmtime(path)))))
    return rows


def refresh(db_path=DB_PATH):
    """
    Rebuild the whole database from STUDIES plus the filesystem.

    Destructive by design: the arms table is emptied first, so a run deleted from
    results/ disappears from here too. An index that keeps rows for artifacts
    that no longer exist is the same failure as a stale status field.

    :param db_path: where to write
    :type db_path: str
    :return: (n_experiments, n_arms)
    :rtype: (int, int)
    """
    directory = os.path.dirname(db_path)
    if directory and not os.path.isdir(directory):
        os.makedirs(directory)

    connection = sqlite3.connect(db_path)
    try:
        connection.executescript(SCHEMA)
        connection.execute("DELETE FROM experiments")
        connection.execute("DELETE FROM arms")
        connection.execute("DELETE FROM refreshed")

        arm_rows = []
        for study_id, spec in STUDIES.items():
            connection.execute(
                "INSERT INTO experiments VALUES (?,?,?,?,?,?,?)",
                (study_id, spec["title"], spec["idea"], spec["runner"],
                 spec["prefix"], ",".join(spec["models"]), spec["expected_arms"]),
            )
            arm_rows.extend(scan_arms(study_id, spec))

        connection.executemany(
            "INSERT OR REPLACE INTO arms VALUES (%s)" % ",".join("?" * 14), arm_rows)
        connection.execute(
            "INSERT INTO refreshed VALUES (?,?)",
            (time.strftime("%Y-%m-%d %H:%M:%S"), ",".join(sorted(running_studies()))))
        connection.commit()
        return len(STUDIES), len(arm_rows)
    finally:
        connection.close()


def state_of(study_id, done, expected, live):
    """
    One word for where a study stands, computed from what is on disk.

    :return: "running", "done", "partial", "scouted" or "not started"
    :rtype: str
    """
    if study_id in live:
        return "running"
    if done == 0:
        return "not started"
    if expected and done >= expected:
        return "done"
    return "partial"


def print_summary(db_path=DB_PATH):
    """Print one line per study, newest id last."""
    connection = sqlite3.connect(db_path)
    try:
        live = set(
            filter(None, (connection.execute("SELECT running FROM refreshed")
                          .fetchone() or [""])[0].split(",")))
        at = connection.execute("SELECT at FROM refreshed").fetchone()[0]
        print("experiment index -- refreshed %s -- %s" % (at, db_path))
        print()
        print("%-5s %-11s %7s %7s  %-52s" % (
            "id", "state", "arms", "scout", "title"))
        print("-" * 92)
        for study_id, title, expected in connection.execute(
                "SELECT id, title, expected_arms FROM experiments ORDER BY id"):
            done = connection.execute(
                "SELECT COUNT(*) FROM arms WHERE experiment_id=? AND kind='full'",
                (study_id,)).fetchone()[0]
            scouted = connection.execute(
                "SELECT COUNT(*) FROM arms WHERE experiment_id=? AND kind='scout'",
                (study_id,)).fetchone()[0]
            print("%-5s %-11s %7s %7s  %-52s" % (
                study_id, state_of(study_id, done, expected, live),
                "%d/%s" % (done, expected if expected else "?"),
                scouted or "-", title[:52]))
        print("-" * 92)
        if live:
            print("running now: %s" % ", ".join(sorted(live)))
        print()
        print("ideas:")
        for study_id, idea in connection.execute(
                "SELECT id, idea FROM experiments ORDER BY id"):
            print("  %-5s %s" % (study_id, idea))
    finally:
        connection.close()


def print_arms(study_id, db_path=DB_PATH):
    """Print every arm of one study, best payout first."""
    connection = sqlite3.connect(db_path)
    try:
        rows = connection.execute(
            "SELECT run_name, model, kind, n_features, n_periods, corr, mmc, "
            "payout, corr_sharpe, corr_max_dd, runtime_min, finished_at "
            "FROM arms WHERE experiment_id=? "
            "ORDER BY kind DESC, payout DESC", (study_id.upper(),)).fetchall()
        if not rows:
            print("no arms recorded for %s" % study_id.upper())
            return
        print("%-30s %-10s %-6s %5s %6s %9s %9s %9s %7s %7s %7s  %s" % (
            "run", "model", "kind", "feat", "n", "CORR", "MMC", "payout",
            "sharpe", "maxdd", "min", "finished"))
        print("-" * 140)
        for row in rows:
            values = ["" if v is None else v for v in row]
            print("%-30s %-10s %-6s %5s %6s %9s %9s %9s %7s %7s %7s  %s" % (
                values[0], values[1], values[2], values[3], values[4],
                "%.6f" % row[5] if row[5] is not None else "-",
                "%.6f" % row[6] if row[6] is not None else "-",
                "%.6f" % row[7] if row[7] is not None else "-",
                "%.3f" % row[8] if row[8] is not None else "-",
                "%.3f" % row[9] if row[9] is not None else "-",
                "%.1f" % row[10] if row[10] is not None else "-",
                values[11]))
        print("-" * 140)
        print("payout here is 0.1*corr + mmc rebuilt from the two MEANS, which is")
        print("fine for ranking a list and wrong for a claim -- a report forms the")
        print("series per period and summarises once. See CLAUDE.md.")
    finally:
        connection.close()


STUDIES["E182"] = {
    "title": "Volatility replacement: ~1M-parameter MLP at 1x and 10x epoch schedule",
    "idea": "Add-on to the volatility-replacement study (experiments/volatility_proxies.md): ReLU MLP widths 984x984 "
            "(~1M params, overparameterised) trained on CUDA at the size-dependent recipe schedule x1 and x10 "
            "(overcomputation), on original full / original matched / replacement-volatility matched v2.0 inputs, "
            "11 development folds to 2026-02-19. Ridge/LightGBM reused from results/volatility_replacement_mlp_10x. "
            "Writes OUTSIDE results/metrics/: results/volatility_replacement_mlp_1m_{1x,10x}/, checkpointed every "
            "300 epochs; queue results/volatility_replacement_mlp_1m_1x/queue.sh. Report = the 10x report "
            "(results/volatility_replacement_mlp_10x/volatility_replacement_report.pdf) re-rendered with each run as --addon, "
            "keeping the prior 10x MLP. Launched 2026-11-16 on westeros GPU; registered after launch on 2026-11-17.",
    "runner": "src/analysis/volatility_replacement.py",
    "prefix": "e182_", "scout_prefix": None,
    "models": ["mlp"], "expected_arms": 0,
}


STUDIES["E184"] = {
    "title": "TabPFN + a new output layer, LoRA fine-tuned on an MMC objective for the TV epoch count",
    "idea": "src/analysis/tabpfn_lora_head_mmc.py: LoRA r=8 on every attention q/k/v/out projection (E102's set, "
            "backbone frozen) plus a NEW zero-initialised Linear(192->1) on each query row's final hidden state (the "
            "input of TabPFN's output_projection), added as a residual to the bar-distribution mean, so step 0 is "
            "zero-shot. Loss = 1 - BMC against the real meta model (E45's mmc_loss), one date's cross-section per "
            "step, context = 130 dates before the T-20 wall (4096 rows). Leak-safe meta-covered training dates only: "
            "38 dates 2024-05-07..2024-06-27, 11,400 rows. Epochs = Timmermann-Vulicevic floor(0.2*P^0.8)+10 with "
            "P = 295,105 trainable (LoRA 294,912 + layer 193) -> 4,763 epochs, 180,994 steps, no early stopping; "
            "measured 375 s/epoch on one RTX 2070 -> ~21 days. Walk-forward eval on E19's 510 dates at epochs "
            "1,3,10,30,100,300,1000,3000 (descriptive) and 4763 (pre-specified result): e184_ep<N> (LoRA+layer), "
            "e184_lora_ep<N> (layer dropped), e184_zs (matched n_est=1 zero-shot). Writes forecasts/metrics under "
            "the tabpfn_head model tree (results/*/crypto/tabpfn_head/), resumable state models/tabpfn/e184/state.pt. "
            "deepfive GPU via src.cluster (experiments/e184_tabpfn_lora_head_mmc.jobs).",
    "runner": "src/analysis/tabpfn_lora_head_mmc.py",
    "prefix": "e184_", "scout_prefix": None,
    "models": ["tabpfn_head"], "expected_arms": 19,
}

STUDIES["E185"] = {
    "title": "IA_01..IA_04 sklearn MLPs at 1x and 10x Timmermann-Vulicevic epochs",
    "idea": "Paired retrain of the four live MLP legs (sklearn MLPRegressor, pinned registry configs, IA_01 from its "
            "November cache) on 4 rolling holdouts (130 train / 22 gap / 30 val / 130 test dates, 520 scored): current "
            "recipe vs fixed 1x TV reference epochs vs 10x final vs 10x validation-selected checkpoint, same weights path. "
            "Writes OUTSIDE results/metrics/: results/ia_mlp_10x/ (run.py, build_report.py, mlp_10x_report.pdf). "
            "Ran 2026-11-16 on westeros; registered after the fact on 2026-11-17.",
    "runner": "results/ia_mlp_10x/run.py",
    "prefix": "e185_", "scout_prefix": None,
    "models": ["mlp"], "expected_arms": 0,
}

STUDIES["E186"] = {
    "title": "IA_01..IA_04 as torch MLPs (sklearn init) trained on an MMC loss at TV reference epochs",
    "idea": "Same data, folds and pinned configs as E185, but the network is TorchMLPRegressor._build (sklearn "
            "Glorot init, float64, Adam, sklearn L2) trained for exactly the TV reference epochs "
            "max(floor(0.2 P^0.8),1)+10 with no early stopping, on whole-date batches. Arms: per-date negative BMC "
            "against the real meta model (torch_mmc) vs half-MSE in the same loop (torch_mse), 5 seeds each; paired "
            "against E185's sklearn 'before' and 'reference' arms on the same 520 dates. Fold 0 trains 66% of rows on "
            "dates before the meta model exists, where the loss reduces to per-date CORR. Writes OUTSIDE "
            "results/metrics/: results/e186_ia_torch_mmc/.",
    "runner": "experiments/e186_ia_torch_mmc.py",
    "prefix": "e186_", "scout_prefix": None,
    "models": ["torch_mlp"], "expected_arms": 0,
}


STUDIES["E188"] = {
    "title": "Compute scaling laws for IARA-family MLPs (fenccausal), MSE+L2 vs MMC loss",
    "idea": "TV Appendix A.1 MLP (5 x [Linear(w), ReLU, LayerNorm], dropout 0.1 on the 3 interior blocks, He-normal, "
            "training-moment standardisation) at 35 distinct sizes P = 217..1,001,777 (36 targets 200..1M; 700 and "
            "800 share w=8), trained for E(P) = max(floor(0.2 P^0.8),1)+10 epochs in full, Adam lr 0.01, clip 1.0, "
            "fp32 deterministic, retained checkpoint = best 5-epoch median validation score. Loss A: MSE + alpha "
            "sum||W||^2 (alpha from a 4-value validation sweep at 1k/10k/100k); loss B: per-era meta-neutralised "
            "correlation (whole-era batches). 4 folds (E186 splitter, 22-date gaps), 5 seeds -> 1,400 runs + 48 "
            "sweep runs. Scaling laws L/R2/payout/era-Sharpe vs PetaFLOP-days via variable projection + pairs "
            "bootstrap; ridge baselines. Writes OUTSIDE results/metrics/: results/e188_iara_scaling/ "
            "(runs/<id>/*.parquet, claims/, alpha.json, reports).",
    "runner": "experiments/e188_iara_scaling.py",
    "prefix": "e188_", "scout_prefix": None,
    "models": ["torch_mlp"], "expected_arms": 0,
}

STUDIES["E189"] = {
    "title": "Normalisation of frozen Chronos-2-Synth hidden states: 5 axes x 7 transforms, ridge only",
    "idea": "Frozen autogluon/chronos-2-synth (rev 3607918a, eval, no fine-tune) cov-mode target-patch state "
            "(768-d input to output_patch_embedding, E143 extractor, cache /scratch/danielco/c2syn verified "
            "against frozen panel data/crypto/v2.0-asof-e189). Embedding-only pooled ridge (repo 'ridge'; no "
            "ridge_ktz exists) on 35 arms = axes {CS across assets, TS per-asset history, POOL dates x assets, "
            "DIM within vector, GRP across assets within causal size group} x transforms {z, robust, min-max, "
            "pct rank, rank-normal, clipped z +-3, Numerai 5-bin}, + RAW, B_ALL (v2.0 full universe), B_COV "
            "(v2.0 on covered rows). E131 block schedule (11 dev blocks 130/22/130 + test block 2026-02-20.."
            "2026-08-20 held for confirmation), inner pick on last 40 train dates after 22 purge, common alpha "
            "grid 1e-3..1e9 (25 log pts), train-referenced transforms refit per inner/outer fold. Routed R_SLOT "
            "vs B_ALL and covered-only scoring. Writes OUTSIDE results/metrics/: "
            "results/reports/crypto/e189_c2norm/ (preds, scores, manifest, report) and /scratch/danielco/e189/ "
            "(transform parameters, verification states).",
    "runner": "experiments/e189_c2norm.py",
    "prefix": "e189_", "scout_prefix": None,
    "models": ["ridge"], "expected_arms": 38,
}


STUDIES["E190"] = {
    "title": "E189 follow-up: v2.0 + normalised Chronos-2-Synth states (TS_MM, GRP_MM, POOL_MM, RAW), ridge",
    "idea": "Same design as E189 (frozen cov-mode 768-d states, cache /scratch/danielco/c2syn, frozen panel "
            "data/crypto/v2.0-asof-e189, repo 'ridge', E131 blocks with test block 2026-02-20..2026-08-20 held "
            "for confirmation, inner pick on last 40 train dates, alpha grid 1e-3..1e9 + boundary expansion, "
            "train-referenced transforms refit per fold, R_SLOT routing) but the ridge information set is the 22 "
            "v2.0 features hstacked with the transformed embedding (790 cols) on covered rows. Arms V_N_TS_MM, "
            "V_N_GRP_MM, V_N_POOL_MM, control V_RAW (v2.0 + raw states); baselines B_ALL/B_COV and the "
            "embedding-only E189 arms reused from E189's preds (same schedule, same rows). One shared alpha "
            "over both blocks, as in the pipeline. Writes OUTSIDE results/metrics/: "
            "results/reports/crypto/e190_c2norm_v2/ and /scratch/danielco/e190/.",
    "runner": "experiments/e190_c2norm_v2.py",
    "prefix": "e190_", "scout_prefix": None,
    "models": ["ridge"], "expected_arms": 4,
}


STUDIES["E191"] = {
    "title": "E190 follow-up: cross-asset Chronos-2 state variants (group mean, relative state + LightGBM, market PCs x own PCs)",
    "idea": "E190 design (frozen C2-Synth cov states, panel data/crypto/v2.0-asof-e189, E131 blocks + held-out test "
            "block, v2.0 + transformed state, R_SLOT routing) with the own state replaced by: (2') own | leave-one-out "
            "mean of other covered coins in the same size group on the date, ridge, transforms TS_MM/GRP_MM/POOL_MM/RAW "
            "(arms G_*); (2'') own minus leave-one-out mean of all other covered coins on the date, lgb_ktz (E133 FIXED + "
            "6-candidate GRID, seed 0), transforms RAW/TS_MM, with lgb controls v2.0-only and v2.0+own RAW (arms L_*); "
            "(3') own | 16 market PCs (PCA of per-date cross-sectional mean states on fit dates) | 32 own-PC x 16 "
            "market-PC products (own PCA on fit rows, scores standardised on fit rows), ridge, TS_MM/GRP_MM/POOL_MM/RAW "
            "(arms M_*). Writes OUTSIDE results/metrics/: results/reports/crypto/e191_c2cross/.",
    "runner": "experiments/e191_c2cross.py",
    "prefix": "e191_", "scout_prefix": None,
    "models": ["ridge", "lgb_ktz"], "expected_arms": 12,
}


STUDIES["E192"] = {
    "title": "Options 1-3 for the Chronos-2-Synth state with ONE RIDGE PER COIN: own, own | LOO mean of others, flat concat of all coins",
    "idea": "The user's original options 2 and 3 (which cannot change a date's ranking in E189/E190's pooled ridge) refitted "
            "per coin, where each coin weights the date-common part with its own coefficients. E189 design (frozen cov-mode "
            "768-d states, cache /scratch/danielco/c2syn, panel data/crypto/v2.0-asof-e189, E131 blocks + held-out test "
            "block 2026-02-20..2026-08-20, R_SLOT routing, E189 scorer). Blocks: OWN x_i; LOO [x_i | (S_d - x_i)/(n_d - 1)] "
            "over covered coins on the date; CAT every coin's state in fixed slots (0 when absent), via the date Gram "
            "K[d,d'] = sum_c x_c,d . x_c,d' so the ~1M columns are never formed. Arms C_{OWN,LOO,CAT} (state only), "
            "CV_{OWN,LOO,CAT} (22 v2.0 + state), CV_B (v2.0 only, per coin); RAW states. Ridge with intercept per coin and "
            "block in dual form (checked == sklearn to 1e-12), one alpha per arm and block shared by coins, picked on the "
            "inner fold by E189's rule; coins with < 30 training rows (< 20 inner) take the pooled twin's prediction. "
            "Pooled twins reused: RAW/B_COV/B_ALL (E189), V_RAW (E190). Writes OUTSIDE results/metrics/: "
            "results/reports/crypto/e192_c2percoin/.",
    "runner": "experiments/e192_c2percoin.py",
    "prefix": "e192_", "scout_prefix": None,
    "models": ["ridge"], "expected_arms": 7,
}


STUDIES["E193"] = {
    "title": "E189 rerun with Toto 2.0 states instead of Chronos-2-Synth: 5 axes x 7 transforms, ridge only",
    "idea": "E189's design unchanged except the frozen state: Toto 2.0 (Datadog/Toto-2.0-313m), zero-shot, eval, no fine-tune; label target + 22 features as known_dynamic covariates in one series; state = output_head input (next-patch token) of the target variate at the horizon patch holding D. "
            "Extractor src/data_mani/tsfm_states.py --model toto (venv /scratch/danielco/tsfm2/venv_toto) on exactly E189's covered rows (asserted equal "
            "to the Chronos-2 cov cache's row set), wall D-35d, 256-step context, frozen panel data/crypto/v2.0-asof-e189. "
            "Same 35 N_<axis>_<tf> arms + RAW, repo 'ridge', E131 blocks + held-out test block 2026-02-20..2026-08-20, "
            "alpha grid 1e-3..1e9 + boundary expansion, R_SLOT routing; B_ALL/B_COV reused from E189 (identical rows, "
            "schedule and model). Writes OUTSIDE results/metrics/: states /scratch/danielco/tsfmstates/toto/, "
            "preds/scores results/reports/crypto/e193_totonorm/.",
    "runner": "experiments/e193_tsfm_norm.py --tsfm toto",
    "prefix": "e193_", "scout_prefix": None,
    "models": ["ridge"], "expected_arms": 38,
}

STUDIES["E194"] = {
    "title": "E189 rerun with TabPFN-TS states instead of Chronos-2-Synth: 5 axes x 7 transforms, ridge only",
    "idea": "E189's design unchanged except the frozen state: TabPFN-TS (TabPFN-3 time-series checkpoint tabpfn-v3-regressor-v3_20260506_timeseries), zero-shot, eval, no fine-tune; one TabPFN fit per row on resolved context steps X=[step index, 22 features], y=label; state = get_embeddings of D's test row, n_estimators=1. "
            "Extractor src/data_mani/tsfm_states.py --model tabpfnts (venv /scratch/danielco/tsfm/envs/tabpfnts) on exactly E189's covered rows (asserted equal "
            "to the Chronos-2 cov cache's row set), wall D-35d, 256-step context, frozen panel data/crypto/v2.0-asof-e189. "
            "Same 35 N_<axis>_<tf> arms + RAW, repo 'ridge', E131 blocks + held-out test block 2026-02-20..2026-08-20, "
            "alpha grid 1e-3..1e9 + boundary expansion, R_SLOT routing; B_ALL/B_COV reused from E189 (identical rows, "
            "schedule and model). Writes OUTSIDE results/metrics/: states /scratch/danielco/tsfmstates/tabpfnts/, "
            "preds/scores results/reports/crypto/e194_tabpfntsnorm/.",
    "runner": "experiments/e193_tsfm_norm.py --tsfm tabpfnts",
    "prefix": "e194_", "scout_prefix": None,
    "models": ["ridge"], "expected_arms": 38,
}

STUDIES["E195"] = {
    "title": "E189 rerun with TempoPFN states instead of Chronos-2-Synth: 5 axes x 7 transforms, ridge only",
    "idea": "E189's design unchanged except the frozen state: TempoPFN (AutoML-org/TempoPFN 38M), zero-shot, eval, no fine-tune; UNIVARIATE label series only (TempoPFN processes channels independently, so covariates cannot reach the target); state = encoder output at prediction position h (input of model.mlp). "
            "Extractor src/data_mani/tsfm_states.py --model tempopfn (venv /scratch/danielco/tsfm/envs/tempopfn) on exactly E189's covered rows (asserted equal "
            "to the Chronos-2 cov cache's row set), wall D-35d, 256-step context, frozen panel data/crypto/v2.0-asof-e189. "
            "Same 35 N_<axis>_<tf> arms + RAW, repo 'ridge', E131 blocks + held-out test block 2026-02-20..2026-08-20, "
            "alpha grid 1e-3..1e9 + boundary expansion, R_SLOT routing; B_ALL/B_COV reused from E189 (identical rows, "
            "schedule and model). Writes OUTSIDE results/metrics/: states /scratch/danielco/tsfmstates/tempopfn/, "
            "preds/scores results/reports/crypto/e195_tempopfnnorm/.",
    "runner": "experiments/e193_tsfm_norm.py --tsfm tempopfn",
    "prefix": "e195_", "scout_prefix": None,
    "models": ["ridge"], "expected_arms": 38,
}

STUDIES["E196"] = {
    "title": "E189 rerun with t0 states instead of Chronos-2-Synth: 5 axes x 7 transforms, ridge only",
    "idea": "E189's design unchanged except the frozen state: t0 (theforecastingcompany/t0-gamma), zero-shot, eval, no fine-tune; label target + 22 features as future covariates over context+horizon; state = decoder-block input (next-patch token ctx_patches-1+j) of the target row. "
            "Extractor src/data_mani/tsfm_states.py --model t0 (venv /scratch/danielco/tsfm2/venv_tt) on exactly E189's covered rows (asserted equal "
            "to the Chronos-2 cov cache's row set), wall D-35d, 256-step context, frozen panel data/crypto/v2.0-asof-e189. "
            "Same 35 N_<axis>_<tf> arms + RAW, repo 'ridge', E131 blocks + held-out test block 2026-02-20..2026-08-20, "
            "alpha grid 1e-3..1e9 + boundary expansion, R_SLOT routing; B_ALL/B_COV reused from E189 (identical rows, "
            "schedule and model). Writes OUTSIDE results/metrics/: states /scratch/danielco/tsfmstates/t0/, "
            "preds/scores results/reports/crypto/e196_t0norm/.",
    "runner": "experiments/e193_tsfm_norm.py --tsfm t0",
    "prefix": "e196_", "scout_prefix": None,
    "models": ["ridge"], "expected_arms": 38,
}

STUDIES["E197"] = {
    "title": "E189 rerun with Timestral states instead of Chronos-2-Synth: 5 axes x 7 transforms, ridge only",
    "idea": "E189's design unchanged except the frozen state: Timestral (mistralai/Timestral-209M), zero-shot, eval, no fine-tune; label target + 22 features as known covariates over context+horizon; state = QuantileHead input of the target row at the horizon patch holding D (un-mirrored pass). "
            "Extractor src/data_mani/tsfm_states.py --model timestral (venv /scratch/danielco/tsfm2/venv_tt) on exactly E189's covered rows (asserted equal "
            "to the Chronos-2 cov cache's row set), wall D-35d, 256-step context, frozen panel data/crypto/v2.0-asof-e189. "
            "Same 35 N_<axis>_<tf> arms + RAW, repo 'ridge', E131 blocks + held-out test block 2026-02-20..2026-08-20, "
            "alpha grid 1e-3..1e9 + boundary expansion, R_SLOT routing; B_ALL/B_COV reused from E189 (identical rows, "
            "schedule and model). Writes OUTSIDE results/metrics/: states /scratch/danielco/tsfmstates/timestral/, "
            "preds/scores results/reports/crypto/e197_timestralnorm/.",
    "runner": "experiments/e193_tsfm_norm.py --tsfm timestral",
    "prefix": "e197_", "scout_prefix": None,
    "models": ["ridge"], "expected_arms": 38,
}

STUDIES["E198"] = {
    "title": "Cross-sectional statistics of raw (pre-bin) features: crypto/v2.0-cs, B_all / B_covered / F_covered",
    "idea": "Rebuild raw volatility (simple-return var 19/59 weekdays), Bollinger z 20, Sharpe 20/60, RSI 20/60 and log "
            "USD volume 20 from spot closes (E157/E164-E166 definitions), attach as of D-1, gate wrong-coin series with "
            "build_vol_causal's identity gate, then add 15 columns: per-coin 20-quantile ranks (vol/sharpe/rsi 20+60) and "
            "squashed robust z of log vol 20/60; date-level causal-percentile CS median/Bowley skew of Bollinger z, "
            "median/IQR of log vol, std of log volume; two interactions (bollinger_20d x cs_trend, volatility_20d x "
            "cs_vol_level). Chosen by a pre-2024 screen (Bollinger CS median t +5.5, vol within-bin t -5.6). Evaluation "
            "follows the missing-value protocol (B_all, B_covered, F_covered on cov_cs_all, routed), ridge/mlp_ktz/lgb_ktz. "
            "Added 2026-11-20: ONE TABNET PER COIN, F_TN_COIN (v2.0-cs, 37 cols) vs its baseline B_TN_COIN (the 22 v2.0 "
            "features, no CS columns), identical covered rows, folds, pinned config and seeds; per-coin predictions ranked "
            "per date and routed into B_all. Per coin, the date-level CS columns become a time series the coin can weight.",
    "runner": "experiments/e198_cs_eval.py (dataset: src/data_mani/build_cs_moments.py)",
    "prefix": "e198_", "scout_prefix": None,
    "artifact_root": "results/reports/crypto/e198_cs",
    "models": ["ridge", "mlp_ktz", "lgb_ktz", "tabnet_percoin"], "expected_arms": 11,
}

STUDIES["E199"] = {
    "title": "E198 rerun of the per-coin TabNet arms with training that actually runs (batch 32): TN_B vs TN_F",
    "idea": "E198's per-coin TabNets never trained: batch 256 > every coin's <= 130 rows and the wrapper's drop_last dropped "
            "the only batch (in-sample bias 0.99, train R2 -40). Refit both arms with batch 32 / virtual 16, TV epochs, "
            "everything else E198's (v2.0-cs, cov_cs_all rows, E131 blocks + test block 11, seeds 0-2, < 30 rows -> ridge "
            "B_COV, R_SLOT into ridge B_ALL). Batch picked on development coins by training fit only (bias 0.012, train R2 "
            "0.73). Pooled arms reused from E198. Writes OUTSIDE results/metrics/: results/reports/crypto/e199_tabnet_percoin/.",
    "runner": "E198_VARIANT=e199 experiments/e198_cs_eval.py",
    "prefix": "e199_", "scout_prefix": None,
    "models": ["tabnet_percoin"], "expected_arms": 2,
    "artifact_root": "results/reports/crypto/e199_tabnet_percoin",
}

STUDIES["E200"] = {
    "title": "E198 with an equal-budget hyperparameter search: does v2.0-cs beat v2.0 when every arm is tuned?",
    "idea": "E198's pooled arms (B_ALL / B_COV / F_COV on ridge, lgb_ktz, mlp_ktz) used E131's fixed configs, tuned on v2.0. "
            "E200 searches instead: the SAME candidate list for every arm of a model (ridge alpha 0.1..1e5, 10; lgb "
            "num_leaves x colsample x min_child, 18; mlp alpha x lr x activation, 12), picked per block and seed on the last "
            "40 train dates after a 22-date purge by mean per-date Spearman, refit on all 130 dates. Same rows, blocks, seeds, "
            "routing and test block as E198; per-coin TabNet not searched (E199). Writes OUTSIDE results/metrics/: "
            "results/reports/crypto/e200_cs_tuned/.",
    "runner": "E198_VARIANT=e200 experiments/e198_cs_eval.py",
    "prefix": "e200_", "scout_prefix": None,
    "models": ["ridge", "mlp_ktz", "lgb_ktz"], "expected_arms": 9,
    "artifact_root": "results/reports/crypto/e200_cs_tuned",
}

STUDIES["E201"] = {
    "title": "E192 with an independent ridge per coin (own alpha per coin): own / own+v2.0 / LOO / LOO+v2.0 / CAT / CAT+v2.0",
    "idea": "E192's per-coin ridge on frozen Chronos-2-Synth RAW states (cache /scratch/danielco/c2syn, panel "
            "data/crypto/v2.0-asof-e189, E131 blocks + test block 2026-02-20..2026-08-20, R_SLOT routing, E189 scorer) but "
            "each coin picks its OWN alpha instead of one alpha per arm and block shared by all coins: validation MSE on the "
            "coin's rows in E189's purged inner split (fit train[:-62], validate last 40), 49-pt half-decade grid 1e-9..1e15, "
            "then refit on all the coin's block training rows. Arms A_OWN, AV_OWN (+22 v2.0), A_LOO, AV_LOO (own | "
            "leave-one-out mean of other covered coins), A_CAT, AV_CAT (every coin's state in fixed slots via the date Gram). "
            "Coins with >= 30 training rows but < 20 inner / < 10 validation rows take the block's median coin alpha; coins "
            "< 30 rows take the pooled twin (as E192). Twins reused: E192 C_*/CV_* (shared alpha), RAW/V_RAW/B_COV/B_ALL. "
            "Writes OUTSIDE results/metrics/: results/reports/crypto/e201_c2percoin_alpha/.",
    "runner": "experiments/e201_c2percoin_alpha.py",
    "prefix": "e201_", "scout_prefix": None,
    "models": ["ridge"], "expected_arms": 6,
}


STUDIES["E202"] = {
    "title": "Top-four TSFM states on the 60-day label: 60d states + 60d ridge scored on 20d, meta-residualised, blended with three live slots",
    "idea": "The four best E193-E197 arms (N_TS_MM of Timestral, TabPFN-TS, Toto 2.0, t0) re-extracted with target_binned_return_60 as the "
            "label series (wall D-91d = E189's D-35d + the 56 days the 60-day label lags the 20-day one in the frozen panel; same 256-step "
            "context and >=32-label rule on the 60-day label, 417,199 covered rows), ridge tuned and fitted on the 60-day label (outer "
            "train window 130 dates ending 78 dates before each E131 block so every 60-day label is resolved at block start; inner split "
            "E189's), scored routed on the payable 20-day label as in E193. Reference B_ALL60 = v2.0 ridge on the 60-day label. Then the "
            "eight models (4 x 20d from E193-E197, 4 x 60d) meta-residualised (E107 transform, src.prediction.meta_resid, strength 0.5, "
            "meta lag 5d) and screened as prediction-level rank-average blends with CU_SA_IA_BO_MA_R_01, CU_SA_IA_BO_MA_01, CU_SA_IA_BO_02 "
            "on their common window, picked on dates < 2026-02-20, read on the rest. Writes OUTSIDE results/metrics/ for the fits: states "
            "/scratch/danielco/tsfmstates60/<model>/, preds/scores/tables results/reports/crypto/e202_tsfm_t60/; the 16 exported runs go "
            "to results/{forecast,per_period,metrics}/crypto/tsfm_states/e202_*.",
    "runner": "experiments/e202_tsfm_t60.py",
    "prefix": "e202_", "scout_prefix": None,
    "models": ["tsfm_states"], "expected_arms": 16,
}

STUDIES["E203"] = {
    "title": "CU_SA_IA_BO_02 / _MA_01 / _MA_R_01 retrained from scratch with the 9 replacement volatility measures",
    "idea": "Every leaf under the three slots (SACI_04, CURUPIRA_04, CURUPIRA_05 + 5 members, CURUPIRA_05_60 + 5 members, "
            "IA_01, IA_02, MA_FENC, MA_ALLFEAT) refitted with the live protocol (src.live.refit.fit_one) on the 11 "
            "volatility-replacement development folds, 3 arms per the missing-value standard: B_all (deployed features, full "
            "universe), B_cov (deployed features on rows with all 9 new measures, 'old vol'), F_cov (feature_volatility_20d/60d "
            "replaced by the 9 measures, same rows, 'new vol'). Derived v2.0 statistics recomputed on the new block: causal "
            "symmeans (NaN-aware), rolling means, 40d-120d vol spreads, vol products on the 9-measure mean; one-hot vocabulary "
            "from each arm's rows. Slots rank-averaged in-arm (E107 resid on resid legs) and routed into B_all ranks. "
            "Writes OUTSIDE results/metrics/: results/e203_volrep_slots/ (leaves/, scores.parquet, table.csv, paired_deltas.csv). "
            "Features were selected on these same folds, so the comparison is development-only.",
    "runner": "experiments/e203_volrep_slots.py",
    "prefix": "e203_", "scout_prefix": None,
    "models": ["lgb", "ridge_glmnet", "ridge", "mlp", "rf_ktz"], "expected_arms": 0,
}


STUDIES["E204"] = {
    "title": "Fixed-weight rank blends of E191's three LightGBM arms with CU_SA_IA_BO_MA_R_01, CU_SA_IA_BO_02, CU_R_IA_MA_60_01",
    "idea": "Per-date percentile-rank averages with weights fixed in advance (BOOK3 = the 3 slots equal; ALL6; BOOK3 + each "
            "E191 lgb arm; BOOK3 + L3 50/50; BOOK3 + L_REL_N_TS_MM at 10/20/30%), every member and blend scored on one "
            "row set (the slots' 300-coin backtest universe x 470 dates 2024-07-25..2026-05-13), corr on target 20, mmc vs "
            "the frozen E189 meta model; NW lag 20 vs BOOK3 and vs CU_SA_IA_BO_MA_R_01, Holm. No fitting. Writes OUTSIDE "
            "results/metrics/: results/reports/crypto/e204_blend_e191_slots/.",
    "runner": "experiments/e204_blend_e191_slots.py",
    "prefix": "e204_", "scout_prefix": None,
    "models": ["blend"], "expected_arms": 15,
}


STUDIES["E205"] = {
    "title": "Per-asset TS momentum formula datasets: ridge and sklearn-initialised Torch MLP",
    "idea": "User-requested12 formula datasets, each containing all11 TS-binned weekday-lookback variants as joint inputs. "
            "24 portfolios =12 formulas x{ridge,mlp_torch}; separate scaler/model/tuning per permanent asset ID, "
            "no pooled model, no one-hot encodings or cross-sectional signal processing. "
            "Fresh inner asset-time MSE selection: ridge100 alphas; Torch identityMLP80 frozen E163 candidates, "
            "exact NumPy/sklearn weights AND biases only, five refit seeds. Independent parameter blocks batched "
            "for compute. Outer130/purge22/predict130; inner68/purge22/validate40; labels before2026-02-20 only. "
            "Common causal coverage; per-asset historical-mean controls/fallback, covered portfolios and full-universe "
            "rank-slot routing; fixed equal-rank12-formula/model and24-model ensembles. "
            "CORR/historical-meta proxyMMC/payout/drawdown, HAC20/block20, coverage/asset/seed/fold diagnostics. "
            "Standalone research, no marginal-feature/deployment claim or notifications. "
            "Writes OUTSIDE results/metrics/: results/reports/crypto/e205_asset_momentum/.",
    "runner": "experiments/e205_asset_momentum.py",
    "prefix": "e205_", "scout_prefix": None,
    "models": ["ridge", "mlp_torch"], "expected_arms": 24,
    "artifact_root": "results/reports/crypto/e205_asset_momentum",
}


STUDIES["E206"] = {
    "title": "Momentum3 frozen TSFM embeddings: 72 per-asset ridge forecasting and portfolio configurations",
    "idea": "crypto/v2.0-e205-ts-momentum3; frozen Timestral/t0/Chronos-2/TabPFN-TS, contextual pre-head states from each asset's own resolved label and33 momentum covariates. "
            "Six standardizations x own/leave-one-out distribution/full training-universe concatenation =72 separately named configurations, fresh independent per-asset ridges. "
            "Train before2024, validation2024 with35-calendar-day label resolution wall, final test2025-01-01..2026-02-19; no test tuning. "
            "Original dataset and signal choices already explored in E205: reserved-grid test, not virgin signal confirmation. "
            "Actual source-price top/bottom-decile portfolios, lag1 calendar day,10bps per traded notional, missing-price accountability; Numerai/proxyMMC separately. "
            "Study-scoped scheduler share0.60 doubles default0.30 without mutating defaults; restore/expire scoped lease on completion/stop. "
            "Writes OUTSIDE results/metrics/: results/reports/crypto/e206_momentum3_tsfm/; reusable frozen caches /scratch/danielco/e206_momentum3_tsfm/.",
    "runner": "experiments/e206_momentum3_tsfm.py", "prefix": "e206_", "scout_prefix": None,
    "models": ["timestral", "t0", "chronos2", "tabpfnts"], "expected_arms": 72,
    "artifact_root": "results/reports/crypto/e206_momentum3_tsfm",
}


STUDIES["E207"] = {
    "title": "E206 full-sample walk-forward portfolio scoring on momentum3",
    "idea": "User requests full-sample portfolio scoring instead of reserved train/test summaries. Reuse all four frozen E206 embedding caches; refit72 per-asset ridge configurations chronologically across history with35-calendar-day label purges, trailing504 panel dates,63-date inner validation,130-date forecast blocks. Score one concatenated full-history OOS portfolio per configuration; explicit warm-up/cash, no in-sample substitution. Writes results/reports/crypto/e207_fullsample/ and /scratch/danielco/e207_fullsample/. Scoped doubled scheduler allowance inherited per fold and restored after each stop/completion.",
    "runner": "experiments/e207_fullsample.py", "prefix": "e207_", "scout_prefix": None,
    "models": ["timestral", "t0", "chronos2", "tabpfnts"], "expected_arms":72,
    "artifact_root":"results/reports/crypto/e207_fullsample",
}


def main(argv=None):
    parser = argparse.ArgumentParser(
        description="Refresh and query the experiment index.")
    parser.add_argument("--db", default=DB_PATH, help="database path")
    parser.add_argument("--arms", metavar="ID",
                        help="print every arm of one study, e.g. E09")
    parser.add_argument("--sql", help="run an arbitrary read-only query")
    parser.add_argument("--no-refresh", action="store_true",
                        help="query without rescanning; only for a machine where "
                             "results/ is unavailable, since every status field "
                             "then describes the last refresh, not now")
    args = parser.parse_args(argv)

    if not args.no_refresh:
        studies, arms = refresh(args.db)
        if args.sql or args.arms:
            print("refreshed: %d studies, %d arms\n" % (studies, arms))

    if args.sql:
        connection = sqlite3.connect(args.db)
        try:
            cursor = connection.execute(args.sql)
            names = [d[0] for d in cursor.description or []]
            if names:
                print(" | ".join(names))
            for row in cursor.fetchall():
                print(" | ".join("" if v is None else str(v) for v in row))
        finally:
            connection.close()
    elif args.arms:
        print_arms(args.arms, args.db)
    else:
        print_summary(args.db)
    return 0


STUDIES["E208"] = {
    "title": "Per-coin TabNet (E199) fitted on the 60-day label, residualised, and rank-blended with the CU_SA_IA_BO book",
    "idea": "E199's TN_B / TN_F refitted on target_binned_return_60 (purge 60, same blocks, batch 32, seeds 0-2), scored on "
            "the 20-day label. The four TabNets (TN_B/TN_F x fit 20/60) are residualised on the meta model lagged 5 days "
            "(E107, strength 0.5). Equal-weight rank blends of 2-5 members: pool A = the 4 residualised TabNets + IA_02, "
            "CURUPIRA_05_60, CU_SA_IA_BO_01, MAPINGUARI_01; pool B = the 4 raw TabNets + CU_SA_IA_BO_02, CU_SA_IA_BO_MA_01, "
            "CU_SA_IA_BO_MA_R_01; on the slots' 300-coin x 470-date row set. Writes OUTSIDE results/metrics/: "
            "results/reports/crypto/e208_tabnet_t60/.",
    "runner": "E198_VARIANT=e208 experiments/e198_cs_eval.py + experiments/e208_tabnet_ensembles.py",
    "prefix": "e208_", "scout_prefix": None,
    "models": ["tabnet_percoin"], "expected_arms": 2,
    "artifact_root": "results/reports/crypto/e208_tabnet_t60",
}

STUDIES["E209"] = {
    "title": "E205-style independent per-asset selected volatility models with matched momentum controls",
    "idea": "Nine selected volatility estimator/calendar/side configurations, each jointly using11 own-history-binned windows; "
            "also selected9 pre-CS views, joint momentum132 TS-bin control, and combined141 inputs. "
            "12 datasets x ridge/Torch identityMLP =24 portfolios, separate scaler/inner-MSE tuning/weights per asset. "
            "E205 unchanged100-alpha/80-candidate searches, sklearn weights AND biases, five MLP refit seeds, "
            "outer130/purge22/test130 and inner68/purge22/validation40. Common causal source and fit coverage, "
            "per-asset matched-mean controls and full-universe fallback, exact baseline rank-slot routing. "
            "Three fixed nine-formula ensembles, paired matched momentum/combined comparisons, HAC20/block20 bootstrap. "
            "Frozen E157 prices and E205 momentum inputs, source-prefix audits; current-vendor and prior-selection caveats. "
            "Development-only dates<2026-02-20; no native22 marginal/live or investment-return claim. "
            "Writes OUTSIDE results/metrics/: results/reports/crypto/e209_asset_volatility/; completion emails PDF.",
    "runner": "experiments/e209_asset_volatility.py", "prefix": "e209_", "scout_prefix": None,
    "models": ["ridge", "mlp_torch"], "expected_arms": 24,
    "artifact_root": "results/reports/crypto/e209_asset_volatility",
}


STUDIES["E210"] = {
    "title": "Recommended E206 TSFM and momentum prediction ensemble search",
    "idea": "User requests all 2/3/4/5-member ensembles of the five E206 recommended common-asset PDF rows: Chronos rolling C, t0 rolling C, TabPFN-TS asset C, Timestral robust C and momentum ridge. Equal within-date prediction-rank average, rescore CORR/historical-meta proxyMMC on identical common assets and297 score dates; 26 ensembles plus5 reproduced standalone controls. Consolidated payout-descending table, unannualized sharpe.p and cumulative payout plot for the top2 ensembles plus5 standalone models appended to E206 PDF. Exploratory same-history membership selection; no refitting or independent confirmation, no investment-return or marginal-native-feature claim. Writes OUTSIDE results/metrics/: results/reports/crypto/e210_tsfm_ensembles/; source E206 forecasts and common-mask artifacts frozen/hashed.",
    "runner": "experiments/e210_tsfm_ensembles.py", "prefix": "e210_", "scout_prefix": None,
    "models": ["rank_ensemble"], "expected_arms": 26,
    "artifact_root": "results/reports/crypto/e210_tsfm_ensembles",
}


STUDIES["E211"] = {
    "title": "Momentum3 20d/60d full-history TSFM heads, causal meta residualization and ensembles",
    "idea": "User requests retraining Chronos rolling C, momentum ridge, t0 rolling C and Timestral robust C on60d, evaluating20d/60d raw and prediction residualized against >=5-calendar-day lagged meta (existing strength0.5), then ensemble search and all-trial tables/top5 curves. Fresh matched full-history chronological20d/60d per-asset heads, trailing504 dates,63-date inner validation,130-date forecast blocks; label walls35/91 calendar days. Reuse20d frozen embeddings; regenerate3 target60 embedding caches with target60 context and91d wall; frozen checkpoints unchanged. 8 head streams ->16 raw/residual standalone forecasts; each scored on20d and60d on common asset/date keys. All6868 equal-rank2..5 subsets plus16 controls, scored on both targets (13768 rows). Payout/sharpe.p/cumulative-payout only; same-history selection exploratory. Writes results/reports/crypto/e211_cross_target_tsfm/ and /scratch/danielco/e211_cross_target_tsfm/. User-authorized GPU restart2026-11-23: one idle GPU per host (gpu_slots=1), default30% CPU/RAM share, reuse completed asset caches, resumable folds and bounded recovery.",
    "runner": "experiments/e211_cross_target_tsfm.py", "prefix": "e211_", "scout_prefix": None,
    "models": ["chronos2", "t0", "timestral", "momentum"], "expected_arms": 8,
    "artifact_root": "results/reports/crypto/e211_cross_target_tsfm",
}


STUDIES["E212"] = {
    "title": "Volatility99 TSFM signal experiment: GPU-queued horizon-specific H, per-asset C ridge and exhaustive ensembles",
    "idea": "User invoked tsfm-signal-experiment on crypto/v2.0-e209-ts-volatility99 with available GPUs and waiting queue. "
            "Chronos-2/t0/Timestral (TabPFN-TS canceled by user 2026-11-26), each fresh target20/60-context frozen H plus feature-only per-asset ridge control. "
            "Recommended rolling/rolling/robust H, C-only fixed training vocabulary,33 alpha grid and causal rolling-window selection. "
            "35/91 calendar-day walls, context256/min32, trailing504/validation63/forecast130, first origin after200 dates. "
            "8 head streams,16 raw/residual standalones,6868 exhaustive2..5-member subsets; raw and once-post-residualized blend views "
            "on BOTH evaluation targets =27504 rows. Lagged meta strength0.5, snapshot<=D-5; native helper parity. "
            "Common causal rank/transform universe before evaluation-only label/meta masking, same assets/dates, full-panel baseline rank-slot routing. "
            "Both-target standalone tables, DAILY payout correlation heatmaps, all standalone cumulative curves and top THREE ensemble curves, "
            "full machine tables/daily metrics/reconstructable forecasts, hashes, audits and PDF emailed at completion. "
            "No momentum data/cache reuse, no new holdout opening, no native22 marginal/live/investment-return claim. "
            "Writes OUTSIDE results/metrics/: results/reports/crypto/e212_volatility99_tsfm/; shared home cache results/reports/crypto/e212_volatility99_tsfm/cache/. "
            "Default30% CPU/RAM, one study GPU per host when free, no CPU extraction fallback; registered GPU smokes precede extraction.",
    "runner": "experiments/e212_volatility99_tsfm.py", "prefix": "e212_", "scout_prefix": None,
    "models": ["chronos2", "t0", "timestral", "feature_ridge"], "expected_arms": 8,
    "artifact_root": "results/reports/crypto/e212_volatility99_tsfm",
}


STUDIES["E213"] = {
    "title": "E206 rolling/cross-section design-C exhaustive 2..8 ensembles",
    "idea": "User requests daily-payout correlation heatmap for8 E206 design-C configurations (4 TSFMs x rolling/cross_section), all247 equal-rank2..8-member ensembles, payout-ranked table, top3 ensemble cumulative payout plus8 standalone curves on original common assets/297 dates. Fresh prediction-blend scoring, standalone replay, no retraining; same-history selection exploratory. Writes results/reports/crypto/e213_design_c_ensembles/; append to E206_standardization_comparison.pdf. No price-return claims.",
    "runner": "experiments/e213_design_c_ensembles.py", "prefix": "e213_", "scout_prefix": None,
    "models": ["rank_ensemble"], "expected_arms": 247,
    "artifact_root": "results/reports/crypto/e213_design_c_ensembles",
}


STUDIES["E214"] = {
 "title": "E213 fixed best ensemble and component meta-residualization strengths and blends",
 "idea": "User confirms both fixed best ensemble and its4 component models: strengths0/.25/.5/.75/1 against native lag>=5-day meta,25 variants, all68380 equal-rank2..5 blends plus25 controls on same E213 common asset/date sample. Fresh scoring of predictions; payout/corr/proxyMMC/sharpe.p/maxdd.p, comparison tables and cumulative payout plots. Same-history search exploratory, no refits. Writes results/reports/crypto/e214_meta_variants/; full all-trial CSV, concise PDF with all25 standalone variants and top50 blends.",
 "runner": "experiments/e214_meta_variants.py", "prefix": "e214_", "scout_prefix": None,
 "models": ["meta_resid"], "expected_arms": 25,
 "artifact_root": "results/reports/crypto/e214_meta_variants",
}


STUDIES["E215"] = {
 "title": "Three CU_SA book slots plus FIXED_s0.75 exhaustive rank ensembles",
 "idea": "User requests CU_SA_IA_BO_02, CU_SA_IA_BO_MA_R_01, CU_SA_IA_BO_MA_01 and E214 FIXED_s0.75 blends, performance table and cumulative payout. Reuse canonical historical slot forecasts and frozen FIXED predictions, strict common symbol/date rows; re-rank within shared dates, fresh target20 CORR/proxyMMC, payout/sharpe.p/maxdd.p. All11 equal-rank2..4 subsets plus4 controls. No refits/re-residualization or live leaderboard claims; same-history selection exploratory. Writes results/reports/crypto/e215_book_fixed_ensembles/.",
 "runner": "experiments/e215_book_fixed_ensembles.py", "prefix": "e215_", "scout_prefix": None,
 "models": ["rank_ensemble"], "expected_arms": 11,
 "artifact_root": "results/reports/crypto/e215_book_fixed_ensembles",
}


STUDIES["E216"] = {
 "title": "JACI_01 live path: historical parity and production round trip for CU_SA_IA_BO_MA_JA_01",
 "idea": "User asks to start submissions to the new account slot cu_sa_ia_bo_ma_ja_01 the proper way. Build src/live/jaci.py: "
         "incremental spot refresh (same per-symbol source), live momentum3 (E205 formulas, prior TS bins, E157 cohort), "
         "pinned Chronos-2/t0/Timestral state extraction, causal rolling/cross_section normalization, design-C kernel "
         "with the FROZEN E206 per-asset dual-ridge heads (final fit <=2024-11-27, no refit), equal-rank 4-blend, "
         "0.75 lagged-meta residualization; slot routes the 50/50 CU_SA_IA_BO_MA_R_01+JACI blend into CU ranks. "
         "Parity gates: re-extracted states vs stored float16, recomputed heads vs stored E206 predictions, recomputed "
         "FIXED_s0.75 vs E214 on test dates; then a dry-run on the live date before ORDER promotion. "
         "Writes results/reports/crypto/e216_jaci_live/ and models/live/jaci/; states /scratch/danielco/jaci_live/.",
 "runner": "src/live/jaci.py", "prefix": "e216_", "scout_prefix": None,
 "models": ["jaci_live"], "expected_arms": 0,
 "artifact_root": "results/reports/crypto/e216_jaci_live",
}


STUDIES["E217"] = {
 "title": "Restored E206 suggestions plus cross-section and post-blend meta residualization",
 "idea": "User restores attached E206 backup five-row suggestions, adds Chronos/t0/Timestral cross_section C, excludes TabPFN-TS cross_section. Eight rows ->247 equal-rank2..8 subsets, each raw and output-residualized strength0.5 against native lag>=5 meta.502 scores including8 standalone controls on E206 common assets/297 dates. Restore main E206 table/plots, append raw/residual ensemble table and cumulative comparisons; preserve backup/history, hashes and forecasts. No fits/new labels; exploratory same-history selection. Outputs results/reports/crypto/e217_restored_suggestions/ and restored E206_momentum3_tsfm.pdf.",
 "runner": "experiments/e217_restored_suggestions.py", "prefix": "e217_", "scout_prefix": None,
 "models": ["rank_ensemble"], "expected_arms": 494,
 "artifact_root": "results/reports/crypto/e217_restored_suggestions",
}


STUDIES["E218"] = {
 "title": "Per-asset KTZ learners on seven frozen E206 design-C inputs plus ridge ensembles",
 "idea": "User requests screenshot seven TSFM input configurations excluding momentum: Chronos rolling/cross_section C; t0 rolling/cross_section C; Timestral robust/cross_section C; TabPFN-TS asset C. Reuse exact normalized H, selected rolling windows and training-asset vocabulary, explicitly materialize C (no PCA/kernel-as-features). Fresh per-asset lgbm_ktz (repo lgb_ktz), native sklearn-initialized mlp_ktz, catboost_ktz with4 frozen KTZ candidates per family, past-validation MSE per asset, fresh final refit. Original target20/date splits and matched297-date common scoring vs7 ridge references.21 new portfolios plus7 ridge, all122409 equal-rank2..5 subsets, all-trial CSV and concise PDF/plots. User explicitly authorizes one-off CPU share0.60 (default0.30 unchanged), auto restore on stop/completion, start email and completion email with PDF. Writes results/reports/crypto/e218_asset_ktz_states/ and /scratch/danielco/e218_asset_ktz_states/. Atomic configuration/asset/model checkpoints, bounded recovery, exact identity-MLP affine snapshots to avoid redundant large hidden-weight archives. Same-history exploratory standalone research, no live/price-return claims.",
 "runner": "experiments/e218_asset_ktz_states.py", "prefix": "e218_", "scout_prefix": None,
 "models": ["lgbm_ktz","mlp_ktz","catboost_ktz"], "expected_arms": 21,
 "artifact_root": "results/reports/crypto/e218_asset_ktz_states",
}

STUDIES["E219"] = {
    "title": "E205/E209-style independent per-asset reversal metrics: 17 formula datasets x 11 TS-binned windows",
    "idea": "User asks to define reversal metrics (incl. short RSI and pivots) and run step 2 in the style of the latest "
            "volatility/momentum studies: one model per asset, TS bins. 17 formula datasets from "
            "src/data_mani/reversal_metrics.py (short return; residual on BTC and BTC+ETH; vol-scaled return; "
            "stochastic %K; distance from w-high/low; low/high abnormal-volume return; max/min daily return; "
            "trend deviation; RSI Wilder and SMA; classic floor pivot over ATR; swing-high/low distance), each "
            "jointly using 11 weekday windows 2/3/4/5/7/10/14/20/30/60/120 (swing half-widths 1..40) as strictly-prior "
            "own-history 252/min126 five-bin TS inputs, D-1 attach. Plus matched E205 momentum132 control refitted on "
            "identical common rows. 18 datasets x {ridge, Torch identity MLP} = 36 portfolios; unchanged E205 per-asset "
            "tuning (100 alphas / 80 frozen candidates, five seeds), folds, fallback, rank-slot routing, scoring. "
            "Three fixed 17-formula equal-rank ensembles; paired HAC20/block20 vs asset mean, baseline and momentum132. "
            "BTC/ETH excluded (residual factors). Development dates <2026-02-20; no native22 marginal/live claim. "
            "Writes OUTSIDE results/metrics/: results/reports/crypto/e219_asset_reversal/; completion emails PDF.",
    "runner": "experiments/e219_asset_reversal.py", "prefix": "e219_", "scout_prefix": None,
    "models": ["ridge", "mlp_torch"], "expected_arms": 36,
    "artifact_root": "results/reports/crypto/e219_asset_reversal",
}



STUDIES["E220"] = {
 "title": "JA four H configurations: per-asset KTZ heads, H versus H plus momentum33",
 "idea": "User requests MLP KTZ sklearn initialization, LightGBM KTZ, TabNet KTZ on JA four TSFM/standardization/design datasets, then same heads on H concatenated with crypto/v2.0-e205-ts-momentum3. Chronos2 rolling C, t0 cross_section C, t0 rolling C, Timestral cross_section C. Each target asset receives fixed-vocabulary full C plus its own33 momentum columns in Hmom.24 portfolios:8 exact E218 H-only MLP/LGB references plus16 fresh per-asset portfolios (4 H-only TabNet +12 Hmom). Original E206/E218 target20 splits, common masks/label wall, four frozen candidates/family, per-asset validation MSE then independent final refit. TabNet KTZ axes preserved except effective batch=min64,grid batch,largest power2<=fit rows; virtual batch capped correspondingly. Exact sparse identity storage avoids quadratic allocation; no projection/PCA/grouping. Prediction/gradient parity and small-history/serialization tests required before launch. Own cache copies hashed, original caches never modified. Matched common payout metrics and PDF/cumulative plot; no new ensembles or residualization requested. Source vintage/pretraining limits inherited; no marginal/live claim. OUTSIDE results/metrics: results/reports/crypto/e220_ja_heads/; scratch /scratch/danielco/e220_ja_heads/. Default30percent admission,4 cores per worker,48GiB reservation.",
 "runner":"experiments/e220_ja_heads.py", "prefix":"e220_", "scout_prefix":None,
 "models":["mlp_ktz","lgbm_ktz","tabnet_ktz"], "expected_arms":24,
 "artifact_root":"results/reports/crypto/e220_ja_heads",
}

STUDIES["E221"] = {
 "title": "Reversal187 TSFM states: per-asset ridge/LightGBM/MLP/TabNet on H and H plus reversal187",
 "idea": "User requests representations of the selected TSFMs (Chronos-2, t0, TabPFN-TS, Timestral) on crypto/v2.0-e219-ts-reversal187 with the recommended standardization (Chronos-2/t0 rolling 63/126/252 chosen by H-ridge validation MSE, TabPFN-TS asset, Timestral robust) and design C, then per-asset ridge, lgbm_ktz, mlp_ktz and tabnet_ktz tuned from scratch on H, and again on H concatenated with the asset's own 187 reversal187 columns (HX); matched reversal187-only (X) control per learner. Unchanged E212 extractor, target20 context only, 35-day label wall, context 256/min 32; GPU-queued smokes then extraction. E206 target20 splits; ridge 33 alphas, KTZ four frozen E220 candidates/family, validation MSE then fresh final fit. One common causal sample (complete187 coverage, all four H valid, 32-origin history). 36 portfolios = 4 TSFMs x {H,HX} x 4 learners + 4 X controls; paired NW20 deltas HX-X, HX-H, H-X; routed full-panel outputs on an X-ridge baseline. OUTSIDE results/metrics: results/reports/crypto/e221_reversal187_tsfm/; embeddings and C matrices /scratch/danielco/e221_reversal187_tsfm/.",
 "runner":"experiments/e221_reversal187_tsfm.py", "prefix":"e221_", "scout_prefix":None,
 "models":["chronos2","t0","timestral","ridge","lgbm_ktz","mlp_ktz","tabnet_ktz"], "expected_arms":28,
 "artifact_root":"results/reports/crypto/e221_reversal187_tsfm",
}

STUDIES["E222"] = {
 "title": "Chronos-2 feature-row state mean vs target-row state, per-asset design-C ridge",
 "idea": "User asks whether the discarded Chronos-2 states of the 187 reversal187 covariate rows add value. Same Chronos-2 pass as E221 (frozen E221 panel, target20 context, 35-day wall, E212 extractor via src/data_mani/e222_featmean_embeddings.py) keeping the target-row state and the mean of the 187 feature-row states at the same output patch. Per-asset dual ridge, design C, rolling standardization (63/126/252 by validation MSE), E206 target20 splits, three arms on one common sample: T (target row, parity-checked vs E221), F (feature-row mean), TF (concatenated); paired NW20 F-T, TF-T, TF-F. OUTSIDE results/metrics: results/reports/crypto/e222_c2_featmean_ridge/; cache /scratch/danielco/e222_c2_featmean_ridge/.",
 "runner":"experiments/e222_c2_featmean_ridge.py", "prefix":"e222_", "scout_prefix":None,
 "models":["chronos2","ridge"], "expected_arms":3,
 "artifact_root":"results/reports/crypto/e222_c2_featmean_ridge",
}

STUDIES["E223"] = {
 "title": "E222 rebuilt on westeros with six standardizations of H, Chronos-2 T/F/TF ridge",
 "idea": "User asks for a new version of E222 with a different standardization of the hidden states H, and chose all of them: rolling (63/126/252 by validation MSE, the E222 baseline), pooled, asset, cross_section, robust and l2. Built on westeros, which cannot reach E221/E222's inputs, so the chain is rebuilt from a FRESH price download (yfinance -> Binance cascade), a westeros-vintage reversal187 dataset (data/crypto/v2.0-e223-ts-reversal187, same E219 formulas on the frozen E156 keys) and a re-made E221-style panel; numbers are therefore not E222's and the rolling arm is the matched rebuilt baseline. Chronos-2 extraction with the E222 extractor (target row + mean of the 187 feature-row states). Per-asset dual ridge, design C, 33 alphas, E206 target20 splits; 3 arms (T, F, TF) x 6 standardizations = 18 portfolios on one common sample; paired NW20 F-T, TF-T, TF-F per standardization and each standardization vs rolling. OUTSIDE results/metrics: results/reports/crypto/e223_c2_featmean_norms/; cache /home/danielco/scratch/e223_c2_featmean_norms/.",
 "runner":"experiments/e223_featmean_norms.py", "prefix":"e223_", "scout_prefix":None,
 "models":["chronos2","ridge"], "expected_arms":18,
 "artifact_root":"results/reports/crypto/e223_c2_featmean_norms",
}

STUDIES["E224"] = {
 "title": "E222 and E223 with t0 and Timestral: target-row vs feature-row-mean states, six standardizations",
 "idea": "User asks to run E222 and its standardization variant E223 again with representations built by t0 (t0-gamma) and Timestral (Timestral-209M). Same westeros rebuild as E223 (fresh prices, v2.0-e223-ts-reversal187, same panel and common sample), extractors keep the target row's pre-head state and the mean of the 187 covariate-row states at the same horizon token. Per TSFM: T, F, TF x 6 standardizations (rolling 63/126/252, pooled, asset, cross_section, robust, l2) = 18 portfolios, 36 in all; per-asset dual ridge, design C, E206 target20 splits; paired NW20 as E223. OUTSIDE results/metrics: results/reports/crypto/e224_t0_timestral_featmean_norms/; cache /home/danielco/scratch/e223_c2_featmean_norms/.",
 "runner":"experiments/e223_featmean_norms.py", "prefix":"e224_", "scout_prefix":None,
 "models":["t0","timestral","ridge"], "expected_arms":36,
 "artifact_root":"results/reports/crypto/e224_t0_timestral_featmean_norms",
}

STUDIES["E225"] = {
 "title": "E222+E223 on momentum3: Chronos-2 target-row vs covariate-row-mean states, six standardizations",
 "idea": "User asks for the same extended experiment as E223 but with crypto/v2.0-e205-ts-momentum3 as inputs. E206's frozen momentum3 panel (target20 + 33 momentum covariates, 35-day wall, E206 target20 splits; panel symlinked, PREPARED.json copied with dataset added) through the unchanged E222 extractor: target-row state T (compared with E206's Chronos-2 cache) and mean of the 33 covariate-row states F; per-asset design-C dual ridge under rolling, pooled, asset, robust, cross_section, l2; arms T, F, TF; 18 fits on one common sample; paired NW20 within norm and against rolling. OUTSIDE results/metrics: results/reports/crypto/e225_mom3_c2_featmean_norms/; cache /scratch/danielco/e225_mom3_c2_featmean_norms/.",
 "runner":"experiments/e225_mom3_c2_featmean_norms.py", "prefix":"e225_", "scout_prefix":None,
 "models":["chronos2","ridge"], "expected_arms":18,
 "artifact_root":"results/reports/crypto/e225_mom3_c2_featmean_norms",
}

STUDIES["E226"] = {
 "title": "Volatility99 CS-only and TS+CS per-asset ridge controls for E212",
 "idea": "User requests adding CS-only bin processing of the selected nine volatility formula groups x11 windows to the TS99 base, packaging both TS99 and CS99 as a separate198-input dataset, tuning ridge20/60, and adding results to E212 PDF. CS ranks use only finite, source-eligible raw D-1 volatility estimates per feature/date, average ties, five bins; no TS transformation before CS. NaNs and all base keys retained. Four fresh per-asset fits (CS99/TS+CS198 x20/60) match E212 common training/evaluation keys, folds,35/91-day walls, train-only scaling and33-alpha search. Existing TS99 forecasts are controls, not refitted; raw/residual strength0.5 D-5 views scored on both targets. OUTSIDE results/metrics: data/crypto/v2.0-e226-ts-cs-volatility198 and results/reports/crypto/e226_volatility_cs_ridge; existing E212 ensemble membership/results remain fixed. Research representation comparison, no native-feature marginal/live claim.",
 "runner":"experiments/e226_volatility_cs_ridge.py", "prefix":"e226_", "scout_prefix":None,
 "models":["ridge"], "expected_arms":4,
 "artifact_root":"results/reports/crypto/e226_volatility_cs_ridge",
}

STUDIES["E227"] = {
 "title": "Original v2.0 volatility-only tuned ridge controls for E212",
 "idea": "User asks to add tuned ridge using v2.0 volatility features to the report. Two fresh per-asset heads (20d/60d) on feature_volatility_20d and feature_volatility_60d from frozen v2.0-e156-frozen, no additional binning. Match E212 common training, validation, forecasts and scoring keys; trailing504/validation63/forecast130,35/91-day label walls, train-only scaling,33 alphas1e-4..1e4. Exact primal ridge for two inputs, audited against original dual solver. Raw/residual D-5 strength0.5, both evaluation targets. OUTSIDE results/metrics: results/reports/crypto/e227_v20_volatility_ridge. Add standalone controls to existing E212/E226 tables, plots and heatmaps; existing forecasts, trials and ensemble pool unchanged. Feature-only retrospective comparison, not native22 marginal/live claim.",
 "runner":"experiments/e227_v20_volatility_ridge.py", "prefix":"e227_", "scout_prefix":None,
 "models":["ridge"], "expected_arms":2,
 "artifact_root":"results/reports/crypto/e227_v20_volatility_ridge",
}

STUDIES["E228"] = {
 "title": "Top-five standalone hidden-state momentum versus E212 volatility correlations",
 "idea": "User requests a correlation matrix between top5 per-asset hidden-state momentum and top5 E212 volatility models, explicitly excluding ensembles. Pool completed E206 design-C TSFM standalone configurations and E211 H-only raw/residual standalone streams; exclude feature-only momentum controls and unfinished E218/E220/E225 studies. Volatility pool is all28 standalone streams in updated E212/E226/E227 report. Rescore all candidates on one joint covered asset/date cohort with consistent target20 and E212 historical-meta benchmark; rank each family by mean20d payout, select5 each. Frozen residual views retained as delivered. Pearson correlation of daily payout series and equal-date mean Spearman prediction-rank correlation; full10x10 and cross-family5x5 matrices, selected-model mapping, coverage, native-score and reconstruction audits. No training, new ensembles, live or native-feature marginal claim. Same-history top selection exploratory. OUTSIDE results/metrics: results/reports/crypto/e228_momentum_volatility_correlation.",
 "runner":"experiments/e228_momentum_volatility_correlation.py", "prefix":"e228_", "scout_prefix":None,
 "models":["forecast_correlation"], "expected_arms":10,
 "artifact_root":"results/reports/crypto/e228_momentum_volatility_correlation",
}

STUDIES["E229"] = {
 "title": "Exhaustive rank ensembles of E228 top-five momentum and volatility models",
 "idea": "User requests ensembles of the ten E228 selected standalone models, cumulative results and table. Freeze E228 selections and common 297-date target20 cohort. Exhaustive equal-weight within-date prediction-rank blends of every subset of size2..10:1013 ensembles (961 mixed,26 momentum-only,26 volatility-only), plus10 standalone controls. Preserve original member residual transforms, no new residualization or fitting. Exact integer midrank accumulation; same permanent keys/labels/meta; native Numerai score parity. Rank by mean20d payout; plot top3 mixed, pure-family winners, all10 blend and best standalone per family, export full ranking/daily scores. Same-history selection exploratory; covered-sample comparison only, no marginal/live claim. OUTSIDE results/metrics: results/reports/crypto/e229_momentum_volatility_ensembles.",
 "runner":"experiments/e229_momentum_volatility_ensembles.py", "prefix":"e229_", "scout_prefix":None,
 "models":["rank_ensemble"], "expected_arms":1023,
 "artifact_root":"results/reports/crypto/e229_momentum_volatility_ensembles",
}

STUDIES["E230"] = {
 "title": "Momentum33 plus TS volatility99 plus native volatility2: per-asset and pooled ridge/MLP",
 "idea": "User requests concatenating unique raw feature columns behind E229 winning members and fitting ridge/MLP per asset and on pooled panel. Dataset crypto/v2.0-e230-momentum-volatility134 contains unchanged33 E205 momentum TS bins,99 E209 volatility TS bins and2 original frozen v2.0 volatility bins; preserve base keys/targets/NaNs, join permanent ID/date with symbol/target identity assertions and source hashes. Target20 with E206 chronological split: train<=2023-11-27,validation2024-01-01..2024-11-27,final<=2024-11-27,test2025-01-01..2026-02-19,35-day label walls. Complete134/source-eligible rows only; asset eligibility min60 train/20 validation fixed before test; identical train/validation/final/test row union for per-asset vs pooled. Ridge33 alphas1e-4..1e4, train-only scaling, validation MSE then fresh final refit; nonlinear ReLU MLP grid widths32 or64-32 x alpha0.01/1,Adam lr0.001,100 fixed epochs,no early stopping,seed230,train-only scaling; independently selected per asset vs one pooled selection. Pooled models use asset-date rows, no asset-ID input or cross-asset slot concatenation. Covered-sample target20 comparison on matched E228 keys where eligible, all4 standalone forecasts, cumulative plots/table/PDF with frozen E229 references rescored if needed. No hidden states, new residualization, native-feature marginal or live claim. OUTSIDE results/metrics: data/crypto/v2.0-e230-momentum-volatility134 and results/reports/crypto/e230_momentum_volatility134.",
 "runner":"experiments/e230_momentum_volatility134.py", "prefix":"e230_", "scout_prefix":None,
 "models":["ridge","mlp"], "expected_arms":4,
 "artifact_root":"results/reports/crypto/e230_momentum_volatility134",
}

STUDIES["E231"] = {
 "title": "TabNet per asset and pooled panel on E230 feature134, exhaustive six-model ensembles",
 "idea": "User requests adding TabNet per asset and pooled panel to E230 four-model table, then ensembles of all6. Reuse frozen E230 dataset,134 columns,226 pretest-eligible assets and exact train/validation/final/query/score keys; target20,35-day walls,no ID inputs or new residualization. Two fresh TabNet portfolios:4 candidates tied decision/attention width8/16 x lambda_sparse0.001/0.1,n_steps3,Adam lr0.01,40 fixed epochs,no eval_set/early stopping,seed231. Train-only scaling and fresh final refit; adaptive batch<=256 asset/1024 panel,virtual<=128; avoid singleton last batches and use drop_last=False so every eligible row is processed every epoch. Same matched37334 asset-dates/297 dates as E230. Freeze4 old ridge/MLP streams, add2 TabNet streams, exhaustive57 equal-weight integer-midrank ensembles of subsets2..6 plus6 standalone controls, rank by mean20d payout, cumulative tables/plots/PDF with E229 winner as frozen context only, not an ensemble member. CPU shards scheduled under30% policy; exact model/scaler, eligible-row, epoch, source-hash and native-scoring audits. OUTSIDE results/metrics: results/reports/crypto/e231_volatility134_tabnet_ensembles. Expanded report preserves original E230 artifacts. Exploratory covered-sample learner/ensemble comparison, no native-feature marginal/full-universe/live claim.",
 "runner":"experiments/e231_tabnet_ensembles.py", "prefix":"e231_", "scout_prefix":None,
 "models":["ridge","mlp","tabnet","rank_ensemble"], "expected_arms":63,
 "artifact_root":"results/reports/crypto/e231_volatility134_tabnet_ensembles",
}

STUDIES["E232"] = {
    "title": "Full-sample expanding walk-forward of the six E231 learners on feature134, all 57 rank ensembles",
    "idea": "User asks to run walk forward over the full sample for all methods in the E231 final table. Same E230 panel/134 features/target20, same E230 ridge+MLP and E231 TabNet grids, seeds and train-only scaling. Expanding window, 8 blocks of 130 test dates 2022-07-01..2026-02-19; per block validation = last 126 final-fit dates, 35-day label walls, fresh refit, per-block asset eligibility >=60 train/>=20 validation rows. Score on rows where all six predict; 57 equal-weight rank ensembles + 6 standalones. CORR over full window; MMC/payout only from 2024-05-07 (historical meta-model start). Supervisor experiments/e232_walkforward.py supervise. OUTSIDE results/metrics: results/reports/crypto/e232_feature134_walkforward.",
    "runner": "experiments/e232_walkforward.py", "prefix": "e232_", "scout_prefix": None,
    "models": ["ridge","mlp","tabnet","rank_ensemble"], "expected_arms": 63,
    "artifact_root": "results/reports/crypto/e232_feature134_walkforward",
}

STUDIES["E233"] = {
    "title": "TSFM hidden states on volatility297 (TS + TS->CS + CS bins), all six H standardizations, vs E212",
    "idea": "User asks for a dataset adding TS->CS and CS bin processing to crypto/v2.0-e209-ts-volatility99, then Chronos-2/t0/Timestral states one asset at a time, then per-asset design-C ridge tuned from scratch under every H standardization (pooled, asset, cross_section, rolling, robust, l2), portfolios, table and cumulative payout plots including E212 hidden-state results. Dataset data/crypto/v2.0-e233-ts-tscs-cs-volatility297 = E209 TS99 + TS99 re-ranked across assets per date (TSCS99) + E226 CS99; covered = all 297 finite (same 228,730 origins as E212). Target20 only (training and evaluation). Frozen E212 extractor, fold schedule, 33-alpha grid, rolling 63/126/252. Raw predictions, no residualization or ensembles. Comparison rows: E212 chronos2/t0/timestral (recommended norm) and feature ridge TS99, E226 CS99 and TS_CS198 ridges, re-scored on the common sample. OUTSIDE results/metrics: results/reports/crypto/e233_volatility297_tsfm.",
    "runner": "experiments/e233_volatility297_tsfm.py", "prefix": "e233_", "scout_prefix": None,
    "models": ["chronos2","t0","timestral","ridge"], "expected_arms": 19,
    "artifact_root": "results/reports/crypto/e233_volatility297_tsfm",
}

STUDIES["E234"] = {
 "title": "E206 rows with one pooled panel ridge instead of per-asset ridge",
 "idea": "User asks to add to the momentum3 TSFM summary report (E206) the same rows (prediction model and features) fitted on the panel of assets in a single batch instead of one model per asset. E206's frozen momentum3 panel, splits, common causal rows and normalized H (Chronos-2, t0, Timestral, TabPFN-TS); one primal ridge over all asset-date rows, no asset ID, alpha logspace(-4,8,49) by pooled validation MSE, rolling window by validation MSE, fresh final fit. Designs A and B x 6 standardizations x 4 models = 48 fits + pooled momentum feature ridge; design C has no pooled analogue (identical input for every asset on a date). Scored on E206's 40,652 common test rows with E206's scorer (parity-checked). OUTSIDE results/metrics: results/reports/crypto/e234_e206_pooled_ridge/; cache /scratch/danielco/e234_e206_pooled_ridge/; report rows added to results/reports/crypto/e206_momentum3_tsfm/momentum_new_tsfm_hs_summary.pdf.",
 "runner":"experiments/e234_e206_pooled_ridge.py", "prefix":"e234_", "scout_prefix":None,
 "models":["chronos2","t0","timestral","tabpfnts","ridge"], "expected_arms":49,
 "artifact_root":"results/reports/crypto/e234_e206_pooled_ridge",
}

STUDIES["E235"] = {
 "title": "Momentum3 TSFM rows on feature-row state statistics (mean/std/skew over the 33 feature rows), per-asset and pooled",
 "idea": "User asks for two more sets analogous to E206 (per-asset) and E234 (pooled panel) where the input is the mean, std and skew of the hidden states of the FEATURES (the 33 momentum covariate rows) instead of the target-row state; user chose statistics across the 33 feature rows, replacing the target state. New one-pass extractor src/data_mani/e235_featstats_embeddings.py (unchanged E212 protocol, 35-day wall) on E206's frozen momentum3 panel for Chronos-2, t0, Timestral (TabPFN-TS has no feature rows). S=[mean|std|skew] width 3d. Per-asset: E206 fit_group (designs A/B/C x 6 standardizations, 54 fits); pooled: E234 fit_config (designs A/B, 36 fits). Training rows = E206 common rows with S for all three models. OUTSIDE results/metrics: results/reports/crypto/e235_mom3_featstats_hs/{per_asset,pooled}/; cache /scratch/danielco/e235_mom3_featstats_hs/; all four sets combined in results/reports/crypto/e206_momentum3_tsfm/momentum_new_tsfm_hs_summary.pdf.",
 "runner":"experiments/e235_mom3_featstats_hs.py", "prefix":"e235_", "scout_prefix":None,
 "models":["chronos2","t0","timestral","ridge"], "expected_arms":90,
 "artifact_root":"results/reports/crypto/e235_mom3_featstats_hs",
}

STUDIES["E236"] = {
 "title":"Completed E218 sklearn MLP and LightGBM versus matched E206 ridge heads and E238 sigmoid MLPs",
 "idea":"User asks to report completed sklearn-initialized MLP and LightGBM together with previous ridge results while E218 CatBoost continues. Read-only comparison of28 streams after registered E240 completes: original7 H model/standardization/design-C configurations x ridge/mlp_ktz/lgbm_ktz, plus two completed E238 sigmoid MLPs (t0/cross_section/C and Chronos2/cross_section/C) and five remaining sigmoid portfolios from E240. Same original E20640652 common keys and297 score dates; fresh CORR/MMC/payout/sharpe.p/maxdd.p/rankIC/MSE, seven ridge per-date replay assertions, explicit finite full-panel rank-slot forecasts saved separately. Combined and per-learner tables sorted descending payout, all28 cumulative payout curves in individual colors and learner colors, daily-payout correlation heatmap, PDF and CSV. No retraining, ensembles, residualization or changes to E218. Historical standalone learner comparison; original learner tuning budgets differ and source-vintage/pretraining limitations remain. OUTSIDE results/metrics: results/reports/crypto/e236_e218_completed_heads/; scratch forecasts /scratch/danielco/e236_e218_completed_heads/.",
 "runner":"experiments/e236_e218_completed_heads_report.py", "prefix":"e236_", "scout_prefix":None,
 "models":["ridge","mlp_ktz","lgbm_ktz","mlp_sigmoid"], "expected_arms":28,
 "artifact_root":"results/reports/crypto/e236_e218_completed_heads",
}

STUDIES["E237"] = {
 "title":"Training diagnostics for E236 best and worst sklearn identity-MLP portfolios",
 "idea":"User supplies independent GRU diagnostic images as visual inspiration and requests two PDFs for E236 best/worst MLP. Select by E236 mean payout: t0/cross_section/C best and Chronos2/cross_section/C worst,180 independent per-asset MLP heads each. Existing artifacts only; original epoch losses/gradients/intermediate weights were not retained (identity-MLP snapshots store fitted scaler and exact affine collapse). Reconstruct final-fit training and original common test predictions for all360 heads from saved checkpoints and exact C matrices; verify against stored forecasts and E236 metrics. Show data MSE/generalization gaps, per-asset/dated correlations, prediction-target snapshots on fixed assets, spread/calibration/residual tails/calendar movement, validation candidate search diagnostics, selected hyperparameters, actual architecture parameter counts and effective coefficient context concentration. Do not fabricate epoch/gradient/gate/clip plots or confuse final-fit in-sample predictions with causal backtests. No retraining/tuning/portfolio ensemble change. OUTSIDE results/metrics: results/reports/crypto/e237_mlp_diagnostics/; scratch /scratch/danielco/e237_mlp_diagnostics/. Two standalone PDFs, CSVs, provenance/audit; original E218 training remains untouched. Inherited vintage/pretraining limitations and post-hoc selection acknowledged.",
 "runner":"experiments/e237_mlp_diagnostics.py", "prefix":"e237_", "scout_prefix":None,
 "models":["mlp_ktz"], "expected_arms":2,
 "artifact_root":"results/reports/crypto/e237_mlp_diagnostics",
}

STUDIES["E238"] = {
 "title":"Native sklearn sigmoid/MSE heads with training-mean initialization on E237 best/worst H inputs",
 "idea":"User approves testing bounded regression output: sigmoid prediction in[0,1], output weights gain0.001, bias logit(asset final-fit training target mean). Two fixed E237 input groups: t0/cross_section/C and Chronos2/cross_section/C. Fresh independent per-asset fits for all180 heads/group (360 total), no retuning: reuse each original E218 selected hidden identity architecture/alpha/lr/batch, exact original final-fit rows, fitted scaler/column mask, own hashed C copy, same sklearn hidden initialization/Adam/train-loss stopping/max_iter200. Native MLP subclass applies the required sigmoid derivative to squared-error output delta, leaving sklearn training intact. Query labels are observation-only telemetry, proven unable to change updates/stopping; no best-test-epoch selection. Log epoch0 and actual epochs, regularized running/fixed losses, train/test MSE/Pearson/spread/saturation, per-update/layer gradient norms and weight norms, epoch test predictions. Retain final neural weights and scalers (exclude optimizer moment buffers/initial duplicate weights); per-asset atomic recovery. Compare two bounded portfolios to old MLP/ridge/LightGBM references (8 rows total) on E23640652 common rows/297 dates, full-panel baseline rank-slot routing, PDF/CSV/cumulative plots and training diagnostics. Head and initializer are a treatment package, not separately identified effects. Post-hoc group selection and inherited source vintage/pretraining caveats, no live/production or native-feature marginal claim. OUTSIDE results/metrics: results/reports/crypto/e238_bounded_mlp/; scratch /scratch/danielco/e238_bounded_mlp/. Default30percent CPU admission,4cores/24GiB per worker,4 shards per group; no GPU.",
 "runner":"experiments/e238_bounded_mlp.py", "prefix":"e238_", "scout_prefix":None,
 "models":["mlp_sigmoid","mlp_ktz","ridge","lgbm_ktz"], "expected_arms":8,
 "artifact_root":"results/reports/crypto/e238_bounded_mlp",
}

STUDIES["E239"] = {
 "title":"Per-asset LSTM and Transformer with sigmoid regression head on full uncompressed design-C TSFM states",
 "idea":"User asks to try the E236 inputs with an LSTM network per asset and a Transformer per asset, each tuned from scratch per asset, with a sigmoid regression head, on full uncompressed design C (no PCA). Inputs: the seven E218 explicit C matrices (/scratch/danielco/e218_asset_ktz_states/inputs/cXX/{selection,final}.npy, one row per date = 296-asset vocabulary x 512-1024 standardized H; c00/c01 Chronos2 cross_section/rolling, c02/c03 t0 cross_section/rolling, c04 TabPFN-TS asset, c05/c06 Timestral cross_section/robust). Input sequence for a row at date s = C rows of the L calendar steps ending at s (zeros before history start). Per-step linear projection of the full C row learned inside each per-asset network (computed once per unique date in a batch). Sigmoid output in [0,1], output weights init gain 0.001, bias logit(asset training-target mean), MSE loss on target_binned_return_20. Original E206/E218 splits/rows: 20 random trials per asset per family on train (selection-phase C) scored by validation MSE with early stopping; refit on final_fit rows (final-phase C) for the selected trial's best epoch count; predict E218 test rows. 7 configs x 2 families = 14 portfolios, ~180 assets each; scored with E236 code on the identical 40,652 common keys/297 dates against the 21 E236 rows, table sorted by payout, cumulative curves, PDF/CSV. GPU, one card per host (--gpu-slots 1), lock-file asset queue with atomic per-asset checkpoints. Inherited source-vintage/pretraining caveats; historical standalone comparison only. OUTSIDE results/metrics: results/reports/crypto/e239_asset_seq_sigmoid/; scratch /scratch/danielco/e239_asset_seq_sigmoid/.",
 "runner":"experiments/e239_asset_seq_sigmoid.py", "prefix":"e239_", "scout_prefix":None,
 "models":["lstm_sigmoid","transformer_sigmoid"], "expected_arms":14,
 "artifact_root":"results/reports/crypto/e239_asset_seq_sigmoid",
}

STUDIES["E240"] = {
 "title":"Sigmoid MLP completion of five remaining E218 design-C inputs",
 "idea":"User requests sigmoid MLPs on the other missing datasets already run with original MLP and LightGBM. Five new portfolios: Chronos2/rolling/C, t0/rolling/C, TabPFN-TS/asset/C, Timestral/cross_section/C and Timestral/robust/C; 180 independently fitted asset heads per configuration, 900 fresh fits. Exact E238 native sklearn sigmoid/MSE implementation: unchanged sklearn hidden initialization, head gain0.001 and training-mean logit bias. Reuse E218-selected per-asset hyperparameters, final-fit training rows, column masks and scalers, with fresh weights and native train-loss stopping; no additional search, no query-label selection. Pin exact final design-C matrices before E218 cleanup. Retain epoch/gradient telemetry and snapshots. Same original40652 common keys and297 dates, historical-meta proxy MMC/payout/sharpe.p/maxdd.p and MSE; preserve unavailable raw predictions and verify full-panel baseline rank-slot routing. Extend E236 PDF/CSV/plots/heatmap to28 streams (seven sigmoid plus original21), retain exact historical21 column order and parity checks; E238 two completed streams are reused. Default30% shared-host CPU budget,4cores/24GiB per training worker,4 resumable shards per configuration; Vision host allowlist only. No live activity or marginal native-feature claim. OUTSIDE results/metrics: results/reports/crypto/e240_remaining_sigmoid_mlp/; scratch /scratch/danielco/e240_remaining_sigmoid_mlp/; consolidated E236 report path unchanged.",
 "runner":"experiments/e240_remaining_sigmoid_mlp.py", "prefix":"e240_", "scout_prefix":None,
 "models":["mlp_sigmoid"], "expected_arms":5,
 "artifact_root":"results/reports/crypto/e240_remaining_sigmoid_mlp",
}

STUDIES["E241"] = {
 "title":"Matched-scaler, length-one and frozen-MLP residual LSTM/Transformer controls",
 "idea":"User requests stopping current E239 LSTM/Transformer workers and implementing the proposed controls on datasets with completed results. E239 Vision workers/sync and separate Westeros worker stopped; artifacts retained. Three completed inputs: c00 Chronos2/cross_section/C, c02 t0/cross_section/C, c04 TabPFN-TS/asset/C. Two sequence families x three variants x three inputs =18 fresh portfolios/3240 per-asset fits. Variants: scaled_seq (same E239 sequences5/10/20/40, matched own-training-row nonconstant mask and ScaleContinuousOnly); scaled_l1 (same scaling, sequence length1); mlp_residual (frozen sigmoid MLP logit plus zero-initialized temporal correction, validation allowed to retain epoch0). Selection-phase sigmoid baseline fit from scratch only on original train rows with fixed E218 MLP settings; final-fit baseline frozen E238/E240 source model, never used in validation selection. Extra scalers fit on eligible own-asset fitting rows only, preserving existing H standards/design C, original row sets,35-day label walls and missing-context routing. Same20 E239 trial seeds/settings per asset/family, except L override; same validation-MSE/patience15/selected-epoch refit; no forced extra epochs or query-label selection. Include selected epochs, optimizer updates, gradient traces, actual final weights, MSE, CORR/MMC/payout/sharpe.p/maxdd.p/rankIC and paired Newey-West20 deltas against original same-family E239 and sigmoid MLP. Compare33 total rows on original40652 common keys/297 dates (15 frozen references plus18 new), payout-sorted PDF/CSV, cumulative payout plots and daily-payout correlations. Three supervised Vision GPU workers, one card/host,2CPU/32GiB per worker under default30% CPU budget, GPU slot override1 per host. No new Westeros execution or live activity. OUTSIDE results/metrics: results/reports/crypto/e241_sequence_controls/; pinned inputs/baselines/models /scratch/danielco/e241_sequence_controls/; checkpoints retained on scratch. Historical post-hoc comparison with inherited source-vintage/pretraining and tuning-budget limitations.",
 "runner":"experiments/e241_sequence_controls.py", "prefix":"e241_", "scout_prefix":None,
 "models":["lstm_scaled_seq","lstm_scaled_l1","lstm_mlp_residual","transformer_scaled_seq","transformer_scaled_l1","transformer_mlp_residual"], "expected_arms":18,
 "artifact_root":"results/reports/crypto/e241_sequence_controls",
}

STUDIES["E242"] = {"title":"ci-proto momentum3 design-C states across every H standard with Ridge, LightGBM and sigmoid MLP", "idea":"User requests replacing the attached report's TSFM representation by ci-proto while preserving momentum3 covariates, lag35 target20 context, per-asset extraction and design C. Six H standards pooled/asset/cross_section/rolling126/robust/l2 times Ridge, native LightGBM KTZ, native sklearn-initialized sigmoid MLP =18 portfolios. Upstream ci code pinned38c95a97fac6110f718aebf6c20faa464f9109c8, checkpoint revision/hash pinned at setup; portable Torch backend on available devices in an isolated package env. State: target-row final temporal patch after stack_out_norm before forecasting head; native observed-value normalization, no forecast TTA. E206 mutation/prefix/batch-independence gates before extraction. Same original train/validation/final-fit walls, fixed context256, no query labels in fitting/selection. Original296-slot vocabulary, native missing states, own eligibility masks and baseline rank-slot routing. Ridge33 alphas; LGB/sigmoid4 source candidates selected by validation MSE and fresh final refit. Strict match to40652 keys/297 dates; fail rather than silently shrink common sample. Tables/payout curves/heatmap and appended latest E239 PDF. Resources: existing jobs retained, use idle GPU cards where available (gpu_slots2 admission), default30% CPU share; CPU heads4cores/24GiB. OUTSIDE results/metrics: results/reports/crypto/e242_ciproto/; artifacts/env/weights /scratch/danielco/e242_ciproto/. Historical/pretraining chronology caveat; no native-feature marginal, live or pristine-holdout claim.", "runner":"experiments/e242_ciproto.py", "prefix":"e242_", "scout_prefix":None,"models":["ridge","lgbm_ktz","mlp_sigmoid"],"expected_arms":18,"artifact_root":"results/reports/crypto/e242_ciproto"}


STUDIES["E243"] = {
 "title":"Diagnose and recover E241 numerical failures with full-FP32 refits",
 "idea":"User requests diagnosing and rerunning13 unresolved E241 asset/dataset failures. Representative full-window audits prove finite scaled values171602/445153/80683 exceed float16 max65504 and overflow under autocast; failures comprise8 no-finite-trial,3 nonfinite-refit-loss,2 nonfinite-query-output. Snapshot75 missing asset x family x variant fits across13 asset/input pairs; preserve all successful source fits. Reuse pinned E241 rows, training-only scalers, cached selection sigmoid MLP and frozen final baseline, source20 trial seeds/settings,150 cap/patience15 and refit logic; disable AMP for selection/refit/prediction, no clipping, feature substitution, label changes or new hyperparameter budget. Stage outputs under E243, verify finite bounded predictions, atomically publish successful missing results back into E241, archive resolved failure evidence, and mark recovery provenance/precision in parent diagnostics. Temporarily reserve one E241 GPU slot via a runtime mask on e241_w0; other E241/E242/E218 workers retained; unmask/resume the original worker after recovery. Default30% CPU share, one2CPU/32GiB GPU worker on deepfour and1CPU supervisor; actual GPU availability checked. OUTSIDE results/metrics: results/reports/crypto/e243_e241_recovery/; staged weights /scratch/danielco/e243_e241_recovery/; source E241 roots retained. Same historical/post-hoc/pretraining conditions apply; mixed precision recovery is explicitly disclosed.",
 "runner":"experiments/e243_e241_recovery.py","prefix":"e243_","scout_prefix":None,
 "models":["lstm_scaled_seq","lstm_scaled_l1","lstm_mlp_residual","transformer_scaled_seq","transformer_scaled_l1","transformer_mlp_residual"],"expected_arms":75,"artifact_root":"results/reports/crypto/e243_e241_recovery",
}

STUDIES["E244"] = {
 "title":"Second E241 FP32 recovery batch and automatic numerical fallback",
 "idea":"User repeats request to diagnose/rerun failures. E243's original75/75 fits succeeded and E241 worker resumed; repair terminal metadata duplicate-time-key bug without retraining. Six new affected pairs c00/3987 and c04/5488,5567,5617,5632,5647 contain32 missing fits. Current final-training windows reach135126.77 and79793.86, above float16 limit65504, reproducing numerical overflow. Reuse E243's FP32-only recovery engine, same source rows/scalers/20 seeds/settings/stopping; preserve completed fits. Register automatic numerical-only AMP-to-FP32 fallback for subsequent failures within E241's already planned3240 fits, with no query-label selection or feature clipping. Resource errors propagate; failed FP32 attempts propagate. Freeze known batch before launch, stage32 outputs in E244 and publish atomically into E241; archive resolved failure evidence and record per-portfolio precision recovery counts. Temporarily reserve E241 worker0 slot on deepfour; resume after recovery. Refresh other E241 worker processes so fallback is active; checkpointed completed fits retained; ci-proto/E218 workers untouched. OUTSIDE results/metrics: results/reports/crypto/e244_e241_recovery/ and /scratch/danielco/e244_e241_recovery/. Historical/pretraining limitations and mixed-precision disclosure retained.",
 "runner":"experiments/e244_e241_recovery.py","prefix":"e244_","scout_prefix":None,
 "models":["lstm_scaled_seq","lstm_scaled_l1","lstm_mlp_residual","transformer_scaled_seq","transformer_scaled_l1","transformer_mlp_residual"],"expected_arms":32,"artifact_root":"results/reports/crypto/e244_e241_recovery",
}


STUDIES["E245"] = {
 "title":"Per-row hidden-dimension standardization of TSFM states, design C ridge",
 "idea":"User asks to add a standardization that, for each (asset, t), removes the mean across the hidden-state dimensions from every dimension, and run the ridge on the selected TSFMs' states with it. New src.analysis.tsfm_momentum_study.ROW_NORMS: dim (row minus own mean, divided by own sd, LayerNorm without affine) and dim_center (row minus own mean only); no fit statistics, row uses only itself. Four E206 frozen states (Timestral, t0, Chronos-2, TabPFN-TS) x 2 =8 per-asset dual-ridge portfolios, design C only, E206 protocol unchanged (same H_rows, common training rows, 33 alphas on 2024 validation MSE, fresh final fit, 35-day wall). Scored on E206's common universe 40652 rows/297 dates with E206's scorer (parity-checked against stored scores) and ranked with the 24 E206 design-C ridge rows; paired NW20 delta vs each model's best E206 standardization. OUTSIDE results/metrics: results/reports/crypto/e245_dim_norm/; normalized H and ridge parameters /scratch/danielco/e245_dim_norm/ (E206 embeddings/common rows symlinked read-only).",
 "runner":"experiments/e245_dim_norm.py","prefix":"e245_","scout_prefix":None,
 "models":["timestral","t0","chronos2","tabpfnts"],"expected_arms":8,"artifact_root":"results/reports/crypto/e245_dim_norm",
}


STUDIES["E246"] = {
 "title":"Walk-forward LSTM on momentum3: PyTorch-default head, 60x1, L84, Adam; MSE/CORR/PAYOUT x per-asset/panel",
 "idea":"User asks to change our E239/E241 LSTM to: PyTorch-default head init; 60 hidden, 1 layer, sequence 84; Adam with fixed lr (1e-3), no weight decay; expanding-window walk-forward refit every 6 months with causal target20 splits; try the same network on CORR, PAYOUT and MSE losses, per-asset and panel, on crypto/v2.0-e205-ts-momentum3 (33 own-history TS momentum bins, inputs x-0.5, no TSFM states). Kept from ours: sigmoid output on the last step, input dropout (fixed 0.1), validation early stopping on the training objective (max 150, patience 15) then a fresh refit on train+val for the selected epoch count, fp32. One custom LSTM cell for both modes (exactly nn.LSTM maths and default init); per-asset = independent parameter blocks per asset (>=80 selection-train rows), trained jointly in whole-date batches (4 dates) so CORR/PAYOUT are cross-sectional per date; panel = one shared block. Sequence = the asset's last 84 covered rows up to D (masked left padding). Losses: MSE; CORR = -mean per-date Pearson; PAYOUT = -mean per-date (0.1*Pearson + z-scored-prediction MMC vs rank-gaussianised meta), MMC term only on meta dates (meta exists from 2024-05-07, so early folds are CORR-dominated). Refits R = 2024-07-01, 2025-01-01, 2025-07-01, 2026-01-01; labelled rows dated <= R-35 calendar days; validation = last 126 eligible dates; selection-train <= validation start - 35 days; test [R, next R), last to 2026-02-19. 2 modes x 3 losses x 4 folds x 3 seeds = 72 units; 6 seed-averaged portfolios. References on the same folds: per-asset historical-mean baseline (routing fallback), pooled ridge, per-asset ridge. Scored on common covered meta-date test keys plus routed full-universe; payout-sorted performance PDF with cumulative payout, and a training-diagnostics PDF (loss, CORR/MMC train/val/test, per-gate gradients, weights, prediction dynamics, walk-forward P1-P4). Three Vision GPU workers (one card per host, gpu-slots 1). OUTSIDE results/metrics: results/reports/crypto/e246_lstm_walkforward/. Development-only; E205 chose these 3 formulas on dates overlapping the test window.",
 "runner":"experiments/e246_lstm_walkforward.py","prefix":"e246_","scout_prefix":None,
 "models":["lstm_asset_mse","lstm_asset_corr","lstm_asset_payout","lstm_panel_mse","lstm_panel_corr","lstm_panel_payout"],"expected_arms":6,"artifact_root":"results/reports/crypto/e246_lstm_walkforward",
}
STUDIES["E247"] = {
 "title":"Frozen TSFM states on the ORIGINAL v2.0 22 features, all eight H standardizations, design-C per-asset ridge",
 "idea":"User asks to take the original v2.0 dataset, break the panel into assets, forward pass each asset at a time into Timestral, Chronos-2, TabPFN-TS and t0, apply all available standardizations, concatenate/flatten (design C), fit ridge per asset and aggregate back into portfolios, run and report. Panel = crypto/v2.0-e156-frozen (frozen v2.0) dated < 2026-02-20: 474,496 rows / 1,256 assets / 1,602 dates, identical keys and row order to the E206 spine; covered = all 22 native features finite (458,779 rows); uncovered rows are never origins, training rows or predictions, past NaN in context passed as missing. Context per asset = its own target20 (through D-35 calendar days) + 22 v2.0 features (through D), 256 dates, >=32 resolved labels; unchanged E206 extractor src.data_mani.e206_tsfm_embeddings (one asset per call). H standardizations: NORMS pooled/asset/cross_section/rolling/robust/l2 + ROW_NORMS dim/dim_center = 8; 4 TSFMs x 8 = 32 design-C per-asset dual ridges (33 alphas on 2024 validation MSE, rolling window 63/126/252 on validation, fresh final fit), E206 protocol and splits (test 2025-01-01..2026-02-19). Matched baseline: per-asset ridge on the 22 v2.0 features (E206.momentum_baseline on this panel). Scored on the common rows where all 33 predict; CORR / proxy MMC / payout / sharpe.p / maxdd.p, NW20 dpay vs feature ridge; second table compares recommended-norm rows with E206 (momentum3 inputs) on the intersected sample. TabPFN-TS extraction ~100+ compute-hours (E206: 1.14 s/origin). GPU workers one card per host (gpu-slots 1). OUTSIDE results/metrics: results/reports/crypto/e247_v20_tsfm_norms/; caches results/reports/crypto/e247_v20_tsfm_norms/cache/ (scratch at quota).",
 "runner":"experiments/e247_v20_tsfm_norms.py","prefix":"e247_","scout_prefix":None,
 "models":["timestral","t0","chronos2","tabpfnts"],"expected_arms":32,"artifact_root":"results/reports/crypto/e247_v20_tsfm_norms",
}

STUDIES["E248"] = {
 "title":"Per-asset Transformer on momentum3, PAYOUT loss: E246's best LSTM cell with the network swapped",
 "idea":"User asks to run a torch Transformer with parameterization similar to E246's LSTM per-asset / PAYOUT, optimising the same loss. Everything but the network is E246's code, imported (experiments/e246_lstm_walkforward.py): crypto/v2.0-e205-ts-momentum3 33 TS momentum bins (x-0.5), sequence = the asset's last 84 covered rows (masked left padding), per-asset independent parameter blocks (>=80 selection-train rows) trained jointly in 4-date batches, PAYOUT loss = -mean per-date (0.1*Pearson + MMC vs rank-gaussianised meta), Adam lr 1e-3 no weight decay, early stopping on validation PAYOUT (max 150, patience 15), fresh refit on train+val for the selected epochs, same 4 causal target20 folds (refits 2024-07/2025-01/2025-07/2026-01, label wall 35d, val 126 dates), 3 seeds rank-averaged. Network: dropout 0.1 on x -> Linear(33,60) + sinusoidal position -> one post-norm nn.TransformerEncoderLayer(d_model 60, nhead 4, dim_feedforward 120, dropout 0.1, relu) with key-padding mask -> last position -> Linear(60,1) -> sigmoid; PyTorch-default init throughout (checked vs nn.TransformerEncoderLayer to 6e-8). ~31.6k params per asset block vs the LSTM's ~22.6k (dim_feedforward 120 instead of the default 2048, which would be ~270k). 4 folds x 3 seeds = 12 units, 1 portfolio. Compared with E246's lstm_asset_payout and the refs (per-asset hist mean, per-asset/pooled ridge) on common covered meta-date keys, incl. BTC-USD bear-market p.sharpe/dd(pay); performance + training-diagnostics PDFs. Three Vision GPU workers, one card per host (gpu-slots 1). OUTSIDE results/metrics: results/reports/crypto/e248_transformer_walkforward/ (prepared arrays, refs and the E246 LSTM units are symlinks into the E246 root). Development-only, as E246.",
 "runner":"experiments/e248_transformer_walkforward.py","prefix":"e248_","scout_prefix":None,
 "models":["tf_asset_payout"],"expected_arms":1,"artifact_root":"results/reports/crypto/e248_transformer_walkforward",
}


STUDIES["E249"] = {
 "title":"Random-feature controls on momentum3: RFF and ROCKET through E206's heads",
 "idea":"User asks whether random, untrained nonlinear representations explain what E206's pretrained TSFM states buy. Q1: does a TSFM state H beat a random projection of the same inputs at matched width through the same design-C per-asset dual ridge? Q2: does a kernel (RFF) model on the 33 momentum3 bins beat the linear momentum ridge? Inputs: E206's frozen panel (crypto/v2.0-e205-ts-momentum3, x-0.5), E206 splits (train ..2023-11-27, val 2024, test 2025-01-01..2026-02-19), 35-day wall, E206 common training rows. Representations, no weights trained: RFF of the 33 bins, kernel {rbf, laplace} x bandwidth {1, 2} x median-heuristic pairwise distance (train rows only) x D {256, 1024, 4096}; ROCKET (random causal dilated convolutions, PPV+max over a trailing 256-row window) on 34 channels = 33 bins + the resolved-target series known at each date (label wall 35d), 2K = {256, 1024, 4096} features, pooled-standardised on fit rows. 5 seeds each = 75 draws. Heads: (C) E206 per-asset design-C dual ridge (concatenation over the >=60-row training vocabulary), (A) per-asset dual ridge on the asset's own features, (FE) pooled primal ridge with unpenalised asset fixed effects (within transform), alpha logspace(-4,8,49). 33 alphas on 2024 validation MSE for per-asset heads; fresh final fit. 225 fits; seeds averaged to 45 rows. Scored on E206's 40,652 common test rows with E206's scorer, against the momentum ridge, the per-asset historical mean and E206's recommended design-C TSFM rows; paired NW20 dpay. CPU only. OUTSIDE results/metrics: results/reports/crypto/e249_rff_momentum3/. Development-only.",
 "runner":"experiments/e249_rff_momentum3.py","prefix":"e249_","scout_prefix":None,
 "models":["rff_ridge","rocket_ridge"],"expected_arms":45,"artifact_root":"results/reports/crypto/e249_rff_momentum3",
}


STUDIES["E250"] = {
 "title":"Pooled fixed-effect ridge head on E206's TSFM states, for E249's A/C/FE head comparison",
 "idea":"User asks for E249's head comparison (A per-asset own, C per-asset design-C concatenation, FE pooled ridge with unpenalised asset fixed effects) across every tried model, running whatever TSFM heads are missing first. E206 already has A and C for the recommended standardizations (chronos2 rolling w252, t0 rolling w252, timestral robust, tabpfnts asset); FE is missing. Fit E249's pooled_fe (within transform, alpha logspace(-4,8,49) on pooled 2024 validation MSE, fresh final fit on E206 final_fit common rows) on E206's cached normalized H (the window E206 selected for design C), 4 fits, deterministic, CPU. Scored with E249's scorer on E206's 40,652 common test rows; E206's A rows read from its fits. Writes OUTSIDE results/metrics: results/reports/crypto/e249_rff_momentum3/fits/tsfm_<model>_FE/; reads /scratch/danielco/e206_momentum3_tsfm/normalizations. Development-only, test window already inspected.",
 "runner":"experiments/e249_rff_momentum3.py fit-tsfm-fe","prefix":"e250_","scout_prefix":None,
 "models":["tsfm_fe_ridge"],"expected_arms":4,"artifact_root":"results/reports/crypto/e249_rff_momentum3",
}


STUDIES["E251"] = {
 "title":"Panel LSTM with EITHER asset fixed effects OR learnable asset embeddings: MSE / CORR / PAYOUT",
 "idea":"User asks to run E246's panel LSTM x {corr, mse, payout} with FE or learnable asset embeddings (two separate models, not both in one), and to report them inside the E246 report in place of the combined arm. E246's shared LSTM (60 hidden, 1 layer, sequence 84, input dropout 0.1, sigmoid head, Adam lr 1e-3, no weight decay, early stop on validation objective max 150 / patience 15, refit on train+val, 4 folds, 3 seeds rank-averaged) on crypto/v2.0-e205-ts-momentum3. Arm panelfe: a per-asset learnable logit bias (fixed effect, init 0), LSTM input 33. Arm panelemb: an 8-dim nn.Embedding per asset concatenated to every step's 33 features, no bias. Slots assigned per training phase from the rows trained on; assets absent from that phase map to a zero, gradient-free slot 0. 2 arms x 3 losses x 4 folds x 3 seeds = 72 units, 6 portfolios. A combined arm (panelfeemb, both in one net) was run first by mistake: kept on disk under fits/panelfeemb_*, not reported. GPU workers. OUTSIDE results/metrics: results/reports/crypto/e251_lstm_panel_fe/ (prepared arrays/refs symlinked from E246); reported units and portfolios symlinked into E246 fits/ and shown in E246_performance.pdf / E246_training_diagnostics.pdf. Development-only, as E246.",
 "runner":"experiments/e251_lstm_panel_fe.py","prefix":"e251_","scout_prefix":None,
 "models":["lstm_panelfe_mse","lstm_panelfe_corr","lstm_panelfe_payout","lstm_panelemb_mse","lstm_panelemb_corr","lstm_panelemb_payout"],"expected_arms":6,"artifact_root":"results/reports/crypto/e251_lstm_panel_fe",
}


STUDIES["E252"] = {
 "title":"Ensembles of the E246 + E248 networks: every 2-4 member rank blend",
 "idea":"User asks to take the union of the models tried in E246 (6 LSTMs: per-asset/panel x MSE/CORR/PAYOUT) and E248 (per-asset Transformer PAYOUT) and try ensembles of up to 4 standalone models. Equal-weight per-date rank average of the 3-seed portfolio predictions, all C(7,2)+C(7,3)+C(7,4)=91 combinations plus the 7 singles, on E246's common covered sample (429 test dates). Payout rebuilt per period with E246's scorer; paired NW20 dpay against each blend's best member and against the per-asset historical mean and pooled FE ridge refs; BTC-USD bear columns. CPU, seconds. OUTSIDE results/metrics: results/reports/crypto/e252_e246_e248_ensembles/. Development-only; selecting the best of 91 blends on the test window is in-sample.",
 "runner":"experiments/e252_ensembles.py","prefix":"e252_","scout_prefix":None,
 "models":["rank_blend"],"expected_arms":98,"artifact_root":"results/reports/crypto/e252_e246_e248_ensembles",
}


STUDIES["E253"] = {
 "title":"Ensembles of E247's per-standardization 4-TSFM averages and the v2.0 feature ridge: every 1-9 member rank blend",
 "idea":"User asks, after E247's plot of the cumulative 4-TSFM average payout per H standardization and its correlation matrix, to try ensembles of the elements of that table using up to 9 models inside. Elements (9): for each of the 8 standardizations (pooled/asset/cross_section/rolling/robust/l2/dim/dim_center), the per-date equal-weight average of the 4 TSFMs' (Chronos-2, t0, Timestral, TabPFN-TS) prediction ranks, plus the v2.0 feature ridge. Ensembles = every non-empty subset, 2^9-1 = 511 (sizes 1..9), equal weight per element on per-date ranks (prediction-level, not payout averaging). Scored with E247's scorer (E150 matrix_scores: CORR + historical-meta proxy MMC) on E247's 47,695 common asset-dates / 297 test dates; singletons must reproduce E247's numbers. Paired NW20 dpay vs the feature ridge and vs the blend's best member; BTC-USD bear p.sharpe / dd(pay); split-half check (choose on the first half of dates, read the second). CPU, minutes. OUTSIDE results/metrics: results/reports/crypto/e247_v20_tsfm_norms/ensembles/. Historical test window already inspected by E247; choosing the best of 511 is in-sample.",
 "runner":"experiments/e253_e247_norm_ensembles.py","prefix":"e253_","scout_prefix":None,
 "models":["rank_blend"],"expected_arms":511,"artifact_root":"results/reports/crypto/e247_v20_tsfm_norms/ensembles",
}


STUDIES["E254"] = {
 "title":"E247 rerun on a pooled panel ridge with asset fixed effects: 32 TSFM x standardization heads + the v2.0 feature ridge, then E253's ensembles",
 "idea":"User asks to run everything in the E247 report on a ridge panel + FE basis and update the PDF. Same frozen E247 states, standardizations (8), rolling-window choice (63/126/252 for rolling, 126 otherwise), splits, label wall and common training rows; only the head changes: instead of one design-C dual ridge per asset, ONE pooled ridge per (TSFM, standardization) on each row's OWN standardized H (design C would give every row of a date identical features), with an unpenalised asset fixed effect via the within transform (E249/E250 pooled_fe: demean H and target by the asset's fit-row means, assets with >=60 fit rows). alpha from logspace(-4,8,49) and window on POOLED 2024 validation MSE, fresh final fit on final_fit rows. Baseline: the same pooled FE ridge on the 22 v2.0 features (per-asset z-scored as in E247's feature ridge). 33 fits, CPU. Scored with E247's scorer on the panel rows' common sample; paired NW20 vs the panel feature ridge and vs the per-asset E247 twin on the intersection; per-norm 4-TSFM average plot + correlation; E253's 511 rank blends of the 9 panel elements with a split half. OUTSIDE results/metrics: results/reports/crypto/e247_v20_tsfm_norms/panel_fe/; section appended to E247_v20_tsfm_norms.pdf. Test window already inspected by E247/E253.",
 "runner":"experiments/e254_e247_panel_fe.py","prefix":"e254_","scout_prefix":None,
 "models":["timestral","t0","chronos2","tabpfnts","feature_ridge"],"expected_arms":33,"artifact_root":"results/reports/crypto/e247_v20_tsfm_norms/panel_fe",
}


STUDIES["E255"] = {
 "title":"E249's RFF and ROCKET generators on E247's v2.0 panel: per-asset (C, A) and panel + FE ridge heads",
 "idea":"User asks to take RFF and ROCKET from E249 as feature generators, with per-asset and panel + FE ridge models, run whatever E249 lacks, and add everything to E247_v20_tsfm_norms.pdf. E249 only ran on momentum3 (E206 panel), so this reruns E249's code unchanged (imported, module globals repointed) on E247's v2.0 panel (crypto/v2.0-e156-frozen, same spine/splits/35-day wall) and E247's common training rows: RFF z=sqrt(2/D)cos(Wx+b) on the 22 v2.0 features - 0.5 (rbf/laplace, bandwidth multiple 1/2 of the median pairwise distance, D 256/1024/4096) and ROCKET (D/2 random causal dilated kernels over each asset's own rows, 23 channels = 22 features + resolved target through D-35, PPV + max over 256 rows, pooled-standardised); 15 configs x 5 seeds x heads C (E206 per-asset design-C dual ridge), A (per-asset dual ridge on own representation), FE (pooled ridge with unpenalised asset fixed effects, within transform, alpha 1e-4..1e8) = 225 fits; predictions averaged over seeds (45 rows). Added reference: per-asset historical mean of final-fit labels. Scored with E247's scorer on the common sample of E247, E254 and E255 rows; NW20 vs the per-asset feature ridge, the panel feature ridge and the asset mean. CPU. OUTSIDE results/metrics: results/reports/crypto/e247_v20_tsfm_norms/random_features/; section appended to E247_v20_tsfm_norms.pdf. Test window already inspected.",
 "runner":"experiments/e255_v20_random_features.py","prefix":"e255_","scout_prefix":None,
 "models":["rff","rocket"],"expected_arms":225,"artifact_root":"results/reports/crypto/e247_v20_tsfm_norms/random_features",
}


STUDIES["E256"] = {
 "title":"E247 family on refreshed v2.0, forward window 2026-02-20..2026-11-03: TSFM x norm (C), E253 ensembles, E254 panel FE, E255 RFF/ROCKET, momentum3 comparison",
 "idea":"User asks to update the data so all models see it, add a cron routine that keeps it updated, then run the full models x datasets of E247_v20_tsfm_norms.pdf on the new data. Data: src.data_mani.refresh_crypto_data (cron on deepsix 10:50 local / 13:50 UTC) keeps data/crypto/v2.0/{train,historical_meta_models}.parquet current (meta had stopped at 2026-08-06); snapshot data/crypto/v2.0-asof-e256 (train to 2026-11-03, meta to 2026-12-02), equal to v2.0-e156-frozen on every pre-fence key. Study: experiments/e247_v20_tsfm_norms.py with E247_VARIANT=e256 -- same rows/ids before the fence, same train/validation/final-fit splits, 35-day wall and selection rules, so fits equal E247's; test = forward window 2026-02-20..2026-11-03 (183 dates, 54,900 rows), never scored by an E206-family study. TSFM states: E247's reused for pre-fence rows; new origins from 2026-02-02 extracted (src.data_mani.e206_tsfm_embeddings with TSFM_EMBED_ORIGIN_FROM), 2026-02-02..02-19 overlap is the parity check against E247's stored states. Rows: 4 TSFM x 8 norms design-C per-asset ridge + v2.0 feature ridge (33), E253 511 rank blends, E254 panel+FE ridge (33), E255 RFF/ROCKET 15 configs x 5 seeds x heads C/A/FE (225) + asset-mean reference, and the momentum3 comparison (E206 recommended-norm design-C rows + momentum feature ridge) on a forward momentum3 panel built with the E216/JACI E205 feature functions. GPU extraction on deepfour cuda:1 + deepfive cuda:0; CPU fits via src.cluster. OUTSIDE results/metrics: results/reports/crypto/e256_v20_tsfm_forward/ (PDF E256_v20_tsfm_forward.pdf).",
 "runner":"experiments/e247_v20_tsfm_norms.py (E247_VARIANT=e256)","prefix":"e256_","scout_prefix":None,
 "models":["chronos2","t0","timestral","tabpfnts","ridge","rff","rocket"],"expected_arms":33,"artifact_root":"results/reports/crypto/e256_v20_tsfm_forward",
}


STUDIES["E257"] = {
 "title":"Ensembles of E249/E250 rows with every head-C row removed from the candidate pool",
 "idea":"User asks to add ensembles of the E249 models to the report, removing only the C version from the ensemble trials. Candidates: every scored E249/E250 row whose head is not C -- TSFM A (E206) and FE (E250) for the 4 recommended H, RFF and ROCKET A and FE (5-seed means, 15 configs), the momentum ridge and the per-asset historical mean: 40 rows. Equal-weight average of within-date prediction ranks, scored with E206's CORR/proxy-MMC (matrix_scores, columnwise) on E206's 40,652 common test rows / 297 dates. Pre-specified blends, an exhaustive 2- and 3-member screen (780 + 9,880), and a split-half check (choose the best blend and the best single on the first half of dates, score both on the second half, paired NW20). No refitting. Test window already inspected: in-sample screen rows are upper bounds. Writes OUTSIDE results/metrics: results/reports/crypto/e249_rff_momentum3/E257_*.",
 "runner":"experiments/e249_rff_momentum3.py score","prefix":"e257_","scout_prefix":None,
 "models":["rank_blend"],"expected_arms":10660,"artifact_root":"results/reports/crypto/e249_rff_momentum3",
}


STUDIES["E258"] = {
 "title":"LightGBM, TabNet and MLP tuned from scratch on momentum3 TSFM and RFF representations, per asset and FE",
 "idea":"User asks to run lgbm, tabnet and mlp tuned from scratch on the momentum3 representations of the TSFMs and RFFs, per asset and FE but no pooled model alone, plus mlp with asset embeddings, and add the results to the E249 report. Representations: E206's cached normalized H for chronos2/t0 (rolling), timestral (robust), tabpfnts (asset) at the window E206 chose for design C; E249 RFF rbf and laplace, bandwidth x1, D=1024, seed 0. Heads: A = one model per asset (E206 eligibility), one shared configuration chosen on the equal-weight mean of per-asset 2024 validation MSE, per-asset early-stopping point carried to the refit; FE = pooled model on within-asset demeaned X and y, prediction = asset label mean + f(x - asset feature mean); EMB (mlp only) = pooled MLP + learned asset embedding. Random search from a fixed grid (lgb 8/8, tabnet 4/6, mlp 8/10/10 configurations for A/FE/EMB), early stopping on 2024 validation, refit on E206 final_fit common rows. 6 representations x 7 model-heads = 42 fits. Scored on E206's 40,652 common test rows by E249's scorer. Development-only, test window already inspected. Writes OUTSIDE results/metrics: results/reports/crypto/e258_nonlinear_heads/ (fits/, smoke/).",
 "runner":"experiments/e258_nonlinear_heads.py","prefix":"e258_","scout_prefix":None,
 "models":["lgb","tabnet","mlp","mlp_emb"],"expected_arms":42,"artifact_root":"results/reports/crypto/e258_nonlinear_heads",
}

STUDIES["E259"] = {
 "title":"Panel Transformer with EITHER asset fixed effects OR learnable asset embeddings: CORR / PAYOUT",
 "idea":"User asks to train the Transformer with FE or embeddings and with CORR or PAYOUT loss on the same dataset (crypto/v2.0-e205-ts-momentum3). E248's Transformer block (d_model 60, 4 heads, ff 120, one post-norm layer, sinusoidal positions, input dropout 0.1, last position -> sigmoid) as ONE shared panel block, with E251's asset parts: panelfe = per-asset logit bias (init 0, in-proj 33); panelemb = 8-dim nn.Embedding concatenated to every step (in-proj 41), no bias. Slots per training phase; unseen assets -> zero slot 0. E246 protocol except training length: user set max 1000 epochs and patience 1000 (E246: 150 / 15), so selection effectively runs all 1000 epochs and keeps the best validation epoch (4 folds, wall 35d, val 126, refit train+val for the selected epoch count, 3 seeds rank-averaged, Adam 1e-3). 2 arms x 2 losses x 4 folds x 3 seeds = 48 units, 4 portfolios. GPU workers. OUTSIDE results/metrics: results/reports/crypto/e259_transformer_panel_fe/ (prepared arrays/refs symlinked from E246); published into E246 fits/ and reported in E246_performance.pdf / E246_training_diagnostics.pdf. Development-only, as E246.",
 "runner":"experiments/e259_transformer_panel_fe.py","prefix":"e259_","scout_prefix":None,
 "models":["tf_panelfe_corr","tf_panelfe_payout","tf_panelemb_corr","tf_panelemb_payout"],"expected_arms":4,"artifact_root":"results/reports/crypto/e259_transformer_panel_fe",
}

STUDIES["E260"] = {
 "title":"Panel LSTM with EITHER asset FE OR learnable asset embeddings, CORR / PAYOUT, 1000 epochs / patience 1000",
 "idea":"User asks to queue the LSTM counterpart of E259: E251's panel LSTM with either a per-asset logit bias (panelfe) or an 8-dim learnable asset embedding (panelemb), CORR and PAYOUT losses, trained up to 1000 epochs with patience 1000 (E246/E251: 150 / 15), so selection runs all 1000 epochs and keeps the best validation epoch, then refits on train+val for that count. Same dataset (crypto/v2.0-e205-ts-momentum3), folds, walls, batches, 3 seeds rank-averaged. 2 arms x 2 losses x 4 folds x 3 seeds = 48 units, 4 portfolios, tags lstm1k_<arm>_<loss>. GPU workers sharing the 3 usable GPUs with E259. OUTSIDE results/metrics: results/reports/crypto/e260_lstm_panel_fe_1k/ (prepared arrays/refs symlinked from E246); published into E246 fits/ and reported in E246_performance.pdf / E246_training_diagnostics.pdf. Development-only, as E246.",
 "runner":"experiments/e260_lstm_panel_fe_1k.py","prefix":"e260_","scout_prefix":None,
 "models":["lstm1k_panelfe_corr","lstm1k_panelfe_payout","lstm1k_panelemb_corr","lstm1k_panelemb_payout"],"expected_arms":4,"artifact_root":"results/reports/crypto/e260_lstm_panel_fe_1k",
}


if __name__ == "__main__":
    raise SystemExit(main())


STUDIES["E261"] = {
 "title":"E247 family on the full out-of-sample window 2025-01-01..2026-11-03 (E247 test + E256 forward): TSFM x norm (C), E253 ensembles, E254 panel FE, E255 RFF/ROCKET, momentum3 comparison",
 "idea":"User asks for a full-sample report as well, after E256. No refitting: E256's fits equal E247's (same alpha, window and training rows per asset for all 32 TSFM fits, checked to floating ulp), so each configuration's E247 test predictions (2025-01-01..2026-02-19, 297 dates) and E256 forward predictions (2026-02-20..2026-11-03, 183 dates) are joined into one 480-date out-of-sample series on E256's panel (row ids identical before the fence). Same for E254 panel FE fits, E255 RFF/ROCKET fits, the v2.0 feature ridge, and the momentum3 comparison (E206 test predictions + E256 momentum3 forward predictions). Scored with E247's score() under E247_VARIANT=full; E253 re-screens 511 blends on the full window. Caveat: the first 297 dates were already inspected by E206/E245/E247, and E247/E253 choices were made there. Builder experiments/e261_full_sample.py. OUTSIDE results/metrics: results/reports/crypto/e261_v20_tsfm_full/ (PDF E261_v20_tsfm_full.pdf).",
 "runner":"experiments/e261_full_sample.py (E247_VARIANT=full)","prefix":"e261_","scout_prefix":None,
 "models":["chronos2","t0","timestral","tabpfnts","ridge","rff","rocket"],"expected_arms":33,"artifact_root":"results/reports/crypto/e261_v20_tsfm_full",
}


STUDIES["E262"] = {
 "title":"v2.0 representations report, refactored: every model tried on E261's full window, grouped boxplots, and rank-blend ensembles of up to 10 members",
 "idea":"User asks to refactor the v2.0 representations PDF: a table of every model tried, cumulative payout of everything, a daily-payout correlation heatmap, payout boxplots by representation group (Timestral/t0/Chronos-2/TabPFN-TS/RFF/ROCKET/references), by H standardization and by TSFM, then ensembles of every model with up to 10 members (table with the best standalone, cumulative payout of the top 5 ensembles and top 5 standalone). Universe: 112 rows on E261's 2025-01-01..2026-11-03 window (32 TSFM x norm per-asset C, 32 panel+FE, 45 RFF/ROCKET seed-averaged rows on heads C/A/FE, per-asset and panel-FE feature ridge, per-asset historical mean), one common sample. No refitting. Ensembles: equal-weight per-date rank average, beam search (width 100) over sizes 1..10 on the full window (in-sample upper bound) and, as the honest check, the same search on E247's window (to 2026-02-19) with its picks read on E256's forward window. Scorer: E150 matrix_scores (E247's). Writes OUTSIDE results/metrics: results/reports/crypto/e262_v20_representations/ (PDF E262_v20_representations.pdf).",
 "runner":"experiments/e262_v20_representations.py (E247_VARIANT=full)","prefix":"e262_","scout_prefix":None,
 "models":["chronos2","t0","timestral","tabpfnts","ridge","rff","rocket","rank_blend"],"expected_arms":112,"artifact_root":"results/reports/crypto/e262_v20_representations",
}


STUDIES["E263"] = {
 "title":"Covariate shift from live covariates: live-vs-train parity, universe drift, dependence-structure drift and adversarial validation, tied to realized payout",
 "idea":"User asks to explore ways to use live covariates to measure covariate shift in Numerai Crypto. Per-date rank binning fixes every feature's marginal (5/20/50/20/5), so shift can only appear in (a) feed parity -- live_history vs train.parquet on the overlapping (symbol,date) cells, (b) the universe -- symbols, tenure, NaN/neutral rates, (c) the joint law -- per-date Spearman matrix distance and pairwise co-binning, (d) adversarial validation -- a domain classifier live-window vs trailing train window, with the historical window-vs-window AUC as its null. Each historical metric is then correlated with realized per-period payout of a deployed slot to ask whether it warns of degradation. Analysis only, no model fits for submission. Writes OUTSIDE results/metrics: results/reports/crypto/e263_covariate_shift/.",
 "runner":"experiments/e263_covariate_shift.py","prefix":"e263_","scout_prefix":None,
 "models":["lgb_domain_classifier"],"expected_arms":0,"artifact_root":"results/reports/crypto/e263_covariate_shift",
}


STUDIES["E264"] = {
 "title":"Submitted slots' sharpe.p in covariate-shift vs normal periods (E263 shift labels)",
 "idea":"User asks to take every submitted slot (ORDER minus NOT_SUBMITTED, 26 on 2026-12-05) and compute sharpe.p separately on the periods E263 classifies as covariate shift and on normal periods. Labels are feature-only (no targets): primary corr_dist_z >= 1 (per-date Spearman-matrix distance to the trailing 250 dates, z-scored on its own history); sensitivity corr_dist_z >= 1.5, and domain-classifier window AUC >= its historical median. Each slot is scored on its own native window and on the common window where all 26 exist; the payout gap gets a Newey-West lag-20 t. No fits. Writes OUTSIDE results/metrics: results/reports/crypto/e264_shift_regime_sharpe/.",
 "runner":"experiments/e264_shift_regime_sharpe.py","prefix":"e264_","scout_prefix":None,
 "models":["slots"],"expected_arms":0,"artifact_root":"results/reports/crypto/e264_shift_regime_sharpe",
}


STUDIES["E265"] = {
 "title":"Does covariate shift explain the poor provisional live rounds (1391-1409)? Shift measures vs concept drift, live and backtest",
 "idea":"User asks whether covariate shift explains the recent poor provisional performance, exploring different shift measures, model performance and backtests. Live rounds 1391-1409 (live dates 2026-11-03..11-27) average CORR ~0 and MMC ~-0.04 across the 25-26 submitted slots, after resolved rounds 1355-1389 at CORR 0.1-0.35. No fallbacks in those rounds (every slot source 'model'). Design: (1) size of the drop vs the backtest distribution of rolling 19-round means; (2) a spot-price proxy target, close(D+2)->close(min(D+30,last)) rank-binned, validated against target_binned_return_20 where resolved and against the API's provisional CORR on the live predictions in results/live/<round>/; the meta model scored on the same proxy; (3) shift measures per date on train+live features: E263 corr_dist_z and domain AUC, a kNN novelty score, cross-sectional feature turnover, and an importance-weighted (domain-classifier odds) expected CORR of every slot's backtest under the live window's covariate distribution; (4) the rival explanation, conditional-law (concept) drift: per-feature ICs in the live window vs history, and the cosine between each date's IC vector and the historical mean IC vector; horse race of shift measures vs IC alignment in explaining backtest CORR. No model fits for submission. Writes OUTSIDE results/metrics: results/reports/crypto/e265_shift_explains_live/.",
 "runner":"experiments/e265_shift_explains_live.py","prefix":"e265_","scout_prefix":None,
 "models":["slots","lgb_domain_classifier"],"expected_arms":0,"artifact_root":"results/reports/crypto/e265_shift_explains_live",
}


STUDIES["E266"] = {
 "title":"E249 report rebuilt in E262's layout: every momentum3 model tried (E249/E250/E258), grouped boxplots, rank-blend ensembles of up to 10 members",
 "idea":"User asks to replace the E249 report with E262's tables, plots and ensembles, using everything tried in E249, plus any worthwhile boxplots. Universe: 101 rows on E206's common test sample (40,652 asset-dates, 297 dates 2025-01-01..2026-02-19): TSFM recommended-H ridge C/A/FE (E206/E250), 45 RFF/ROCKET ridge rows (E249, 5-seed means), 42 E258 LightGBM/TabNet/MLP rows (A/FE/EMB), momentum ridge and per-asset mean. No refitting. Boxplots by group, TSFM, learner, head, learner x head (same 6 reps), RFF/ROCKET width, and H standardization from E206's 48 per-asset ridge fits. Ensembles: equal-weight per-date rank blends, beam search (width 100) sizes 1..10 on the full window (upper bound) and on H1 read on H2 (honest check). Writes OUTSIDE results/metrics: results/reports/crypto/e249_rff_momentum3/ (E266_* files; replaces E249_rff_momentum3.pdf).",
 "runner":"experiments/e266_e249_report.py","prefix":"e266_","scout_prefix":None,
 "models":["chronos2","t0","timestral","tabpfnts","rff","rocket","ridge","lgb","tabnet","mlp","rank_blend"],"expected_arms":101,"artifact_root":"results/reports/crypto/e249_rff_momentum3",
}


STUDIES["E267"] = {
 "title":"Volume/liquidity proxies (16 families x 11 windows) under three standardizations -- CS bins, TS->CS bins, TS bins -- each with and without asset fixed effects, ridge tuned from scratch",
 "idea":"User asks for volume proxies like v2.0's volume_avg/volume_ewa 'and much more', in three standardizations (classical Numerai CS bins, TS bins then CS bins, TS bins only), each with and without asset FE, ridge tuned from scratch, walk-forward on the full available history. Dataset crypto/v2.0-e267-volume (src/data_mani/build_e267_volume.py, formulas src/data_mani/volume_proxies.py): from daily OHLCV (E157/E205 identity cohort, dollar volume = Yahoo USD volume or base volume x close), 16 families -- dvsma, dvema, surprise, trend, dvvol, amihud, pvcorr, signed, vwapgap, csspread, arspread, rollspread, maxshare, depth, share, commonality -- x windows 5..240, bar <= D-1. TS = strictly prior own-history 252/126 percentile bins; CS = Numerai exact tie-preserving bins per date on the covered universe. Rows: covered only (identity + all 176 raw + all 176 TS finite), identical for all six arms. Arms: {cs,tscs,ts} x {ridge, fe_ridge (unpenalised per-asset intercepts on feature_asset_id, src/prediction/fe_ridge.py)}; run_forecast expanding window, refit 130, embargo auto, 5 purged folds, 100 alpha draws (the whole grid), target 20, seed 42. Stand-alone on the covered cohort, not a marginal-over-v2.0 or live claim. Report results/reports/crypto/e267_volume_standardization/.",
 "runner":"experiments/e267_volume_standardization.sh","prefix":"e267_","scout_prefix":None,
 "models":["ridge","fe_ridge"],"expected_arms":6,"artifact_root":"results/reports/crypto/e267_volume_standardization",
}


STUDIES["E268"] = {
 "title":"E266 momentum3 report updated with the 13 finished walk-forward sequence networks (E246/E251 LSTM, E248 Transformer); ensembles re-run",
 "idea":"User attached the E266 report (E249_rff_momentum3.pdf) and asked to update it with the LSTMs and Transformers already finished and to rerun the ensembles, adding results to the existing plots and tables rather than new ones. Universe grows from 101 to 114 rows on E206's common test sample (40,652 asset-dates, 297 dates 2025-01-01..2026-02-19): + E246 LSTM per-asset / plain panel x MSE/CORR/PAYOUT, E251 LSTM panel+FE / panel+EMB x MSE/CORR/PAYOUT, E248 Transformer per-asset PAYOUT (3-seed rank averages, mapped from E246 covered_keys to E206 rows by (ucid,date); full coverage). E259/E260 (still running) excluded. No refitting. Beam search (width 100, k 1..10) re-run on the full window and on H1->H2. Writes OUTSIDE results/metrics: results/reports/crypto/e249_rff_momentum3/ (E266_* files and E249_rff_momentum3.pdf overwritten; the 101-row PDF kept as E249_rff_momentum3_101rows.pdf).",
 "runner":"experiments/e266_e249_report.py","prefix":"e268_","scout_prefix":None,
 "models":["chronos2","t0","timestral","tabpfnts","rff","rocket","ridge","lgb","tabnet","mlp","lstm","transformer","rank_blend"],"expected_arms":114,"artifact_root":"results/reports/crypto/e249_rff_momentum3",
}
