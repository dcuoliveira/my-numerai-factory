# Repository instructions for Codex

## Keep Claude Code and Codex in sync

When the user asks to add repository context or skills, make equivalent
additions for both agents in the same change. Put context in both
`CLAUDE.md` and `AGENTS.md`, and add matching skills under
`.claude/skills/` and `.agents/skills/`. Use each agent's own paths and
invocation syntax, then verify that both versions give the same guidance.
If the user explicitly limits the request to one agent, follow that scope.

## Commit and push repository changes

After verifying each requested repository change, commit it and push it to the
branch's configured remote. Stage only files that belong to the requested
work. If the user explicitly asks to keep a change local, follow that scope.
Report any commit or push failure.

## Register every experiment before launch

`results/experiments.db` (`python3 -m src.analysis.experiment_db`) indexes
every numbered study; the tracked source of truth is `STUDIES` in
`src/analysis/experiment_db.py`, and findings go in `experiments/EXPERIMENTS.md`.

Every experiment gets a number and a registration BEFORE it launches -- no
exceptions for "quick" reruns, add-on runs, GPU queues, or anything outside
`results/metrics/` (e.g. a study that writes its own output directory). An
unregistered job cannot be found later by `experiment_db` or by grep, which
is how the 1M-parameter volatility MLP runs ran for a day with no study id
(registered after the fact as E182). Before starting any run:

1. Take the next free id: `grep -oE '"E[0-9]+"' src/analysis/experiment_db.py | sort -V | tail -1`, plus one.
2. Add a `STUDIES["E<n>"]` entry to `src/analysis/experiment_db.py`
   (title, idea, runner, prefix, models, expected_arms). If the study writes
   outside `results/metrics/`, say where in `idea`.
3. Add a `### E<n>: <title> (registered <date>)` section to
   `experiments/EXPERIMENTS.md` with the user's request, design, launch
   command, host and output paths.
4. Commit both before (or together with) launching, and tell the user the id.

If you find a running or finished job with no id, register it the same way
before reporting on it.

## Numerai Crypto missing values

When creating, extending, rebuilding, testing or evaluating a Numerai Crypto
dataset with potentially missing candidate features, use
[`$numerai-crypto-missing-values`](.agents/skills/numerai-crypto-missing-values/SKILL.md)
before implementation. Before accepting or interpreting the resulting experiment,
use [`$numerai-crypto-missing-values-audit`](.agents/skills/numerai-crypto-missing-values-audit/SKILL.md).

## MLP training compute

For Timmermann–Vulicevic epoch schedules, FLOP budgets, and compute scaling,
use [`$timmermann-mlp-compute`](.agents/skills/timmermann-mlp-compute/SKILL.md).

## Forecasting model embedding standardization

Whenever using Chronos, t0, TabPFN-TS or Timestral embeddings H, use these
user-recommended defaults unless the user specifies another method or requests
a standardization comparison:

| Model family | Recommended H standardization |
| --- | --- |
| Chronos (including Chronos-2 / `chronos2`) | `rolling` |
| t0 | `rolling` |
| TabPFN-TS / `tabpfnts` | `asset` |
| Timestral | `robust` |

The recommended way to use H is **design C**: concatenate standardized H
across a fixed training asset universe, with consistent asset slots and each
asset included once, as input to each per-asset prediction model. Use C by
default alongside the model-specific standardization above, unless the user
specifies another design or requests a design comparison.

Apply these defaults to downstream H processing; preserve the pretrained model's
native input normalization. Use [`$tsfm-embedding-standardization`](.agents/skills/tsfm-embedding-standardization/SKILL.md)
for the causal fitting and reporting details. This is a user preference, not a
claim that these methods universally outperform the alternatives.

## Reusable TSFM signal experiment

When asked to run the **TSFM signal experiment**, or the hidden-state / per-asset
ridge / cross-target residualization and ensemble workflow on a supplied dataset,
use [`$tsfm-signal-experiment`](.agents/skills/tsfm-signal-experiment/SKILL.md).
For example: "Run the TSFM signal experiment on crypto/my-selected-signals with
Chronos-2, t0 and Timestral." The skill covers both20d/60d training and scoring,
raw/residual standalone and ensemble forecasts, common-asset payout reports and
top-three ensemble plots. It generalizes the E206–E211 workflow; do not substitute
momentum-specific paths, features or dates for the supplied dataset.

## TSFM covariate-row states and standardization ensembles

When asked to use the hidden states of a TSFM's feature/covariate series, to
compare target-row vs covariate-row states, to sweep H standardizations on the
same states, or to ensemble those cells (the E222–E224 workflow), use
[`$tsfm-covariate-row-states`](.agents/skills/tsfm-covariate-row-states/SKILL.md).
It covers the one-pass read-out per model, the T/F/TF × standardization grid on
one common sample, rank-average ensembles with a split-half check, and reports
with every table sorted by payout descending.

## Adding a model to the stake book

When the user passes a newly added model and asks to add it to the allocation /
stake pipeline, or asks whether it changes the top 3, use
[`$stake-book-update`](.agents/skills/stake-book-update/SKILL.md). It runs
`python3 -m src.analysis.book_update <SLOT>`. That compares the previous top 3
(the last momentum watch, and the book without the slot) with the recent top 3
(the book with it) on E55's roll-250 resolved-payout ranking, and writes a PDF.
`--write` appends the slot to `factor_momentum_stake.BOOK`. It refuses when the
slot's backtest ends before the book's, because `BOOK` is joined on common dates
and the live watch would lose its tail.

## JACI_01 runs as a pre-stage, not in the round (E216)

`CU_SA_IA_BO_MA_JA_01` routes `CU_SA_IA_BO_MA_R_01` with `JACI_01`, which is E214's
FIXED_s0.75: four frozen-TSFM design-C streams on own-history momentum features.
`JACI_01` cannot be fitted inside `run_round`, so it is in `registry.PRECOMPUTED`
(in no `ORDER`, never uploaded). `src/live/cron_jaci.sh` runs `python3 -m src.live.jaci all`
on deepsix at 08:10 local (11:10 UTC). That job refreshes `data/crypto/live/jaci_prices.parquet`,
rebuilds the momentum3 panel, extracts the new Chronos-2/t0/Timestral states on deepfive's GPUs
(over ssh), and applies the frozen E206 per-asset heads. It then writes `models/live/jaci/forecasts.parquet`.
`blend.JaciForecast` reads the live date's rows and residualises at 0.75 on the round's
lagged meta. `blend.RoutedBlend` puts the 50/50 within-subset rank blend into the CU leg's
rank slots, so coins JACI does not cover keep the CU rank.

If the pre-stage fails, the slot goes out as the CU leg alone and the round report says
`PASS-THROUGH`. Check `route` in `round_report.json`, and `logs/jaci/prestage_<date>.log`.
The heads are never refitted. `python3 -m src.live.jaci parity` re-runs the E216 gates
against the stored E206/E214 artifacts.

## BTC-USD bear-market risk in performance reports

Every performance table also reports risk measured inside BTC-USD bear markets. Put
`bear p.sharpe` and `bear dd(pay)` next to `p.sharpe` and `dd(pay)`. They are the payout
sharpe and the max drawdown of the cumulative payout, computed on the bear dates only.
Shade the same periods in grey on the cumulative-payout plot. Use
`src/analysis/btc_regimes.py` (`bear_periods`, `bear_summary`, `shade_bears`,
`describe`), never a local copy. `python3 -m src.analysis.btc_regimes` lists the periods.

- **What counts as a bear market.** A peak-to-trough leg of the BTC-USD close
  (`data/crypto/spot/ohlcv.parquet`) that falls at least 20%, found with a zigzag. A fall
  still under way counts up to its low so far.
- **The labels are ex post.** They are for slicing a backtest, never a live feature or a
  gate.
- **Dates are prediction dates.**
- **Bear dates are cumulated in order.** So `bear dd(pay)` sums fewer dates than
  `dd(pay)` and is not comparable to it.
- **Print the bear-date count and the period list under the table.** Compare bear
  columns only across rows on the same dates.

E246 is the reference implementation (`experiments/e246_report.py`). There the panel
CORR LSTM kept a full-window p.sharpe of 0.20 but fell to 0.07 in bear markets.

## Report presentation

Omit the **Frozen protocol** section and raw configuration/manifest dumps from
all generated reports, including HTML and PDF. Keep full protocols, configuration,
provenance and audit details in their separate machine-readable artifacts.
Concise descriptions needed to interpret results may remain in the report.

## Optional server: westeros (separate network and storage)

`westeros` is an additional compute option, reached as `danielco` at
`westeros.ime.usp.br` through `ProxyJump imeusp`. The jump host is
`doliveira@ime.usp.br`, port `2222`; both use the existing local identity
`~/.ssh/id_claude_code_rsa`. Connection settings live in `~/.ssh/config`:

```sshconfig
Host westeros
  HostName westeros.ime.usp.br
  User danielco
  ProxyJump imeusp
  IdentityFile ~/.ssh/id_claude_code_rsa
  ServerAliveInterval 60
  ServerAliveCountMax 3

Host imeusp
  HostName ime.usp.br
  Port 2222
  User doliveira
  IdentityFile ~/.ssh/id_claude_code_rsa
  IdentitiesOnly yes
  PreferredAuthentications publickey,password
  PasswordAuthentication yes
  KbdInteractiveAuthentication yes
  BatchMode no
  ControlMaster auto
  ControlPath ~/.ssh/cm-imeusp-persistent
  ControlPersist yes
  ServerAliveInterval 60
  ServerAliveCountMax 3
```

Use `ssh westeros`; unattended probes should use `BatchMode=yes` on both
hops (for example `ssh -o BatchMode=yes -o 'ProxyCommand=ssh -o BatchMode=yes -W %h:%p imeusp' westeros hostname`).
Never commit private keys or credentials, or bypass host-key verification.

Observed 2026-11-25: 48 logical CPUs, 156 GiB RAM and one GTX 1080 Ti
(11 GiB VRAM). Recheck availability before allocating; this is not a reservation.
The existing checkout is `/home/danielco/Downloads/my-numerai-factory`, with
`origin` pointing to `git@github.com:dcuoliveira/my-numerai-factory.git`.

**Westeros is outside the Vision servers' shared NFS environment.** Its home,
checkout, Python environments, datasets, checkpoints, results and logs are
independent. The shared-home statements elsewhere apply only to the Vision pool.
Commit and push the requested source changes from the source checkout to its
configured project remote (currently `mine`), then inspect remote status and
pull on westeros with `git pull --ff-only origin main`. Verify the exact intended
commit is present before execution; stop on divergence or conflicting local
edits rather than resetting, cleaning or overwriting anyone's work. If needed,
use a separate checkout. Do not assume matching absolute paths imply shared files.

Git does not transfer ignored datasets, weights, environments or results.
Transfer only required artifacts explicitly (e.g. rsync/scp via the SSH alias),
verify hashes and source identities on both ends, set host-local paths, and
return outputs explicitly. Check dependencies, disk capacity and Pascal GPU /
CUDA compatibility before choosing work; do not assume the Vision conda or
scratch paths exist here. Keep study registration, resource limits and cache
identity checks. Existing shared-filesystem schedulers/supervisors do not gain
westeros support simply from this documentation: use an explicitly configured
separate-host workflow, never add it blindly to their NFS host pool.
