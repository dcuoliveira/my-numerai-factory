"""E248 reports: per-asset Transformer (PAYOUT) beside E246's per-asset LSTM (PAYOUT).

Reuses experiments/e246_report.py unchanged in its arithmetic: same common covered keys,
per-period payout, NW(20) deltas, BTC-USD bear-market columns and diagnostics panels.

    python3 experiments/e248_report.py perf    # E248_performance.pdf
    python3 experiments/e248_report.py diag    # E248_training_diagnostics.pdf
"""
import argparse
import sys
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO))

from experiments import e248_transformer_walkforward as T  # noqa: E402  (patches the E246 module first)
from experiments import e246_report as R  # noqa: E402

E = T.E
assert R.ROOT == T.ROOT
R.VARIANTS = [T.TAG, 'lstm_asset_payout']
R.LABEL[T.TAG] = 'Transformer per-asset / PAYOUT'
R.PERF_PDF, R.DIAG_PDF = 'E248_performance.pdf', 'E248_training_diagnostics.pdf'
R.PERF_TITLE = 'E248 - Per-asset Transformer vs per-asset LSTM, both on the PAYOUT loss'
R.DIAG_TITLE = 'E248 - training diagnostics (Transformer, then the E246 LSTM for reference)'
R.COVER_NETWORK = [
    'Transformer: dropout 0.1 on x -> Linear(33, 60) + sinusoidal position -> one post-norm TransformerEncoderLayer',
    '  (d_model 60, 4 heads, feed-forward 120, dropout 0.1, relu, key-padding mask) -> last step -> Linear(60, 1) -> sigmoid;',
    '  ~31.6k parameters per asset block. LSTM (E246): 60 hidden x 1 layer -> Linear(60, 1) -> sigmoid, ~22.6k per block.',
    'Both: sequence 84 (asset\'s last 84 covered rows), PyTorch-default init, Adam lr 1e-3, no weight decay, fp32,',
    '  PAYOUT loss = -mean per-date (0.1*Pearson + MMC). Everything except the network is E246\'s code.']

_t_units = E.units


def all_units():
    lstm = [dict(mode='asset', loss='payout', fold=f, seed=s, tag='lstm_asset_payout', name=f'asset_payout_f{f}_s{s}')
            for f in reversed(range(len(E.REFITS))) for s in E.SEEDS]
    return _t_units() + lstm


E.units = all_units

if __name__ == '__main__':
    ap = argparse.ArgumentParser()
    ap.add_argument('command', choices=['perf', 'diag'])
    dict(perf=R.perf, diag=R.diag)[ap.parse_args().command]()
