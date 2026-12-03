"""BTC-USD bear markets, and payout risk measured inside them.

A bear market is a peak-to-trough leg of the BTC-USD close that falls by at least
``drop`` (20% by default). The legs come from a zigzag that alternates peaks and
troughs, each swing at least ``drop``. A fall still under way at the end of the
data counts up to its low so far.

The labels are EX POST: a peak is only known once the fall from it has happened.
Use them to slice a backtest, never as a live feature or a gate.

    python3 -m src.analysis.btc_regimes                # list the periods
    python3 -m src.analysis.btc_regimes --drop 0.3

Reporting use (E246 is the reference implementation, experiments/e246_report.py):

    periods = bear_periods()
    row.update(bear_summary(per_period_frame, periods))   # bear_payout_sharpe, bear_payout_maxdd, bear_n
    shade_bears(ax, periods, start, end)                   # on a cumulative-payout axis
"""
import argparse
from pathlib import Path

import numpy as np
import pandas as pd

REPO = Path(__file__).resolve().parents[2]
SPOT = REPO / 'data/crypto/spot/ohlcv.parquet'
BEAR_DROP = 0.20


def btc_close(path=SPOT):
    d = pd.read_parquet(path, columns=['symbol', 'date', 'close'])
    s = d[d['symbol'] == 'BTC'].sort_values('date').set_index('date')['close'].dropna()
    if s.empty:
        raise ValueError(f'no BTC rows in {path}')
    return s


def bear_periods(drop=BEAR_DROP, close=None):
    """List of (peak_date, trough_date, fall) for every peak-to-trough leg falling >= drop."""
    s = btc_close() if close is None else close
    piv, mode = [], None
    hi_i = lo_i = s.index[0]
    hi = lo = s.iloc[0]
    for t, p in s.items():
        if mode in (None, 'up'):
            if p > hi:
                hi, hi_i = p, t
            if p <= hi * (1 - drop):
                piv.append(('peak', hi_i, hi))
                mode, lo, lo_i = 'down', p, t
                continue
        if mode in (None, 'down'):
            if p < lo:
                lo, lo_i = p, t
            if p >= lo * (1 + drop):
                piv.append(('trough', lo_i, lo))
                mode, hi, hi_i = 'up', p, t
    if mode == 'down':
        piv.append(('trough', lo_i, lo))
    return [(a[1], b[1], 1 - b[2] / a[2]) for a, b in zip(piv, piv[1:])
            if a[0] == 'peak' and b[0] == 'trough']


def in_bear(dates, periods):
    """Boolean mask: which dates fall inside a bear period (both ends inclusive)."""
    dates = pd.DatetimeIndex(dates)
    m = np.zeros(len(dates), bool)
    for a, b, _ in periods:
        m |= (dates >= a) & (dates <= b)
    return m


def bear_summary(s, periods, col='payout'):
    """p.sharpe (ddof=0) and max drawdown of the cumulative payout over the bear dates only.

    ``s`` is a per-period frame indexed by date with a ``col`` column (payout rebuilt per
    period). The bear dates are cumulated in order, so gaps between bear periods are
    skipped, not bridged. Comparable only across rows on the same dates; print bear_n."""
    pay = s[col][in_bear(s.index, periods)]
    if len(pay) < 2:
        return dict(bear_payout_sharpe=np.nan, bear_payout_maxdd=np.nan, bear_n=len(pay))
    cum = pay.cumsum()
    return dict(bear_payout_sharpe=pay.mean() / pay.std(ddof=0),
                bear_payout_maxdd=float((cum.cummax() - cum).max()), bear_n=len(pay))


def periods_in(periods, start, end):
    return [(a, b, x) for a, b, x in periods if b >= start and a <= end]


def shade_bears(ax, periods, start, end, drop=BEAR_DROP):
    """Grey spans for the bear periods inside [start, end], one legend entry."""
    for k, (a, b, x) in enumerate(periods_in(periods, start, end)):
        ax.axvspan(max(a, start), min(b, end), color='grey', alpha=0.15, lw=0,
                   label=f'BTC-USD bear market (>= {drop:.0%} fall)' if k == 0 else None)


def describe(periods, start=None, end=None):
    if start is not None:
        periods = periods_in(periods, start, end)
    return '; '.join(f'{a:%Y-%m-%d} -> {b:%Y-%m-%d} (-{x:.0%})' for a, b, x in periods)


if __name__ == '__main__':
    ap = argparse.ArgumentParser()
    ap.add_argument('--drop', type=float, default=BEAR_DROP)
    args = ap.parse_args()
    for a, b, x in bear_periods(args.drop):
        print(f'{a:%Y-%m-%d} -> {b:%Y-%m-%d}  -{x:.0%}  ({(b - a).days} days)')
