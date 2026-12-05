"""E267: volume and liquidity proxies from daily OHLCV, and their three standardizations.

v2.0 ships four volume features (`feature_volume_avg_20d/60d`, `feature_volume_ewa_20d/60d`):
cross-sectional bins of average traded volume. This module widens that to sixteen
proxy FAMILIES of volume and liquidity, each at the eleven house windows, computed per
coin from its own completed daily bars:

    dvsma       mean dollar volume                      (the v2.0 volume_avg analogue)
    dvema       EMA(span w) dollar volume               (the v2.0 volume_ewa analogue)
    surprise    log dollar volume today minus its mean over the previous w days
    trend       OLS slope of log dollar volume on time over w
    dvvol       std of daily log dollar volume changes over w
    amihud      mean |return| / dollar volume           (Amihud 2002 illiquidity)
    pvcorr      corr(return, log volume change) over w
    signed      sum(sign(return) * DV) / sum(DV)        (signed volume / buying pressure)
    vwapgap     close / volume-weighted typical price over w - 1
    csspread    Corwin-Schultz (2012) high-low spread, mean over w
    arspread    Abdi-Ranaldo (2017) close-high-low spread over w
    rollspread  Roll (1984) spread, 2 sqrt(-cov(r_t, r_t-1))
    maxshare    max single-day DV / sum DV over w       (lumpiness of volume)
    depth       mean DV / ((high - low) / close)        (volume per unit of range)
    share       coin DV over w / total market DV over w (relative volume)
    commonality beta of the coin's log-volume change on the market's (liquidity commonality)

Dollar volume: Yahoo's crypto volume is already in USD; the exchange sources
(binance, gate, ...) report BASE units, so DV = volume * close there.

Calendar: the DAILY bar grid (crypto trades all week; weekend volume is real volume).
A window needs ceil(0.8 w) valid bars (at least 2). Everything at bar t uses bars <= t
only; `asset_momentum.attach` then serves the bar <= D-1, at most 4 days stale.

Standardizations, all rank-based (so any monotone rescaling of a proxy is irrelevant):

    cs    per-date cross-sectional Numerai bins of the raw proxy
    tscs  own-history (TS) bins first, then per-date cross-sectional bins of those
    ts    own-history bins only: percentile against the coin's strictly earlier
          252 bars (>= 126 finite), cut at .05/.25/.75/.95 (`asset_momentum.prior_bins`)

Cross-sectional binning is Numerai's exact rule with ties preserved
(`history_features.bin_ties_preserved`), applied on the COVERED universe of each date.
"""
import math

import numpy as np
import pandas as pd

FAMILIES = [
    "dvsma", "dvema", "surprise", "trend", "dvvol", "amihud", "pvcorr", "signed",
    "vwapgap", "csspread", "arspread", "rollspread", "maxshare", "depth", "share",
    "commonality",
]
WINDOWS = [5, 10, 15, 20, 30, 40, 50, 60, 90, 120, 240]
STANDARDIZATIONS = ["cs", "tscs", "ts"]
PREFIX = "feature_vlm_"
USD_SOURCES = {"yahoo"}


def feature_name(family, std, window):
    return "%s%s_%s_%dd" % (PREFIX, family, std, window)


def min_bars(window):
    return max(2, int(math.ceil(0.8 * window)))


def daily_frames(prices):
    """Wide daily OHLC + dollar volume on a full calendar grid; invalid bars -> NaN.

    A bar is valid when O/H/L/C are positive and consistent (high >= open, close;
    low <= open, close) and volume is finite and >= 0. A whole bar is dropped
    otherwise, so no proxy mixes a good close with a bad volume.
    """
    if prices.duplicated(["symbol", "date"]).any():
        raise ValueError("duplicate source bars")
    p = prices.copy()
    p["dv"] = np.where(p["source"].isin(USD_SOURCES), p["volume"], p["volume"] * p["close"])
    days = pd.date_range(p.date.min(), p.date.max(), freq="D")
    wide = {c: p.pivot(index="date", columns="symbol", values=c).reindex(days).astype(float)
            for c in ["open", "high", "low", "close", "dv"]}
    o, h, l, c, dv = (wide[k] for k in ["open", "high", "low", "close", "dv"])
    good = ((o > 0) & (h > 0) & (l > 0) & (c > 0) & h.ge(o) & h.ge(c) & l.le(o) & l.le(c)
            & np.isfinite(dv) & dv.ge(0))
    return {k: v.where(good) for k, v in wide.items()}


def _roll(x, w):
    return x.rolling(w, min_periods=min_bars(w))


def _paired_cov(x, y, w):
    """Rolling covariance over bars where BOTH are finite (population, ddof 0)."""
    ok = x.notna() & y.notna()
    x, y = x.where(ok), y.where(ok)
    mx, my, mxy = _roll(x, w).mean(), _roll(y, w).mean(), _roll(x * y, w).mean()
    return mxy - mx * my, _roll(x * x, w).mean() - mx * mx, _roll(y * y, w).mean() - my * my


def market_series(f):
    """Total dollar volume per day, and the matched day-on-day log change of the total.

    The change uses only coins valid on BOTH days, so a listing or a data gap does not
    show up as a market-wide volume jump.
    """
    dv = f["dv"]
    total = dv.sum(axis=1, min_count=1)
    both = dv.notna() & dv.shift(1).notna()
    now = dv.where(both).sum(axis=1, min_count=1)
    before = dv.shift(1).where(both).sum(axis=1, min_count=1)
    with np.errstate(divide="ignore", invalid="ignore"):
        dm = np.log(now / before)
    return total, dm.replace([np.inf, -np.inf], np.nan)


def proxy(f, family, w, market=None):
    """One family at one window, wide (days x symbols), NaN where undefined."""
    c, h, lo, dv = f["close"], f["high"], f["low"], f["dv"]
    r = c.pct_change(fill_method=None)
    lr = np.log(c).diff()
    L = np.log1p(dv)
    dL = L.diff()
    if family == "dvsma":
        out = _roll(dv, w).mean()
    elif family == "dvema":
        out = dv.ewm(span=w, adjust=False, min_periods=min_bars(w), ignore_na=True).mean()
        out = out.where(dv.notna())
    elif family == "surprise":
        out = L - _roll(L.shift(1), w).mean()
    elif family == "trend":
        t = pd.DataFrame(np.arange(len(L), dtype=float)[:, None].repeat(L.shape[1], 1),
                         index=L.index, columns=L.columns)
        cov, _, vt = _paired_cov(L, t, w)
        out = cov / vt
    elif family == "dvvol":
        out = _roll(dL, w).std(ddof=0)
    elif family == "amihud":
        out = _roll((r.abs() / dv.where(dv > 0)), w).mean()
    elif family == "pvcorr":
        cov, vx, vy = _paired_cov(r, dL, w)
        out = cov / np.sqrt(vx * vy)
    elif family == "signed":
        ok = r.notna() & dv.notna()
        out = _roll((np.sign(r) * dv).where(ok), w).sum() / _roll(dv.where(ok), w).sum()
    elif family == "vwapgap":
        tp = (h + lo + c) / 3
        out = c / (_roll(tp * dv, w).sum() / _roll(dv.where(tp.notna()), w).sum()) - 1
    elif family == "csspread":
        k = 3 - 2 * math.sqrt(2)
        hl = np.log(h / lo) ** 2
        beta = hl + hl.shift(1)
        gamma = np.log(np.maximum(h, h.shift(1)) / np.minimum(lo, lo.shift(1))) ** 2
        alpha = (np.sqrt(2 * beta) - np.sqrt(beta)) / k - np.sqrt(gamma / k)
        s = 2 * (np.exp(alpha) - 1) / (1 + np.exp(alpha))
        out = _roll(s.clip(lower=0), w).mean()
    elif family == "arspread":
        eta = (np.log(h) + np.log(lo)) / 2
        lc = np.log(c)
        # Pair (t-1, t): uses the previous close against both midranges -> causal at t.
        s2 = 4 * (lc.shift(1) - eta.shift(1)) * (lc.shift(1) - eta)
        out = np.sqrt(_roll(s2, w).mean().clip(lower=0))
    elif family == "rollspread":
        cov, _, _ = _paired_cov(lr, lr.shift(1), w)
        out = 2 * np.sqrt((-cov).clip(lower=0))
    elif family == "maxshare":
        out = _roll(dv, w).max() / _roll(dv, w).sum()
    elif family == "depth":
        rng = (h - lo) / c
        out = _roll(dv.where(rng > 0) / rng.where(rng > 0), w).mean()
    elif family == "share":
        total, _ = market if market is not None else market_series(f)
        tot = pd.DataFrame(np.repeat(total.to_numpy()[:, None], dv.shape[1], 1),
                           index=dv.index, columns=dv.columns).where(dv.notna())
        out = _roll(dv, w).mean() / _roll(tot, w).mean()
    elif family == "commonality":
        _, dm = market if market is not None else market_series(f)
        m = pd.DataFrame(np.repeat(dm.to_numpy()[:, None], dL.shape[1], 1),
                         index=dL.index, columns=dL.columns)
        cov, _, vm = _paired_cov(dL, m, w)
        out = cov / vm
    else:
        raise ValueError(family)
    out = out.replace([np.inf, -np.inf], np.nan)
    # A value exists only on a valid bar of its own.
    return out.where(c.notna())
