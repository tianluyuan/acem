from collections import OrderedDict
from collections.abc import Callable
from pathlib import Path
from typing import TypeVar

import numpy as np
from scipy import ndimage, stats

from acem import model

try:
    import pandas as pd
    HAVE_PANDAS = True
except ImportError:
    HAVE_PANDAS = False


def get_wasserstein_dist(darr):
    nbins = int(darr[0, 509])
    bwidt = darr[0, 508]

    bin_centers = (np.arange(nbins) + 0.5) * bwidt

    current_ws = []

    Xa, Ya = np.meshgrid(np.arange(0, nbins) * bwidt, darr[:, nbins + 2])
    _, Yb = np.meshgrid(np.arange(0, nbins) * bwidt, darr[:, nbins + 3])

    parr = stats.gamma(
        Ya, scale=model.Parametrization1D.FLUKA_MEDIUM.lrad / Yb
    ).pdf(Xa)

    for i in range(len(darr)):
        try:
            dist = stats.wasserstein_distance(bin_centers, bin_centers, darr[i, :nbins] / darr[i, 501], parr[i])
            current_ws.append(dist)
        except ValueError:
            current_ws.append(np.nan)

    return np.array(current_ws)


def get_wasserstein_rw(darr, pid, ene):
    nbins = int(darr[0, 509])
    bwidt = darr[0, 508]

    bin_centers = (np.arange(nbins) + 0.5) * bwidt
    rwth = model.RWParametrization1D(model.Parametrization1D.FLUKA_MEDIUM)
    gamm = rwth._shape(pid, ene)

    Xa, Ya = np.meshgrid(np.arange(0, nbins)*bwidt, gamm.args[0])
    _, Yb = np.meshgrid(np.arange(0, nbins)*bwidt, gamm.kwds['scale'])
    parr = stats.gamma(
        Ya, scale=model.Parametrization1D.FLUKA_MEDIUM.lrad/Yb).pdf(Xa)

    current_ws_rw = []
    for i in range(len(darr)):
        dist_rw = stats.wasserstein_distance(bin_centers, bin_centers, darr[i, :nbins] / darr[i, 501], parr[0])
        current_ws_rw.append(dist_rw)

    return np.array(current_ws_rw)


def get_header(fpath: str | Path):
    # probe number of zbins
    _a = np.loadtxt(fpath, delimiter=',', max_rows=1)
    nzbins = int(_a[-6])
    nzwide = _a[-7]

    return [str(i) for i in np.linspace(0,nzbins * nzwide,nzbins)] + \
        ['Energy','ltot','gammaA','gammaB','covAA','covAB','covBB','NumPeaks','Zwidth','Zbins','Peak1','Peak2','Peak3','Peak4','Peak5']


def get_dtype(header: list[str]) -> list[tuple[str, str]]:
    return [(_, 'i4' if _ in ['Zbins', 'NumPeaks'] else 'f8') for _ in header]


def format_energy(num: float) -> str:
    num_str = f"{num:.5e}"
    coefficient, exponent = num_str.split('e')
    exponent2 = exponent.replace('+0', '')
    if exponent2==exponent:
        raise ValueError("Invalid energy for this formating. Energy must be within the interval [1,1e10)")
    coefficient = coefficient.ljust(7, '0')
    return f"{coefficient}E{exponent2}"


def detached_late_shower(darr: np.ndarray,
                         max_dip: float=1e-2,
                         min_sep: float=2000.,
                         min_frac: float=1e-2) -> np.ndarray:
    """
    Flags showers with a detached late component: two peaks more than min_sep [cm] apart,
    separated by a dip below max_dip times the smaller peak, with at least min_frac of the
    track length on either side of the dip.

    These appear in FLUKA hadron showers above ~100 TeV at up to ~2e-3, with peaks ~25-35 m
    apart; ordinary showers pass the cuts at <~3e-5 at any energy. The late component deposits its
    full energy except in a minority of events, consistent with charmed hadrons that are
    transported without interacting (PHYSICS CHARMDEC). Its depth does not grow with its energy
    as physical charm lifetimes would require, so the carrier is unconfirmed; either way no
    ordinary particle crosses that much ice without interacting.
    """
    nzbins = int(darr[0, -6])
    zwidth = darr[0, -7]
    prof = darr[:, :nzbins]
    smooth = ndimage.uniform_filter1d(prof, 5, axis=1, mode='constant')  # 0.5 m for 10 cm bins
    tot = prof.sum(axis=1, keepdims=True)
    cfrac = np.cumsum(prof, axis=1) / np.where(tot > 0, tot, 1)
    max_before = np.maximum.accumulate(smooth, axis=1)
    max_after = np.maximum.accumulate(smooth[:, ::-1], axis=1)[:, ::-1]
    with np.errstate(divide='ignore', invalid='ignore'):
        ratio = smooth / np.minimum(max_before, max_after)
    ratio = np.where((cfrac >= min_frac) & (cfrac <= 1 - min_frac), ratio, np.inf)
    # deepest dip, and the highest (smoothed) peak on either side of it
    split = np.argmin(ratio, axis=1)
    dip = ratio[np.arange(len(ratio)), split]
    idx = np.arange(nzbins)
    before = idx[None, :] < split[:, None]
    peak1 = np.argmax(np.where(before, smooth, -1), axis=1)
    peak2 = np.argmax(np.where(before, -1, smooth), axis=1)
    return (dip < max_dip) & ((peak2 - peak1) * zwidth > min_sep)


def load_npy(fpath: str | Path, clean: bool=True) -> np.ndarray:
    a = np.loadtxt(fpath, delimiter=',')
    assert len(np.unique(a[:, -6])) == 1, 'showers with different numbers of z bins'
    assert len(np.unique(a[:, -7])) == 1, 'showers with different z bin widths'
    nzbins = int(a[0, -6])

    if not clean:
        return a

    # same cuts in the same order as load_csv: drop failed gamma fits before taking the quantiles
    a = a[~np.isnan(a[:, nzbins+2])]
    lo, hi = np.quantile(a[:, nzbins+1], [0.005, 1.0])
    w1 = get_wasserstein_dist(a)
    return a[(a[:, nzbins+1] >= lo) &
             (a[:, nzbins+1] <= hi) &
             (w1 < np.nanquantile(w1, 0.998)) &
             ~detached_late_shower(a)]


def load_csv(fpath: str | Path, clean: bool=True) -> 'pd.DataFrame | pd.Series':
    if not HAVE_PANDAS:
        raise RuntimeError(
            "The 'load_csv' function requires the 'pandas' package to be installed."
        )

    df = pd.read_csv(fpath, names=get_header(fpath))
    # DEBUG
    # df['Zbins'] = 500
    # df['Zwidth'] = 10
    # END
    if not clean:
        return df

    df.dropna(subset='gammaA', inplace=True)
    lo, hi = np.quantile(df['ltot'], [0.005, 1.0])
    w1 = get_wasserstein_dist(df.to_numpy())
    return df[(df['ltot'] >= lo) & (df['ltot'] <= hi) & (w1 < np.nanquantile(w1, 0.998)) &
              ~detached_late_shower(df.to_numpy())]


T = TypeVar('T')
def load_batch(pattern: str,
               *args,
               loader: Callable[..., T]=load_csv,
               **kwargs) -> dict[float, T]:
    edict = {}
    for fpath in Path('.').glob(pattern):
        ene = float(fpath.stem.split('_')[-1])
        if ene in edict:
            raise RuntimeError(f'Multiple files with identical energies were found: {edict[ene]} and {fpath}')
        edict[ene] = fpath
    Dat = OrderedDict()
    for ene in sorted(edict.keys()):
        Dat[ene] = loader(edict[ene], *args, **kwargs)
    return Dat
