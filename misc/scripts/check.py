#!/usr/bin/env python
# coding: utf-8
"""
Interactive check of the l_tot and shape fits against the FLUKA data, in one window.

Pick the view and the particle with the buttons on the left and the energy with the slider, or use
the keys: left / right particle, up / down energy (0.1 decade, the FLUKA grid), 1-5 view,
z log / linear color scale, r redraw with new random samples. Matplotlib's own keys still work
(s save, q quit, o zoom, p pan, h home). Run from misc/scripts, where the fluka/ data directory is.
"""
import argparse
from functools import lru_cache

import numpy as np
from matplotlib import colors, pyplot as plt
from matplotlib.widgets import RadioButtons, Slider

from acem import util
from acem.model import Parametrization1D, RWParametrization1D
from acem.pdg import PDG2FLUKA

VIEWS = ('l_tot', 'shape pdf', 'profiles', 'legacy eval', 'spline slices')
HELP = ('←/→ particle   ↑/↓ energy   1-5 view   z log/linear color   r resample   '
        's save   q quit')


@lru_cache(maxsize=None)
def fluka_ltot(pdg: int, logE: float) -> np.ndarray | None:
    """FLUKA l_tot values of all showers at one energy (None if there is no file); cached"""
    fname = f'fluka/DataOutputs_{PDG2FLUKA[pdg]}/{PDG2FLUKA[pdg]}_{util.format_energy(10**logE)}.csv'
    try:
        # copy: to_numpy() can be a view of the whole (~40 MB) frame, which the cache would then keep
        return util.load_csv(fname, False)['ltot'].to_numpy().copy()
    except FileNotFoundError:
        return None


class Viewer:
    def __init__(self, args):
        self.rng = np.random.default_rng(args.seed)
        self.curr = Parametrization1D(Parametrization1D.FLUKA_MEDIUM, random_state=self.rng)
        self.prev = RWParametrization1D(Parametrization1D.FLUKA_MEDIUM, random_state=self.rng)
        em = [p for p in (11, 22) if p in self.curr.THETAS]
        self.pdgs = em + sorted(p for p in self.curr.THETAS if p not in em)
        self.logz = args.logz
        self.zfloor = args.zfloor
        x = np.linspace(0, 1, 100)
        self.X, self.Y = np.meshgrid(x, x)

        # keys this viewer uses instead of matplotlib's defaults (back / forward / home)
        for km, keys in (('keymap.back', ('left',)), ('keymap.forward', ('right',)), ('keymap.home', ('r',))):
            plt.rcParams[km] = [k for k in plt.rcParams[km] if k not in keys]

        self.fig = fig = plt.figure(figsize=(14, 8.5))
        outer = fig.add_gridspec(1, 2, width_ratios=[1, 5], left=0.01, right=0.97, bottom=0.14, top=0.92,
                                 wspace=0.12)
        left = outer[0].subgridspec(2, 1, height_ratios=[len(VIEWS) + 1, len(self.pdgs) + 1], hspace=0.05)
        self.content = outer[1]
        ax_view, ax_pdg = fig.add_subplot(left[0]), fig.add_subplot(left[1])
        ax_view.set_title('view', fontsize=9, loc='left')
        ax_pdg.set_title('particle', fontsize=9, loc='left')
        self.view_radio = RadioButtons(ax_view, [f'{i + 1} {v}' for i, v in enumerate(VIEWS)])
        self.pdg_radio = RadioButtons(ax_pdg, [f'{p} {PDG2FLUKA[p]}' for p in self.pdgs])
        ax_slider = fig.add_axes([0.25, 0.05, 0.6, 0.03])
        self.slider = Slider(ax_slider, 'log10(E / GeV)', 0., 6., valinit=round(args.logE, 1), valstep=0.1)
        fig.text(0.01, 0.01, HELP, fontsize=8, color='0.35')
        self.widget_axes = {ax_view, ax_pdg, ax_slider}

        self.view_radio.on_clicked(lambda _: self.redraw())
        self.pdg_radio.on_clicked(lambda _: self.redraw())
        self.slider.on_changed(lambda _: self.redraw())
        fig.canvas.mpl_connect('key_press_event', self.on_key)
        self.redraw()

    @property
    def view(self) -> str:
        return VIEWS[[t.get_text() for t in self.view_radio.labels].index(self.view_radio.value_selected)]

    @property
    def pdg(self) -> int:
        return self.pdgs[[t.get_text() for t in self.pdg_radio.labels].index(self.pdg_radio.value_selected)]

    @property
    def logE(self) -> float:
        return round(float(self.slider.val), 1)

    def on_key(self, event):
        ipdg = self.pdgs.index(self.pdg)
        if event.key in ('left', 'right'):
            self.pdg_radio.set_active((ipdg + (1 if event.key == 'right' else -1)) % len(self.pdgs))
        elif event.key in ('up', 'down'):
            self.slider.set_val(min(6., max(0., self.logE + (0.1 if event.key == 'up' else -0.1))))
        elif event.key in [str(i + 1) for i in range(len(VIEWS))]:
            self.view_radio.set_active(int(event.key) - 1)
        elif event.key == 'z':
            self.logz = not self.logz
            self.redraw()
        elif event.key == 'r':
            self.redraw()

    def axes(self, ncols: int = 1) -> list:
        """Remove the previous plot and return ncols fresh axes in the content area"""
        for ax in list(self.fig.axes):
            if ax not in self.widget_axes:
                ax.remove()
        sub = self.content.subgridspec(1, ncols, wspace=0.3)
        return [self.fig.add_subplot(sub[i]) for i in range(ncols)]

    def redraw(self):
        pdg, logE, view = self.pdg, self.logE, self.view
        self.fig.suptitle(f'{view}: {PDG2FLUKA[pdg]} ({pdg}), E = {10**logE:.4g} GeV (log10 E = {logE:.1f})'
                          if view != 'l_tot' else f'l_tot, all particles, E = {10**logE:.4g} GeV', x=0.2, ha='left')
        ncols = {'legacy eval': 2, 'spline slices': 2}.get(view, 1)
        axs = self.axes(ncols)
        try:
            getattr(self, 'draw_' + view.replace(' ', '_'))(axs, pdg, logE)
        except ValueError as e:  # energy outside the fitted range of this particle
            for ax in axs:
                ax.cla()
                ax.set_axis_off()
            axs[0].text(0.5, 0.5, str(e), ha='center', va='center', wrap=True, transform=axs[0].transAxes)
        self.fig.canvas.draw_idle()

    def draw_l_tot(self, axs, pdg, logE):
        ax, top = axs[0], 0.
        for p in self.pdgs:
            lt = fluka_ltot(p, logE)
            lo, hi = self.curr.THETAS[p].logE_range
            if lt is None or not lo <= logE <= hi:
                continue
            bins = np.linspace(lt.min(), lt.max(), 100)
            sel = p == pdg
            n, _, h = ax.hist(lt, bins=bins, density=True, histtype='step', lw=2 if sel else 1)
            top = max(top, n.max())
            xs = np.linspace(bins[0], bins[-1], 1000)
            ax.plot(xs, self.curr.ltot_dist(p, 10**logE).pdf(xs), '--', color=h[0].get_edgecolor(),
                    lw=2 if sel else 1, label=f'{PDG2FLUKA[p]} ({p})')
        ax.set(xlabel='ltot [cm]', ylabel='density [1/cm]', yscale='log')
        # the fitted pdfs fall to ~1e-300 towards rare low-ltot showers; show 6 decades below the peak
        if top > 0:
            ax.set_ylim(top * 1e-6, top * 3)
        ax.legend(fontsize=8, ncols=2, title='histogram: FLUKA, dashed: fit (bold: selected)', title_fontsize=8)

    def draw_shape_pdf(self, axs, pdg, logE):
        ax, T = axs[0], self.curr.THETAS[pdg]
        T.check_logE(logE)
        pdf = np.exp(T(self.X, self.Y, logE))
        vmax = np.nanmax(pdf)
        # values below the floor of the log scale (and the zeros / NaN where the depth factor vanishes)
        # are drawn in the lowest color
        cmap = plt.get_cmap('viridis').with_extremes(under=plt.get_cmap('viridis')(0.), bad=plt.get_cmap('viridis')(0.))
        norm = colors.LogNorm(vmin=self.zfloor * vmax, vmax=vmax) if self.logz else colors.Normalize(vmin=0., vmax=vmax)
        pcm = ax.pcolormesh(self.X, self.Y, pdf, cmap=cmap, shading='auto', norm=norm)
        self.fig.colorbar(pcm, ax=ax, label='PDF', extend='min' if self.logz else 'neither')
        ax.plot(*T.sample(logE, 40, random_state=self.rng).T, 'k.', markersize=2, label='samples (via rejection)')
        ax.plot(*T.mode(logE), 'r*', label='mode')
        ax.plot(*T.mean(logE), 'b*', label='mean')
        ax.legend(fontsize=8)
        ax.set(xlabel="a'", ylabel="b'", title=('log' if self.logz else 'linear') + ' color scale (z to toggle)')

    def draw_profiles(self, axs, pdg, logE):
        ax = axs[0]
        xs = np.arange(0, 3000)
        for s in self.curr.sample(pdg, 10**logE, 100):
            ax.plot(xs, s.dldx(xs), color='k', lw=0.5, alpha=0.5)
        handles = [plt.Line2D([], [], color='k', lw=1, label='Parametrization1D (this fit)')]
        if pdg in self.prev.MEAN_ALPHAS:
            for s in self.prev.sample(pdg, 10**logE, 100):
                ax.plot(xs, s.dldx(xs), color='r', lw=0.5, ls='--', alpha=0.5)
            handles.append(plt.Line2D([], [], color='r', lw=1, ls='--', label='RWParametrization1D'))
        ax.legend(handles=handles, fontsize=8, title='100 sampled profiles each', title_fontsize=8)
        ax.set(xlim=(0, 2000), xlabel='x [cm]', ylabel='dl/dx')

    def draw_legacy_eval(self, axs, pdg, logE):
        T = self.curr.THETAS[pdg]
        T.check_logE(logE)
        Z0, Z1 = T._legacy_eval(self.X, self.Y, logE), T(self.X, self.Y, logE)
        for ax, d, title in ((axs[0], (np.exp(Z0) - np.exp(Z1)) / np.exp(Z1), '(exp(B) - exp(NdB)) / exp(NdB)'),
                             (axs[1], (Z0 - Z1) / Z1, '(B - NdB) / NdB')):
            pcm = ax.pcolormesh(self.X, self.Y, d, shading='auto')
            self.fig.colorbar(pcm, ax=ax)
            ax.set(xlim=(0, 1), ylim=(0, 1), xlabel="a'", ylabel="b'", title=title)

    def draw_spline_slices(self, axs, pdg, logE):
        T = self.curr.THETAS[pdg]
        am, bm = T.mode(logE)  # slice through the mode
        g = np.arange(0., 1., 0.001)
        for ax, vals, knots, lab, other in ((axs[0], T(g, bm, logE), T.bspl.t[0], "a'", f"b' = {bm:.3f}"),
                                            (axs[1], T(am, g, logE), T.bspl.t[1], "b'", f"a' = {am:.3f}")):
            ax.plot(g, vals)
            vmax = np.nanmax(vals)
            # the depth factor sends ln p to -inf at a' = 0 and b' = 1; show 100 units below the peak
            ax.set_ylim(max(np.nanmin(vals[np.isfinite(vals)]), vmax - 100) - 2, vmax + 2)
            for k in knots:
                ax.axvline(k, ls='--', lw=0.5, color='0.6')
            ax.set(xlim=(0, 1), xlabel=lab, ylabel="spline value ln p(a', b')", title=f'slice through the mode at {other}')


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument('logE', type=float, nargs='?', default=3., help='initial log10 of the energy in GeV (default: 3)')
    parser.add_argument('seed', type=int, nargs='?', default=None, help='random seed (default: None)')
    parser.add_argument('--logz', action='store_true',
                        help='start with a log color scale for the shape PDF, floored at --zfloor times the peak')
    parser.add_argument('--zfloor', type=float, default=1e-10,
                        help='lowest PDF value on the log color scale, relative to the peak (default: 1e-10)')
    viewer = Viewer(parser.parse_args())
    plt.show()
