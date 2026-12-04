#!/usr/bin/env python
# coding: utf-8
import argparse
import numpy as np
from matplotlib import colors, pyplot as plt
from acem.model import Parametrization1D, RWParametrization1D
from acem import util
from acem.pdg import PDG2FLUKA


if __name__=='__main__':
    parser = argparse.ArgumentParser(description='Compare the ltot and shape fits with the FLUKA data at one energy',
                                     formatter_class=argparse.ArgumentDefaultsHelpFormatter)
    parser.add_argument('logE', type=float, help='log10 of the energy in GeV')
    parser.add_argument('seed', type=int, nargs='?', default=None, help='random seed')
    parser.add_argument('--logz', action='store_true',
                        help='log color scale for the shape PDF, floored at --zfloor times the peak')
    parser.add_argument('--zfloor', type=float, default=1e-10,
                        help='lowest PDF value on the log color scale, relative to the peak')
    args = parser.parse_args()
    logE = args.logE
    rng = np.random.default_rng(args.seed)
    curr = Parametrization1D(Parametrization1D.FLUKA_MEDIUM, random_state=rng)
    prev = RWParametrization1D(Parametrization1D.FLUKA_MEDIUM, random_state=rng)

    for pdg in curr.THETAS.keys():
        try:
            df = util.load_csv(
                f"fluka/DataOutputs_{PDG2FLUKA[pdg]}/{PDG2FLUKA[pdg]}_{util.format_energy(10**logE)}.csv", False)
            bins = np.linspace(df["ltot"].min(), df["ltot"].max(), 100).tolist()
            _, _, lines = plt.hist(
                df["ltot"],
                bins=bins,
                density=True,
                histtype="step",
            )
            xs = np.linspace(bins[0], bins[-1], 1000)
            plt.plot(xs,
                     curr.ltot_dist(pdg, 10**logE).pdf(xs), "--",
                     color=lines[0].get_edgecolor(), label=f"{pdg}")
        except FileNotFoundError:
            pass
    plt.legend()
    plt.xlabel("ltot [cm]")
    plt.ylabel("Density [1/cm]")
    plt.yscale("log")
    plt.show()
        
    N = 100
    x = np.linspace(0, 1, N)
    y = np.linspace(0, 1, N)

    X, Y = np.meshgrid(x, y)

    for pdg in curr.THETAS.keys():
        Z= curr.THETAS[pdg](X, Y, logE)

        plt.figure(figsize=(8, 6))
        pdf = np.exp(Z)
        vmax = np.nanmax(pdf)
        # values below the floor of the log scale (and the zeros / NaN where the depth factor vanishes)
        # are drawn in the lowest color
        cmap = plt.get_cmap('viridis').with_extremes(under=plt.get_cmap('viridis')(0.),
                                                     bad=plt.get_cmap('viridis')(0.))
        norm = colors.LogNorm(vmin=args.zfloor * vmax, vmax=vmax) if args.logz else colors.Normalize(vmin=0., vmax=vmax)
        plot = plt.pcolormesh(X, Y, pdf, cmap=cmap, shading='auto', norm=norm)

        cbar = plt.colorbar(plot, ax=plt.gca(), label='PDF', extend='min' if args.logz else 'neither')

        plt.plot(*curr.THETAS[pdg].sample(logE,40,random_state=rng).T,
                 'k.',
                 label='samples (via rejection)',
                 markersize=1.5)
        # plt.plot(*curr.THETAS[pdg]._igrid_sample(logE,40, num_quad_nodes=10, random_state=rng).T,
        #          'r.',
        #          label='Binary sampling',
        #          markersize=1.5)
        plt.plot(*curr.THETAS[pdg].mode(logE), 'r*', label='mode')
        plt.plot(*curr.THETAS[pdg].mean(logE), 'b*', label='mean')
        plt.legend()
        plt.title(f"{pdg}")
        plt.xlabel("a'")
        plt.ylabel("b'")

    plt.show()

    xs=np.arange(0, 3000)
    for pdg in [11, 22, 211]:
        plt.figure()
        [plt.plot(xs, _.dldx(xs), color='k', linewidth=0.5) for _ in curr.sample(pdg, 10**logE, 10)]
        [plt.plot(xs, _.dldx(xs), color='r', linewidth=0.5, linestyle='--') for _ in prev.sample(pdg, 10**logE, 10)]
        plt.xlim(0, 2000)
        plt.xlabel('x [cm]')
        plt.ylabel('dl/dx')
        plt.title(f"{pdg}")
    plt.show()

    for pdg, B in curr.THETAS.items():
        Z0 = B._legacy_eval(X, Y, logE)
        Z1 = B(X, Y, logE)

        plt.figure()
        plt.pcolormesh(X, Y, (np.exp(Z0)-np.exp(Z1)) / np.exp(Z1))
        plt.colorbar()
        plt.xlim(0,1)
        plt.ylim(0,1)
        plt.xlabel("a'")
        plt.ylabel("b'")
        plt.title(f"{pdg} (exp(B)-exp(NdB)) / exp(NdB)")

        plt.figure()
        plt.pcolormesh(X, Y, (Z0-Z1) / Z1)
        plt.colorbar()
        plt.xlim(0,1)
        plt.ylim(0,1)
        plt.xlabel("a'")
        plt.ylabel("b'")
        plt.title(f"{pdg} (B-NdB) / NdB")
    
        ap = np.arange(0., 1., 0.001)
        plt.figure()
        plt.plot(ap, B(ap, 0.3, logE))
        [plt.axvline(_, linestyle='--', linewidth=0.5) for _ in B.bspl.t[0]]
        plt.xlabel("a'")
        plt.ylabel('spline value')
        plt.title(f"{pdg}")

        bp = np.arange(0., 1., 0.001)
        plt.figure()
        plt.plot(bp, B(0.3, bp, logE))
        [plt.axvline(_, linestyle='--', linewidth=0.5) for _ in B.bspl.t[1]]
        plt.ylabel("b'")
        plt.ylabel('spline value')
        plt.title(f"{pdg}")
    plt.show()
