"""Mushroom-body circuit model, odor library and valence readout shared by the Phase 2 scripts."""

import numpy as np, flysim

# Valence assignment from Aso et al. 2014 (eLife 3:e04580, doi:10.7554/eLife.04580; names/numbers from
# eLife 3:e04577 Table 1), checked against the full text:
#  avoidance: glutamatergic MBON-01 (g5b'2a), -03 (b'2mp), -04 (b'2mp_bilateral), -05 (g4>g1g2), -06 (b1>a)
#  approach:  GABAergic MBON-11 (g1pedc>a/b), cholinergic MBON-12 (g2a'1) and the V2 cluster driven by MB052B:
#             MBON-15 (a'1), -16 (a'3ap), -17 (a'3m), -18 (a2sc), -19 (a2p3p)
APPROACH = ["MBON11", "MBON12", "MBON15", "MBON16", "MBON17", "MBON18", "MBON19"]
AVOID = ["MBON01", "MBON03", "MBON04", "MBON05", "MBON06"]


def mb_net():
    net = flysim.Net()
    net.restrict(net.mb_mask())
    return net


_GL = {}


def glomeruli(net):
    if id(net) not in _GL:
        _GL[id(net)] = _glomeruli(net)
    return _GL[id(net)]


def _glomeruli(net):
    a = net.ann
    gl = sorted({t[4:] for t in a.type[a.type.str.startswith("ORN_")]})
    d = {g: tuple(sorted(a.type[a.type.str.match(rf"^{g}_(?:ad|l|lv|v|il)\d?PN$")].unique())) for g in gl}
    return {g: v for g, v in d.items() if v}


def odor(net, seed, n=24, hi=200.0, lo=100.0, gain=1.0):
    """An odor = n glomeruli whose projection neurons fire at hi (first half) or lo Hz."""
    pn = glomeruli(net)
    G = list(pn)
    pick = np.random.default_rng(seed).choice(len(G), n, replace=False)
    return {pn[G[i]]: gain * (hi if j < n // 2 else lo) for j, i in enumerate(pick)}


def valence(net, rates):
    """rates (B, N) -> (index, approach_hz, avoid_hz) per row; index = (app - avo) / (app + avo + 1)."""
    app, avo = rates[:, net.idx(APPROACH)].mean(1), rates[:, net.idx(AVOID)].mean(1)
    return (app - avo) / (app + avo + 1.0), app, avo
