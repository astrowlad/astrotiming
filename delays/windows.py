"""
Definition of the analysis windows.

Transients (GRBs, bursts, flares with known T90)
    core = [Tstart, Tstop] (e.g. T90). The curve is built on
    [Tstart - f*T, Tstop + f*T] with T = core duration (f = pad_factor, default
    1: "one T before and one T after"). With --tstep the core is split into
    sub-windows of duration Tstep, each with its own padding of f*Tstep.
    If the padding extends beyond the data (outside GTI / outside file) the
    missing part is filled with simulated background (as `sim_before/sim_later`).

Persistent sources (GTI)
    The windows are the GTIs common to both series (optionally restricted to
    [Tstart, Tstop] and split into Tstep-long pieces). The curve is built ONLY
    inside the window, without padding, unless `gti_bkg=True`: in that case
    f*T of simulated background is added before and after.
    With use_gti=False (--no-gti) a single window spans the whole observation
    (or [Tstart, Tstop], or Tstep pieces of it) and the gaps between GTIs inside
    it are filled with simulated background at the mean rate of the data.
"""

from dataclasses import dataclass

import numpy as np

from .gti import clip_gti, complement_gti, intersect_gti, normalize_gti


@dataclass
class Window:
    core_start: float
    core_stop: float
    start: float          # curve start (core - padding)
    stop: float           # curve end (core + padding)
    pad_mode: str         # "data" | "bkg" | "holes" | "none"
    index: int = 0

    @property
    def core_length(self):
        return self.core_stop - self.core_start

    @property
    def center(self):
        return 0.5 * (self.core_start + self.core_stop)

    @property
    def padded(self):
        return self.pad_mode != "none"

    def fill_intervals(self, data_gti):
        """Window intervals to be filled with simulated background."""
        if self.pad_mode == "none":
            return np.zeros((0, 2))
        if self.pad_mode == "holes":
            # one window over several GTIs (--no-gti): only the gaps inside it are filled
            return complement_gti(data_gti, self.start, self.stop)
        if self.pad_mode == "bkg":
            out = []
            if self.start < self.core_start:
                out.append([self.start, self.core_start])
            if self.stop > self.core_stop:
                out.append([self.core_stop, self.stop])
            # also any gaps inside the core
            holes = complement_gti(data_gti, self.core_start, self.core_stop)
            return np.concatenate([np.array(out).reshape(-1, 2), holes])
        return complement_gti(data_gti, self.start, self.stop)

    def label(self):
        return f"w{self.index:03d}_{self.core_start:.6g}_{self.core_stop:.6g}"


def _split(s, e, tstep, min_frac):
    if tstep is None or tstep <= 0:
        return [(s, e)]
    out = []
    edges = np.arange(s, e, tstep)
    for a in edges:
        b = min(a + tstep, e)
        if b - a >= min_frac * tstep - 1e-12:
            out.append((a, b))
    return out


def transient_windows(tstart, tstop, tstep=None, pad_factor=1.0, min_frac=0.5):
    if tstart is None or tstop is None:
        raise ValueError("A transient requires --tstart and --tstop (e.g. the T90)")
    ws = []
    for i, (a, b) in enumerate(_split(tstart, tstop, tstep, min_frac)):
        p = pad_factor * (b - a)
        ws.append(Window(a, b, a - p, b + p, "data" if p > 0 else "none", i))
    return ws


def persistent_windows(gti, tstart=None, tstop=None, tstep=None, min_length=0.0,
                       gti_bkg=False, pad_factor=1.0, min_frac=0.5, use_gti=True):
    g = normalize_gti(gti)
    if not use_gti:
        lo = g[0, 0] if tstart is None else tstart
        hi = g[-1, 1] if tstop is None else tstop
        g = np.array([[lo, hi]])
    if tstart is not None or tstop is not None:
        lo = -np.inf if tstart is None else tstart
        hi = np.inf if tstop is None else tstop
        g = clip_gti(g, lo, hi)
    ws = []
    for s, e in g:
        if e - s < min_length:
            continue
        for a, b in _split(s, e, tstep, min_frac):
            p = pad_factor * (b - a) if gti_bkg else 0.0
            mode = "bkg" if gti_bkg else ("none" if use_gti else "holes")
            ws.append(Window(a, b, a - p, b + p, mode, len(ws)))
    if not ws:
        raise ValueError("No valid window: GTIs too short or outside "
                         "[Tstart, Tstop]. Check --tstep / --min-gti")
    return ws


def common_gti(*event_lists):
    g = event_lists[0].gti
    for ev in event_lists[1:]:
        g = intersect_gti(g, ev.gti)
    return g
