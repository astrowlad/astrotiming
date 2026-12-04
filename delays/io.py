"""
Universal reader for FITS event files (and ToA lists in txt).

Automatically recognised instruments (TELESCOP / INSTRUME):
  Fermi/GBM (PHA + EBOUNDS), Fermi/LAT and LLE (ENERGY in MeV), XMM-Newton,
  NICER, NuSTAR, Swift/XRT, Insight-HXMT (HE/ME/LE), IXPE, eROSITA, Suzaku/XIS,
  Chandra, INTEGRAL/IBAS, HERMES, and in general any file with an ENERGY
  column or PI/PHA + an EBOUNDS extension.
For instruments not in the table, --pi-gain/--pi-offset or --energy-column
can be passed.

Internal conventions
--------------------
* energies in keV;
* each event has an energy interval [e_lo, e_hi]: for continuous energies
  e_lo = e_hi = E, for channel data (GBM) they are the channel edges. An event
  belongs to band [E1, E2] if e_lo >= E1 and e_hi <= E2 (same rule as the
  original script for GBM channels);
* times are relative to a reference time t0 (in MET of the first file);
  all files are brought to the time system of the first one via MJDREF.
"""

from __future__ import annotations

import os
import re
import warnings
from dataclasses import dataclass, field
from typing import Optional, Sequence

import numpy as np
from astropy.io import fits

from .gti import complement_gti, intersect_gti, normalize_gti

# (TELESCOP, INSTRUME prefix or None): (gain keV/PI, offset keV)
# Entries marked "verify" are nominal values: check them against the CALDB
# for your data version, or override with --pi-gain/--pi-offset.
PI_CALIBRATION = {
    ("XMM", None): (1.0e-3, 0.0),          # PI in eV
    ("NICER", None): (1.0e-2, 0.0),        # PI in units of 10 eV
    ("NUSTAR", None): (0.04, 1.6),
    ("SWIFT", "XRT"): (1.0e-2, 0.0),
    ("HXMT", "HE"): (370.0 / 256.0, 15.0),  # as in the original script
    ("HXMT", "ME"): (60.0 / 1024.0, 3.0),   # verify
    ("HXMT", "LE"): (13.0 / 1536.0, 0.1),   # verify
    ("IXPE", None): (0.04, 0.0),
    ("SRG", "EROSITA"): (1.0e-3, 0.0),
    ("EROSITA", None): (1.0e-3, 0.0),
    ("SUZAKU", "XIS"): (3.65e-3, 0.0),
}

TIME_COLUMNS = ("TIME", "BARYTIME_1", "BARYTIME", "TIME_BARY")
ENERGY_COLUMNS = ("ENERGY", "ENERGY_KEV", "E")
UNIT_TO_KEV = {"ev": 1.0e-3, "kev": 1.0, "mev": 1.0e3, "gev": 1.0e6}


@dataclass
class EventList:
    """Event list with energies (keV), GTIs and metadata."""

    time: np.ndarray                 # s, relative to t0
    e_lo: np.ndarray                 # keV
    e_hi: np.ndarray                 # keV
    gti: np.ndarray                  # (N, 2) s, relative to t0
    t0: float                        # reference MET (time system of the first file)
    telescope: str = ""
    instrument: str = ""
    files: list = field(default_factory=list)
    timedel: float = 0.0             # nominal time resolution (s)
    has_energy: bool = True
    trigger_time: Optional[float] = None

    def __len__(self):
        return self.time.size

    @property
    def label(self) -> str:
        parts = [p for p in (self.telescope, self.instrument) if p]
        return "/".join(parts) if parts else "events"

    def select(self, mask: np.ndarray) -> "EventList":
        return EventList(
            self.time[mask], self.e_lo[mask], self.e_hi[mask], self.gti.copy(),
            self.t0, self.telescope, self.instrument, list(self.files),
            self.timedel, self.has_energy, self.trigger_time,
        )


# --------------------------------------------------------------------------- #
# Header utilities
# --------------------------------------------------------------------------- #

def _hdr_get(hdul, key, default=None):
    for hdu in hdul:
        if key in hdu.header:
            return hdu.header[key]
    return default


def _mjdref(hdul) -> float:
    mjdi = _hdr_get(hdul, "MJDREFI")
    mjdf = _hdr_get(hdul, "MJDREFF")
    if mjdi is not None:
        return float(mjdi) + float(mjdf or 0.0)
    mjd = _hdr_get(hdul, "MJDREF")
    return float(mjd) if mjd is not None else 0.0


def _find_events_hdu(hdul):
    for hdu in hdul:
        if hdu.name.upper() in ("EVENTS", "EVENT", "STDEVT") and hasattr(hdu, "columns"):
            return hdu
    for hdu in hdul:
        if hasattr(hdu, "columns"):
            names = [n.upper() for n in hdu.columns.names]
            if any(c in names for c in TIME_COLUMNS) and len(names) > 2:
                return hdu
    raise ValueError("No event extension with a TIME column found")


_NUMBERED_EVENTS = re.compile(r"^EVENTS?_?\d+$")


def _find_events_hdus(hdul):
    """All event extensions to merge: several numbered ones (EVENTS0..EVENTSn, e.g. the four
    readout channels of a GRID detector), otherwise the single one of `_find_events_hdu`."""
    multi = [h for h in hdul if _NUMBERED_EVENTS.match(h.name.upper()) and hasattr(h, "columns")
             and any(_col(h, c) for c in TIME_COLUMNS)]
    return multi if multi else [_find_events_hdu(hdul)]


def single_channel_noise_masks(times, dt=0.05, nsig=6.0, nsig_others=3.0, pad=1):
    """Masks (one per readout channel) that drop bursts of events confined to one channel.

    GRID detectors (e.g. GRID-07, channel 1) show ~150 ms electronic noise bursts, mostly at
    low PI, that appear in a single SiPM readout channel. A bin of `dt` s is flagged in channel
    k when its counts exceed the channel median by `nsig` sigma *and* the sum of the other
    channels is not in excess (< `nsig_others` sigma): a real burst lights up all channels and
    is never removed. Flagged bins are widened by `pad` bins on each side.
    Returns (list of boolean keep masks, list of flagged-bin counts per channel)."""
    nonempty = [t for t in times if t.size]
    if len(times) < 2 or not nonempty:
        return [np.ones(t.size, bool) for t in times], [0] * len(times)
    t_lo = min(t.min() for t in nonempty)
    t_hi = max(t.max() for t in nonempty)
    edges = np.arange(t_lo, t_hi + dt, dt)
    counts = np.array([np.histogram(t, edges)[0] for t in times], float)
    total = counts.sum(0)
    keeps, nflag = [], []
    for k, t in enumerate(times):
        ck = counts[k]
        co = total - ck
        mk, mo = np.median(ck), np.median(co)
        bad = (ck > mk + nsig * np.sqrt(max(mk, 1.0))) & (co < mo + nsig_others * np.sqrt(max(mo, 1.0)))
        if pad:
            bad = np.convolve(bad.astype(int), np.ones(2 * pad + 1, int), mode="same") > 0
        idx = np.clip(np.searchsorted(edges, t, side="right") - 1, 0, bad.size - 1)
        keeps.append(~bad[idx])
        nflag.append(int(bad.sum()))
    return keeps, nflag


def _col(hdu, name):
    """Case-insensitive column name, or None."""
    for n in hdu.columns.names:
        if n.upper() == name.upper():
            return n
    return None


def _read_gti(hdul, events=None, ccd_column=None):
    """Read the GTIs. For XMM with STDGTIxx, pick the source CCD."""
    gti_hdus = []
    for hdu in hdul:
        if not hasattr(hdu, "columns"):
            continue
        names = [n.upper() for n in hdu.columns.names]
        if "START" in names and "STOP" in names:
            gti_hdus.append(hdu)
    if not gti_hdus:
        return None
    std = [h for h in gti_hdus if h.name.upper().startswith("STDGTI")]
    if std:
        chosen = None
        if events is not None and ccd_column is not None and len(events):
            vals, counts = np.unique(events, return_counts=True)
            ccd = int(vals[np.argmax(counts)])
            for h in std:
                if h.name.upper() in (f"STDGTI{ccd:02d}", f"STDGTI{ccd}"):
                    chosen = [h]
                    break
            if chosen:
                # GTI tables written by a time filter (e.g. evselect with the flare GTI,
                # extensions GTI0xxyy with CCDID): the events exist only inside them, so
                # they are intersected with the standard GTI of the same CCD (otherwise
                # the removed flares would look like intervals with no counts)
                chosen += [h for h in gti_hdus if not h.name.upper().startswith("STDGTI")
                           and h.header.get("CCDID") == ccd]
        gti_hdus = chosen or std
        gtis = [np.column_stack([h.data["START"], h.data["STOP"]]) for h in gti_hdus]
        g = gtis[0]
        for other in gtis[1:]:
            g = intersect_gti(g, other)
        return g
    g = gti_hdus[0]
    return np.column_stack([g.data["START"], g.data["STOP"]]).astype(float)


def _energy_keV(hdul, ev, telescope, instrument, energy_column=None,
                pi_gain=None, pi_offset=None):
    """Return (e_lo, e_hi) in keV for each event."""
    # 1) explicit or standard energy column
    cands = [energy_column] if energy_column else list(ENERGY_COLUMNS)
    for c in cands:
        name = _col(ev, c) if c else None
        if name is None:
            continue
        e = np.asarray(ev.data[name], dtype=float)
        idx = ev.columns.names.index(name)
        unit = (ev.columns[idx].unit or "").strip().lower()
        if unit in UNIT_TO_KEV:
            f = UNIT_TO_KEV[unit]
        elif "LAT" in instrument.upper() or telescope.upper() in ("GLAST", "FERMI"):
            f = 1.0e3          # LAT / LLE: MeV
        elif telescope.upper() == "CHANDRA":
            f = 1.0e-3         # eV
        else:
            f = 1.0
        e = e * f
        return e, e
    # 2) channels + EBOUNDS (GBM, but also any file with EBOUNDS)
    chan_name = _col(ev, "PHA") or _col(ev, "PI") or _col(ev, "PHA_CHANNEL")
    ebounds = None
    for hdu in hdul:
        if hdu.name.upper() == "EBOUNDS":
            ebounds = hdu
    if chan_name is not None and ebounds is not None and pi_gain is None:
        ch = np.asarray(ev.data[chan_name], dtype=int)
        eb_ch = np.asarray(ebounds.data["CHANNEL"], dtype=int)
        lo = np.asarray(ebounds.data["E_MIN"], dtype=float)
        hi = np.asarray(ebounds.data["E_MAX"], dtype=float)
        lut_lo = np.full(max(eb_ch.max(), ch.max()) + 1, np.nan)
        lut_hi = lut_lo.copy()
        lut_lo[eb_ch] = lo
        lut_hi[eb_ch] = hi
        return lut_lo[ch], lut_hi[ch]
    # 3) PI/PHA with linear calibration: PI (gain-corrected channels) first, raw PHA only if
    #    there is no PI (XMM files have both: PHA is the uncalibrated ADC channel)
    chan_name = _col(ev, "PI") or chan_name
    if chan_name is None:
        return None, None
    if pi_gain is None:
        tel = telescope.upper()
        ins = instrument.upper()
        for (t, i), (g, o) in PI_CALIBRATION.items():
            if tel.startswith(t) and (i is None or ins.startswith(i) or i in ins):
                pi_gain, pi_offset = g, o
                break
    if pi_gain is None:
        raise ValueError(
            f"Instrument {telescope}/{instrument}: cannot convert {chan_name} to "
            "energy. Use --pi-gain and --pi-offset, or --energy-column."
        )
    e = np.asarray(ev.data[chan_name], dtype=float) * pi_gain + (pi_offset or 0.0)
    return e, e


def _time_column(ev):
    for c in TIME_COLUMNS:
        name = _col(ev, c)
        if name:
            return name
    raise ValueError(f"{ev.name}: no time column")


def _read_multi_channel(hdul, evs, telescope, instrument, energy_column, pi_gain, pi_offset,
                        spike_filter, path):
    """Merge several event extensions (readout channels), optionally removing
    single-channel noise bursts. Returns t, e_lo, e_hi, has_energy."""
    ts, los, his = [], [], []
    has_energy = True
    for ev in evs:
        t = np.asarray(ev.data[_time_column(ev)], dtype=float)
        lo, hi = _energy_keV(hdul, ev, telescope, instrument, energy_column, pi_gain, pi_offset)
        if lo is None:
            has_energy = False
            lo = hi = np.full(t.size, np.nan)
        ts.append(t); los.append(np.asarray(lo, float)); his.append(np.asarray(hi, float))
    if spike_filter is None:
        spike_filter = instrument.upper().startswith("GRID")
    if spike_filter:
        keeps, nflag = single_channel_noise_masks(ts)
        nrem = [int((~k).sum()) for k in keeps]
        if sum(nrem):
            print(f"[delays] {os.path.basename(path)}: single-channel noise filter removed "
                  + ", ".join(f"{ev.name} {n} ev ({b} bins)" for ev, n, b in zip(evs, nrem, nflag) if n))
        ts = [t[k] for t, k in zip(ts, keeps)]
        los = [x[k] for x, k in zip(los, keeps)]
        his = [x[k] for x, k in zip(his, keeps)]
    return np.concatenate(ts), np.concatenate(los), np.concatenate(his), has_energy


def dither_quantized_times(t, timedel, path="", seed=12345):
    """Spread times quantised to a clock tick `timedel` (e.g. Swift/BAT, 100 us) uniformly
    within the tick, when identical times are present: N-photon light curves need strictly
    increasing times. TIMEPIXR = 0 is assumed (time = start of the tick). Deterministic seed.
    The added scatter (timedel/sqrt(12)) is far below the delays of interest."""
    if timedel <= 0 or t.size < 2 or not np.any(np.diff(t) == 0):
        return t
    ndup = int(np.sum(np.diff(t) == 0))
    rng = np.random.default_rng(seed)
    out = np.sort(t + rng.uniform(0.0, timedel, t.size))
    print(f"[delays] {os.path.basename(path)}: {ndup} events with identical times "
          f"(tick {timedel*1e6:g} us): times dithered uniformly within the tick")
    return out


_SWIFT_CLOCK = None


def swift_utcf_caldb(met):
    """UTCF (s) of the Swift clock at `met` from the CALDB clock-correction table
    (swclockcor*.fits in delays/data/caldb/ or in $DELAYS_SWIFT_CLOCK), or None if the
    table is missing or does not cover `met`.

    UTCF = TOFFSET - (C0 + C1*dt + C2*dt^2) * 1e-6, dt = (met - TSTART) in days, i.e. the
    polynomial (in microseconds) of the row containing `met`. Checked against the header
    UTCFINIT of GRB 211211A (BAT): agreement to 0.1 ms, the header value being the
    on-board estimate at the start of the file."""
    global _SWIFT_CLOCK
    if _SWIFT_CLOCK is None:
        import glob as _glob
        cands = []
        if os.environ.get("DELAYS_SWIFT_CLOCK"):
            cands.append(os.environ["DELAYS_SWIFT_CLOCK"])
        here = os.path.join(os.path.dirname(os.path.abspath(__file__)), "data", "caldb")
        cands += sorted(_glob.glob(os.path.join(here, "swclockcor*.fits")))[::-1]
        _SWIFT_CLOCK = False
        for c in cands:
            if os.path.isfile(c):
                with fits.open(c) as h:
                    d = h["CLOCK_CORRECT"].data
                    _SWIFT_CLOCK = {k: np.asarray(d[k], float)
                                    for k in ("TSTART", "TSTOP", "TOFFSET", "C0", "C1", "C2")}
                    _SWIFT_CLOCK["file"] = os.path.basename(c)
                break
    if not _SWIFT_CLOCK:
        return None
    c = _SWIFT_CLOCK
    i = np.where((c["TSTART"] <= met) & (met < c["TSTOP"]))[0]
    if not i.size:
        return None
    i = i[-1]
    dt = (met - c["TSTART"][i]) / 86400.0
    return float(c["TOFFSET"][i] - (c["C0"][i] + c["C1"][i] * dt + c["C2"][i] * dt * dt) * 1e-6)


def swift_clock_shift(hdul, header, t):
    """Shift (s) that brings raw Swift MET to TT seconds since MJDREF, like Fermi MET.

    Swift TIME is spacecraft clock: UTC = 2001.0 + TIME + UTCF (UTCF includes the clock
    offset and the leap seconds), while MJDREF (TT) + TIME is what the package assumes.
    So TT-since-MJDREF = TIME + UTCF + (leap seconds since 2001). Only when CLOCKAPP is
    False (raw MET); the header UTCFINIT is used, whose residual error (clock drift not in
    the header, ~ up to ms) must be checked against the Swift clock-correction CALDB file."""
    tel = str(_hdr_get(hdul, "TELESCOP", "") or "").upper()
    if not tel.startswith("SWIFT"):
        return 0.0
    clockapp = header.get("CLOCKAPP", _hdr_get(hdul, "CLOCKAPP"))
    if clockapp is True:
        return 0.0
    tmid = float(np.nanmedian(t)) if len(t) else 0.0
    utcf = swift_utcf_caldb(tmid)
    if utcf is None:
        utcf = header.get("UTCFINIT", _hdr_get(hdul, "UTCFINIT"))
        if utcf is None:
            warnings.warn("Swift file without UTCFINIT: times not corrected")
            return 0.0
    from astropy.time import Time
    ref = Time("2001-01-01T00:00:00", scale="utc")
    utc = Time(ref.jd1, ref.jd2 + (tmid + float(utcf)) / 86400.0, format="jd", scale="utc")
    def tt_minus_utc(x):          # numeric TT-UTC (s): compare the calendar labels
        return ((x.tt.jd1 - x.utc.jd1) + (x.tt.jd2 - x.utc.jd2)) * 86400.0
    leap = round(tt_minus_utc(utc) - tt_minus_utc(ref))
    return float(utcf) + leap


def _is_hermes(hdul, ev, path):
    """HERMES files: the HERMES pipeline (hermesdas) writes TELESCOP = 'NuSTAR', INSTRUME = 'FPMA'
    (template of the barycentring tools); recognise them from SOFTVER / PL_ID / columns / name."""
    soft = str(_hdr_get(hdul, "SOFTVER", "") or "").lower()
    plid = str(_hdr_get(hdul, "PL_ID", "") or "").strip().upper()
    cols = {c.upper() for c in ev.columns.names}
    return ("hermes" in soft or "hermes" in os.path.basename(path).lower()
            or (plid.startswith("FM") and {"QUADID", "TIMEMARK"} <= cols))


def gti_from_event_gaps(t, gti, max_gap):
    """Remove from the GTIs the intervals between consecutive events longer than `max_gap` s
    (lost telemetry packets inside nominal GTIs, e.g. HERMES). Returns (gti, n_gaps, total)."""
    t = np.sort(np.asarray(t, float))
    if t.size < 2 or not max_gap or max_gap <= 0:
        return gti, 0, 0.0
    dt = np.diff(t)
    k = np.where(dt > max_gap)[0]
    if gti is None:
        gti = np.array([[t[0], t[-1]]])
    gti = normalize_gti(gti)
    if not k.size:
        return gti, 0, 0.0
    # data intervals = [first event, last event] with the gaps cut out
    starts = np.concatenate([[t[0]], t[k + 1]])
    stops = np.concatenate([t[k], [t[-1]]])
    data = normalize_gti(np.column_stack([starts, stops]))
    return intersect_gti(gti, data), int(k.size), float(dt[k].sum())


def read_event_file(path, energy_column=None, pi_gain=None, pi_offset=None,
                    region=None, region_xy=None, min_dt=None, spike_filter=None,
                    gap_gti=None):
    """Read a FITS event file. Returns a dict with MET times and metadata.

    Files with several numbered event extensions (EVENTS0..n, e.g. GRID) are merged;
    `spike_filter` (None = automatic, on for GRID) removes single-channel noise bursts.
    `gap_gti` (s; None = automatic, 0.5 s for HERMES, 0 = off) removes from the GTIs the gaps
    between events longer than that (lost packets)."""
    with fits.open(path, memmap=True) as hdul:
        evs = _find_events_hdus(hdul)
        ev = evs[0]
        telescope = str(_hdr_get(hdul, "TELESCOP", "") or "").strip()
        instrument = str(_hdr_get(hdul, "INSTRUME", "") or "").strip()
        if not telescope and "IBIS" in str(_hdr_get(hdul, "EXTNAME", "")).upper():
            telescope = "INTEGRAL"
        if not telescope and instrument.upper().startswith("GRID"):
            telescope = "GRID"
        hermes = _is_hermes(hdul, ev, path)
        if hermes:
            plid = str(_hdr_get(hdul, "PL_ID", "") or "").strip() or "FM?"
            mode = str(_hdr_get(hdul, "DATAMODE", "") or "").strip()
            if telescope.upper() != "HERMES":
                print(f"[delays] {os.path.basename(path)}: HERMES {plid} file (header TELESCOP = "
                      f"'{telescope}', INSTRUME = '{instrument}' from the HERMES pipeline template)")
            telescope, instrument = "HERMES", plid + (f"/{mode}" if mode else "")
        tcol = _time_column(ev)
        if len(evs) > 1:
            t, e_lo, e_hi, has_energy = _read_multi_channel(
                hdul, evs, telescope, instrument, energy_column, pi_gain, pi_offset,
                spike_filter, path)
        else:
            t = np.asarray(ev.data[tcol], dtype=float)
            e_lo, e_hi = _energy_keV(hdul, ev, telescope, instrument,
                                     energy_column, pi_gain, pi_offset)
            has_energy = e_lo is not None
            if not has_energy:
                e_lo = e_hi = np.full(t.size, np.nan)

        mask = np.isfinite(t)
        if len(evs) > 1 and (region is not None or region_xy is not None):
            warnings.warn(f"{os.path.basename(path)}: multi-channel file, regions ignored")
            region = region_xy = None
        if region is not None:
            ra_c, dec_c = _col(ev, "RA"), _col(ev, "DEC")
            if ra_c is None:
                warnings.warn(f"{os.path.basename(path)}: no RA/DEC, --region ignored")
            else:
                mask &= angular_distance_deg(ev.data[ra_c], ev.data[dec_c],
                                             region[0], region[1]) < region[2]
        if region_xy is not None:
            xc, yc = _col(ev, "X"), _col(ev, "Y")
            if xc is None:
                warnings.warn(f"{os.path.basename(path)}: no X/Y, --region-xy ignored")
            else:
                d = np.hypot(ev.data[xc] - region_xy[0], ev.data[yc] - region_xy[1])
                mask &= d < region_xy[2]

        ccd_name = _col(ev, "CCDNR") if len(evs) == 1 else None
        ccd = np.asarray(ev.data[ccd_name])[mask] if ccd_name else None
        gti = _read_gti(hdul, ccd, ccd_name)

        timedel = float(ev.header.get("TIMEDEL", _hdr_get(hdul, "TIMEDEL", 0.0)) or 0.0)
        trig = _hdr_get(hdul, "TRIGTIME")
        clock_shift = swift_clock_shift(hdul, ev.header, t)
        if clock_shift:
            t = t + clock_shift
            if gti is not None:
                gti = np.asarray(gti, float) + clock_shift
            if trig is not None:
                trig = float(trig) + clock_shift
            print(f"[delays] {os.path.basename(path)}: Swift clock not applied (CLOCKAPP=F), "
                  f"times shifted by UTCF + leap seconds = {clock_shift:+.6f} s to TT since MJDREF")
        if trig is None and "IBIS" in instrument.upper():
            trig = _hdr_get(hdul, "TFIRST")
        # time unit: INTEGRAL lists are in days (IJD, TIMEUNIT = 'd'); everything else in s
        tunit = str(ev.header.get("TIMEUNIT", _hdr_get(hdul, "TIMEUNIT", "s")) or "s").strip().lower()
        idx_t = ev.columns.names.index(tcol)
        cunit = (ev.columns[idx_t].unit or "").strip().lower()
        if tunit in ("d", "day", "days") or cunit in ("d", "day", "days"):
            t = t * 86400.0
            if gti is not None:
                gti = np.asarray(gti, float) * 86400.0
            if trig is not None:
                trig = float(trig) * 86400.0
            timedel = timedel * 86400.0
        out = dict(
            time=t[mask], e_lo=np.asarray(e_lo)[mask], e_hi=np.asarray(e_hi)[mask],
            gti=gti, mjdref=_mjdref(hdul), telescope=telescope,
            timesys=str(_hdr_get(hdul, "TIMESYS", "TT") or "TT").strip(),
            instrument=instrument, timedel=timedel,
            trigger=float(trig) if trig is not None else None,
            tstart=float(_hdr_get(hdul, "TSTART", np.nan) or np.nan),
            has_energy=has_energy, file=os.path.abspath(path),
        )
    order = np.argsort(out["time"], kind="stable")
    for k in ("time", "e_lo", "e_hi"):
        out[k] = out[k][order]
    out["time"] = dither_quantized_times(out["time"], timedel, path)
    if min_dt:
        # "dead time"-like filter from the original script (HXMT/HERMES)
        keep = np.ones(out["time"].size, bool)
        keep[1:] = np.diff(out["time"]) > min_dt
        for k in ("time", "e_lo", "e_hi"):
            out[k] = out[k][keep]
    if gap_gti is None:
        gap_gti = 0.5 if hermes else 0.0
    if gap_gti and out["time"].size > 1:
        out["gti"], ngap, tgap = gti_from_event_gaps(out["time"], out["gti"], gap_gti)
        if ngap:
            print(f"[delays] {os.path.basename(path)}: {ngap} gaps without events longer than "
                  f"{gap_gti:g} s ({tgap:.1f} s in total) removed from the GTIs")
    if out["gti"] is None:
        out["gti"] = np.array([[out["time"][0], out["time"][-1]]]) if out["time"].size \
            else np.zeros((0, 2))
    return out


def read_txt_toas(path):
    """ToA list (one column, optionally a second column with energy in keV)."""
    d = np.atleast_2d(np.loadtxt(path, comments="#"))
    if d.shape[0] == 1 and d.shape[1] != 2:
        d = d.T
    t = d[:, 0].astype(float)
    has_e = d.shape[1] > 1
    e = d[:, 1].astype(float) if has_e else np.full(t.size, np.nan)
    o = np.argsort(t)
    return dict(time=t[o], e_lo=e[o], e_hi=e[o],
                gti=np.array([[t.min(), t.max()]]), mjdref=0.0, telescope="TXT",
                instrument=os.path.basename(path), timedel=0.0, trigger=None,
                tstart=float(t.min()), has_energy=has_e, file=os.path.abspath(path))


# --------------------------------------------------------------------------- #
# Binned light curves (e.g. INTEGRAL SPI-ACS, 50 ms) as pseudo-photons
# --------------------------------------------------------------------------- #

_LC_COLUMNS = ("COUNTS", "RATE", "COUNT")


def is_binned_fits(path) -> bool:
    """FITS light curve: a table with TIME and COUNTS/RATE, and no event-like columns."""
    if path.lower().endswith((".txt", ".dat", ".csv")):
        return False
    try:
        with fits.open(path) as h:
            for x in h:
                if not hasattr(x, "columns"):
                    continue
                names = [n.upper() for n in x.columns.names]
                if "TIME" in names and any(c in names for c in _LC_COLUMNS) and \
                        not any(c in names for c in ("PHA", "PI", "ENERGY", "PHA_CHANNEL")):
                    return True
    except OSError:
        return False
    return False


def _ascii_header(path):
    kw = {}
    with open(path) as f:
        for line in f:
            if not line.lstrip().startswith("#"):
                continue
            m = re.match(r"#\s*([A-Za-z_]+)\s*[=:]\s*(\S+)", line.strip())
            if m:
                kw[m.group(1).upper()] = m.group(2).strip("'\"")
    return kw


def read_binned_lightcurve(path, timepixr=None, seed=2468):
    """Binned light curve -> pseudo-photon list (N counts of a bin = N uniform times in it).

    FITS: table with TIME and COUNTS (or RATE in counts/s, converted with the bin width);
    bin width from TIMEDEL (column or keyword) or from the spacing of TIME; TIMEPIXR from the
    header (0 = TIME is the bin start, 0.5 = centre; OGIP default 0), unless `timepixr`.
    ASCII: columns time, counts [, bin width]; '# KEY = value' comment lines give MJDREF,
    TIMESYS, TIMEUNIT (s or d), TIMEDEL, TIMEPIXR, TELESCOP, INSTRUME.

    The pseudo-photons keep the bin centroids exactly; the CCF of the package then works
    unchanged (as IPN uses 50 ms SPI-ACS histories). No energy information (band ignored)."""
    if path.lower().endswith((".txt", ".dat", ".csv")):
        hk = _ascii_header(path)
        d = np.atleast_2d(np.loadtxt(path, comments="#", delimiter="," if path.endswith(".csv") else None))
        t, c = d[:, 0].astype(float), d[:, 1].astype(float)
        width = d[:, 2].astype(float) if d.shape[1] > 2 else None
        mjdref = float(hk.get("MJDREF", 0.0))
        timesys = hk.get("TIMESYS", "TT")
        tunit = hk.get("TIMEUNIT", "s").lower()
        timedel = float(hk["TIMEDEL"]) if "TIMEDEL" in hk else None
        tpix = float(hk.get("TIMEPIXR", 0.0))
        telescope, instrument = hk.get("TELESCOP", "LC"), hk.get("INSTRUME", os.path.basename(path))
        is_rate = False
        trig = float(hk["TRIGTIME"]) if "TRIGTIME" in hk else None
        t = t + float(hk.get("TIMEZERO", 0.0))
    else:
        with fits.open(path) as h:
            lc = next(x for x in h if hasattr(x, "columns") and "TIME" in [n.upper() for n in x.columns.names]
                      and any(n.upper() in _LC_COLUMNS for n in x.columns.names))
            names = {n.upper(): n for n in lc.columns.names}
            t = np.asarray(lc.data[names["TIME"]], float)
            ccol = next(names[c] for c in _LC_COLUMNS if c in names)
            c = np.asarray(lc.data[ccol], float)
            is_rate = ccol.upper() == "RATE"
            width = np.asarray(lc.data[names["TIMEDEL"]], float) if "TIMEDEL" in names else \
                (np.asarray(lc.data[names["XAX_E"]], float) * 2 if "XAX_E" in names else None)
            timedel = lc.header.get("TIMEDEL", _hdr_get(h, "TIMEDEL"))
            timedel = float(timedel) if timedel is not None else None
            tpix = float(lc.header.get("TIMEPIXR", _hdr_get(h, "TIMEPIXR", 0.0)) or 0.0)
            mjdref = _mjdref(h)
            timesys = str(_hdr_get(h, "TIMESYS", "TT") or "TT")
            tunit = str(lc.header.get("TIMEUNIT", _hdr_get(h, "TIMEUNIT", "s")) or "s").lower()
            telescope = str(_hdr_get(h, "TELESCOP", "") or "").strip() or "LC"
            instrument = str(_hdr_get(h, "INSTRUME", "") or "").strip()
            trig = _hdr_get(h, "TRIGTIME")
            trig = float(trig) if trig is not None else None
            # OGIP: absolute time = TIMEZERO + TIME (e.g. MMODA SPI-ACS curves, TIME relative)
            tzero = float(lc.header.get("TIMEZERO", _hdr_get(h, "TIMEZERO", 0.0)) or 0.0)
            t = t + tzero
    if tunit in ("d", "day", "days"):
        t = t * 86400.0
        if timedel is not None and timedel < 1e-2:   # TIMEDEL in days for IJD curves
            timedel *= 86400.0
        if width is not None:
            width = width * 86400.0
        if trig is not None:
            trig *= 86400.0
    o = np.argsort(t)
    t, c = t[o], c[o]
    if width is None:
        if timedel is None:
            timedel = float(np.median(np.diff(t)))
        width = np.full(t.size, timedel)
    else:
        width = width[o]
    if timepixr is not None:
        tpix = float(timepixr)
    if is_rate:
        c = c * width
    n = np.clip(np.rint(c), 0, None).astype(np.int64)
    start = t - tpix * width
    rng = np.random.default_rng(seed)
    times = np.repeat(start, n) + rng.uniform(0.0, 1.0, int(n.sum())) * np.repeat(width, n)
    times.sort()
    print(f"[delays] {os.path.basename(path)}: binned light curve ({t.size} bins of "
          f"{np.median(width)*1e3:g} ms, TIMEPIXR={tpix:g}) -> {times.size} pseudo-photons")
    gti = np.array([[start[0], start[-1] + width[-1]]])
    return dict(time=times, e_lo=np.full(times.size, np.nan), e_hi=np.full(times.size, np.nan),
                gti=gti, mjdref=mjdref, timesys=timesys, telescope=telescope, instrument=instrument,
                # timedel = 0: the pseudo-photons are not quantised, so the CCF grid may be
                # finer than the bins (the peak is interpolated, as in IPN analyses)
                timedel=0.0, bin_width=float(np.median(width)), trigger=trig, tstart=float(start[0]),
                has_energy=False, file=os.path.abspath(path))


def load_events(paths: Sequence[str], t0="auto", ref_mjd=None, **kw) -> EventList:
    """
    Load and merge one or more files (e.g. several NaI detectors).

    t0 : "auto" (TRIGTIME if present, otherwise start of the first GTI),
         "trigger", "tstart" or a number (MET in the time system of the first file).
    ref_mjd : MJDREF of the reference system (to align files from different
         missions). If None, the one of the first file is used.
    """
    binned = kw.pop("binned", False)
    timepixr = kw.pop("timepixr", None)
    raw = []
    for p in paths:
        if binned or is_binned_fits(p):
            raw.append(read_binned_lightcurve(p, timepixr=timepixr))
        elif p.lower().endswith((".txt", ".dat", ".csv")):
            raw.append(read_txt_toas(p))
        else:
            raw.append(read_event_file(p, **kw))
    if ref_mjd is None:
        ref_mjd = raw[0]["mjdref"]
    for r in raw:
        if r["mjdref"] and ref_mjd and abs(r["mjdref"] - ref_mjd) > 1e-12:
            shift = (r["mjdref"] - ref_mjd) * 86400.0
            r["time"] = r["time"] + shift
            r["gti"] = r["gti"] + shift
            if r["trigger"] is not None:
                r["trigger"] += shift
            warnings.warn(f"{os.path.basename(r['file'])}: different MJDREF, times "
                          f"shifted by {shift:.6f} s to the common system")
    time = np.concatenate([r["time"] for r in raw])
    e_lo = np.concatenate([r["e_lo"] for r in raw])
    e_hi = np.concatenate([r["e_hi"] for r in raw])
    o = np.argsort(time, kind="stable")
    gti = normalize_gti(raw[0]["gti"])
    for r in raw[1:]:
        gti = intersect_gti(gti, normalize_gti(r["gti"]))
    trig = next((r["trigger"] for r in raw if r["trigger"] is not None), None)

    if isinstance(t0, str) and is_iso_time(t0):
        t0v = utc_to_met(t0, ref_mjd, raw[0].get("timesys", "TT"))
    elif isinstance(t0, (int, float, np.floating)):
        t0v = float(t0)
    elif t0 == "trigger":
        if trig is None:
            raise ValueError("No TRIGTIME in the headers: specify a numeric --t0")
        t0v = trig
    elif t0 == "tstart":
        t0v = float(gti[0, 0]) if gti.size else float(time.min())
    else:  # auto
        t0v = trig if trig is not None else (float(gti[0, 0]) if gti.size else float(time.min()))

    return EventList(
        time=time[o] - t0v, e_lo=e_lo[o], e_hi=e_hi[o], gti=gti - t0v, t0=t0v,
        telescope=raw[0]["telescope"], instrument=raw[0]["instrument"],
        files=[r["file"] for r in raw], timedel=max(r["timedel"] for r in raw),
        has_energy=all(r["has_energy"] for r in raw),
        trigger_time=None if trig is None else trig - t0v,
    ), ref_mjd


_ISO_RE = re.compile(r"^\s*\d{4}-\d{2}-\d{2}[T ]\d{2}:\d{2}:\d{2}(\.\d*)?\s*$")


def is_iso_time(text) -> bool:
    """True for an ISO date-time such as '2023-07-03T22:53:07.384' (or with a space)."""
    return isinstance(text, str) and bool(_ISO_RE.match(text))


def utc_to_met(iso_utc: str, mjdref: float, timesys: str = "TT") -> float:
    """UTC date-time -> mission time (s since MJDREF) in the file's time system (TT, UTC, ...).

    E.g. a Fermi/GBM trigger time from a catalogue, to set t0 for instruments without
    TRIGTIME (GRID). MJDREF is taken in the same system as TIMESYS, as in OGIP files."""
    from astropy.time import Time
    scale = (timesys or "TT").strip().lower()
    if scale not in ("tt", "utc", "tai", "tdb", "tcg", "tcb", "ut1"):
        scale = "tt"
    t = getattr(Time(iso_utc.strip().replace(" ", "T"), scale="utc"), scale)
    ref = Time(mjdref, format="mjd", scale=scale)
    return float((t - ref).to_value("s"))   # two-double arithmetic: sub-us precision


def find_trigger(paths_a, paths_b=()):
    """TRIGTIME from any file (A or B), expressed in the time system of the first file of A."""
    def info(p):
        if p.lower().endswith((".txt", ".dat", ".csv")):
            return None, 0.0
        with fits.open(p) as h:
            trig = _hdr_get(h, "TRIGTIME")
            if trig is not None:
                trig = float(trig) + swift_clock_shift(h, h[0].header, np.array([float(trig)]))
            return trig, _mjdref(h)
    ref = info(paths_a[0])[1]
    for p in list(paths_a) + list(paths_b or []):
        trig, mjd = info(p)
        if trig is not None:
            return trig + ((mjd - ref) * 86400.0 if mjd and ref else 0.0)
    return None


def angular_distance_deg(ra1, dec1, ra2, dec2):
    ra1, dec1, ra2, dec2 = map(np.radians, (ra1, dec1, ra2, dec2))
    c = (np.sin(dec1) * np.sin(dec2) + np.cos(dec1) * np.cos(dec2) * np.cos(ra1 - ra2))
    return np.degrees(np.arccos(np.clip(c, -1.0, 1.0)))


# --------------------------------------------------------------------------- #
# Energy bands
# --------------------------------------------------------------------------- #

@dataclass(frozen=True)
class Band:
    emin: float           # keV
    emax: float           # keV
    exclude: Optional[tuple] = None   # (emin, emax) to exclude (complementary band)
    name: str = ""

    def mask(self, ev: EventList) -> np.ndarray:
        if not ev.has_energy:
            return np.ones(len(ev), bool)
        m = (ev.e_lo >= self.emin) & (ev.e_hi <= self.emax)
        if self.exclude is not None:
            m &= ~((ev.e_lo >= self.exclude[0]) & (ev.e_hi <= self.exclude[1]))
        return m

    @property
    def center(self) -> float:
        return float(np.sqrt(self.emin * self.emax)) if self.emin > 0 else 0.5 * (self.emin + self.emax)

    @property
    def label(self) -> str:
        if self.name:
            return self.name
        s = f"{fmt_energy(self.emin)}-{fmt_energy(self.emax)}"
        if self.exclude is not None:
            s += f" excl.{fmt_energy(self.exclude[0])}-{fmt_energy(self.exclude[1])}"
        return s


def fmt_energy(e_kev: float) -> str:
    if e_kev >= 1e6:
        return f"{e_kev/1e6:g}GeV"
    if e_kev >= 1e3:
        return f"{e_kev/1e3:g}MeV"
    return f"{e_kev:g}keV"


_BAND_RE = re.compile(r"^\s*([0-9.eE+-]+)\s*[-:,]\s*([0-9.eE+-]+)\s*([a-zA-Z]*)\s*$")


def parse_band(text: str, default_unit="keV") -> Band:
    """'0.3-2', '0.3-2keV', '100-1000MeV', '1:10GeV' -> Band in keV."""
    m = _BAND_RE.match(text)
    if not m:
        raise ValueError(f"Invalid band: {text!r} (use e.g. 0.5-2keV)")
    unit = (m.group(3) or default_unit).lower()
    if unit not in UNIT_TO_KEV:
        raise ValueError(f"Unknown unit in {text!r}")
    f = UNIT_TO_KEV[unit]
    a, b = float(m.group(1)) * f, float(m.group(2)) * f
    if b <= a:
        raise ValueError(f"Band with emax <= emin: {text!r}")
    return Band(a, b)
