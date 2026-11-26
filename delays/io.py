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

from .gti import intersect_gti, normalize_gti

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
    # 3) PI/PHA with linear calibration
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


def read_event_file(path, energy_column=None, pi_gain=None, pi_offset=None,
                    region=None, region_xy=None, min_dt=None):
    """Read a FITS event file. Returns a dict with MET times and metadata."""
    with fits.open(path, memmap=True) as hdul:
        ev = _find_events_hdu(hdul)
        telescope = str(_hdr_get(hdul, "TELESCOP", "") or "").strip()
        instrument = str(_hdr_get(hdul, "INSTRUME", "") or "").strip()
        if not telescope and "IBIS" in str(_hdr_get(hdul, "EXTNAME", "")).upper():
            telescope = "INTEGRAL"
        tcol = None
        for c in TIME_COLUMNS:
            tcol = _col(ev, c)
            if tcol:
                break
        t = np.asarray(ev.data[tcol], dtype=float)
        e_lo, e_hi = _energy_keV(hdul, ev, telescope, instrument,
                                 energy_column, pi_gain, pi_offset)
        has_energy = e_lo is not None
        if not has_energy:
            e_lo = e_hi = np.full(t.size, np.nan)

        mask = np.isfinite(t)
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

        ccd_name = _col(ev, "CCDNR")
        ccd = np.asarray(ev.data[ccd_name])[mask] if ccd_name else None
        gti = _read_gti(hdul, ccd, ccd_name)

        timedel = float(ev.header.get("TIMEDEL", _hdr_get(hdul, "TIMEDEL", 0.0)) or 0.0)
        trig = _hdr_get(hdul, "TRIGTIME")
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
            instrument=instrument, timedel=timedel,
            trigger=float(trig) if trig is not None else None,
            tstart=float(_hdr_get(hdul, "TSTART", np.nan) or np.nan),
            has_energy=has_energy, file=os.path.abspath(path),
        )
    order = np.argsort(out["time"], kind="stable")
    for k in ("time", "e_lo", "e_hi"):
        out[k] = out[k][order]
    if min_dt:
        # "dead time"-like filter from the original script (HXMT/HERMES)
        keep = np.ones(out["time"].size, bool)
        keep[1:] = np.diff(out["time"]) > min_dt
        for k in ("time", "e_lo", "e_hi"):
            out[k] = out[k][keep]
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


def load_events(paths: Sequence[str], t0="auto", ref_mjd=None, **kw) -> EventList:
    """
    Load and merge one or more files (e.g. several NaI detectors).

    t0 : "auto" (TRIGTIME if present, otherwise start of the first GTI),
         "trigger", "tstart" or a number (MET in the time system of the first file).
    ref_mjd : MJDREF of the reference system (to align files from different
         missions). If None, the one of the first file is used.
    """
    raw = []
    for p in paths:
        if p.lower().endswith((".txt", ".dat", ".csv")):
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

    if isinstance(t0, (int, float, np.floating)):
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


def find_trigger(paths_a, paths_b=()):
    """TRIGTIME from any file (A or B), expressed in the time system of the first file of A."""
    def info(p):
        if p.lower().endswith((".txt", ".dat", ".csv")):
            return None, 0.0
        with fits.open(p) as h:
            trig = _hdr_get(h, "TRIGTIME")
            return (float(trig) if trig is not None else None), _mjdref(h)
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
