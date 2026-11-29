"""
ventilation.py — Ventilatory burden (VB).

Ventilatory burden quantifies the amount of reduced airflow across the night,
independent of desaturation or arousal. Defined and validated by Parekh, Ayappa,
Rapoport and colleagues (*Ventilatory Burden as a Measure of Obstructive Sleep
Apnea Severity Is Predictive of Cardiovascular and All-Cause Mortality*, Am J
Respir Crit Care Med 2023;208(11):1216, doi 10.1164/rccm.202301-0109OC):

    VB = the proportion of overnight breaths with < 50% of the normalized
         (eupneic) breathing amplitude — i.e. the percentage of "small breaths".

**This implementation is not the published algorithm**, and the difference
matters for the reference value:

  ============================  ==============================  ===========================
                                Parekh 2023                     this library
  ============================  ==============================  ===========================
  breath amplitude              mean flow in the middle third   peak of the normalized
                                of inspiration; apneas imputed  Hilbert envelope within
                                as zero-amplitude breaths       the breath
  eupneic reference             moving average of the 10 most   adaptive ~95th-percentile
                                recent prior breaths that are   baseline of
                                < 150% of the previous average  ``_compute_flow_norm``
                                and not flow-limited
  which breaths                 all overnight breaths           breaths in sleep (when a
                                                                hypnogram is given)
  ============================  ==============================  ===========================

The paper reports a healthy 95th percentile of 25.2–26.7% and a night-to-night
ICC of 0.89 **for its own definition**. ``VB_NORMATIVE_MAX`` (25%) is that
number; it has not been shown to apply to the value computed here
(``VB_NORMATIVE_MAX_APPLIES`` is False). A report should print the value with
its method (``VB_METHOD``) and without the 25% reference until the two have
been compared on the same recordings.

Why the per-breath *peak* and not a time-fraction over the envelope: the
smoothed envelope dips between breaths even during normal breathing, so a raw
time-fraction over-counts heavily.

(Up to 29-11-2026 this docstring attributed the measure to another group. The
attribution above was checked against the publication.)
"""
from __future__ import annotations

import numpy as np

VB_NORMATIVE_MAX = 25.0   # healthy 95th percentile for the PUBLISHED definition (Parekh 2023)
VB_NORMATIVE_MAX_APPLIES = False   # not shown to apply to this implementation
VB_METHOD = "envelope_peak_lt50pct"


def compute_ventilatory_burden(flow_norm: np.ndarray | None,
                               sf_flow: float,
                               breaths: list | None,
                               hypno: list | None = None,
                               threshold: float = 0.5) -> float | None:
    """Ventilatory burden: percentage of (sleep) breaths whose peak airflow amplitude
    is below ``threshold`` of the eupneic baseline.

    Parameters
    ----------
    flow_norm : normalized flow envelope where 1.0 = eupneic baseline
                (as produced by the pipeline's ``_compute_flow_norm``).
    sf_flow   : sampling frequency of ``flow_norm`` (Hz).
    breaths   : detected breaths (each with ``onset_s`` / ``duration_s``), e.g.
                ``output["respiratory"]["_breaths"]``.
    hypno     : per-epoch sleep stages; when given, only breaths starting in a sleep
                epoch (N1/N2/N3/R) are counted. If None, all breaths are used.
    threshold : "small breath" cut-off as a fraction of the eupneic amplitude
                (default 0.5 = <50%, per the AJRCCM 2023 definition).

    Returns
    -------
    float | None : ventilatory burden in **percent (0–100)**, or None if it cannot be
                   computed. Method ``VB_METHOD``; the published 25% reference
                   is not established for this method (see module docstring).
    """
    if flow_norm is None or len(flow_norm) == 0 or not breaths:
        return None
    fn = np.asarray(flow_norm, dtype=float)
    n = len(fn)
    sleep_eps = None
    if hypno:
        from .constants import EPOCH_LEN_S
        sleep_eps = {i for i, s in enumerate(hypno) if s in ("N1", "N2", "N3", "R")}
        epoch_len = EPOCH_LEN_S
    peaks = []
    for b in breaths:
        onset = b.get("onset_s")
        if onset is None:
            continue
        if sleep_eps is not None and int(onset // epoch_len) not in sleep_eps:
            continue
        o = max(0, int(onset * sf_flow))
        e = int((onset + (b.get("duration_s") or 0.0)) * sf_flow)
        e = min(n, e if e > o else o + 1)
        if e <= o:
            continue
        seg = fn[o:e]
        seg = seg[~np.isnan(seg)]
        if len(seg) == 0:
            continue
        peaks.append(float(np.max(seg)))            # breath peak amplitude / eupneic baseline
    if not peaks:
        return None
    return round(float(np.mean(np.asarray(peaks) < threshold)) * 100.0, 1)
