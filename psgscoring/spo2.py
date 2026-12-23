"""
psgscoring.spo2
===============
SpO2 analysis: ODI, time-below thresholds, desaturation detection,
and per-event desaturation coupling (AASM Rule 1A / Uddin 2021).

Dependencies: numpy, scipy, psgscoring.constants, psgscoring.utils
"""

from __future__ import annotations
import logging
import traceback

import numpy as np
from scipy.ndimage import label, maximum_filter1d

from .indices import per_hour
from .utils import (
    build_sleep_mask, epoch_bounds, fmt_time, hypno_to_numeric, is_nrem, is_rem, safe_r,
)

logger = logging.getLogger("psgscoring.spo2")

#: Noemer van ODI en T90/T80/T70 in `analyze_spo2`. "artifact_free_sleep" =
#: dezelfde noemer als de AHI (artefact-epochs eruit, percentages over
#: geldige samples); "sleep" = alle slaapsamples, incl. artefact-epochs en
#: uitval (gedrag tot 11-10-2026, gepind op de bevroren profielen).
SPO2_INDEX_DENOMINATORS = ("artifact_free_sleep", "sleep")


def nadir_time_axis_from_profile(profile: dict | None) -> bool:
    """Profielvlag `spo2_nadir_time_axis` uit de legacy-dict (default aan)."""
    return bool((profile or {}).get("SPO2_NADIR_TIME_AXIS", True))


def index_denominator_from_profile(profile: dict | None) -> str:
    """Profielvlag `spo2_index_denominator` uit de legacy-dict."""
    mode = str((profile or {}).get("SPO2_INDEX_DENOMINATOR", "artifact_free_sleep"))
    if mode not in SPO2_INDEX_DENOMINATORS:
        raise ValueError(
            f"SPO2_INDEX_DENOMINATOR={mode!r}; verwacht een van {SPO2_INDEX_DENOMINATORS}")
    return mode


# ---------------------------------------------------------------------------
# Per-event SpO2 coupling
# ---------------------------------------------------------------------------

def mask_dropout_margin(spo2_data, sf: float, margin_s: float | None):
    """Kopie van de SpO2 met elke uitval (niet-eindig of buiten 50-100 %)
    plus ``margin_s`` seconden ervoor en erna op NaN.

    Zie profielveld `spo2_dropout_margin_s`. Zonder marge of zonder uitval
    komt de reeks ongewijzigd terug.
    """
    if spo2_data is None or not margin_s or not sf:
        return spo2_data
    x = np.asarray(spo2_data, dtype=float)
    bad = ~np.isfinite(x) | (x < 50) | (x > 100)
    if not bad.any():
        return spo2_data
    k = int(round(float(margin_s) * float(sf)))
    if k > 0:
        from scipy.ndimage import binary_dilation
        bad = binary_dilation(bad, structure=np.ones(2 * k + 1, dtype=bool))
    uit = x.copy()
    uit[bad] = np.nan
    return uit


def get_desaturation(
    spo2_data: np.ndarray | None,
    onset_s: float,
    dur_s: float,
    sf_spo2: float,
    global_spo2_baseline: float | None = None,
    post_win_s: float = 45,
    early_nadir_min_drop_pct: float = 5.0,
    global_baseline_min_local_pct: float | None = None,
    nadir_time_axis: bool = True,
    global_baseline_min_local_drop_pct: float | None = None,
) -> tuple[float | None, float | None]:
    """
    Compute SpO2 desaturation associated with a respiratory event.

    Operationalisation (the AASM fixes the 3 % / 4 % drop, not the baseline or
    the search window; those are this library's choices):
    - Baseline = 90th percentile of 120 s pre-event window
    - Nadir search window = event onset → post_win_s after event end
    - Nadir must occur ≥ 3 s after event onset (circulatory delay)
    - Desaturation = baseline − nadir ≥ 3% (recommended) or ≥ 4% (1B optional)

    For severe OSAS the pre-event window may already be desaturated; the
    *global_spo2_baseline* (95th percentile of all sleep SpO2) is used
    when it exceeds the local baseline.

    NOTE (v0.4.4 review): for chronic-desaturator patients (COPD, OHS)
    whose true baseline is genuinely below the cohort 95th percentile,
    the global override may artificially inflate the baseline and
    under-count events. To opt into the chronic-baseline-aware behaviour,
    set ``global_baseline_min_local_pct`` to a value (e.g. 88) so the
    override only fires when the local baseline is implausibly low.
    Default is None (always-override = paper v31 behaviour).

    Parameters
    ----------
    early_nadir_min_drop_pct : float
        Reject nadirs occurring < 3 s after onset unless the drop is at
        least this many percent (default 5.0, paper v31 behaviour).
        Lower this to 3.0 to align with the AASM ≥3% criterion and
        retain genuine fast responders.
    global_baseline_min_local_pct : float | None
        If not None, only fall back to the global baseline when the local
        pre-event baseline is below this value. Default None preserves
        v0.4.3 / paper-v31 behaviour (always override when global > local).
    global_baseline_min_local_drop_pct : float | None
        If not None, the global baseline only overrides the local one when
        the drop against the LOCAL baseline (local P90 minus nadir) is at
        least this many percent. A low plateau without a dip then measures
        against its own level. Default None = always override (unchanged).
    nadir_time_axis : bool
        Meet de "nadir < 3 s na onset"-regel in TIJD. Tot 11-10-2026 werd het
        segment eerst op 50-100 % gefilterd en pas daarna geïndexeerd, dus
        een sensoruitval van 10 s aan het begin van het event schoof de
        nadir-index 10 posities naar voren en een echte 4 %-desaturatie met
        nadir op 11 s werd als "te vroeg" afgewezen. ``False`` reproduceert
        dat (profielvlag `spo2_nadir_time_axis`, bevroren profielen). Zonder
        ongeldige samples zijn beide paden byte-identiek.

    Returns
    -------
    (desaturation_pct, min_spo2)  – both None if no valid SpO2 data.
    """
    if spo2_data is None:
        return None, None
    try:
        POST_WIN_S = post_win_s  # v0.8.15: configurable via scoring profile
        s_start = max(0, int(onset_s * sf_spo2))
        s_end   = min(len(spo2_data),
                      int((onset_s + dur_s + POST_WIN_S) * sf_spo2))
        seg_raw = spo2_data[s_start:s_end]
        valid   = (seg_raw >= 50) & (seg_raw <= 100)
        seg     = seg_raw[valid]
        if len(seg) < 3:
            return None, None

        pre_s   = max(0, int((onset_s - 120) * sf_spo2))
        pre_seg = spo2_data[pre_s:s_start]
        pre_seg = pre_seg[(pre_seg >= 50) & (pre_seg <= 100)]
        spo2_bl = (
            float(np.percentile(pre_seg, 90)) if len(pre_seg) > 3
            else float(np.percentile(seg, 90))
        )
        # Default behaviour (paper v31): always override local baseline
        # with the global 95th-percentile baseline when global is higher.
        # Opt-in chronic-baseline-aware behaviour: pass
        # global_baseline_min_local_pct (e.g. 88) to gate the override
        # so it only fires when the local baseline is implausibly low.
        min_spo2  = float(np.min(seg))
        if global_spo2_baseline is not None and global_spo2_baseline > spo2_bl:
            # Tussenvorm (22-12-2026): de globale basislijn mag alleen overnemen
            # wanneer de SpO2 ook tegen de LOKALE basislijn daalt. Op een laag
            # plateau zonder dip is "globaal min plateau" geen desaturatie.
            dip_ok = (global_baseline_min_local_drop_pct is None
                      or spo2_bl - min_spo2 >= global_baseline_min_local_drop_pct)
            if dip_ok and (global_baseline_min_local_pct is None
                           or spo2_bl < global_baseline_min_local_pct):
                spo2_bl = global_spo2_baseline

        desat     = spo2_bl - min_spo2
        if nadir_time_axis:
            # Index op de ONGEFILTERDE tijd-as: ongeldige samples tellen als
            # verstreken tijd, niet als verdwenen tijd.
            nadir_idx = int(np.flatnonzero(valid)[np.argmin(seg)])
        else:
            nadir_idx = int(np.argmin(seg))

        # Reject very early nadirs (< 3 s after onset) only if the drop is
        # below `early_nadir_min_drop_pct` (default 5 %); genuine fast
        # responders with a larger drop are kept.
        if nadir_idx < int(3 * sf_spo2) and desat < early_nadir_min_drop_pct:
            return None, safe_r(min_spo2)

        return safe_r(desat), safe_r(min_spo2)
    except Exception:
        return None, None


# ---------------------------------------------------------------------------
# Hypoxic burden  (Azarbarzin et al., Eur Heart J 2019; AJRCCM 2023)
#
# SIGNAALTOETS. Een burden op een onbruikbare oximeter is geen meting, en een
# getal dat als meting leest terwijl het een artefact is, is in een klinisch
# rapport erger dan een ontbrekende waarde. Tot 0.40.0 hield een vast plafond
# van 150 %·min/u zulke getallen tegen (aanleiding: een gelijkspanning-
# gekoppelde, ruizige SAO2 gaf op 26-08-2026 een burden van 243). Op 307
# diagnostische PSG's van de eigen kliniek (29/30-11-2026) verborg dat plafond
# het getal bij 34 van de 101 nachten met AHI >= 30; bij 31 van die 34 was
# hoogstens 10 % van de slaaptijd onbruikbaar, en het getal veranderde niet
# toen de verdachte seconden (uitval én sprongen) werden weggelaten
# (verhouding 0,91 tot 1,04).
# Omgekeerd liet het plafond negen nachten door met meer dan 10 % onbruikbaar
# signaal. Het toetste de grootte van het getal, niet het signaal.
#
# De regel toetst nu het signaal zelf: het aandeel van de slaaptijd waarin de
# SpO2 (op 1 Hz) buiten 50-100 % ligt of ontbreekt, met 5 s marge vóór en 6 s
# na elke uitval (de achterrand is het eerste goede sample). Boven 10 % rapporteren we de REDEN in plaats van het
# getal. De grens is op hetzelfde cohort gekozen (12 van 306 nachten erboven)
# en niet op andere data bevestigd; de casus van 26-08 is er niet opnieuw op
# getoetst.
#
# GEEN sprongtoets. De meting telde ook sprongen van meer dan 4 procentpunt
# per seconde, maar die veranderden geen enkele beslissing (dezelfde 12
# nachten met en zonder), en een oximeter die zijn waarde om de paar seconden
# ververst geeft bij een snelle resaturatie echte stappen van die grootte. Ruis
# die binnen 50-100 % blijft ziet deze toets dus niet.
# Zie docs/hypoxic_burden_signaaltoets_20261130.md.
HYPOXIC_BURDEN_MAX_BAD_FRACTION = 0.10
SPO2_BAD_MARGIN_S = 5


def spo2_bad_signal_fraction(spo2_data, sf_spo2, hypno) -> float | None:
    """Aandeel van de slaaptijd met een onbruikbare SpO2 (0-1).

    Onbruikbaar is een seconde waarin de mediaan buiten 50-100 % ligt of
    ontbreekt, of die binnen ``SPO2_BAD_MARGIN_S`` van de rand van een uitval
    ligt. Alles op 1 Hz, zodat het aandeel niet van de bemonstering van het
    bestand afhangt. Stappen binnen het bereik tellen niet mee.

    ``None`` zonder signaal, zonder geldige bemonstering of zonder slaap.
    """
    if spo2_data is None or sf_spo2 is None or sf_spo2 <= 0:
        return None
    x = np.asarray(spo2_data, dtype=float)
    if x.size == 0:
        return None
    sf = float(sf_spo2)
    if abs(sf - 1.0) < 1e-9:
        x1 = x
    elif sf > 1.0:
        n1 = int(len(x) / sf)
        if n1 == 0:
            return None
        if abs(sf - round(sf)) < 1e-9:
            k = int(round(sf))
            blok = x[:n1 * k].reshape(n1, k)
        else:
            idx = (np.arange(n1)[:, None] * sf
                   + np.arange(int(sf))[None, :]).astype(int)
            blok = x[np.minimum(idx, len(x) - 1)]
        leeg = np.all(np.isnan(blok), axis=1)
        x1 = np.full(n1, np.nan)
        if not leeg.all():
            x1[~leeg] = np.nanmedian(blok[~leeg], axis=1)
    else:
        # Trager dan 1 Hz: elke seconde krijgt de waarde van het sample dat op
        # dat ogenblik geldt (ook als 1/sf geen geheel getal is).
        n1 = int(len(x) / sf)
        x1 = x[np.minimum((np.arange(n1) * sf).astype(int), len(x) - 1)]
    slaap = build_sleep_mask(hypno, 1.0, len(x1)) if hypno is not None else (
        np.ones(len(x1), dtype=bool))
    n_slaap = int(np.sum(slaap))
    if n_slaap == 0:
        return None
    with np.errstate(invalid="ignore"):
        oor = np.isnan(x1) | (x1 < 50) | (x1 > 100)
    vorige_oor = np.concatenate(([oor[0]], oor[:-1]))
    slecht = oor.copy()
    kern = np.flatnonzero(oor != vorige_oor)
    if len(kern):
        m = SPO2_BAD_MARGIN_S
        merk = np.zeros(len(x1) + 1, dtype=int)
        np.add.at(merk, np.maximum(kern - m, 0), 1)
        np.add.at(merk, np.minimum(kern + m + 1, len(x1)), -1)
        slecht |= np.cumsum(merk[:-1]) > 0
    return float(np.sum(slecht & slaap) / n_slaap)


def _apply_signal_gate(result: dict, burden, spo2_data, sf_spo2, hypno) -> None:
    """Zet het getal of de reden in ``result`` volgens de signaaltoets."""
    try:
        frac = spo2_bad_signal_fraction(spo2_data, sf_spo2, hypno)
    except Exception as e:  # noqa: BLE001 — de toets mag de maat niet breken
        logger.warning("[spo2] signaaltoets mislukt, burden zonder toets: %s", e)
        frac = None
    result["spo2_bad_fraction"] = safe_r(frac, 4) if frac is not None else None
    if (burden is not None and frac is not None
            and frac > HYPOXIC_BURDEN_MAX_BAD_FRACTION):
        # Het getal blijft beschikbaar voor wie het wil narekenen, maar de
        # hoofdwaarde wordt None: een rapport dat een getal toont, nodigt uit
        # tot een klinische conclusie over een oximeter die niet meewerkte.
        result["hypoxic_burden"] = None
        result["hypoxic_burden_raw"] = burden
        result["hypoxic_burden_unreliable"] = (
            f"{frac * 100:.1f} % van de slaaptijd heeft geen bruikbare SpO2 "
            f"(buiten bereik of ontbrekend; grens "
            f"{HYPOXIC_BURDEN_MAX_BAD_FRACTION * 100:.0f} %) — de burden van "
            f"{burden:.0f} %·min/u is op dit signaal niet betrouwbaar")
        logger.warning("[spo2] hypoxic burden %.0f niet gerapporteerd: %.0f %% "
                       "van de slaaptijd zonder bruikbare SpO2",
                       burden, frac * 100)
    else:
        result["hypoxic_burden"] = burden
# ---------------------------------------------------------------------------

def _ensemble_search_window(
    spo2: np.ndarray,
    sf_spo2: float,
    resp_events: list,
    pre_s: float = 60.0,
    post_s: float = 60.0,
    window_method: str = "flanking",
) -> tuple:
    """
    Compute a subject-specific search window from the ensemble average
    of time-aligned SpO2 curves (Azarbarzin et al. 2019, Fig. 1).

    All SpO2 segments are synchronised at event termination ("time zero")
    and averaged.  The two peaks flanking the nadir of the ensemble curve
    define the search window: left peak → right peak.

    Returns
    -------
    (left_offset_s, right_offset_s, ensemble_curve, time_axis)
        Offsets are in seconds relative to event termination (negative =
        before termination).  Returns (None, None, None, None) if fewer
        than 3 events are available.
    """
    n_spo2 = len(spo2)
    pre_samp = int(pre_s * sf_spo2)
    post_samp = int(post_s * sf_spo2)
    total_samp = pre_samp + post_samp

    segments = []
    for ev in resp_events:
        onset_s = float(ev.get("onset_s", 0))
        dur_s = float(ev.get("duration_s", 0))
        if dur_s <= 0:
            continue
        # time zero = event termination
        t0 = int((onset_s + dur_s) * sf_spo2)
        seg_start = t0 - pre_samp
        seg_end = t0 + post_samp
        if seg_start < 0 or seg_end > n_spo2:
            continue
        seg = spo2[seg_start:seg_end].copy()
        # skip if >50% NaN
        if np.sum(np.isnan(seg)) > 0.5 * len(seg):
            continue
        # interpolate NaNs for averaging
        nans = np.isnan(seg)
        if np.any(nans) and not np.all(nans):
            seg[nans] = np.interp(
                np.flatnonzero(nans), np.flatnonzero(~nans), seg[~nans]
            )
        segments.append(seg)

    if len(segments) < 3:
        return None, None, None, None

    ensemble = np.nanmean(np.array(segments), axis=0)
    time_axis = np.arange(total_samp) / sf_spo2 - pre_s  # relative to t0

    # Smooth lightly (3s moving average) to suppress noise
    win = max(1, int(3 * sf_spo2))
    if win > 1 and len(ensemble) > win:
        kernel = np.ones(win) / win
        ensemble_sm = np.convolve(ensemble, kernel, mode="same")
    else:
        ensemble_sm = ensemble

    # Find nadir of ensemble
    nadir_idx = int(np.nanargmin(ensemble_sm))

    if window_method == "flanking":
        # De EERSTE piek links en rechts van het dal (geen hogere waarde binnen
        # de volgende 5 s), in plaats van het globale maximum hieronder. Bij
        # dicht op elkaar volgende events bevat +/-60 s meerdere cycli; het
        # globale maximum ligt dan een cyclus verder of aan de rand van het
        # segment (gemeten 29-11-2026: op 4 van 5 PSG-IPA-opnames en 8 van 12
        # MESA-nachten een rand op -60 of +60 s, vijf keer een venster dat
        # vóór het eventeinde ophoudt).
        # Het dal wordt gezocht waar een desaturatie na een event hoort te
        # liggen: ná het eventeinde, tot het einde van het segment (bij trage
        # circulatie ligt het dal 40 tot 50 s na het einde).
        # Eigen afvlakking met randopvulling. De afvlakking hierboven
        # (np.convolve, mode="same") vult de randen met nullen aan: de eerste
        # en laatste samples van de kromme komen daardoor kunstmatig laag uit
        # en het "dal" van het globale pad ligt altijd op een rand van het
        # segment. Dat is de oorzaak van de randvensters; het globale pad
        # blijft zoals het was, alleen om eerdere metingen na te spelen.
        if win > 1 and len(ensemble) > win:
            _pad = np.pad(ensemble, win, mode="edge")
            ensemble_sm = np.convolve(_pad, kernel, mode="same")[win:-win]
        z0 = int(np.searchsorted(time_axis, 0.0))
        z1 = len(time_axis)
        if z1 > z0 + 1:
            # Het EERSTE dal na het eventeinde dat er toe doet: een lokaal
            # minimum (laagste punt binnen +/-5 s) dat minstens half zo diep
            # is als het diepste punt van het segment na het einde. Niet het
            # diepste zonder meer: op nachten met weinig events bevat de
            # kromme ook de daling van een volgend event (gemeten: vensters
            # die pas 33 tot 40 s na het einde begonnen).
            na = ensemble_sm[z0:z1]
            r0 = max(0, z0 - int(10 * sf_spo2))
            ref = float(np.nanmax(ensemble_sm[r0:z0 + int(5 * sf_spo2) + 1]))
            diepst = ref - float(np.nanmin(na))
            if diepst < 0.5:
                # Geen desaturatie in de gemiddelde kromme (ruis op een vlakke
                # saturatie): er is geen dal om een venster rond te leggen.
                return -30.0, 30.0, ensemble, time_axis
            half = max(1, int(5 * sf_spo2))
            nadir_idx = z0 + int(np.nanargmin(na))
            if diepst > 0:
                for i in range(len(na)):
                    lo, hi = max(0, i - half), min(len(na), i + half + 1)
                    if (na[i] <= np.nanmin(na[lo:hi]) + 1e-9
                            and ref - na[i] >= 0.5 * diepst):
                        nadir_idx = z0 + i
                        break
        vooruit = max(1, int(5.0 * sf_spo2))
        li = _flanking_peak(ensemble_sm, nadir_idx, -1, vooruit)
        ri = _flanking_peak(ensemble_sm, nadir_idx, +1, vooruit)
        left_offset_s = time_axis[li]
        right_offset_s = time_axis[min(ri, len(time_axis) - 1)]
        if (right_offset_s - left_offset_s) < 5:
            # Ontaard venster: de aanroeper herkent de terugval aan -30/+30
            # en meldt haar als window_source = "fallback".
            left_offset_s, right_offset_s = -30.0, 30.0
        return left_offset_s, right_offset_s, ensemble, time_axis

    # Left peak: max of ensemble before nadir.
    #
    # Azarbarzin defines the window as "the interval between the pre-event and
    # post-event maximum oxygen saturation values", so the left edge belongs
    # BEFORE event termination. On recordings with densely clustered events the
    # +/-60 s ensemble span holds more than one event cycle, the nadir lands in
    # a later cycle, and the maximum before it can sit well AFTER termination:
    # measured [+29.4, +60.0] s on mesa-sleep-1374. The window then no longer
    # brackets the event it belongs to. Restrict the left peak to t <= 0 when
    # the unrestricted search lands after termination.
    left_region = ensemble_sm[:nadir_idx] if nadir_idx > 0 else ensemble_sm[:1]
    left_peak_idx = int(np.nanargmax(left_region))
    if time_axis[left_peak_idx] > 0.0:
        pre_end = int(np.searchsorted(time_axis, 0.0))
        if pre_end > 1:
            left_peak_idx = int(np.nanargmax(ensemble_sm[:pre_end]))

    # Right peak: max of ensemble after nadir
    right_region = ensemble_sm[nadir_idx:] if nadir_idx < len(ensemble_sm) else ensemble_sm[-1:]
    right_peak_idx = nadir_idx + int(np.nanargmax(right_region))

    # Convert to seconds relative to event termination
    left_offset_s = time_axis[left_peak_idx]
    right_offset_s = time_axis[min(right_peak_idx, len(time_axis) - 1)]

    # Sanity: left must be before right, window must be reasonable
    if left_offset_s >= right_offset_s or (right_offset_s - left_offset_s) < 5:
        # Fallback: -30s to +30s around termination
        left_offset_s = -30.0
        right_offset_s = 30.0

    return left_offset_s, right_offset_s, ensemble, time_axis


def compute_hypoxic_burden(
    spo2_data: np.ndarray,
    sf_spo2: float,
    resp_events: list,
    hypno: list,
    recovery_margin_pct: float = 1.0,
    max_recovery_s: float = 120.0,
    baseline_method: str = "percentile",
    local_baseline_only: bool = False,
    cap_at_next_event: bool = False,
    window_method: str = "flanking",
) -> dict:
    """
    Compute the hypoxic burden: total area of SpO2 desaturation
    associated with respiratory events, normalised per hour of sleep.

    Parameters
    ----------
    spo2_data : array
        Raw SpO2 signal.
    sf_spo2 : float
        Sampling frequency of the SpO2 signal (Hz).
    resp_events : list[dict]
        Respiratory events from detect_respiratory_events(), each with
        'onset_s', 'duration_s', 'desaturation_pct'.
    hypno : list
        Epoch-level sleep staging.
    recovery_margin_pct : float
        SpO2 must recover to baseline - margin to end integration (default 1%).
    max_recovery_s : float
        Maximum seconds after event end to search for recovery (default 120 s).
    baseline_method : str
        Method for computing the per-event SpO2 baseline:

        - ``"percentile"`` (default): 90th percentile of 120 s pre-event
          window with global 95th-percentile fallback.  Simple, robust,
          validated by He et al. (2023) as comparable to ensemble method.

        - ``"ensemble"``: Subject-specific search window derived from the
          ensemble average of all time-aligned SpO2 curves.  The baseline
          is taken from the first seconds of that window.  **Not the
          published definition** -- see ``"azarbarzin"``.

        - ``"azarbarzin"`` (v0.23.0): the published definition. The
          pre-event baseline is the **maximum SpO2 in the 100 s before the
          END of the event**; the area is integrated over the
          ensemble-derived search window. See
          docs/hypoxic_burden_bevinding.md for how the other two paths
          deviate and by how much.

    window_method : str
        Only for ``"ensemble"`` / ``"azarbarzin"``. ``"flanking"`` (default
        since 29-11-2026): the window runs between the FIRST peaks on either
        side of the first relevant nadir after event termination; a
        degenerate window falls back to -30/+30 s and is reported as
        ``window_source`` = "fallback". ``"global"`` (the default until then,
        kept to replay earlier measurements): global maxima of the +/-60 s
        ensemble curve around its nadir. That path has a defect: the
        smoothing zero-pads the edges, so the nadir always lands on an edge
        of the segment and the window runs to +/-60 s or falls back to
        +/-30 s. See ``_ensemble_search_window`` and
        docs/voorbij_de_ahi_20261129.md.

    Returns
    -------
    dict with keys:
        hypoxic_burden       – total burden in %·min / h of sleep
        total_area_pct_s     – summed area in %·seconds (before normalisation)
        n_events_with_burden – number of events contributing
        mean_event_burden    – average burden per event (%·s)
        unit                 – '%·min/h'
        baseline_method      – which method was actually used
        ensemble_window_s    – (ensemble only) [left, right] offsets in s

    References
    ----------
    Azarbarzin A, et al. The hypoxic burden of sleep apnoea predicts
    cardiovascular disease-related mortality. Eur Heart J. 2019;40(14):
    1149-1157.

    He S, Cistulli PA, de Chazal P. Comparison of oximetry event
    desaturation transient area-based methods. IEEE EMBC 2024.
    """
    result = {
        "hypoxic_burden": None,
        "total_area_pct_s": 0.0,
        "n_events_with_burden": 0,
        "mean_event_burden": 0.0,
        "unit": "%·min/h",
        "baseline_method": baseline_method,
    }

    if (baseline_method in ("ensemble", "azarbarzin")
            and window_method not in ("global", "flanking")):
        raise ValueError(f"window_method moet 'global' of 'flanking' zijn, "
                         f"niet {window_method!r}")
    if spo2_data is None or len(resp_events) == 0 or sf_spo2 <= 0:
        return result

    try:
        spo2 = spo2_data.astype(float)
        spo2[(spo2 < 50) | (spo2 > 100)] = np.nan
        n_spo2 = len(spo2)

        # Total sleep time
        sleep_mask = build_sleep_mask(hypno, sf_spo2, n_spo2)
        # Total sleep time — require both in-sleep AND valid SpO2 so numerator
        # (per-event integration already drops NaN) and denominator span the
        # same time set; sensor dropouts during sleep would otherwise inflate the
        # denominator and deflate HB. Matches de Chazal calcHB.m (HourSleep). #2
        tst_h = float(np.sum(sleep_mask & ~np.isnan(spo2))) / sf_spo2 / 3600
        if tst_h < 0.1:
            return result

        # Global baseline (95th pct of sleep SpO2)
        spo2_sleep = spo2[sleep_mask]
        spo2_sleep = spo2_sleep[~np.isnan(spo2_sleep)]
        if len(spo2_sleep) < 10:
            return result
        global_bl = float(np.percentile(spo2_sleep, 95))

        # ── Ensemble method: compute search window ────────────────
        use_ensemble = baseline_method in ("ensemble", "azarbarzin")
        spec_baseline = (baseline_method == "azarbarzin")
        ens_left_s, ens_right_s = None, None
        if use_ensemble:
            ens_left_s, ens_right_s, _, _ = _ensemble_search_window(
                spo2, sf_spo2, resp_events,
                pre_s=60.0, post_s=60.0, window_method=window_method,
            )
            if ens_left_s is None:
                # Not enough events for ensemble → fall back to percentile
                use_ensemble = False
                result["baseline_method"] = "percentile (ensemble fallback)"
            else:
                result["window_method"] = window_method
                if window_method == "flanking":
                    result["window_source"] = (
                        "fallback" if (ens_left_s, ens_right_s) == (-30.0, 30.0)
                        else "ensemble")
                result["ensemble_window_s"] = [
                    safe_r(ens_left_s, 1), safe_r(ens_right_s, 1)
                ]

        total_area = 0.0
        n_burden = 0

        # v0.23.0: grens per event, om dubbeltelling te voorkomen. De
        # herstelzoektocht loopt tot 120 s na het eventeinde als de saturatie
        # niet terugkeert; bij geclusterde events overlappen die vensters en
        # telt dezelfde hypoxemie meermaals mee. Wat na de ONSET van het
        # volgende event gebeurt, hoort per definitie bij dat event.
        _ordered = sorted(
            resp_events,
            key=lambda e: float(e.get("onset_s", 0)),
        )
        _next_onset = {}
        if cap_at_next_event:
            for _i, _e in enumerate(_ordered):
                _key = (float(_e.get("onset_s", 0)), float(_e.get("duration_s", 0)))
                _next_onset[_key] = (
                    float(_ordered[_i + 1].get("onset_s", 0))
                    if _i + 1 < len(_ordered) else None
                )

        _trapz = getattr(np, "trapezoid", getattr(np, "trapz", None))

        for ev in resp_events:
            onset_s = float(ev.get("onset_s", 0))
            dur_s = float(ev.get("duration_s", 0))
            if dur_s <= 0:
                continue

            event_end_s = onset_s + dur_s

            if use_ensemble:
                # ── Ensemble baseline + search window ─────────────
                # Search window: [event_end + left_offset, event_end + right_offset]
                win_start_s = event_end_s + ens_left_s
                win_end_s = event_end_s + ens_right_s

                win_start_idx = max(0, int(win_start_s * sf_spo2))
                win_end_idx = min(n_spo2, int(win_end_s * sf_spo2))
                if win_start_idx >= win_end_idx:
                    continue

                seg = spo2[win_start_idx:win_end_idx].copy()
                seg_valid = ~np.isnan(seg)
                if np.sum(seg_valid) < 2:
                    continue

                if spec_baseline:
                    # Azarbarzin: "the maximum SpO2 during the 100 s prior to
                    # the END of the event is considered as the pre-event
                    # baseline oxygen saturation". Purely local, taken BEFORE
                    # termination -- not from inside the search window, which
                    # on a degenerate window lies in the desaturation itself.
                    pre_i0 = max(0, int((event_end_s - 100.0) * sf_spo2))
                    pre_i1 = max(pre_i0 + 1, int(event_end_s * sf_spo2))
                    pre = spo2[pre_i0:min(pre_i1, n_spo2)]
                    pre = pre[~np.isnan(pre)]
                    baseline = float(np.max(pre)) if len(pre) else global_bl
                else:
                    # Baseline: SpO2 at start of search window (first valid samples)
                    bl_region = seg[:max(1, int(3 * sf_spo2))]
                    bl_valid = bl_region[~np.isnan(bl_region)]
                    if len(bl_valid) > 0:
                        baseline = float(np.max(bl_valid))
                    else:
                        baseline = global_bl

                # Area: integral of (baseline - SpO2) within search window
                deficit = np.zeros(len(seg))
                deficit[seg_valid] = np.maximum(0, baseline - seg[seg_valid])
                area = float(_trapz(deficit, dx=1.0 / sf_spo2))

            else:
                # ── Percentile baseline + recovery window ─────────
                # Pre-event baseline: 90th pct of 120 s before event
                pre_start = max(0, int((onset_s - 120) * sf_spo2))
                pre_end = max(0, int(onset_s * sf_spo2))
                pre_seg = spo2[pre_start:pre_end]
                pre_seg = pre_seg[(~np.isnan(pre_seg)) & (pre_seg >= 50)]
                if len(pre_seg) > 3:
                    local_bl = float(np.percentile(pre_seg, 90))
                else:
                    local_bl = global_bl
                # Paper v31 behaviour: always use the higher of local and
                # global baseline. Het globale plafond voorkomt dat een
                # clusterend event de lokale basislijn omlaag trekt.
                #
                # Maar op een nacht met dalende saturatie meet dat events laat
                # in de nacht tegen een basislijn van vroeg in de nacht.
                # Gemeten op een trend van 94% naar 82%: burden 21,6 -> 41,2
                # zonder dat de events veranderen. Bij een VLAKKE lage
                # basislijn speelt het niet: 85% en 96% geven allebei 21,6.
                #
                # `local_baseline_only` volgt dan de lokale basislijn. Standaard
                # uit: dit verschuift een gepubliceerde grootheid.
                baseline = local_bl if local_baseline_only else max(local_bl, global_bl)

                # Integration window: event onset → recovery or max_recovery_s
                int_start = int(onset_s * sf_spo2)
                int_end_max = min(n_spo2, int((event_end_s + max_recovery_s) * sf_spo2))
                if cap_at_next_event:
                    nxt = _next_onset.get((onset_s, dur_s))
                    if nxt is not None and nxt > onset_s:
                        int_end_max = min(int_end_max, int(nxt * sf_spo2))
                if int_start >= int_end_max:
                    continue

                seg = spo2[int_start:int_end_max].copy()
                seg_valid = ~np.isnan(seg)

                # Find recovery point
                event_end_idx = int(dur_s * sf_spo2)
                recovery_idx = len(seg)
                recovery_thresh = baseline - recovery_margin_pct
                for k in range(min(event_end_idx, len(seg)), len(seg)):
                    if seg_valid[k] and seg[k] >= recovery_thresh:
                        recovery_idx = k + 1
                        break

                seg_area = seg[:recovery_idx].copy()
                valid = ~np.isnan(seg_area)
                if np.sum(valid) < 2:
                    continue

                deficit = np.zeros(len(seg_area))
                deficit[valid] = np.maximum(0, baseline - seg_area[valid])
                area = float(_trapz(deficit, dx=1.0 / sf_spo2))

            if area > 0:
                total_area += area
                n_burden += 1

        # Normalise: %·s → %·min/h
        burden_pct_min_h = (total_area / 60.0) / tst_h if tst_h > 0 else 0.0

        _burden = safe_r(burden_pct_min_h, 2)
        _apply_signal_gate(result, _burden, spo2_data, sf_spo2, hypno)
        result["total_area_pct_s"] = safe_r(total_area, 1)
        result["n_events_with_burden"] = n_burden
        result["mean_event_burden"] = (
            safe_r(total_area / n_burden, 1) if n_burden > 0 else 0.0
        )

    except Exception as e:
        result["error"] = str(e)

    return result


# ---------------------------------------------------------------------------
# Full SpO2 analysis
# ---------------------------------------------------------------------------

def analyze_spo2(
    spo2_data: np.ndarray,
    sf: float,
    hypno: list,
    artifact_epochs: list | None = None,
    index_denominator: str = "artifact_free_sleep",
    desat_lookback: bool = False,
) -> dict:
    """
    Compute ODI, time-below thresholds, and individual desaturation events.

    ``desat_lookback``: profielveld `desat_lookback_window` (default uit).

    ``artifact_epochs`` / ``index_denominator``: tot 11-10-2026 rekenden de
    ODI en de T90-percentages over ALLE slaapsamples, inclusief
    artefact-epochs en sensoruitval, terwijl de AHI de artefact-epochs uit
    zijn noemer houdt. Met een artefactlijst én ``"artifact_free_sleep"``
    (profielvlag `spo2_index_denominator`, default) geldt dezelfde noemer als
    de AHI: artefact-epochs uit teller en noemer, en de percentages over het
    aantal GELDIGE samples. Zonder lijst (``None``) of met ``"sleep"`` is de
    uitkomst byte-identiek aan vroeger.

    Returns a result dict with keys: success, summary, desaturations, error.
    """
    result: dict = {"success": False, "summary": {}, "desaturations": [], "error": None}
    try:
        if index_denominator not in SPO2_INDEX_DENOMINATORS:
            raise ValueError(
                f"index_denominator={index_denominator!r}; verwacht een van "
                f"{SPO2_INDEX_DENOMINATORS}")
        artefactvrij = (index_denominator == "artifact_free_sleep"
                        and artifact_epochs is not None)
        art_set = set(int(i) for i in (artifact_epochs or [])) if artefactvrij else set()

        spo2_clean = spo2_data.copy().astype(float)
        spo2_clean[(spo2_clean < 50) | (spo2_clean > 100)] = np.nan

        sleep_mask  = build_sleep_mask(hypno, sf, len(spo2_clean),
                                       sorted(art_set) if artefactvrij else None)
        spo2_sleep  = spo2_clean[sleep_mask]
        spo2_sleep  = spo2_sleep[~np.isnan(spo2_sleep)]

        if len(spo2_sleep) == 0:
            result["error"] = "No usable SpO2 data during sleep"
            return result

        total_sleep_s = float(np.sum(sleep_mask)) / sf
        total_sleep_h = total_sleep_s / 3600   # zie psgscoring/indices.py
        # Noemer van de percentages: geldige samples (artefactvrij) of alle
        # slaapsamples (oud) -- uitval verdunt het percentage in het tweede
        # geval.
        pct_denominator_s = (len(spo2_sleep) / sf) if artefactvrij else total_sleep_s
        baseline_spo2 = float(np.percentile(spo2_sleep, 90))

        def pct_below(thresh: float):
            """Bereken het percentage van de tijd dat SpO2 onder een drempel valt."""
            n_below = np.sum(spo2_sleep < thresh)
            t_s     = float(n_below) / sf
            pct     = t_s / pct_denominator_s * 100 if pct_denominator_s > 0 else 0.0
            return safe_r(pct), fmt_time(t_s)

        pct90, t90 = pct_below(90)
        pct80, t80 = pct_below(80)
        pct70, t70 = pct_below(70)

        def _band(lo: float, hi: float):
            """Minutes and % of sleep time with lo ≤ SpO2 < hi (NaN excluded)."""
            n_in = int(np.sum((spo2_sleep >= lo) & (spo2_sleep < hi)))
            t_s = float(n_in) / sf
            pct = t_s / pct_denominator_s * 100 if pct_denominator_s > 0 else 0.0
            return safe_r(t_s / 60.0), safe_r(pct)          # minutes, %

        band_95_100_min, band_95_100_pct = _band(95, 101)   # include 100
        band_90_95_min,  band_90_95_pct  = _band(90, 95)
        band_80_90_min,  band_80_90_pct  = _band(80, 90)
        band_70_80_min,  band_70_80_pct  = _band(70, 80)
        band_below_70_min = safe_r(float(np.sum(spo2_sleep < 70)) / sf / 60.0)

        desaturations_3pct = detect_desaturations(
            spo2_clean, sf, sleep_mask, drop_pct=3.0, lookback=desat_lookback)
        desaturations_4pct = detect_desaturations(
            spo2_clean, sf, sleep_mask, drop_pct=4.0, lookback=desat_lookback)
        desaturations = desaturations_3pct  # backward compat

        # Eén decimaal, zoals safe_r() hier vóór 0.14.7 deed. Bij de
        # noemer-reparatie kreeg deze aanroep per ongeluk 2 mee, waarna het
        # rapport "24.05 /u" toonde in plaats van "24.0 /u". De golden-digest
        # rondt zelf op 1 af en kon dat dus niet zien; tests/test_index_precision.py
        # bewaakt het nu rechtstreeks.
        odi_3pct = per_hour(len(desaturations_3pct), total_sleep_h)
        odi_4pct = per_hour(len(desaturations_4pct), total_sleep_h)

        # REM / NREM split
        hypno_num = hypno_to_numeric(hypno)
        rem_mask  = np.zeros(len(spo2_clean), dtype=bool)
        nrem_mask = np.zeros(len(spo2_clean), dtype=bool)
        for ep_i, stage in enumerate(hypno_num):
            if ep_i in art_set:
                continue
            s, e = epoch_bounds(ep_i, sf, len(rem_mask))
            if is_rem(stage):
                rem_mask[s:e]  = True
            elif is_nrem(stage):
                nrem_mask[s:e] = True

        def stage_spo2_stats(mask: np.ndarray):
            """Bereken SpO2-statistieken per slaapstadium (gemiddelde, nadir, ODI)."""
            seg = spo2_clean[mask]
            seg = seg[~np.isnan(seg)]
            if len(seg) == 0:
                return None, None, None
            dur   = (len(seg) if artefactvrij else float(np.sum(mask))) / sf
            t90_s = float(np.sum(seg < 90)) / sf
            pct   = t90_s / dur * 100 if dur > 0 else 0
            return safe_r(pct), fmt_time(t90_s), safe_r(float(np.min(seg)))

        rem_p90,  rem_t90,  rem_min  = stage_spo2_stats(rem_mask)
        nrem_p90, nrem_t90, nrem_min = stage_spo2_stats(nrem_mask)

        _avg = safe_r(float(np.nanmean(spo2_sleep)))
        result["summary"] = {
            "baseline_spo2":      safe_r(baseline_spo2),
            "min_spo2":           safe_r(float(np.nanmin(spo2_sleep))),
            "avg_spo2":           _avg,
            "mean_spo2":          _avg,           # v0.8.22: alias voor PDF
            "n_desaturations":    len(desaturations),
            "desat_index":        odi_3pct,
            "odi_3pct":           odi_3pct,       # v0.8.22: ODI ≥3%
            "odi_4pct":           odi_4pct,       # v0.8.22: ODI ≥4%
            "n_desat_3pct":       len(desaturations_3pct),
            "n_desat_4pct":       len(desaturations_4pct),
            "pct_below_90":       pct90,
            "time_below_90":      t90,
            "pct_below_80":       pct80,
            "time_below_80":      t80,
            "pct_below_70":       pct70,
            "time_below_70":      t70,
            # v0.12.0: time-in-saturation-bands (minutes + % of sleep time) for the
            # report's saturation-band table. Keys match generate_pdf_report's reader.
            "time_95_100_min":    band_95_100_min,
            "pct_95_100":         band_95_100_pct,
            "time_90_95_min":     band_90_95_min,
            "pct_90_95":          band_90_95_pct,
            "time_80_90_min":     band_80_90_min,
            "pct_80_90":          band_80_90_pct,
            "time_70_80_min":     band_70_80_min,
            "pct_70_80":          band_70_80_pct,
            "time_below_70_min":  band_below_70_min,
            "total_sleep_s":      safe_r(total_sleep_s),
            # Welke noemer er gold, zodat een ODI naast een AHI leesbaar is.
            "index_denominator":  "artifact_free_sleep" if artefactvrij else "sleep",
            "n_artifact_epochs_excluded": sum(1 for i in art_set if 0 <= i < len(hypno)),
            "rem_pct_below_90":   rem_p90,
            "rem_time_below_90":  rem_t90,
            "rem_min_spo2":       rem_min,
            "nrem_pct_below_90":  nrem_p90,
            "nrem_time_below_90": nrem_t90,
            "nrem_min_spo2":      nrem_min,
            # v0.2.5: Low baseline warning for COPD/OHS overlap
            "low_baseline_warning": baseline_spo2 < 88.0,
            "low_baseline_note": (
                "Baseline SpO₂ < 88%: consider COPD/OHS overlap. "
                "The 3% desaturation criterion may undercount events; "
                "absolute SpO₂ thresholds (T90, T80) are more informative."
            ) if baseline_spo2 < 88.0 else None,
        }
        result["desaturations"] = desaturations[:200]
        # v0.8.12: 1-Hz timeseries for PDF overview plot. NaN (uitval) wordt
        # None: NaN is geen JSON, en `json.dumps` schrijft er stil `NaN` in
        # dat een strikte lezer weigert.
        step = max(1, int(sf))  # downsample to ~1 Hz
        result["timeseries"] = [None if np.isnan(v) else v
                                for v in spo2_clean[::step].tolist()]
        result["success"]       = True

    except Exception as e:
        result["error"]     = str(e)
        result["traceback"] = traceback.format_exc()
    return result


def detect_desaturations(
    spo2: np.ndarray,
    sf: float,
    sleep_mask: np.ndarray,
    drop_pct: float = 3.0,
    lookback: bool = False,
) -> list[dict]:
    """
    Identify contiguous desaturation episodes (>= *drop_pct* % below
    the 60 s rolling maximum) using vectorised rolling-max approximation.

    LET OP: het venster van 60 s kijkt VOORUIT, niet terug (de oorsprong van
    het maximumfilter ligt op de linkerrand). Een blijvende daling geeft dus
    geen desaturatie, een blijvende stijging er één vóór de stijging, en een
    lange desaturatie wordt laat en te klein gemeld. Een terugkijkend venster
    verandert de ODI en wacht op een meting (codelezing 11-12-2026, C6).
    """
    win         = max(1, int(sf * 3))
    # Interpolate NaN / sensor-dropout gaps for smoothing instead of filling a
    # constant 95% — a fixed fill manufactures a fake plateau at gap edges that
    # registers as a spurious desaturation. Dropout regions are then excluded
    # from detection (below), so they never produce or anchor an event.
    finite = np.isfinite(spo2)
    if finite.all():
        spo2_filled = spo2
    elif finite.any():
        _x = np.arange(len(spo2))
        spo2_filled = np.interp(_x, _x[finite], spo2[finite])
    else:
        spo2_filled = np.full(len(spo2), 95.0)
    spo2_smooth = np.convolve(spo2_filled, np.ones(win) / win, mode="same")
    baseline_win  = int(sf * 60)
    # `-(n // 2)`, niet `-n // 2`: bij een oneven venster (0,25 Hz, 1,25 Hz,
    # 31,25 Hz) rondt de tweede naar beneden af en valt de oorsprong buiten
    # het venster (`ValueError: invalid origin`). Bij een even venster zijn ze
    # gelijk.
    # `lookback` (profielveld `desat_lookback_window`, default uit): de
    # oorsprong op de RECHTERrand, zodat de piek het maximum van de
    # voorgaande 60 s is.
    rolling_peak  = maximum_filter1d(
        spo2_smooth, size=baseline_win,
        origin=((baseline_win - 1) // 2 if lookback else -(baseline_win // 2)),
    )
    # Exclude samples that were NaN (dropout), dilated by the smoothing window so
    # fill-contaminated edges cannot register as desaturations.
    invalid = ~finite
    if invalid.any():
        invalid = np.convolve(invalid.astype(float), np.ones(win), mode="same") > 0
    desat_mask = (spo2_smooth <= rolling_peak - drop_pct) & sleep_mask & ~invalid

    events: list[dict] = []
    labeled, n_ev = label(desat_mask)
    for i in range(1, n_ev + 1):
        idx = np.where(labeled == i)[0]
        if len(idx) < int(sf * 3):
            continue
        nadir = float(np.min(spo2_smooth[idx[0] : idx[-1] + 1]))
        peak  = float(rolling_peak[idx[0]])
        drop  = peak - nadir
        if drop >= drop_pct:
            events.append({
                "onset_s":    safe_r(idx[0] / sf),
                "duration_s": safe_r(len(idx) / sf),
                "nadir_spo2": safe_r(nadir),
                "drop_pct":   safe_r(drop),
            })
    return events


# ---------------------------------------------------------------------------
# Hypoxic burden uit de oximetrie alleen
# ---------------------------------------------------------------------------

HB_OXI_DROP_PCT = 2.0
HB_OXI_BASELINE_S = 100.0
HB_OXI_SPAN_S = 60.0
HB_OXI_FALLBACK_WINDOW_S = (-30.0, 30.0)
HB_OXI_PEAK_LOOKAHEAD_S = 5.0


def _flanking_peak(curve: np.ndarray, start: int, step: int,
                   lookahead: int, eps: float = 0.02) -> int:
    """Loop vanaf `start` (het dal) naar buiten (`step` = -1 of +1) tot de
    eerste piek: het punt vanwaar er binnen `lookahead` samples geen hogere
    waarde meer volgt. Niet het globale maximum van het hele segment: bij
    dicht op elkaar volgende desaturaties bevat +/-60 s meerdere cycli en ligt
    het globale maximum een cyclus verder, waardoor het venster de buren
    meetelt (gemeten op PSG-IPA: vensters tot aan de rand van het segment)."""
    i, n = start, len(curve)
    # Eerst over een vlak dal heen (1 %-gekwantiseerde oximetrie geeft dalen
    # van vele seconden op één waarde): tot de rand van het plateau.
    while 0 <= i + step < n and curve[i + step] <= curve[start] + eps:
        i += step
    while True:
        lo, hi = (i + 1, min(n, i + 1 + lookahead)) if step > 0 else (
            max(0, i - lookahead), i)
        if hi <= lo:
            return i
        seg = curve[lo:hi]
        j = int(np.argmax(seg)) if step > 0 else int(len(seg) - 1 - np.argmax(seg[::-1]))
        if seg[j] > curve[i] + eps:
            i = lo + j
        else:
            return i


def compute_hypoxic_burden_oximetry(
    spo2_data,
    sf_spo2: float,
    hypno: list,
    drop_pct: float = HB_OXI_DROP_PCT,
    baseline_s: float = HB_OXI_BASELINE_S,
) -> dict:
    """Hypoxic burden uit de oximetrie alleen, zonder gescoorde events.

    Naar Esmaeili e.a., *Hypoxic Burden Based on Automatically Identified
    Desaturations Is Associated with Adverse Health Outcomes*, Ann Am Thorac
    Soc 2023, doi 10.1513/AnnalsATS.202303-248OC (abstract gelezen, de
    methodesectie niet): desaturaties van minstens 2 % worden automatisch
    gezocht (3 % en 4 % in de gevoeligheidsanalyse), de SpO2-krommen worden
    gesynchroniseerd op het DAL in plaats van op het eventeinde, en het
    patiënt-eigen zoekvenster is zoals bij Azarbarzin 2019 het interval tussen
    de twee pieken van de gemiddelde kromme. In SHHS: Spearman 0,81 met de
    eventgebonden burden en vergelijkbare associaties met de uitkomst.

    Waarom naast de eventgebonden burden: deze maat hangt niet af van de
    respiratoire scoring. Een flowkanaal dat uitvalt of een hypopneuregel die
    anders ingesteld staat verandert haar niet. Lopen de twee ver uiteen, dan
    zegt dat iets over de eventlijst.

    Wat de bibliotheek zelf kiest (niet uit de bron):
      - de desaturaties komen van ``detect_desaturations`` (daling tegen het
        voortschrijdend maximum van 60 s, alleen in slaap);
      - gerekend wordt op 1 Hz (gemiddelde per seconde);
      - de basislijn per desaturatie is het maximum van de ``baseline_s``
        (100 s) vóór het gedetecteerde BEGIN van de desaturatie, tot aan het
        dal (naar analogie met Azarbarzin), en de oppervlakte telt vanaf de
        laatste seconde waarop de saturatie nog op die basislijn lag;
      - aanhoudende hypoxemie is geen desaturatie: van een daling die langer
        dan ongeveer twee minuten op het dal blijft telt alleen het begin
        (T90 meet de rest);
      - de twee pieken zijn de EERSTE pieken links en rechts van het dal van
        de gemiddelde kromme (geen hogere waarde binnen de volgende 5 s), niet
        het globale maximum van het segment;
      - het venster dekt minstens de hele gedetecteerde desaturatie (twee
        dalen zonder herstel ertussen zijn voor de detector één desaturatie);
      - waar de vensters van twee opeenvolgende desaturaties overlappen, stopt
        elk venster halverwege de twee dalen (``n_windows_clipped``), zodat
        geen seconde twee keer telt. De eventgebonden definitie doet dat niet;
      - de drempel van 2 % vindt veel meer desaturaties dan er respiratoire
        events gescoord worden, dus het NIVEAU is niet uitwisselbaar met de
        eventgebonden burden (gemeten op PSG-IPA); de pipeline rekent de maat
        daarom ook uit op 3 %;
      - bij minder dan drie desaturaties of een ontaard venster geldt een vast
        venster van −30 tot +30 s (``window_source`` = "fallback");
      - dezelfde signaaltoets als de eventgebonden burden (``spo2_bad_fraction``).

    Geen referentiewaarde: de gepubliceerde afkapwaarden (kwintielen in MrOS
    en SHHS) gelden voor de eventgebonden definitie.
    """
    result: dict = {
        "hypoxic_burden": None,
        "unit": "%·min/h",
        "method": "esmaeili2023_oximetry",
        "drop_pct": float(drop_pct),
        "baseline_s": float(baseline_s),
        "n_desaturations": 0,
        "total_area_pct_s": 0.0,
        "search_window_s": None,
        "window_source": None,
        "reason": None,
    }
    if spo2_data is None or sf_spo2 is None or sf_spo2 <= 0:
        result["reason"] = "geen SpO2-signaal"
        return result
    if hypno is None:
        result["reason"] = "geen hypnogram: de slaaptijd is onbekend"
        return result
    try:
        raw = np.asarray(spo2_data, dtype=float).copy()
        raw[(raw < 50) | (raw > 100)] = np.nan
        # Alles op 1 Hz (gemiddelde per seconde). Een oximeter levert geen
        # informatie boven 1 Hz, en op de bemonstering van de EDF (tot 256 Hz)
        # kost het gesynchroniseerde gemiddelde honderden MB.
        if abs(float(sf_spo2) - 1.0) < 1e-9:
            spo2 = raw
        elif sf_spo2 > 1.0:
            sec = np.floor(np.arange(len(raw)) / float(sf_spo2)).astype(int)
            n_sec = int(sec[-1]) + 1 if len(sec) else 0
            ok = ~np.isnan(raw)
            som = np.bincount(sec[ok], weights=raw[ok], minlength=n_sec)
            cnt = np.bincount(sec[ok], minlength=n_sec)
            spo2 = np.full(n_sec, np.nan)
            spo2[cnt > 0] = som[cnt > 0] / cnt[cnt > 0]
        else:
            spo2 = np.repeat(raw, int(round(1.0 / float(sf_spo2))))
        sf = 1.0
        n = len(spo2)
        sleep_mask = build_sleep_mask(hypno, sf, n)
        tst_h = float(np.sum(sleep_mask & ~np.isnan(spo2))) / 3600
        if tst_h < 0.1:
            result["reason"] = "te weinig slaap met geldige SpO2"
            return result

        desats = detect_desaturations(spo2, sf, sleep_mask, drop_pct=drop_pct)
        nadirs: list[int] = []
        spans: dict[int, tuple[int, int]] = {}
        for d in desats:
            a = int(float(d["onset_s"]))
            b = min(n, a + max(1, int(float(d["duration_s"]))))
            seg = spo2[a:b]
            if len(seg) == 0 or np.all(np.isnan(seg)):
                continue
            i0 = a + int(np.nanargmin(seg))
            if i0 in spans:
                continue
            nadirs.append(i0)
            spans[i0] = (a, b)
        nadirs = sorted(nadirs)
        result["n_desaturations"] = len(nadirs)
        if not nadirs:
            _apply_signal_gate(result, 0.0, spo2_data, sf_spo2, hypno)
            return result

        # ── Patiënt-eigen venster uit de op het dal gesynchroniseerde krommen ──
        span = int(HB_OXI_SPAN_S)
        som = np.zeros(2 * span + 1)
        tel = np.zeros(2 * span + 1)
        n_seg = 0
        for i0 in nadirs:
            if i0 - span < 0 or i0 + span + 1 > n:
                continue
            seg = spo2[i0 - span:i0 + span + 1]
            ok = ~np.isnan(seg)
            if ok.sum() < 0.5 * len(seg):
                continue
            som[ok] += seg[ok]
            tel[ok] += 1
            n_seg += 1
        left_s, right_s = HB_OXI_FALLBACK_WINDOW_S
        source = "fallback"
        if n_seg >= 3 and np.all(tel > 0):
            ens = som / tel
            ens = np.convolve(np.pad(ens, 1, mode="edge"), np.ones(3) / 3,
                              mode="valid")
            vooruit = max(1, int(HB_OXI_PEAK_LOOKAHEAD_S))
            li = _flanking_peak(ens, span, -1, vooruit)
            ri = _flanking_peak(ens, span, +1, vooruit)
            cand_l, cand_r = float(li - span), float(ri - span)
            if cand_l < 0 < cand_r and (cand_r - cand_l) >= 5:
                left_s, right_s, source = cand_l, cand_r, "ensemble"
        result["search_window_s"] = [safe_r(left_s, 1), safe_r(right_s, 1)]
        result["window_source"] = source

        total = 0.0
        n_clipped = 0
        n_base = int(baseline_s)
        for k, i0 in enumerate(nadirs):
            d0, d1 = spans[i0]
            # Basislijn van VÓÓR de desaturatie: het hoogste punt in de 100 s
            # vóór haar gedetecteerde begin, tot aan het dal. De detector
            # meldt van een lange daling alleen de laatste minuut (zijn
            # voortschrijdend maximum kijkt vooruit); een basislijn uit de
            # 100 s vóór het DAL ligt dan in de daling zelf.
            b0 = max(0, min(d0, i0) - n_base)
            pre = spo2[b0:i0 + 1]
            geldig = ~np.isnan(pre)
            if not geldig.any():
                continue
            baseline = float(np.nanmax(pre))
            # Vertrekpunt: de laatste seconde vóór het dal waarop de saturatie
            # nog op de basislijn lag. Vandaar telt de oppervlakte.
            op_basis = np.flatnonzero(geldig & (pre >= baseline - 0.5))
            vertrek = b0 + int(op_basis[-1])
            w0 = max(0, i0 + int(round(left_s)))
            w1 = min(n, i0 + int(round(right_s)) + 1)
            w0, w1 = min(w0, d0, vertrek), max(w1, d1)
            # Geen dubbeltelling: het venster stopt halverwege het dal van de
            # buur. Elke seconde hypoxemie hoort bij precies één desaturatie.
            if k > 0:
                mid = (nadirs[k - 1] + i0) // 2 + 1
                if w0 < mid:
                    w0, n_clipped = mid, n_clipped + 1
            if k + 1 < len(nadirs):
                mid = (i0 + nadirs[k + 1]) // 2 + 1
                if w1 > mid:
                    w1, n_clipped = mid, n_clipped + 1
            seg = spo2[w0:w1]
            ok = ~np.isnan(seg)
            if np.sum(ok) < 2:
                continue
            total += float(np.sum(np.maximum(0.0, baseline - seg[ok])))

        burden = safe_r((total / 60.0) / tst_h, 2)
        result["total_area_pct_s"] = safe_r(total, 1)
        result["n_windows_clipped"] = n_clipped
        _apply_signal_gate(result, burden, spo2_data, sf_spo2, hypno)
    except Exception as e:  # noqa: BLE001 — rapportmaat, nooit blokkerend
        result["error"] = str(e)
        result["reason"] = "berekening mislukt"
    return result
