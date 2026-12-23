"""
psgscoring.respiratory
======================
AASM apnea / hypopnea event detection and Rule 1B reinstatement.

This module orchestrates the signal-level primitives from ``signal``,
``breath``, ``classify``, and ``spo2`` into the full respiratory-event
detection pipeline.

Public API
----------
detect_respiratory_events(...)  -> dict
reinstate_rule1a_arousal_hypopneas(...) -> (reinstated, all_events)
"""

from __future__ import annotations
import os
import traceback
import logging

import numpy as np
from scipy.ndimage import label, find_objects, uniform_filter1d

from .constants import (
    APNEA_THRESHOLD, HYPOPNEA_THRESHOLD, HYPOPNEA_SMOOTH_S,
    APNEA_MIN_DUR_S, HYPOPNEA_MIN_DUR_S,
    APNEA_MAX_DUR_S, HYPOPNEA_MAX_DUR_S,
    DESATURATION_DROP_PCT, EPOCH_LEN_S,
    MMSD_APNEA_THRESH, RULE1B_AROUSAL_WINDOW_S,
)
from .indices import INDEX_DENOMINATORS, index_denominator_from_profile
from .utils import build_sleep_mask, is_nrem, is_rem, is_sleep, safe_r
from .signal import (
    bandpass_flow, compute_dynamic_baseline, compute_mmsd,
    compute_pre_event_baseline,
    compute_stage_baseline, detect_position_changes, preprocess_effort,
    preprocess_flow, reset_baseline_at_position_changes,
)
from .breath import (
    compute_breath_amplitudes, compute_flattening_index,
    detect_breath_events, detect_breaths,
)
from .classify import classify_apnea_type
from .spo2 import detect_desaturations, get_desaturation

logger = logging.getLogger("psgscoring.respiratory")


# ---------------------------------------------------------------------------
# Overschatting-correcties (5 mechanismen)
# ---------------------------------------------------------------------------

def _detect_signal_gaps(
    flow_data: np.ndarray,
    sf: float,
    min_gap_s: float = 10.0,
    postgap_excl_s: float = 15.0,
    flatline_thresh: float = 1e-5,
    scale_free: bool = False,
    scale_free_frac: float = 0.10,
) -> tuple[np.ndarray, int]:
    """
    Fix 5 — Artefact-flanken.

    Detecteer signaaluitval (vlakke lijn / bevroren signaal ≥ min_gap_s).
    Geef een bool-masker terug dat de eerste postgap_excl_s na elk gat als
    True markeert (= uitsluiten van event-detectie).
    Zo wordt de herstelramp na een dropout niet als event gescoord.

    Returns
    -------
    (gap_exclusion_mask, n_gaps_detected)
    """
    n = len(flow_data)
    if n == 0:
        return np.zeros(0, dtype=bool), 0
    excl = np.zeros(n, dtype=bool)
    min_samp = int(min_gap_s * sf)
    post_samp = int(postgap_excl_s * sf)

    if scale_free:
        # `flatline_thresh` is ABSOLUUT en wordt op het RUWE signaal toegepast,
        # dus hij betekent iets anders bij elke montage en elke eenheid.
        # Gemeten op mesa-sleep-0001: 1e-5 vuurt op 0,00 % van de `Pres`-samples
        # en 6,44 % van de `Therm`-samples -- dezelfde opname, alleen een andere
        # amplitudeschaal. Voor het kanaal waarop apneus gescoord worden is het
        # mechanisme daarmee dood, terwijl een LOSGERAAKTE CANULE juist ruist
        # en dus ook `diff == 0` niet haalt.
        #
        # Schaalvrij: vergelijk de LOKALE activiteit met de eigen typische
        # activiteit van het kanaal. Een dode sensor zakt naar zijn ruisvloer,
        # ordes onder de mediaan; ademhaling niet. Zelfde reparatiepatroon als
        # bij de RIP-poort.
        _win = max(1, int(2.0 * sf))
        _c = np.cumsum(np.insert(np.abs(np.diff(flow_data, prepend=flow_data[0])), 0, 0.0))
        _act = (_c[_win:] - _c[:-_win]) / _win
        _act = np.concatenate([np.full(len(flow_data) - len(_act), _act[0] if _act.size else 0.0), _act])
        _typ = float(np.median(_act[_act > 0])) if np.any(_act > 0) else 0.0
        if _typ <= 0:
            flat_reg = np.ones(n, dtype=bool)
        else:
            flat_reg = _act < scale_free_frac * _typ
    else:
        is_flat   = np.abs(flow_data) < flatline_thresh
        diff      = np.diff(flow_data, prepend=flow_data[0] - 1)
        is_frozen = diff == 0
        flat_reg  = is_flat | is_frozen

    labeled, n_gaps = label(flat_reg)
    for i, sl in enumerate(find_objects(labeled)):
        if sl is None:
            continue
        sl0 = sl[0]
        seg_len = sl0.stop - sl0.start
        if seg_len >= min_samp:
            # Exclude the flat/frozen span ITSELF (a dead or frozen channel has
            # flow_norm ≈ 0 across it and would otherwise score as back-to-back
            # apneas) as well as the post-gap recovery ramp.
            excl[sl0.start : sl0.stop] = True
            end = sl0.stop
            excl[end : end + post_samp] = True

    return excl, n_gaps


def _breath_rhythm(seg: np.ndarray, sf: float) -> float:
    """Sterkte van het ademritme in een stuk signaal, tussen 0 en 1: de hoogste
    piek van de autocorrelatie, mits die bij een vertraging van 2 tot 10 s ligt
    (6 tot 30 teugen per minuut).

    Het stuk gaat eerst naar ongeveer 8 Hz en door een laagdoorlaatfilter van
    0,7 Hz: hartslag en netbrom vallen weg, ademhaling blijft. De piek is een
    lokaal maximum na het eerste dal, dus trage drift (die zonder dal
    uitdooft) telt niet; ligt de hoogste piek onder 2 s, dan is het geen
    ademhaling. Schaalvrij. Witte ruis geeft 0,1 tot 0,2, gewone ademhaling
    boven 0,6.
    """
    from scipy.signal import butter, sosfiltfilt
    x = np.asarray(seg, dtype=float)
    stap = max(int(round(sf / 8.0)), 1)
    fs = sf / stap
    m = len(x) // stap
    if m < int(12 * fs) or not np.all(np.isfinite(x[:m * stap])):   # minder dan 12 s: geen oordeel
        return 0.0
    y = x[:m * stap].reshape(m, stap).mean(axis=1)
    idx = np.arange(len(y))
    y = y - np.polyval(np.polyfit(idx, y, 1), idx)                  # lineaire trend eruit
    if fs > 1.6:
        y = sosfiltfilt(butter(4, 0.7, btype="low", fs=fs, output="sos"), y)
    e = float(np.dot(y, y))
    if not np.isfinite(e) or e <= 0:
        return 0.0
    f = np.fft.rfft(y, 2 * len(y))
    ac = np.fft.irfft(f * np.conj(f))[:len(y)] / e
    hi = min(int(10 * fs), len(ac) - 2)
    lo = int(round(2 * fs))
    if hi <= lo:
        return 0.0
    dal = int(np.argmin(ac[:hi + 1]))
    best, best_i = 0.0, -1
    for i in range(dal + 1, hi + 1):
        if ac[i] >= ac[i - 1] and ac[i] >= ac[i + 1] and ac[i] > best:
            best, best_i = float(ac[i]), i
    if best_i < lo:
        return 0.0
    return max(0.0, min(1.0, best))


#: Werkwijzen van `flow_dropout_min_s`; zie `PostProcessingRules.flow_dropout_mode`.
FLOW_DROPOUT_MODES = frozenset({"exclude", "confirm_desat"})
#: Zie `PostProcessingRules.flow_dropout_confirm_unique` (gelijk aan
#: `postprocess.DROPOUT_CONFIRM_UNIQUE`).
FLOW_DROPOUT_CONFIRM_UNIQUE = frozenset({"strict", "dropout", "none"})
#: Zie `PostProcessingRules.flow_dropout_confirm_baseline` (gelijk aan
#: `postprocess.DROPOUT_CONFIRM_BASELINE`).
FLOW_DROPOUT_CONFIRM_BASELINE = frozenset(
    {"event", "local", "local_or_episode"})


def _sensor_dropout_mask(
    flow_data: np.ndarray,
    sf: float,
    min_s: float,
    rel: float = 0.05,
    block_s: float = 4.0,
    bridge_s: float = 8.0,
    post_s: float = 15.0,
    ref_mask: np.ndarray | None = None,
    rhythm_min: float | None = 0.35,
    rhythm_seg_s: float = 30.0,
    return_info: bool = False,
):
    """Sensoruitval: stukken waarin het kanaal langer dan `min_s` vlak ligt.

    Een echte apneu maakt een flowkanaal ook vlak; het onderscheid is de DUUR.
    Een apneu duurt hoogstens `apnea.max_duration_s` (90 s), een losgeraakte
    thermistor of canule minuten. `min_s` hoort daarom boven die maximumduur
    te liggen (de aanroeper bewaakt dat).

    "Vlak" is schaalvrij: de standaardafwijking in blokken van `block_s`
    seconden (lang genoeg om bij 6 tot 30 teugen per minuut een flink stuk van
    een teug te bevatten) ligt onder `rel` maal het 90e percentiel van diezelfde
    blokwaarden. Het 90e percentiel is de activiteit van het kanaal wanneer het
    werkt en blijft bruikbaar tot het kanaal 90 % van de nacht vlak ligt; de
    MAD van het hele kanaal (de maat van de kanaalkwaliteit) zakt al naar de
    ruisvloer zodra meer dan de helft vlak is. Een kanaal zonder enige
    ademhaling heeft geen eigen activiteit om tegen af te zetten en krijgt
    geen uitval: dat is het werk van de thermistorpoort.

    Onderbrekingen tot `bridge_s` (een tik op een losse sensor) breken een blok
    niet. Na elk blok blijft `post_s` uitgesloten voor de herstelflank, zoals
    bij `_detect_signal_gaps`.

    `ref_mask` (per sample, bv. het slaapmasker) beperkt de blokken waaruit het
    90e percentiel komt. Zonder die beperking bepalen bewegingsartefacten in
    waak de referentie en geldt rustige of zwakke ademhaling in slaap als vlak
    (gemeten op MESA, 14-11-2026: een zwakke maar werkende canule verloor zo
    266 slaapminuten). Ligt het kanaal de hele slaap vlak maar werkte het in
    waak, dan heeft de slaap geen eigen activiteit: valt de slaapreferentie
    onder een vijftigste van die van de hele opname (een ruisvloer, geen
    ademhaling; bewegingsartefacten halen die verhouding niet omdat ze op het
    ADC-bereik vastlopen), dan geldt de hele opname.

    RITMETOETS (derde versie, 15-11-2026). De signaalgrootte onderscheidt een
    dode canule niet van een verzwakte die nog ademt (gemeten op MESA: 3 van 6
    bekeken blokken hadden nog ademritme, en daar zaten de menselijke
    hypopneeen die de poort wegnam). Binnen een vlak blok krijgt elk stuk van
    `rhythm_seg_s` seconden een ritmesterkte (`_breath_rhythm`); over vijf
    stukken wordt de mediaan genomen, en alleen waar die onder `rhythm_min`
    blijft gedurende minstens `min_s` is het uitval. `rhythm_min=None` slaat de
    toets over (het gedrag van de tweede versie).

    Returns (masker per sample, [[onset_s, duur_s], ...]); met `return_info`
    ook een dict met de gebruikte referentie ("sleep" of "recording"), het
    aantal vlakke blokken en hoeveel daarvan de ritmetoets helemaal behield.
    """
    info = {"reference": "recording", "n_flat_blocks": 0, "n_rhythm_kept": 0}
    x = np.asarray(flow_data, dtype=float)
    n = len(x)
    mask = np.zeros(n, dtype=bool)
    blk = max(int(round(block_s * sf)), 2)
    nb = n // blk
    if nb < 2 or not min_s or min_s <= 0:
        return (mask, [], info) if return_info else (mask, [])
    act = np.nanstd(x[:nb * blk].reshape(nb, blk), axis=1)
    act = np.where(np.isfinite(act), act, 0.0)
    ref = float(np.percentile(act, 90))
    if ref_mask is not None and len(ref_mask) >= nb * blk:
        in_ref = np.asarray(ref_mask[:nb * blk], dtype=bool).reshape(nb, blk).mean(axis=1) > 0.5
        if int(in_ref.sum()) >= 30:                       # minstens twee minuten om een percentiel uit te nemen
            ref_sleep = float(np.percentile(act[in_ref], 90))
            if ref_sleep >= 0.02 * ref:
                ref = ref_sleep
                info["reference"] = "sleep"
    if ref <= 0:                      # volledig constant kanaal: de hele opname is uitval
        flat = np.ones(nb, dtype=bool)
    else:
        flat = act < rel * ref
    # korte onderbrekingen overbruggen
    max_gat = int(bridge_s // block_s)
    if max_gat > 0 and flat.any():
        idx = np.flatnonzero(flat)
        for a, b in zip(idx[:-1], idx[1:]):
            if 1 < b - a <= max_gat + 1:
                flat[a:b] = True
    stukken = []
    labeled, _ = label(flat)
    for sl in find_objects(labeled):
        if sl is None:
            continue
        a, b = sl[0].start, sl[0].stop
        duur = (b - a) * blk / sf
        if duur < float(min_s):
            continue
        info["n_flat_blocks"] += 1
        s0, s1 = a * blk, b * blk
        if rhythm_min is None:
            delen = [(s0, s1)]
        else:
            seg = max(int(round(rhythm_seg_s * sf)), 1)
            ns = max((s1 - s0) // seg, 1)
            r = np.array([_breath_rhythm(x[s0 + i * seg: min(s1, s0 + (i + 1) * seg)], sf)
                          for i in range(ns)])
            # mediaan over vijf stukken: een enkel stuk met toevallig ritme of ruis beslist niet
            rm = np.array([np.median(r[max(0, i - 2): i + 3]) for i in range(ns)])
            dood = rm < float(rhythm_min)
            delen = []
            lab2, _ = label(dood)
            for sl2 in find_objects(lab2):
                if sl2 is None:
                    continue
                i0, i1 = sl2[0].start, sl2[0].stop
                d0 = s0 + i0 * seg
                d1 = s1 if i1 == ns else s0 + i1 * seg
                if (d1 - d0) / sf >= float(min_s):
                    delen.append((d0, d1))
            if not delen:
                info["n_rhythm_kept"] += 1
        for d0, d1 in delen:
            mask[d0: min(n, d1 + int(post_s * sf))] = True
            stukken.append([round(d0 / sf, 1), round((d1 - d0) / sf, 1)])
    return (mask, stukken, info) if return_info else (mask, stukken)


def _build_postapnea_recovery_mask(
    apnea_events: list,
    n_samples: int,
    sf: float,
    recovery_s: float = 30.0,
) -> np.ndarray:
    """
    Fix 1 — Post-apnea hyperpnea basislijnopblazing.

    Geef een bool-masker terug dat de eerste recovery_s na elke bevestigde
    apnea markeert als True (= uitsluiten uit basislijnberekening).
    Zo zorgen compensatoire hyperventilaties niet voor een kunstmatig hoge
    95e-percentiel basislijn, wat anders hypopnea-aantallen opblaast.
    """
    mask = np.zeros(n_samples, dtype=bool)
    rec  = int(recovery_s * sf)
    for ev in apnea_events:
        end = int((ev["onset_s"] + ev["duration_s"]) * sf)
        mask[end : end + rec] = True
    return mask


def _hypopnea_envelope_mask(
    norm_smooth: np.ndarray,
    hypop_thresh: float,
    apnea_thresh: float,
    exclude_apnea_band: bool,
) -> np.ndarray:
    """Envelope-masker voor hypopneekandidaten.

    Met `exclude_apnea_band` (het gedrag tot 0.35.2, en nog overal de
    profieldefault) vallen samples onder `apnea_thresh` uit het masker. De
    bevestigde apneus staan dan al in `excl`, dus dit raakt alleen een korte
    bijna-stilstand (<10 s) MIDDEN in een hypopneu -- en knipt die kandidaat
    in twee stukken die elk de duureis missen. Zie
    profiles.hypopnea_mask_excludes_apnea_band.
    """
    mask = norm_smooth < hypop_thresh
    if exclude_apnea_band:
        mask &= ~(norm_smooth < apnea_thresh)
    return mask


def _breath_is_reduced(
    ratio: float, hypop_thresh: float, apnea_thresh: float,
    exclude_apnea_band: bool,
) -> bool:
    """Dezelfde schakelaar voor de ademteugregel van de gecorrigeerde pas."""
    return ratio < hypop_thresh and (ratio >= apnea_thresh or not exclude_apnea_band)


def _peak_mask(
    breaths: list, baseline: np.ndarray, sf: float, n: int, *,
    hypop_thresh: float, apnea_thresh: float, exclude_apnea_band: bool,
    min_consecutive: int, same_scale: bool = False,
    envelope: np.ndarray | None = None,
    breath_baseline: bool = False, breath_baseline_window_s: float = 120.0,
) -> np.ndarray:
    """Het ademteugmasker ("piekmasker") van de hypopneedetectie.

    Markeert reeksen van minstens `min_consecutive` opeenvolgende teugen
    waarvan de amplitude, gedeeld door de basislijn op het midden van de teug,
    onder `hypop_thresh` ligt.

    DE SCHALEN. `breaths[i]["amplitude"]` is piek-tot-dal van het
    bandgefilterde RUWE hypopneekanaal; `baseline` is het percentiel van de
    ENVELOPE van datzelfde kanaal. Gemeten op 10-11-2026 op een zuivere sinus:

    * één flowkanaal (envelope zonder wortel): piek-tot-dal 2A tegen een
      envelope A, verhouding 2,0 bij elke eenheid. "Onder 0,70" vraagt dan
      ongeveer 65 % daling in plaats van 30 %;
    * apart drukkanaal (envelope NA wortellinearisatie): de teugamplitude
      schaalt met de eenheid s, de envelope met de wortel ervan. De verhouding
      is ~1,64 x wortel(s) -- 0,05 bij s = 1e-3, 16 bij s = 100. Het masker is
      dan leeg of dekt vrijwel de hele opname, afhankelijk van de eenheid
      waarin het kanaal is opgeslagen.

    `same_scale=False` is dat gedrag, ongewijzigd (profielveld
    `peak_mask_same_scale`, default uit op elk profiel). `True` leest de
    amplitude van een teug uit `envelope` zelf (de mediaan over de teug), de
    reeks waaruit ook de basislijn komt: de verhouding is dan 1,0 bij rustige
    ademhaling, op beide montages en bij elke eenheid. GEMETEN EN WEERLEGD op
    13-11-2026: op echte opnames ligt de envelope mediaan op 0,2-0,6 van zijn
    eigen 95e-percentielbasislijn, het masker dekt 42-89 % van de nacht en de
    F1 van `aasm_v3_rec` zakt van 0,451 naar 0,310 (30 MESA-nachten).

    `breath_baseline=True` (profielveld `peak_mask_breath_baseline`, default
    uit) laat de envelope-basislijn los: de teugamplitude wordt gedeeld door
    de mediaan van de teugen in de `breath_baseline_window_s` seconden ervoor,
    zonder het onderste kwartiel van dat venster (zelfde regel als
    `breath.compute_breath_amplitudes`, met een tijdvenster in plaats van tien
    teugen). Teller en noemer zijn dezelfde grootheid, dus de verhouding is
    eenheidsvrij en 1,0 bij rustige ademhaling. Een teug met minder dan vijf
    voorgangers in het venster heeft geen basislijn en geldt als niet
    gereduceerd. `baseline` wordt op dit pad niet gelezen.
    """
    mask = np.zeros(n, dtype=bool)
    if not breaths:
        return mask
    if breath_baseline and same_scale:
        raise ValueError("breath_baseline en same_scale sluiten elkaar uit")
    if same_scale:
        if envelope is None:
            raise ValueError("same_scale=True vraagt de envelope van het "
                             "hypopneekanaal")
        amps = np.empty(len(breaths))
        for bi, br in enumerate(breaths):
            a = max(0, int(br["onset_s"] * sf))
            b = min(len(envelope), int((br["onset_s"] + br["duration_s"]) * sf))
            amps[bi] = float(np.median(envelope[a:b])) if b > a else np.nan
    else:
        amps = np.array([b["amplitude"] for b in breaths])
    if breath_baseline:
        onsets = np.array([b["onset_s"] for b in breaths], dtype=float)
        eerste = np.searchsorted(onsets, onsets - float(breath_baseline_window_s),
                                 side="left")
    reduced = []
    for bi, br in enumerate(breaths):
        if breath_baseline:
            venster = amps[eerste[bi]:bi]
            if len(venster) < 5:
                local_bl = 0.0                    # geen basislijn: ratio 1,0
            else:
                goed = venster[venster > np.percentile(venster, 25)]
                local_bl = float(np.median(goed if len(goed) > 2 else venster))
        else:
            mid_idx = int((br["onset_s"] + br["duration_s"]/2) * sf)
            mid_idx = min(mid_idx, len(baseline) - 1)
            local_bl = float(baseline[max(0, mid_idx)])
        ratio = amps[bi] / local_bl if local_bl > 1e-9 else 1.0
        reduced.append(_breath_is_reduced(
            ratio, hypop_thresh, apnea_thresh,
            exclude_apnea_band=exclude_apnea_band))
    i = 0
    while i < len(breaths):
        if not reduced[i]:
            i += 1
            continue
        j = i
        while j < len(breaths) and reduced[j]:
            j += 1
        if (j - i) >= min_consecutive:
            for k in range(i, j):
                br = breaths[k]
                s_idx = int(br["onset_s"] * sf)
                e_idx = int((br["onset_s"] + br["duration_s"]) * sf)
                mask[max(0, s_idx):min(n, e_idx)] = True
        i = j
    return mask


def _dynamic_baseline_excluding(
    flow_env: np.ndarray,
    sf: float,
    exclude: np.ndarray,
    window_s: float,
    percentile: float,
) -> np.ndarray:
    """`compute_dynamic_baseline`, maar zonder de samples in `exclude`.

    Zelfde ankers (elke 10 s), zelfde venster, zelfde stabiliteitsregel
    (`seg > 0,30 * anker`) en dezelfde np.interp. Met een leeg masker is de
    uitkomst identiek aan compute_dynamic_baseline(flow_env, sf, window_s,
    percentile). Een venster dat volledig in het masker valt, valt terug op
    zijn eigen samples: beter een opgeblazen anker dan geen anker.
    """
    win  = int(window_s * sf)
    n    = len(flow_env)
    step = max(1, int(sf * 10))
    keep = ~exclude

    sample_points   = np.arange(0, n, step)
    baseline_sparse = np.empty(len(sample_points))
    for idx, center in enumerate(sample_points):
        start = max(0, center - win // 2)
        end   = min(n, center + win // 2)
        seg   = flow_env[start:end][keep[start:end]]
        if seg.size == 0:
            seg = flow_env[start:end]
        anchor = np.percentile(seg, percentile)
        stable = seg[seg > 0.30 * anchor]
        baseline_sparse[idx] = (
            np.percentile(stable, percentile) if len(stable) > 10 else anchor
        )
    baseline = np.interp(np.arange(n), sample_points, baseline_sparse)
    return np.maximum(baseline, 1e-6)


def _recompute_baseline_with_recovery_excluded(
    flow_env: np.ndarray,
    sf: float,
    recovery_mask: np.ndarray,
    original_baseline: np.ndarray,
    min_recovery_fraction: float = 0.05,
    mode: str = "block",
    window_s: float = 300.0,
    percentile: float = 95.0,
    blend=None,
) -> np.ndarray:
    """
    Fix 1 -- herreken de hypopneebasislijn zonder de post-apneu-recovery.

    ``mode="interpolated"`` (profieldefault, zie
    profiles.recovery_baseline_mode): herreken de ijle ankers met de
    profielparameters `window_s`/`percentile` zonder de recovery-samples,
    één np.interp, en geef het resultaat aan `blend` -- de aanroeper levert
    daarin dezelfde stadium-/positiemenging die `original_baseline` kreeg.
    Zonder `blend` komt de kale dynamische basislijn terug.

    ``mode="block"`` is het gedrag tot 0.35.2, gepind op `mesa_shhs` en
    `chicago_1999`: alleen de ankers waar recovery-samples meer dan
    `min_recovery_fraction` van het venster bedekken worden herberekend, met
    een vast venster van 300 s en een vaste P95, en als VLAK blok van 10 s in
    de (verder geïnterpoleerde, gemengde) originele basislijn geschreven.
    Hoeveel ankers dat raakt hangt van de apneudichtheid af; het is geen
    vast percentage.
    """
    if mode == "interpolated":
        dyn = _dynamic_baseline_excluding(
            flow_env, sf, recovery_mask, window_s=window_s, percentile=percentile)
        return blend(dyn) if blend is not None else dyn
    if mode != "block":
        raise ValueError(
            f"recovery_baseline_mode must be 'interpolated' or 'block', got {mode!r}")

    step       = int(sf * 10)
    win        = int(sf * 300)
    min_stable = int(sf * 30)
    n          = len(flow_env)

    # Start met kopie van originele basislijn
    bl = original_baseline.copy()

    # Bouw sparse recovery-fractie vooraf (vectorized) om dure loop te vermijden
    sample_points = np.arange(0, n, step)
    # Gebruik rolling sum via cumsum voor snelle vensterfractie
    rm_cumsum = np.concatenate([[0], np.cumsum(recovery_mask)])

    for idx, center in enumerate(sample_points):
        start = max(0, center - win // 2)
        end   = min(n, center + win // 2)
        win_len = end - start

        # Snel controleren: hoeveel recovery-samples in dit venster?
        n_recovery = int(rm_cumsum[end] - rm_cumsum[start])
        if n_recovery < win_len * min_recovery_fraction:
            continue  # venster nauwelijks beïnvloed — sla over

        # Herbereken alleen voor dit anker
        seg    = flow_env[start:end]
        rm     = recovery_mask[start:end]
        stable = seg[~rm & (seg > 0)]
        if len(stable) < min_stable:
            continue

        p95    = float(np.percentile(stable, 95))
        thresh = 0.3 * p95
        above  = stable[stable > thresh]
        if len(above) > 0:
            bl[center : min(n, center + step)] = float(np.percentile(above, 95))

    return bl


def _spo2_cross_contaminated(
    onset_s: float,
    events_so_far: list,
    post_event_window_s: float = 15.0,
) -> bool:
    """
    Fix 2 — SpO2 kruiscontaminatie (v0.8.14: minder agressief).

    Controleer of het post-event SpO2-venster van het vorige event nog actief
    is bij het begin van het huidige event.

    v0.8.14: window verkleind van 30s naar 15s. Bij 30s werden bijna alle
    events bij matig OSAS geflagd → massale ondertelling van hypopnees.
    De flag is nu INFORMATIEF — de desaturatie wordt nog steeds berekend.

    "Vorige" is het event dat in de TIJD voorafgaat, niet het laatst
    toegevoegde. De hypopneedetector krijgt `events_so_far` binnen met alle
    apneus er al in en voegt zijn kandidaten achteraan toe; het laatste
    element is dan een apneu aan het eind van de nacht of de vorige hypopneu,
    maar zelden de buur. Daarom het maximum van de eindtijden over alle
    events die vóór `onset_s` beginnen.

    Returns True als de SpO2-koppeling mogelijk contaminated is.
    """
    if not events_so_far:
        return False
    vorige_eind = max(
        (ev["onset_s"] + ev["duration_s"] for ev in events_so_far
         if ev["onset_s"] < onset_s),
        default=None,
    )
    if vorige_eind is None:
        return False
    return (onset_s - vorige_eind) < post_event_window_s


def _flag_csr_events(
    events: list,
    csr_info: dict,
    tolerance_s: float = 12.0,
) -> list:
    """
    Fix 3 — Cheyne-Stokes AHI-inflatie.

    Markeer events waarvan het inter-event interval overeenkomt met de
    CSR-periodiciteit (±tolerance_s). Deze events vertegenwoordigen de
    hypopneu-fase van een CSR-cyclus, niet zelfstandige obstructieve events.

    Voegt veld ``csr_flagged: True`` toe aan overeenkomende events.
    Geeft de gemodificeerde eventlijst terug.
    """
    if not csr_info or not csr_info.get("csr_detected"):
        return events

    periodicity_s = float(csr_info.get("periodicity_s", 0) or 0)
    if periodicity_s < 20:  # onwaarschijnlijk / niet ingesteld
        return events

    modified = [dict(e) for e in events]

    # Bereken inter-event intervallen
    for i in range(1, len(modified)):
        prev_end = modified[i-1]["onset_s"] + modified[i-1]["duration_s"]
        iei      = modified[i]["onset_s"] - prev_end  # inter-event interval

        # Controleer of IEI overeenkomt met CSR-periodiciteit (of meervoud)
        for k in range(1, 4):  # tot 3 cycli
            if abs(iei - k * periodicity_s) < tolerance_s:
                modified[i]["csr_flagged"] = True
                modified[i-1]["csr_flagged"] = True
                break

    return modified


# ---------------------------------------------------------------------------
# Main detection function
# ---------------------------------------------------------------------------

def _get_ecg_assessment(ecg_data, tecg, r_peaks, thorax_raw, abdomen_raw,
                        sf_flow, sf_ecg, onset_idx, end_idx,
                        spectral_resolution: str = "event"):
    """Compute ECG-derived effort assessment for one event.

    Handles sample-rate conversion between flow and ECG signals: het ECG
    wordt op zijn eigen indices gelezen, de effortband op die van de flow
    (`onset_idx`/`end_idx` staan in flowsamples).
    """
    try:
        from .ecg_effort import ecg_effort_assessment
        # Convert flow-signal indices to ECG-signal indices
        ratio = sf_ecg / sf_flow if sf_flow > 0 else 1.0
        ecg_onset = int(onset_idx * ratio)
        ecg_end   = int(end_idx * ratio)
        ecg_end   = min(ecg_end, len(ecg_data) if ecg_data is not None else ecg_end)
        return ecg_effort_assessment(
            ecg=ecg_data, thorax_raw=thorax_raw, abdomen_raw=abdomen_raw,
            sf=sf_ecg, onset_idx=ecg_onset, end_idx=ecg_end,
            tecg=tecg, r_peaks=r_peaks,
            spectral_resolution=spectral_resolution,
            effort_sf=sf_flow, effort_onset_idx=onset_idx,
            effort_end_idx=end_idx,
        )
    except Exception as exc:
        logger.debug("ECG effort assessment failed for event %d-%d: %s",
                     onset_idx, end_idx, exc)
        return None


def detect_respiratory_events(
    flow_data:    np.ndarray,
    thorax_data:  np.ndarray | None,
    abdomen_data: np.ndarray | None,
    spo2_data:    np.ndarray | None,
    sf_flow:      float,
    sf_spo2:      float,
    hypno:        list,
    only_during_sleep: bool = True,
    artifact_epochs:   list | None = None,
    hypop_flow:        np.ndarray | None = None,
    sf_hypop:          float | None = None,
    pos_data:          np.ndarray | None = None,
    sf_pos:            float | None = None,
    csr_info:          dict | None = None,
    scoring_profile:   dict | None = None,
    ecg_data:          np.ndarray | None = None,
    sf_ecg:            float | None = None,
    signal_quality:    dict | None = None,
    apnea_on_thermistor: bool = False,
    hypopnea_subtype_aasm: bool = False,
    phase_angle_needs_effort: bool = False,
    #: (aan, schaal) -- zie profiles.shape_evidence_grading
    shape_evidence: tuple[bool, float] = (False, 1.0),
    two_pass: bool = False,
    two_pass_central_fraction: float = 0.15,
    two_pass_min_apneas: int = 5,
    #: Snurkkanaal voor AASM v3 VIII.D.2.a. `None` = niet gemeten, en dat is
    #: iets anders dan niet gesnurkt.
    snore_data:        np.ndarray | None = None,
    sf_snore:          float | None = None,
    _precomputed:      dict | None = None,
) -> dict:
    """
    Detect and classify apneas and hypopneas per AASM.

    Sensor assignment (AASM)
    ----------------------------
    ``flow_data``  : oronasal thermistor  -> apnea detection (cessation)
    ``hypop_flow`` : nasal pressure transducer -> hypopnea detection (more sensitive)
    If *hypop_flow* is None, *flow_data* is used for both (backward-compatible).

    Overschatting-correcties (v0.8.11)
    ------------------------------------
    1. Post-apnea hyperpnea basislijn: recovery-window uitgesloten uit basislijn.
    2. SpO₂ kruiscontaminatie: het event krijgt een vlag als het vorige
       post-event venster nog actief is (de nadir wordt wel toegewezen).
    3. Cheyne-Stokes: events gemarkeerd als ``csr_flagged`` via ``csr_info``.
    4. Borderline default: conf<0.40 events geteld als ``n_low_conf_borderline``.
    5. Artefact-flanken: post-gap exclusiemasker (15 s na uitval ≥10 s).

    Parameters
    ----------
    csr_info : dict, optional
        Output van ``detect_cheyne_stokes()``. Wordt gebruikt om events
        te markeren als onderdeel van een CSR-cyclus.

    Returns
    -------
    dict with keys: success, events, rejected_hypopneas, rejected_apneas,
    n_mmsd_rejected_apneas, summary, breath_analysis, dual_sensor, _breaths,
    error, error_type, n_gap_excluded, n_posthyperpnea_recovery_s.

    Bij een fout is ``success`` False en dragen ``error``/``error_type`` de
    oorzaak. Met ``PSGSCORING_STRICT=1`` wordt een TypeError, IndexError of
    ValueError opnieuw geworpen in plaats van gedegradeerd: een programmeerfout
    hoort in een test zichtbaar te zijn, niet als "nacht zonder events" terug
    te komen.
    """
    result: dict = {"success": False, "events": [], "summary": {}, "error": None,
                    "n_gap_excluded": 0, "n_posthyperpnea_recovery_s": 30}
    # Uitvalduur onder de maximale apneuduur zou een echte lange apneu als
    # sensoruitval wegnemen. Dat is een configuratiefout, geen "nacht zonder
    # events": buiten de try, zodat het altijd zichtbaar is.
    _prof = scoring_profile if isinstance(scoring_profile, dict) else {}
    _drop_min = _prof.get("FLOW_DROPOUT_MIN_S")
    if _drop_min is not None and float(_drop_min) <= float(
            _prof.get("APNEA_MAX_DUR_S", APNEA_MAX_DUR_S)):
        raise ValueError(
            f"FLOW_DROPOUT_MIN_S ({_drop_min}) moet boven de maximale apneuduur "
            f"({_prof.get('APNEA_MAX_DUR_S', APNEA_MAX_DUR_S)} s) liggen")
    _drop_mode = str(_prof.get("FLOW_DROPOUT_MODE") or "exclude")
    if _drop_mode not in FLOW_DROPOUT_MODES:
        raise ValueError(
            f"FLOW_DROPOUT_MODE ({_drop_mode!r}) is geen bekende werkwijze "
            f"({', '.join(sorted(FLOW_DROPOUT_MODES))})")
    _drop_uniq = str(_prof.get("FLOW_DROPOUT_CONFIRM_UNIQUE") or "strict")
    if _drop_uniq not in FLOW_DROPOUT_CONFIRM_UNIQUE:
        raise ValueError(
            f"FLOW_DROPOUT_CONFIRM_UNIQUE ({_drop_uniq!r}) is geen bekende regel "
            f"({', '.join(sorted(FLOW_DROPOUT_CONFIRM_UNIQUE))})")
    _drop_basis = str(_prof.get("FLOW_DROPOUT_CONFIRM_BASELINE") or "event")
    if _drop_basis not in FLOW_DROPOUT_CONFIRM_BASELINE:
        raise ValueError(
            f"FLOW_DROPOUT_CONFIRM_BASELINE ({_drop_basis!r}) is geen bekende "
            f"basislijn ({', '.join(sorted(FLOW_DROPOUT_CONFIRM_BASELINE))})")
    try:
        # ── Niet-eindige samples (codelezing 11-12-2026) ──
        # Tien NaN-samples in het flowkanaal gaven AHI 0,0 "normal" met
        # success=True: filtfilt smeert één NaN over het hele signaal uit.
        from .utils import nonfinite_gap_epochs, repair_nonfinite
        # Lange gaten zijn geen ademstilstand: de epochs die ze raken gaan
        # als artefact de detectie uit, vóór het overbruggen.
        _gap_ep, _gap_s = nonfinite_gap_epochs(flow_data, sf_flow)
        if hypop_flow is not None:
            _g2, _s2 = nonfinite_gap_epochs(hypop_flow, sf_hypop or sf_flow)
            _gap_ep, _gap_s = _gap_ep | _g2, max(_gap_s, _s2)
        if _gap_ep:
            artifact_epochs = sorted(set(artifact_epochs or []) | _gap_ep)
        flow_data, _n_nf, _nf_ok = repair_nonfinite(flow_data)
        _n_nf_h, _nf_ok_h = 0, True
        if hypop_flow is not None:
            hypop_flow, _n_nf_h, _nf_ok_h = repair_nonfinite(hypop_flow)
        result["input_checks"] = {
            "flow_nonfinite_samples": _n_nf,
            "flow_nonfinite_repaired": bool(_nf_ok),
            "hypop_flow_nonfinite_samples": _n_nf_h,
            "hypop_flow_nonfinite_repaired": bool(_nf_ok_h),
            "flow_longest_nonfinite_run_s": _gap_s,
            "n_flow_gap_epochs_excluded": len(_gap_ep),
        }
        if not (_nf_ok and _nf_ok_h):
            result["error"] = (
                "flowkanaal is voor meer dan de helft niet-eindig "
                f"({max(_n_nf, _n_nf_h)} samples NaN/inf); geen meting")
            return result
        if _n_nf or _n_nf_h:
            logger.warning("[resp] %d niet-eindige flowsamples lineair "
                           "overbrugd", _n_nf + _n_nf_h)

        # ── Effortbanden: lengte toetsen vóór er iets mee gerekend wordt ──
        # thorax/abdomen reizen zonder eigen samplefrequentie mee en delen
        # dus stilzwijgend sf_flow en de lengte van het flowkanaal. Klopte
        # dat niet, dan liep het tot een IndexError in _compute_effort_baseline
        # (booleaans masker langer dan de envelope), ving de buitenste except
        # die op, en kwam de HELE detectie terug als success=False met nul
        # events -- terwijl het flowkanaal gewoon te scoren was en alleen de
        # subtypering haar effort miste. Nu valt de band weg, met reden, en
        # draait de rest door. ECG heeft een eigen sf_ecg en wordt op index
        # geknipt in _get_ecg_assessment.
        _n_flow = len(flow_data)
        _effort_weg: list[str] = []
        _effort_len: dict[str, int] = {}
        if thorax_data is not None and len(thorax_data) != _n_flow:
            _effort_weg.append("thorax")
            _effort_len["thorax"] = len(thorax_data)
            thorax_data = None
        if abdomen_data is not None and len(abdomen_data) != _n_flow:
            _effort_weg.append("abdomen")
            _effort_len["abdomen"] = len(abdomen_data)
            abdomen_data = None
        if _effort_weg:
            result["effort_dropped"] = {
                "channels": _effort_weg,
                "reason": (
                    "length_mismatch: flow heeft %d samples, %s" % (
                        _n_flow, ", ".join(
                            f"{k} {v}" for k, v in _effort_len.items()))),
            }
            logger.warning(
                "[resp] effortband(en) %s weggelaten: %s -- subtypering loopt "
                "zonder effort door", _effort_weg,
                result["effort_dropped"]["reason"])

        # ── v0.8.15: Scoring profile → lokale drempels ────────────────────
        # v0.4.1: STABILITY_FILTER_CV + PEAK_MIN_CONSECUTIVE_BREATHS toegevoegd
        # voor monotonieherstel (zie SESSION_2026-04-26_summary.md)
        sp = scoring_profile or {}
        from .spo2 import nadir_time_axis_from_profile
        from .ecg_effort import spectral_resolution_from_profile
        _NADIR_AXIS = nadir_time_axis_from_profile(sp)
        _SPEC_RES   = spectral_resolution_from_profile(sp)
        # Idem: stadiumbasislijn op vloerlengte-hypnogrammen en DC-verwijdering
        # vóór de wortellinearisatie (review 11-10-2026).
        _STAGE_PARTIAL = bool(sp.get("STAGE_BASELINE_PARTIAL_EPOCHS", True))
        _LIN_DC        = bool(sp.get("LINEARISE_AFTER_DC_REMOVAL", False))
        # Zie profiles.peak_mask_same_scale: default uit op elk profiel.
        _PEAK_SAME_SCALE = bool(sp.get("PEAK_MASK_SAME_SCALE", False))
        # Zie profiles.peak_mask_breath_baseline: default uit op elk profiel.
        _PEAK_BREATH_BL = bool(sp.get("PEAK_MASK_BREATH_BASELINE", False))
        _HYPOP_THRESH  = sp.get("HYPOPNEA_THRESHOLD", HYPOPNEA_THRESHOLD)
        _DESAT_PCT     = sp.get("DESATURATION_DROP_PCT", DESATURATION_DROP_PCT)
        _POST_WIN      = sp.get("POST_EVENT_WINDOW_S", 45)
        _SMOOTH_S      = sp.get("HYPOPNEA_SMOOTH_S", HYPOPNEA_SMOOTH_S)
        _CONTAM_WIN    = sp.get("CROSS_CONTAM_WINDOW_S", 15.0)
        _USE_PEAK      = sp.get("USE_PEAK_DETECTION", True)
        _USE_SNAP      = sp.get("USE_BREATH_SNAP", False)  # v0.8.30: off by default
        # v0.22.0: ritmiek-as voor de eenkanaalsfallback; default uit.
        _USE_RHYTHM    = sp.get("SINGLE_CHANNEL_RHYTHM", False)
        _RHYTHM_FLOOR  = sp.get("SINGLE_CHANNEL_RHYTHM_AMP_FLOOR")
        # v0.11.0 (A4): the max-duration cap splits over-long events at a partial
        # recovery point. For genuinely long *central* apneas (CSA/Cheyne-Stokes,
        # which can exceed 90 s) this over-counts. AASM v3 imposes no maximum apnea
        # duration; the cap is a pragmatic artefact guard. It stays profile-default
        # (90 s / 60 s → byte-identical) but is now overridable per-site via env for
        # CSA-heavy montages, and events hitting the cap are flagged downstream.
        _APNEA_MAX     = float(os.environ.get("PSGSCORING_APNEA_MAX_DUR_S")
                               or sp.get("APNEA_MAX_DUR_S", APNEA_MAX_DUR_S))
        _HYPOP_MAX     = float(os.environ.get("PSGSCORING_HYPOPNEA_MAX_DUR_S")
                               or sp.get("HYPOPNEA_MAX_DUR_S", HYPOPNEA_MAX_DUR_S))
        # v0.4.1: monotonie-herstel parameters
        _STABILITY_CV  = sp.get("STABILITY_FILTER_CV", 0.45)
        _PEAK_MIN_BR   = sp.get("PEAK_MIN_CONSECUTIVE_BREATHS", 3)
        # v0.31.0: duurtolerantie. In ADEMTEUGEN (zie _breath_gap_seconds).
        # Env-override om beide armen te meten zonder de registry te muteren,
        # zelfde patroon als PSGSCORING_BASELINE_MODE. Onleesbaar -> profiel-
        # waarde met waarschuwing: stil op nul terugvallen zou een meting
        # ongeldig maken zonder dat het opvalt.
        _GAP_BREATHS   = float(sp.get("EVENT_GAP_TOLERANCE_BREATHS", 0.0))
        _env_gap = os.environ.get("PSGSCORING_EVENT_GAP_TOLERANCE_BREATHS")
        if _env_gap:
            try:
                _GAP_BREATHS = float(_env_gap)
            except ValueError:
                logger.warning(
                    "[resp] PSGSCORING_EVENT_GAP_TOLERANCE_BREATHS=%r is geen "
                    "getal; profielwaarde aangehouden", _env_gap)
        _QUAL_FRAC     = float(sp.get("EVENT_MIN_QUALIFYING_FRACTION", 0.90))
        # v0.31.1: de globale SpO2-basislijn-overname begrenzen. None = altijd
        # overnemen = bestaand gedrag. De parameter bestond al in
        # get_desaturation maar werd door niemand doorgegeven.
        _DESAT_GBL = sp.get("DESAT_GLOBAL_BL_MIN_LOCAL_PCT")
        _env_gbl = os.environ.get("PSGSCORING_DESAT_GLOBAL_BL_MIN_LOCAL_PCT")
        if _env_gbl:
            try:
                _DESAT_GBL = float(_env_gbl)
            except ValueError:
                logger.warning(
                    "[resp] PSGSCORING_DESAT_GLOBAL_BL_MIN_LOCAL_PCT=%r is geen "
                    "getal; profielwaarde aangehouden", _env_gbl)
        _DESAT_GBL = None if _DESAT_GBL is None else float(_DESAT_GBL)
        # 22-12-2026: overname alleen bij een lokale daling van minstens zoveel
        # procent. None = bestaand gedrag.
        _DESAT_GBL_DROP = sp.get("DESAT_GLOBAL_BL_MIN_LOCAL_DROP_PCT")
        _DESAT_GBL_DROP = None if _DESAT_GBL_DROP is None else float(_DESAT_GBL_DROP)
        _env_frac = os.environ.get("PSGSCORING_EVENT_MIN_QUALIFYING_FRACTION")
        if _env_frac:
            try:
                _QUAL_FRAC = float(_env_frac)
            except ValueError:
                logger.warning(
                    "[resp] PSGSCORING_EVENT_MIN_QUALIFYING_FRACTION=%r is "
                    "geen getal; profielwaarde aangehouden", _env_frac)
        result["scoring_thresholds"] = {
            "hypopnea_threshold": _HYPOP_THRESH,
            "desaturation_pct":   _DESAT_PCT,
            "post_event_win_s":   _POST_WIN,
            "smooth_s":           _SMOOTH_S,
            "cross_contam_win_s": _CONTAM_WIN,
            "use_peak_detection": _USE_PEAK,
            "stability_filter_cv": _STABILITY_CV,
            "peak_min_consecutive_breaths": _PEAK_MIN_BR,
            "event_gap_tolerance_breaths": _GAP_BREATHS,
            "event_min_qualifying_fraction": _QUAL_FRAC,
            "desat_global_bl_min_local_pct": _DESAT_GBL,
            "desat_global_bl_min_local_drop_pct": _DESAT_GBL_DROP,
        }

        # ── perf (v0.7.x): shared-preprocessing cache ────────────────────
        # The 3-profile AHI interval (pipeline.py) calls this function 4×
        # with the SAME signals but different profiles. Everything up to event
        # qualification (envelopes, dynamic baseline, position changes, MMSD,
        # effort/SpO2 baselines, breath detection) depends only on the raw
        # signals and on baseline params that are IDENTICAL across strict/
        # standard/sensitive — so it is byte-identical across the reruns.
        # A shared `_precomputed` dict lets the first call compute everything
        # (full result, unchanged) and the reruns reuse it. _cache(key, fn)
        # computes fn() once per key and reuses it on later calls.
        _pc = _precomputed if _precomputed is not None else {}

        # Elk profielveld dat de VOORBEWERKING binnengaat, in één sleutel.
        # De cache deelt envelopes, basislijnen, uitvalmaskers, effort-
        # basislijn en ademteugen tussen de sweep-armen, en dat is alleen
        # geldig zolang de sleutel alles draagt wat die waarden beïnvloedt.
        # Tot 0.35.2 ontbraken FLOW_GAP_SCALE_FREE (het uitvalmasker stond
        # onder een kale sleutel) en de basislijnvelden voor effort_bl (die
        # hangt via flow_norm van het basislijnvenster af). Een arm met een
        # afwijkend veld kreeg dan stil de waarde van de arm die het eerst
        # draaide. Elke cachesleutel draagt deze sleutel nu achter `::`; de
        # naam en zijn eigen suffix ervoor blijven staan als documentatie
        # van wat er in zit (en zodat `k.startswith("flow_env")` blijft
        # werken voor wie in de cache kijkt).
        #
        # Schaalvrije uitvaldetectie: profielvlag, default uit. De absolute
        # variant is op de neusdruk aantoonbaar dood (0,00 % van de samples op
        # mesa-sleep-0001) terwijl een losgeraakte canule ruist en dus als
        # aaneengesloten apneus scoort.
        _gap_sf = bool(sp.get("FLOW_GAP_SCALE_FREE", False))
        # Sensoruitval (profielveld flow_dropout_min_s, default None = uit):
        # een stuk dat langer dan de maximale apneuduur vlak ligt is een losse
        # sensor, geen reeks apneus. Zie `_sensor_dropout_mask`.
        _DROP_MIN = sp.get("FLOW_DROPOUT_MIN_S")
        _DROP_MIN = float(_DROP_MIN) if _DROP_MIN is not None else None
        # Werkwijze (18-12-2026): "exclude" haalt het uitvalstuk uit de
        # detectie; "confirm_desat" laat de detectie ongemoeid en meldt alleen
        # de blokken, waarna de pijplijn per event een eigen desaturatie eist
        # (postprocess.confirm_dropout_events).
        _DROP_EXCL = str(sp.get("FLOW_DROPOUT_MODE") or "exclude") == "exclude"
        # v0.5.1: profile-tunable baseline window/percentile
        _BL_WIN_S  = sp.get("BASELINE_WINDOW_S", 300)
        _BL_PCT    = sp.get("BASELINE_PERCENTILE", 95.0)
        # v0.19.0: the envelope axis. These MUST appear in every cache key
        # below that holds an envelope or anything derived from one. The cache
        # exists because the interval reruns share their preprocessing, and
        # that argument only holds while the preprocessing is profile-
        # independent — which the envelope stopped being. Without the key, a
        # group mixing envelope arms would score every arm on the first arm's
        # envelope and report a suspiciously tight interval.
        _ENV_METHOD = sp.get("ENVELOPE_METHOD", "hilbert")
        _ENV_FS     = sp.get("ENVELOPE_FS", None)
        # v0.20.0: wavelet denoising sits in bandpass_flow, so it changes the
        # filtered waveform that FOUR consumers read (envelope, MMSD, breath
        # detector, boundary snapping). It therefore belongs in the cache key
        # for the same reason the envelope method does.
        _DENOISE    = bool(sp.get("FLOW_WAVELET_DENOISE", False))
        _ENV_KEY    = f"{_ENV_METHOD}|{_ENV_FS}|dn{int(_DENOISE)}"
        _FORCE_LIN  = bool(sp.get("HYPOPNEA_FORCE_LINEARISATION", False))
        # Waar een ademteug in inspiratie en expiratie gesplitst wordt; zie
        # profiles.breath_phase_split. Zonder profiel het oude gedrag.
        _PHASE_SPLIT = str(sp.get("BREATH_PHASE_SPLIT", "midpoint"))
        _pre_key = "|".join(str(x) for x in (
            _ENV_KEY, _BL_WIN_S, _BL_PCT, int(_gap_sf), int(_FORCE_LIN),
            _PHASE_SPLIT, _DROP_MIN, int(_DROP_EXCL),
            # Codelezing 11-12-2026 (C12): deze twee voorbewerkingsvelden
            # ontbraken; een sweep-arm erfde dan de waarde van het profiel
            # dat de cache het eerst vulde.
            int(_STAGE_PARTIAL), int(_LIN_DC)))

        def _cache(_key, _fn):
            _key = f"{_key}::{_pre_key}"
            if _key not in _pc:
                _pc[_key] = _fn()
            return _pc[_key]

        # ── Fix 5: Artefact-flanken — post-gap exclusiemasker ─────────────
        gap_mask_ap, n_gaps = _cache(
            "gap_resp", lambda: _detect_signal_gaps(
                flow_data, sf_flow, scale_free=_gap_sf))
        result["n_gap_excluded"] = n_gaps
        if n_gaps > 0:
            logger.info("Fix5: %d signaaluitvalgaten gedetecteerd → post-gap masker actief", n_gaps)

        # ── v0.8.23: ECG-derived effort (TECG) — compute once ────────────
        _tecg = None
        _r_peaks = None
        _sf_ecg_local = sf_ecg or sf_flow
        if ecg_data is not None and len(ecg_data) > 0:
            try:
                from .ecg_effort import compute_tecg, detect_r_peaks
                _r_peaks = detect_r_peaks(ecg_data, _sf_ecg_local)
                _tecg = compute_tecg(ecg_data, _sf_ecg_local, _r_peaks)
                logger.info("TECG computed: %d R-peaks detected, signal length %d",
                            len(_r_peaks), len(_tecg))
            except Exception as exc:
                logger.warning("TECG computation failed: %s", exc)
                _tecg = None

        # ── Apnea-channel preprocessing (thermistor, no sqrt) ──────────────
        # De profielvelden hiervoor staan hierboven bij `_pre_key`.
        _DN_INFO: dict = {}
        flow_env = _cache(f"flow_env|{_ENV_KEY}", lambda: preprocess_flow(
            flow_data, sf_flow, is_nasal_pressure=False,
            envelope_method=_ENV_METHOD, envelope_fs=_ENV_FS,
            denoise=_DENOISE,
            denoise_info=_DN_INFO.setdefault("apnea_flow", {})))

        # MMSD – drift-independent apnea validation
        mmsd_norm = _cache(
            f"mmsd_norm|dn{int(_DENOISE)}",
            lambda: _compute_mmsd_norm(flow_data, sf_flow, result,
                                       denoise=_DENOISE))

        # Dynamic baseline → stage-specific → position-reset. The final baseline
        # and position changes (#4) are cached as one unit: all inputs (flow_env,
        # hypno, artifacts, position, identical baseline params) are profile-
        # independent across the interval profiles.
        def _build_baseline():
            _bl = compute_dynamic_baseline(
                flow_env, sf_flow, window_s=_BL_WIN_S, percentile=_BL_PCT)
            _bl = _apply_stage_baseline(flow_env, sf_flow, hypno,
                                        artifact_epochs, _bl, result,
                                        partial_epochs=_STAGE_PARTIAL)
            _pc_changes: list[dict] = []
            if pos_data is not None and sf_pos is not None:
                _bl, _pc_changes = _apply_position_reset(
                    _bl, flow_env, sf_flow, pos_data, sf_pos, result)
            return _bl, _pc_changes
        baseline, pos_changes = _cache(
            f"baseline_final|{_BL_WIN_S}|{_BL_PCT}|{_ENV_KEY}", _build_baseline)

        # Provenance van de denoising. Alleen aanwezig als het veld aan staat --
        # een leeg veld in de uitvoer zou suggereren dat er iets gemeten is.
        if _DENOISE:
            result["flow_wavelet_denoise"] = {
                k: v for k, v in _DN_INFO.items() if v}

        flow_norm = np.clip(flow_env / baseline, 0, 2)

        # ── Hypopnea-channel preprocessing (nasal pressure, with sqrt) ─────
        def _build_hypop():
            return _setup_hypop_channel(
                hypop_flow, sf_hypop, flow_env, baseline, flow_norm, sf_flow,
                hypno, artifact_epochs, pos_changes, pos_data, sf_pos, result,
                precomputed_hypop_baseline=baseline,
                # Identiteit komt van HIER, want alleen de aanroeper weet of
                # apneu en hypopnee op hetzelfde kanaal draaien. De oude
                # heuristiek binnen _setup_hypop_channel keek naar lengte en
                # samplefrequentie, en die zijn voor twee kanalen uit dezelfde
                # EDF altijd gelijk.
                hypop_is_same_channel=(
                    hypop_flow is flow_data
                    or (hypop_flow is not None and flow_data is not None
                        and hypop_flow.shape == flow_data.shape
                        and np.array_equal(hypop_flow, flow_data))
                ),
                baseline_window_s=_BL_WIN_S, baseline_percentile=_BL_PCT,
                force_linearisation=_FORCE_LIN,
                envelope_method=_ENV_METHOD, envelope_fs=_ENV_FS,
                denoise=_DENOISE,
                denoise_info=_DN_INFO.setdefault("hypop_flow", {}),
                stage_baseline_partial_epochs=_STAGE_PARTIAL,
                linearise_after_dc_removal=_LIN_DC,
            )
        hypop_env, hypop_norm, hypop_baseline, sf_hy = _cache(
            f"hypop|{_BL_WIN_S}|{_BL_PCT}|{_ENV_KEY}", _build_hypop)

        # ── Breath-by-breath analysis ────────────────────────────────────
        breaths, bb_apneas, bb_hypopneas = _cache(
            f"breaths|dn{int(_DENOISE)}|{_PHASE_SPLIT}", lambda: _run_breath_analysis(
                hypop_flow if hypop_flow is not None else flow_data,
                sf_hy, hypno, result, denoise=_DENOISE,
                phase_split=_PHASE_SPLIT,
            ))

        # Duurtolerantie in seconden. Kan pas HIER: de omrekening leest de
        # mediane ademteugduur van deze opname.
        _gap_s = _breath_gap_seconds(breaths, _GAP_BREATHS)
        _gap_stats_ap: dict = {}
        _gap_stats_hy: dict = {}
        if _gap_s > 0:
            logger.info(
                "[resp] duurtolerantie: %.1f ademteug(en) = %.2f s "
                "(mediane ademteugduur uit %d teugen), minimaal %.0f%% van de "
                "eventduur moet de drempel halen",
                _GAP_BREATHS, _gap_s, len(breaths or []), _QUAL_FRAC * 100)

        # ── Effort envelopes ─────────────────────────────────────────────
        thorax_env  = _cache(f"thorax_env|{_ENV_KEY}", lambda: (
            preprocess_effort(thorax_data, sf_flow, envelope_method=_ENV_METHOD,
                              envelope_fs=_ENV_FS)
            if thorax_data  is not None else None))
        abdomen_env = _cache(f"abdomen_env|{_ENV_KEY}", lambda: (
            preprocess_effort(abdomen_data, sf_flow, envelope_method=_ENV_METHOD,
                              envelope_fs=_ENV_FS)
            if abdomen_data is not None else None))
        effort_bl   = _cache(f"effort_bl|{_ENV_KEY}", lambda: _compute_effort_baseline(
            thorax_env, abdomen_env, flow_norm, sf_flow))

        # ── Global SpO2 baseline ─────────────────────────────────────────
        global_spo2_bl = _cache("global_spo2_bl", lambda: _global_spo2_baseline(
            spo2_data, sf_spo2, hypno, artifact_epochs))

        # ── Event masks ──────────────────────────────────────────────────
        sleep_mask_ap = build_sleep_mask(hypno, sf_flow, len(flow_norm),  artifact_epochs)
        sleep_mask_hy = build_sleep_mask(hypno, sf_hy,   len(hypop_norm), artifact_epochs)

        # Sensoruitval: referentie uit de slaap zelf (voor het uitvalmasker erin zit).
        _slaap_ap = sleep_mask_ap
        if _DROP_MIN is not None:
            _drop_ap, _iv_ap, _inf_ap = _sensor_dropout_mask(
                flow_data, sf_flow, _DROP_MIN, ref_mask=_slaap_ap, return_info=True)
            if _DROP_EXCL:
                gap_mask_ap = gap_mask_ap | _drop_ap
            _kanaal_ap = {
                "n": len(_iv_ap), "total_s": round(sum(d for _, d in _iv_ap), 1),
                "sleep_s": round(float(np.count_nonzero(_drop_ap & _slaap_ap)) / sf_flow, 1),
                "intervals_s": _iv_ap, "reference": _inf_ap["reference"],
                "n_flat_blocks": _inf_ap["n_flat_blocks"], "n_rhythm_kept": _inf_ap["n_rhythm_kept"]}
            result["flow_dropout"] = {
                "min_s": _DROP_MIN, "post_s": 15.0, "rhythm_min": 0.35,
                "mode": "exclude" if _DROP_EXCL else "confirm_desat",
                "apnea_channel": _kanaal_ap,
                "hypopnea_channel": dict(_kanaal_ap, same_channel=True)}
            if _iv_ap:
                logger.info("Sensoruitval op het apneukanaal: %d blok(ken), %.0f s (waarvan %.0f s slaap) uitgesloten",
                            len(_iv_ap), _kanaal_ap["total_s"], _kanaal_ap["sleep_s"])

        # Incorporate Fix 5 gap mask
        sleep_mask_ap = sleep_mask_ap & ~gap_mask_ap
        # Hypop gap mask: hergebruik flow gap mask als zelfde kanaal, anders apart berekenen
        if hypop_flow is None:
            gap_mask_hy = gap_mask_ap  # zelfde signaal, geen herberekening
        else:
            gap_mask_hy, _ = _detect_signal_gaps(hypop_flow, sf_hy,
                                                 scale_free=_gap_sf)
            if _DROP_MIN is not None:
                _drop_hy, _iv_hy, _inf_hy = _sensor_dropout_mask(
                    hypop_flow, sf_hy, _DROP_MIN, ref_mask=sleep_mask_hy, return_info=True)
                if _DROP_EXCL:
                    gap_mask_hy = gap_mask_hy | _drop_hy
                result["flow_dropout"]["hypopnea_channel"] = {
                    "n": len(_iv_hy), "total_s": round(sum(d for _, d in _iv_hy), 1),
                    "sleep_s": round(float(np.count_nonzero(_drop_hy & sleep_mask_hy)) / sf_hy, 1),
                    "intervals_s": _iv_hy, "same_channel": False, "reference": _inf_hy["reference"],
                    "n_flat_blocks": _inf_hy["n_flat_blocks"], "n_rhythm_kept": _inf_hy["n_rhythm_kept"]}
        sleep_mask_hy = sleep_mask_hy & ~gap_mask_hy

        # De apneudrempel hangt af van WELKE sensor de apneus draagt. De
        # neusdruk vergroot een flowdaling uit (het signaal loopt ongeveer met
        # het kwadraat van de flow), de thermistor niet: van 597 door mensen
        # gescoorde apneus haalt 50 % de drempel van 0,90 op de druk en 13 %
        # op de thermistor, terwijl de AUC apneu-vs-hypopneu gelijk is. Eén
        # drempel leest die twee schalen niet.
        #
        # Zonder profielwaarde verandert er niets: dan geldt APNEA_THRESHOLD
        # voor beide, zoals vóór 22-08-2026.
        _ap_thresh = APNEA_THRESHOLD
        if apnea_on_thermistor:
            # `_t` is hier al een FRACTIE VAN DE BASISLIJN (0,28 bij een
            # daling van 0,72): constants.py rendert het dataclassveld
            # flow_reduction_threshold_thermistor als 1 - daling, net als
            # HYPOPNEA_THRESHOLD. Alleen de env-override hieronder is als
            # DALING geschreven, zoals het dataclassveld, en wordt hier
            # omgerekend.
            _t = (scoring_profile or {}).get("APNEA_THRESHOLD_THERMISTOR")
            # Env-override voor metingen, zoals PSGSCORING_PLM_TIME_BASE en
            # PSGSCORING_AROUSAL_LGBM. Onleesbaar -> profielwaarde, met
            # waarschuwing: stil de verkeerde drempel hanteren maakt een
            # meting ongeldig zonder dat het opvalt.
            _env = os.environ.get("PSGSCORING_APNEA_REDUCTION_THERMISTOR")
            if _env:
                try:
                    _t = round(1.0 - float(_env), 4)
                except ValueError:
                    logger.warning(
                        "[resp] PSGSCORING_APNEA_REDUCTION_THERMISTOR=%r is "
                        "geen getal; profielwaarde aangehouden", _env)
            if _t is not None:
                _ap_thresh = float(_t)
                logger.info(
                    "[resp] apneus op de thermistor: drempel %.2f in plaats "
                    "van %.2f", _ap_thresh, APNEA_THRESHOLD)
        apnea_raw    = flow_norm  < _ap_thresh

        # v0.2.5/v0.8.30: bandpass-filtered flow for breath boundary snapping
        # Only computed when USE_BREATH_SNAP is True (sensitive profile only)
        _flow_filt_snap = (bandpass_flow(flow_data, sf_flow, denoise=_DENOISE)
                           if _USE_SNAP else None)

        # ── v0.8.14: AASM-conforme peak-gebaseerde hypopnea-detectie ─────
        # AASM: "peak signal excursions drop by ≥30%"
        # = per-ademhaling piek-amplitude, NIET continue envelope.
        # We combineren peak-mask met envelope-mask (OR) voor max. sensitiviteit.
        _smooth_win = max(1, int(_SMOOTH_S * sf_hy)) if _SMOOTH_S > 0 else 1

        # NOTE (v0.7.4): the initial hypopnea mask (peak + envelope + OR) is
        # intentionally NOT built here. The corrected pass below unconditionally
        # rebuilds peak_mask_corrected / envelope_mask_corrected /
        # hypopnea_raw_corrected (with post-apnea recovery excluded), and only
        # that corrected mask is consumed by _detect_hypopneas. The initial mask
        # was computed and then discarded — dead work (an extra breath-amplitude
        # pass plus two whole-record boolean masks, ×N per profile interval).
        # _MIN_CONSEC is retained here because the corrected pass reuses it.
        _MIN_CONSEC = sp.get("PEAK_MIN_CONSECUTIVE_BREATHS", 3)

        events: list[dict]    = []
        rejected: list[dict] = []
        # Apart van `rejected` (de hypopneekandidaten): die lijst voedt
        # REINSTATABLE_REJECTIONS en de ML-promotor, en een apneu die op MMSD
        # sneuvelt hoort daar niet via de achterdeur in terecht te komen.
        rejected_ap: list[dict] = []

        # ── Detect apneas ─────────────────────────────────────────────────
        events = _detect_apneas(
            apnea_raw, sleep_mask_ap, flow_env, flow_norm, baseline,
            sf_flow, sf_spo2, hypno,
            thorax_env, abdomen_env, thorax_data, abdomen_data, effort_bl,
            spo2_data, global_spo2_bl, mmsd_norm,
            max_dur_s=_APNEA_MAX,
            ecg_data=ecg_data, tecg=_tecg, r_peaks=_r_peaks,
            sf_ecg=_sf_ecg_local,
            flow_filt=_flow_filt_snap,
            signal_quality=signal_quality,  # v0.3.001 BUG2 gate,
            use_rhythm=_USE_RHYTHM,
            rhythm_amp_floor=_RHYTHM_FLOOR,
            gap_tolerance_s=_gap_s,
            min_qualifying_fraction=_QUAL_FRAC,
            gap_stats=_gap_stats_ap,
            desat_global_bl_min_local_pct=_DESAT_GBL,
            desat_global_bl_min_local_drop_pct=_DESAT_GBL_DROP,
            # Hetzelfde venster als de hypopneelus. Dit ontbrak, dus de
            # apneus draaiden op de default van 45 s ongeacht het profiel;
            # alleen aasm_v3_strict (30 s) merkt het verschil.
            post_event_win_s=_POST_WIN,
            phase_angle_needs_effort=phase_angle_needs_effort,
            shape_evidence=shape_evidence,
            two_pass=two_pass,
            rejected=rejected_ap,
            nadir_time_axis=_NADIR_AXIS,
            spectral_resolution=_SPEC_RES,
        )
        result["rejected_apneas"] = rejected_ap
        result["n_mmsd_rejected_apneas"] = len(rejected_ap)
        if rejected_ap:
            logger.info("MMSD: %d apneukandidaten afgewezen (restademhaling)",
                        len(rejected_ap))

        # ── Fix 1: Herbereken hypopnea-basislijn zonder post-apnea recovery ─
        RECOVERY_S = 30.0
        result["n_posthyperpnea_recovery_s"] = RECOVERY_S
        if events:
            recovery_mask = _build_postapnea_recovery_mask(
                events, len(hypop_env), sf_hy, recovery_s=RECOVERY_S
            )
            # Zie profiles.recovery_baseline_mode. Zonder profiel het oude
            # gedrag ("block"), zoals bij de andere voorbewerkingsvelden.
            _RECOV_MODE = str(sp.get("RECOVERY_BASELINE_MODE", "block"))

            def _meng_als_origineel(dyn):
                """Dezelfde stadium-/positiemenging die `hypop_baseline` kreeg.

                Gedeeld kanaal (`hypop_env is flow_env`): _build_baseline gaf
                compute_stage_baseline de dynamische basislijn mee en
                middelde; eigen kanaal: _setup_hypop_channel riep
                compute_stage_baseline zonder die basislijn aan. Daarna in
                beide gevallen de positiereset, als die er was. Elke stap
                valt stil terug, precies zoals het origineel.
                """
                bl = dyn
                try:
                    stage_bl = compute_stage_baseline(
                        hypop_env, sf_hy, hypno, artifact_epochs,
                        dynamic_baseline=dyn if hypop_env is flow_env else None,
                        partial_epochs=_STAGE_PARTIAL)
                    bl = (bl + stage_bl) / 2
                except Exception as e:
                    logger.debug("Fix1: stadiummenging overgeslagen: %s", e)
                if pos_data is not None and sf_pos is not None and pos_changes:
                    try:
                        pc_hy = [{**pc, "sample": int(pc["time_s"] * sf_hy)}
                                 for pc in pos_changes]
                        bl = reset_baseline_at_position_changes(
                            bl, hypop_env, sf_hy, pc_hy)
                    except Exception as e:
                        logger.debug("Fix1: positiereset overgeslagen: %s", e)
                return bl

            # Geef bestaande basislijn mee — geen dubbele berekening
            hypop_baseline_corrected = _recompute_baseline_with_recovery_excluded(
                hypop_env, sf_hy, recovery_mask,
                original_baseline=hypop_baseline,
                mode=_RECOV_MODE,
                window_s=_BL_WIN_S, percentile=_BL_PCT,
                blend=_meng_als_origineel,
            )
            n_recovery_samples = int(recovery_mask.sum())
            logger.info("Fix1: post-apnea recovery mask: %d samples uitgesloten uit basislijn "
                        "(%.1f%% van totaal)", n_recovery_samples,
                        100 * n_recovery_samples / max(len(hypop_env), 1))
        else:
            hypop_baseline_corrected = hypop_baseline

        # Herbereken hypop_norm met gecorrigeerde basislijn
        hypop_norm_corrected = np.clip(hypop_env / hypop_baseline_corrected, 0, 2)
        hypop_norm_corrected_smooth = uniform_filter1d(hypop_norm_corrected, _smooth_win)
        # Zie profiles.hypopnea_mask_excludes_apnea_band: True = oud gedrag,
        # op elk profiel, tot het gemeten is.
        _MASK_EXCL_AP = bool(sp.get("HYPOPNEA_MASK_EXCLUDES_APNEA_BAND", True))
        envelope_mask_corrected = _hypopnea_envelope_mask(
            hypop_norm_corrected_smooth, _HYPOP_THRESH, APNEA_THRESHOLD,
            exclude_apnea_band=_MASK_EXCL_AP)
        # v0.8.14: peak + envelope merge voor gecorrigeerde pass
        # Peak-mask herberekenen met gecorrigeerde basislijn
        # v0.2.8: same consecutive breath requirement as initial pass
        if _USE_PEAK and breaths and len(breaths) > 10:
            peak_mask_corrected = _peak_mask(
                breaths, hypop_baseline_corrected, sf_hy,
                len(hypop_norm_corrected),
                hypop_thresh=_HYPOP_THRESH, apnea_thresh=APNEA_THRESHOLD,
                exclude_apnea_band=_MASK_EXCL_AP,
                min_consecutive=_MIN_CONSEC,
                same_scale=_PEAK_SAME_SCALE, envelope=hypop_env,
                breath_baseline=_PEAK_BREATH_BL)
        else:
            peak_mask_corrected = np.zeros(len(hypop_norm_corrected), dtype=bool)
        hypopnea_raw_corrected = peak_mask_corrected | envelope_mask_corrected

        # ── Detect hypopneas (met gecorrigeerde basislijn + Fix 2 SpO₂) ───
        new_events, rejected = _detect_hypopneas(
            hypopnea_raw_corrected, sleep_mask_hy, hypop_env,
            hypop_norm_corrected, hypop_baseline_corrected,
            sf_hy, sf_flow, sf_spo2, hypno,
            thorax_env, abdomen_env, thorax_data, abdomen_data, effort_bl,
            spo2_data, global_spo2_bl, events,
            apply_spo2_crosscontam_fix=True,
            desat_pct=_DESAT_PCT,
            contam_win_s=_CONTAM_WIN,
            post_event_win_s=_POST_WIN,
            max_dur_s=_HYPOP_MAX,
            ecg_data=ecg_data, tecg=_tecg, r_peaks=_r_peaks,
            sf_ecg=_sf_ecg_local,
            flow_filt=_flow_filt_snap,
            breaths=breaths,
            signal_quality=signal_quality,  # v0.3.001 BUG2 gate,
            # v0.12.3+: profielgestuurde baseline. Default "rolling" = huidig
            # gedrag; HYPOPNEA_THRESHOLD is 1 - flow_reduction_threshold, dus
            # de vereiste daling volgt uit hetzelfde profielgetal.
            # Env-override zodat fase 4 beide standen kan meten zonder het
            # profiel te muteren; zelfde patroon als
            # PSGSCORING_AROUSAL_DERIVATION. Leeg = profielwaarde.
            baseline_mode=(os.environ.get("PSGSCORING_BASELINE_MODE")
                           or sp.get("BASELINE_MODE", "rolling")).strip().lower(),
            flow_reduction_threshold=1.0 - float(sp.get("HYPOPNEA_THRESHOLD", 0.70)),
            local_bl_cv_threshold=sp.get("LOCAL_BL_CV_THRESHOLD", 0.30),
            local_bl_strict_reduction=sp.get("LOCAL_BL_STRICT_RED", 30.0),
            # env wint van het profiel, zodat een meetharnas twee armen op
            # één cohort kan draaien -- zelfde patroon als de pipeline-vlaggen.
            local_bl_recovery_anchor=(
                os.environ.get("PSGSCORING_LOCAL_BASELINE_RECOVERY_ANCHOR") == "1"
                if os.environ.get("PSGSCORING_LOCAL_BASELINE_RECOVERY_ANCHOR") is not None
                else bool(sp.get("LOCAL_BASELINE_RECOVERY_ANCHOR", False))),
            # v0.5.0: profile-aware floors previously hard-coded
            local_bl_min_reduction_pct=sp.get("LOCAL_BL_MIN_REDUCTION_PCT", 20.0),
            local_bl_pre_win_s=sp.get("LOCAL_BL_PRE_WIN_S", 30.0),
            use_rhythm=_USE_RHYTHM,
            rhythm_amp_floor=_RHYTHM_FLOOR,
            gap_tolerance_s=_gap_s,
            min_qualifying_fraction=_QUAL_FRAC,
            gap_stats=_gap_stats_hy,
            desat_global_bl_min_local_pct=_DESAT_GBL,
            desat_global_bl_min_local_drop_pct=_DESAT_GBL_DROP,
            hypopnea_subtype_aasm=hypopnea_subtype_aasm,
            phase_angle_needs_effort=phase_angle_needs_effort,
            shape_evidence=shape_evidence,
            snore_data=snore_data, sf_snore=sf_snore,
            nadir_time_axis=_NADIR_AXIS,
            spectral_resolution=_SPEC_RES,
        )
        events = new_events

        # v0.2.8: Breath-amplitude stability filter
        # v0.4.1: STABILITY_FILTER_CV is nu profielafhankelijk (was hardcoded 0.45)
        # Bij stabiele ademhaling (lage CV van per-breath amplitudes)
        # worden hypopneeën afgewezen die normale variatie vertegenwoordigen.
        # Dit lost het over-counting probleem op bij normale patiënten (SN2, SN4).
        if breaths and len(breaths) > 20:
            events, rejected, n_stable_rejected = reject_stable_breathing(
                events, rejected, breaths,
                stability_cv=_STABILITY_CV,
                all_hypopnea_subtypes=bool(
                    sp.get("STABILITY_FILTER_ALL_HYPOPNEA_SUBTYPES", False)),
            )
            if n_stable_rejected:
                logger.info("v0.2.8: %d hypopneeën afgewezen door stabiele-ademhaling filter "
                            "(breath-amplitude CV < %.2f, profile-dependent)",
                            n_stable_rejected, _STABILITY_CV)
            result["n_stable_breathing_rejected"] = n_stable_rejected

        # v0.8.22: log lokale basislijn-rejecties
        n_local_rejected = sum(1 for r in rejected if "local_reduction" in str(r.get("reject_reason","")))
        if n_local_rejected:
            logger.info("v0.8.22: %d hypopnea-kandidaten afgewezen door lokale basislijn-validatie "
                        "(flow-reductie <20%% t.o.v. pre-event ademhaling)", n_local_rejected)
        result["n_local_baseline_rejected"] = n_local_rejected

        events.sort(key=lambda x: x["onset_s"])

        # ── Blok 1B: grenzen naar ademteuggrenzen snappen ──────────────────
        # Vóór de CSR-markering en vóór de summary, want dit beweegt duren en
        # dus elke telling die erop volgt. Default "envelope" = ongewijzigd.
        if str(sp.get("EVENT_BOUNDARIES", "envelope")).lower() == "breath":
            events, _snap = snap_events_to_breaths(
                events, breaths or [],
                hypopnea_min_duration_s=HYPOPNEA_MIN_DUR_S,
                apnea_min_duration_s=APNEA_MIN_DUR_S)
            result["event_boundary_snap"] = _snap
            if _snap["n_snapped"]:
                logger.info(
                    "1B: %d van %d eventgrenzen naar ademteugranden gesnapt "
                    "(mediane verschuiving onset %+.2f s, offset %+.2f s)",
                    _snap["n_snapped"], _snap["n_events"],
                    _snap["median_onset_shift_s"] or 0.0,
                    _snap["median_offset_shift_s"] or 0.0)

        # ── Fix 3: CSR event markering ─────────────────────────────────────
        if csr_info and csr_info.get("csr_detected"):
            events = _flag_csr_events(events, csr_info)
            n_csr_flagged = sum(1 for e in events if e.get("csr_flagged"))
            logger.info("Fix3: %d events gemarkeerd als mogelijk CSR-gerelateerd", n_csr_flagged)

        # Herkomst. Alleen aanwezig als de tolerantie werkelijk gedraaid
        # heeft; een leeg veld zou suggereren dat er iets gemeten is.
        if _gap_s > 0:
            result["event_gap_bridging"] = {
                "tolerance_breaths": _GAP_BREATHS,
                "tolerance_s":       safe_r(_gap_s, 2),
                "min_qualifying_fraction": _QUAL_FRAC,
                "apnea":     _gap_stats_ap,
                "hypopnea":  _gap_stats_hy,
            }

        # ── Tweepassagepoort (gebruikersbesluit 2026-09-04) ──────────────
        # NA alle her-classificaties en samenvoegingen, VOOR de summary in de
        # pipeline: de beslissing hoort over exact de events te gaan die
        # gerapporteerd worden.
        if two_pass and shape_evidence[0]:
            events, _tp_prov = apply_two_pass_gate(
                events,
                central_fraction=two_pass_central_fraction,
                min_apneas=two_pass_min_apneas)
            result["two_pass_gate"] = _tp_prov
        else:
            # alternatieven nooit naar buiten laten lekken
            for _e in events:
                _e.pop("_graded_alt", None)
        result["events"]             = events
        result["rejected_hypopneas"] = rejected
        result["summary"]            = _compute_summary(
            events, hypno, artifact_epochs, csr_info=csr_info,
            denominator=index_denominator_from_profile(scoring_profile))
        # v0.8.23: count ECG-reclassified events
        n_ecg_reclass = sum(
            1 for e in events
            if e.get("classify_detail", {}).get("ecg_assessment", {}).get("reclassify_as_central", False)
        )
        result["n_ecg_reclassified_central"] = n_ecg_reclass
        if n_ecg_reclass > 0:
            logger.info("ECG-TECG: %d events reclassified as central", n_ecg_reclass)
        result["success"]            = True

    except Exception as e:
        result["error"]      = str(e)
        result["error_type"] = type(e).__name__
        result["traceback"]  = traceback.format_exc()
        # Een programmeerfout die hier landt komt terug als success=False met
        # een lege eventlijst, en dat leest in de AHI-intervalsweep van de
        # pipeline als een arm met AHI 0. In productie is degraderen de juiste
        # keuze (de rest van het rapport blijft bruikbaar); in een test niet,
        # want dan meet de test een nul in plaats van de fout te zien.
        if (os.environ.get("PSGSCORING_STRICT") == "1"
                and isinstance(e, (TypeError, IndexError, ValueError))):
            raise
    return result


# ---------------------------------------------------------------------------
# AASM Rule 1A – arousal-coupled hypopnea qualification
#
# Naamgeving gecorrigeerd in v0.12.3+: de AASM plaatst het arousal-criterium
# in Rule **1A** (">=30% flowreductie EN (>=3% desaturatie OF arousal)").
# Rule 1B is juist de variant met >=4% desaturatie die arousals uitdrukkelijk
# UITSLUIT. De code had het omgekeerd. De oude namen blijven als alias
# bestaan (zie onderaan deze module en in de output), zodat YASAFlaskified
# en bestaande rapporten niet breken.
# ---------------------------------------------------------------------------

def split_long_events(
    events:   list,
    rejected: list,
    *,
    threshold_s: float | None,
    desat_onsets: "np.ndarray | list | None" = None,
    arousal_onsets: "np.ndarray | list | None" = None,
    min_duration_s: float = 10.0,
    edge_margin_s: float = 10.0,
) -> tuple[list, list, dict]:
    """Splits events langer dan `threshold_s` op fysiologische ankers.

    Zie `PostProcessingRules.split_events_longer_than_s`. Ankers zijn eerst
    desaturatie-onsets binnen het event, anders arousal-onsets; zonder anker
    blijft het event heel. Ankers binnen `edge_margin_s` van een van beide
    randen tellen niet mee, want die zouden een fragment opleveren dat per
    constructie onder de duurdrempel valt.

    Delen die de duurtoets niet halen gaan naar `rejected` met
    `reject_reason="split_fragment"`; ze worden niet weggegooid.

    Returns
    -------
    (events, rejected, stats)
    """
    stats = {"threshold_s": threshold_s, "n_candidates": 0, "n_split": 0,
             "n_parts": 0, "n_fragments_rejected": 0, "anchor_desat": 0,
             "anchor_arousal": 0}
    if threshold_s is None or not events:
        return events, rejected, stats

    des = np.sort(np.asarray(desat_onsets if desat_onsets is not None else [],
                             dtype=float))
    aro = np.sort(np.asarray(arousal_onsets if arousal_onsets is not None else [],
                             dtype=float))

    uit = []
    for e in events:
        t0 = float(e.get("onset_s", 0.0))
        dur = float(e.get("duration_s", 0.0))
        t1 = t0 + dur
        if dur <= threshold_s:
            uit.append(e)
            continue
        stats["n_candidates"] += 1

        lo, hi = t0 + edge_margin_s, t1 - edge_margin_s
        ankers = des[(des > lo) & (des < hi)]
        bron = "desaturation"
        if ankers.size == 0:
            ankers = aro[(aro > lo) & (aro < hi)]
            bron = "arousal"
        if ankers.size == 0:
            uit.append(e)          # geen anker: event blijft heel
            continue

        stats["anchor_desat" if bron == "desaturation" else "anchor_arousal"] += 1
        stats["n_split"] += 1
        randen = [t0, *[float(x) for x in ankers], t1]
        for a, b in zip(randen, randen[1:]):
            deel = dict(e)
            deel["onset_s"] = round(a, 2)
            deel["duration_s"] = round(b - a, 2)
            det = dict(deel.get("classify_detail") or {})
            det["split_from"] = {"onset_s": round(t0, 2),
                                 "duration_s": round(dur, 2)}
            det["split_anchor"] = bron
            deel["classify_detail"] = det
            if (b - a) < min_duration_s:
                deel["reject_reason"] = "split_fragment"
                rejected.append(deel)
                stats["n_fragments_rejected"] += 1
            else:
                uit.append(deel)
                stats["n_parts"] += 1
    return uit, rejected, stats


def snap_events_to_breaths(
    events: list,
    breaths: list,
    *,
    hypopnea_min_duration_s: float | None = None,
    apnea_min_duration_s: float | None = None,
) -> tuple[list, dict]:
    """Verschuif elke eventgrens naar de dichtstbijzijnde ademteuggrens.

    De cascadedetector legt een grens waar de envelope zijn drempel kruist, op
    de dalende flank en dus vóór de eerste duidelijk gereduceerde ademteug. Een
    scoorder markeert die ademteug zelf. Gemeten op PSG-IPA start de cascade
    hypopneus 2–5 s te vroeg, dezelfde richting op alle vijf opnames; zie
    `PostProcessingRules.event_boundaries`.

    **Nul gefitte parameters.** Er wordt niets bijgeschoven en niets
    gekalibreerd — de kandidaatgrenzen zijn uitsluitend de ademteuggrenzen die
    de bestaande detector al vond. Een naschuifconstante zou op vijf opnames
    gefit zijn en niet generaliseren.

    Een event dat zélf korter is dan één ademteug blijft ongewijzigd: snappen
    zou het naar een volledige ademteug oprekken en daarmee een duur veranderen
    die onder elke AASM-drempel hoort te blijven.

    En de omgekeerde kant: snappen mag een event ook niet ONDER zijn
    minimumduur trekken. Ligt de onset net vóór een rand en de offset net ná
    een rand, dan schuiven de grenzen naar elkaar toe en wordt 10,5 s 8,0 s --
    terwijl de >=10 s-eis al op de envelope-duur getoetst is. Met
    `hypopnea_min_duration_s`/`apnea_min_duration_s` blijven in dat geval de
    envelope-grenzen staan en telt `n_kept_min_duration` het; zonder die
    argumenten is het gedrag ongewijzigd.

    Returns
    -------
    (events, stats) — nieuwe lijst, originelen niet gemuteerd.
    """
    stats = {"n_events": len(events), "n_snapped": 0, "n_unchanged": 0,
             "n_kept_min_duration": 0,
             "median_onset_shift_s": None, "median_offset_shift_s": None}
    if not events or not breaths:
        stats["n_unchanged"] = len(events)
        return events, stats

    randen = np.unique(np.concatenate([
        np.array([b["onset_s"] for b in breaths], dtype=float),
        np.array([b["onset_s"] + b["duration_s"] for b in breaths], dtype=float),
    ]))
    if randen.size < 2:
        stats["n_unchanged"] = len(events)
        return events, stats

    def _dichtstbij(t: float) -> float:
        """De ademteuggrens die het dichtst bij `t` ligt."""
        i = int(np.searchsorted(randen, t))
        kandidaten = [j for j in (i - 1, i) if 0 <= j < randen.size]
        beste = min(kandidaten, key=lambda j: abs(float(randen[j]) - t))
        return float(randen[beste])

    uit, do, df = [], [], []
    for e in events:
        t0 = float(e.get("onset_s", 0.0))
        t1 = t0 + float(e.get("duration_s", 0.0))
        n0, n1 = _dichtstbij(t0), _dichtstbij(t1)
        # Een event dat zélf korter is dan één ademteug blijft ongemoeid.
        # Snappen zou het naar een volledige ademteug OPREKKEN, en daarmee een
        # duur veranderen die onder elke AASM-drempel hoort te blijven. De
        # toets staat op de oorspronkelijke lengte, niet op de gesnapte.
        if (t1 - t0) < float(np.median(np.diff(randen))) or n1 <= n0:
            uit.append(e)
            stats["n_unchanged"] += 1
            continue
        _min = (hypopnea_min_duration_s if "hypopnea" in str(e.get("type", ""))
                else apnea_min_duration_s)
        if _min is not None and (n1 - n0) < _min <= (t1 - t0):
            # De envelope-duur haalde het minimum, de gesnapte niet: dan is
            # snappen geen verfijning van de grens maar een tweede duurtoets
            # met een andere uitkomst. Envelope-grenzen houden.
            uit.append(e)
            stats["n_kept_min_duration"] += 1
            continue
        nieuw = dict(e)
        nieuw["onset_s"] = round(n0, 2)
        nieuw["duration_s"] = round(n1 - n0, 2)
        nieuw.setdefault("classify_detail", {})
        if isinstance(nieuw["classify_detail"], dict):
            nieuw["classify_detail"] = dict(nieuw["classify_detail"])
            nieuw["classify_detail"]["boundaries"] = "breath"
            nieuw["classify_detail"]["envelope_onset_s"] = round(t0, 2)
            nieuw["classify_detail"]["envelope_offset_s"] = round(t1, 2)
        uit.append(nieuw)
        stats["n_snapped"] += 1
        do.append(n0 - t0)
        df.append(n1 - t1)

    if do:
        stats["median_onset_shift_s"] = round(float(np.median(do)), 3)
        stats["median_offset_shift_s"] = round(float(np.median(df)), 3)
    return uit, stats


def bridge_event_gaps(
    mask: np.ndarray,
    sf: float,
    max_gap_s: float,
    min_event_s: float,
    min_qualifying_fraction: float = 0.90,
    stats: dict | None = None,
) -> np.ndarray:
    """Laat een korte onderbreking een event niet VERNIETIGEN.

    De detectoren labelen AANEENGESLOTEN runs onder de amplitudedrempel. Eén
    ademteug die de drempel niet haalt knipt een event daarmee doormidden, en
    twee helften van elk ~7 s sneuvelen allebei op de eis van >=10 s: het event
    verdwijnt volledig in plaats van iets korter te worden.

    Zo bedoelt de AASM het niet. Voor apneus staat het er letterlijk -- ten
    minste 90 % van de EVENTDUUR moet aan de amplitudereductie voldoen, wat de
    resterende 10 % vrijgeeft. Voor hypopneus volgt hetzelfde uit de
    duurdefinitie: van de nadir van de laatste normale ademteug tot de eerste
    die de basislijn benadert, en die kapt niet af bij de eerste sample die de
    drempel mist.

    DRIE voorwaarden, en de derde is de belangrijkste:

    1. ``max_gap_s`` -- wat overbrugd MAG worden.
    2. ``min_qualifying_fraction`` -- wat het resultaat nog IS. Zonder deze eis
       groeit een reeks korte reducties met steeds een gaatje ertussen aan
       elkaar tot één lang "event" waarin de meerderheid van de tijd normaal
       geademd wordt. Gemeten tegen het ORIGINELE masker: overbrugde samples
       tellen in de noemer en niet in de teller, zodat elke overbrugging het
       oordeel strenger maakt.
    3. ``min_event_s`` -- GEEN van beide zijden mag de minimale eventduur al
       halen. Dit is de voorwaarde die de vlag doet wat hij belooft en niets
       meer. Zonder haar plakt de brug de laagamplitude-ademhaling ná een event
       eraan vast: op een gecontroleerde fixture groeide een event van 30,9 s
       naar 37,3 s door een run van 3,7 s op 2,6 s afstand op te slokken. Dat
       event was al geldig; er viel niets te repareren.

    Daaruit volgt een eigenschap die deze functie bruikbaar maakt in een
    validatie: de vlag kan alleen events TOEVOEGEN die de drempel had
    weggeknipt. Hij kan geen bestaand event verlengen en geen twee geldige
    events tot één samenvoegen -- twee reducties van 14 s met een volledige
    herstelademteug ertussen blijven twee events, wat ook is wat een scoorder
    daar ziet. De richting van het effect staat dus vóór de meting vast, en een
    uitkomst die de andere kant op wijst is per definitie een fout in de meting
    of in deze redenering, niet een verrassing in de data.

    Links naar rechts, greedy en dus deterministisch: dezelfde invoer geeft
    hetzelfde masker, ongeacht in welke volgorde de gaten toevallig liggen. Een
    keten van drie te korte fragmenten levert daardoor één geldig event plus een
    gestrand restant, niet één maximaal event; zodra er een geldig event ligt
    stopt de groei. Bewust: doorgroeien zou voorwaarde 3 langs de achterdeur
    weer opheffen.

    ``max_gap_s <= 0`` geeft het masker ONGEWIJZIGD terug -- dezelfde array,
    geen kopie. Dat is de default, en daarmee is byte-identiek gedrag geen
    belofte maar een eigenschap van het pad.
    """
    if stats is not None:
        stats.setdefault("max_gap_s", float(max_gap_s))
        stats.setdefault("min_event_s", float(min_event_s))
        stats.setdefault("min_qualifying_fraction", float(min_qualifying_fraction))
        stats.setdefault("n_bridged", 0)
        stats.setdefault("n_runs_before", None)
        stats.setdefault("n_runs_after", None)
    if max_gap_s <= 0 or min_qualifying_fraction <= 0:
        return mask
    max_gap = round(max_gap_s * sf)
    if max_gap < 1:
        return mask
    min_event = round(min_event_s * sf)

    lab, n = label(mask)
    if stats is not None:
        stats["n_runs_before"] = n
        stats["n_runs_after"] = n
    if n < 2:
        return mask
    runs = [(sl[0].start, sl[0].stop) for sl in find_objects(lab) if sl is not None]

    out = mask.copy()
    n_bridged = 0
    cur_start, cur_stop = runs[0]
    qual = cur_stop - cur_start
    for nxt_start, nxt_stop in runs[1:]:
        if ((nxt_start - cur_stop) <= max_gap
                and (cur_stop - cur_start) < min_event      # links nog niet geldig
                and (nxt_stop - nxt_start) < min_event):    # rechts nog niet geldig
            new_len  = nxt_stop - cur_start
            new_qual = qual + (nxt_stop - nxt_start)
            if new_qual >= min_qualifying_fraction * new_len:
                out[cur_stop:nxt_start] = True
                cur_stop = nxt_stop
                qual = new_qual
                n_bridged += 1
                continue
        cur_start, cur_stop = nxt_start, nxt_stop
        qual = cur_stop - cur_start

    if stats is not None:
        stats["n_bridged"] = n_bridged
        stats["n_runs_after"] = n - n_bridged
    return out


def _breath_gap_seconds(breaths: list | None, n_breaths: float,
                        fallback_s: float = 4.0) -> float:
    """Reken een tolerantie in ADEMTEUGEN om naar seconden.

    In ademteugen en niet in seconden, om dezelfde reden waarom de RIP-poort
    schaalvrij moest worden: 4 s is bij een ademfrequentie van 30/min twee
    ademteugen en bij 10/min nog geen halve. Een vaste seconde-grens meet dan de
    ademfrequentie van de patient in plaats van "een herstelademteug".

    Bij minder dan tien gemeten ademteugen bestaat er geen bruikbare mediaan en
    valt de omrekening terug op ``fallback_s`` per ademteug -- expliciet, want
    stilzwijgend nul teruggeven zou de vlag uitzetten zonder dat iets dat meldt.
    """
    if n_breaths <= 0:
        return 0.0
    durs = [float(b["duration_s"]) for b in (breaths or [])
            if b.get("duration_s")]
    med = float(np.median(durs)) if len(durs) >= 10 else float(fallback_s)
    return float(n_breaths) * med


def reject_stable_breathing(
    events:   list,
    rejected: list,
    breaths:  list,
    *,
    stability_cv: float,
    all_hypopnea_subtypes: bool = False,
    win_s:        float = 120.0,
    min_breaths:  int = 10,
) -> tuple[list, list, int]:
    """Wijs hypopneus af waar de ademamplitude eromheen stabiel is.

    Bij een lage variatiecoëfficiënt van de per-breath amplitudes is een
    "reductie" waarschijnlijk normale variatie. Ingevoerd in v0.2.8 tegen
    overtelling bij normale patiënten.

    `all_hypopnea_subtypes` bepaalt WELKE events het filter überhaupt ziet. De
    oorspronkelijke code vergeleek exact met `"hypopnea"`, waardoor
    `hypopnea_central`, `hypopnea_mixed` en `hypopnea_uncertain` eraan
    ontsnapten — en dus ook: of het filter draait hing af van of de
    effortclassificatie een subtype kon toekennen, en daarmee van de
    RIP-poort. Zie `PostProcessingRules.stability_filter_all_hypopnea_subtypes`
    voor de meting op beide cohorten.

    Deze functie staat los omdat ze anders onbereikbaar diep in
    `detect_respiratory_events` zit: een test moest dan eerst een volledige
    detectie door de cascade praten, en een fixture die geen events oplevert
    laat de test leeg slagen in plaats van falen.

    Returns
    -------
    (events, rejected, n_afgewezen)
    """
    if not breaths or not events:
        return events, rejected, 0
    amps = np.array([b["amplitude"] for b in breaths], dtype=float)
    onsets = np.array([b["onset_s"] for b in breaths], dtype=float)

    def _is_hypopnea(ev):
        t = str(ev.get("type", ""))
        return ("hypopnea" in t) if all_hypopnea_subtypes else (t == "hypopnea")

    n_afgewezen = 0
    behouden = []
    for ev in events:
        if not _is_hypopnea(ev):
            behouden.append(ev)
            continue
        ev_mid = ev["onset_s"] + ev["duration_s"] / 2
        local = amps[(onsets >= ev_mid - win_s) & (onsets <= ev_mid + win_s)]
        if len(local) >= min_breaths:
            gem = float(np.mean(local))
            local_cv = float(np.std(local) / gem) if gem > 1e-9 else 1.0
            if local_cv < stability_cv:
                n_afgewezen += 1
                rejected.append({
                    # type/stage/epoch are required by downstream consumers of
                    # rejected candidates: ML promotion (mesa_shhs) feeds them
                    # straight into _compute_summary (reads ["type"]) and Rule
                    # 1B reinstatement reads ["stage"]/["epoch"]. Omitting them
                    # crashes those paths.
                    "type": ev.get("type", "hypopnea"),
                    "onset_s": ev["onset_s"],
                    "duration_s": ev["duration_s"],
                    "stage": ev.get("stage"),
                    "epoch": ev.get("epoch"),
                    "desat": ev.get("desat"),
                    "min_spo2": ev.get("min_spo2"),
                    "reject_reason":
                        f"stable_breathing_cv_{local_cv:.2f}<{stability_cv:.2f}",
                })
                continue
        behouden.append(ev)
    return behouden, rejected, n_afgewezen


def limit_events_per_desaturation(
    events:   list,
    rejected: list,
    spo2:     "np.ndarray | None",
    sf_spo2:  float,
    hypno:    list,
    *,
    max_events: int | None,
    drop_pct:   float = 3.0,
    post_win_s: float = 45.0,
    epoch_len_s: float = 30.0,
) -> tuple[list, list, dict]:
    """Begrens hoe vaak één desaturatie een hypopnee mag bevestigen.

    Zie `PostProcessingRules.max_events_per_desaturation` voor het waarom. Kort:
    elke kandidaat toetst zijn desaturatie-eis in zijn eigen nazoekvenster, dus
    twee kandidaten kort na elkaar kunnen dezelfde daling opvoeren. Deze pas
    groepeert de op desaturatie bevestigde hypopneus per werkelijke
    desaturatie-episode, houdt de `max_events` met de hoogste `p_scored` en
    degradeert de rest.

    Degraderen, niet verwijderen: de rest gaat naar `rejected` met
    `reject_reason="desat_reuse_limit"` en behoudt al zijn velden, zodat de
    ML-promotie en de visuele controle er nog bij kunnen en de ingreep
    telbaar blijft.

    Alleen de desaturatietak. Een event zonder gemeten desaturatie, of met een
    ondiepere dan `drop_pct`, is op een arousal bevestigd en blijft ongemoeid.

    Returns
    -------
    (events, rejected, stats) — bij `max_events=None` onveranderd doorgegeven.
    """
    # `n_events_grouped` en `n_groups` staan hier zodat "geen hergebruik" te
    # onderscheiden is van "er is nooit iets gegroepeerd". Zonder die twee
    # ziet een niet-aangesloten koppeling er uit als een schone nulmeting.
    stats = {"limit": max_events, "n_desaturations": 0, "n_events_grouped": 0,
             "n_groups": 0, "n_groups_over_limit": 0, "n_degraded": 0,
             "max_group_size": 0}
    if max_events is None or max_events < 1 or spo2 is None or not events:
        return events, rejected, stats

    sleep = np.zeros(len(spo2), dtype=bool)
    for ep, st in enumerate(hypno):
        if st in ("N1", "N2", "N3", "R"):
            a = int(ep * epoch_len_s * sf_spo2)
            b = int((ep + 1) * epoch_len_s * sf_spo2)
            if a < len(sleep):
                sleep[a:min(b, len(sleep))] = True
    if not sleep.any():
        return events, rejected, stats

    desats = detect_desaturations(np.asarray(spo2, dtype=float), sf_spo2,
                                  sleep, drop_pct=drop_pct)
    stats["n_desaturations"] = len(desats)
    if not desats:
        return events, rejected, stats
    d_start = np.array([float(d["onset_s"]) for d in desats])
    d_end = d_start + np.array([float(d["duration_s"]) for d in desats])

    def _depth(e):
        v = e.get("desaturation_pct")
        if v is None:
            v = e.get("desat")
        return None if v is None else float(v)

    # Groepeer op de desaturatie die het nazoekvenster van dit event het
    # sterkst overlapt. Geen overlap = arousal-bevestigd = ongemoeid.
    groepen: dict[int, list[int]] = {}
    for k, e in enumerate(events):
        if "hypopnea" not in str(e.get("type", "")):
            continue
        d = _depth(e)
        if d is None or d < drop_pct:
            continue
        t0 = float(e.get("onset_s", 0.0))
        t1 = t0 + float(e.get("duration_s", 0.0)) + post_win_s
        ov = np.minimum(d_end, t1) - np.maximum(d_start, t0)
        if ov.size == 0 or ov.max() <= 0:
            continue
        groepen.setdefault(int(ov.argmax()), []).append(k)

    stats["n_groups"] = len(groepen)
    stats["n_events_grouped"] = sum(len(v) for v in groepen.values())
    stats["max_group_size"] = max((len(v) for v in groepen.values()), default=0)

    weg: set[int] = set()
    for _di, idx in groepen.items():
        if len(idx) <= max_events:
            continue
        stats["n_groups_over_limit"] += 1
        # Hoogste p_scored wint; bij gelijkspel de vroegste, zodat de uitkomst
        # niet van de sorteerstabiliteit afhangt.
        idx.sort(key=lambda k: (-float(events[k].get("p_scored")
                                       or events[k].get("confidence") or 0.0),
                                float(events[k].get("onset_s", 0.0))))
        weg.update(idx[max_events:])

    if not weg:
        return events, rejected, stats

    stats["n_degraded"] = len(weg)
    gedegradeerd = []
    for k in sorted(weg):
        e = dict(events[k])
        e["reject_reason"] = "desat_reuse_limit"
        gedegradeerd.append(e)
    behouden = [e for k, e in enumerate(events) if k not in weg]
    return behouden, list(rejected) + gedegradeerd, stats


#: Welke afgewezen kandidaten de arousal-tak van Rule 1A mag herbeoordelen.
#:
#: De AASM stelt de flowreductie (>=30 %) en de duur (>=10 s) in BEIDE takken
#: verplicht; alleen de BEVESTIGING is een disjunctie (>=3 % desaturatie OF
#: arousal). Een kandidaat die op de amplitude of de duur sneuvelde is dus geen
#: Rule 1A-kandidaat, en een arousal kan daar niets aan toevoegen.
#:
#: De lege string dekt de historische vorm zonder ``reject_reason``: die kwam
#: uitsluitend uit de desaturatietoets. Externe aanroepers die hun eigen
#: kandidaten aanleveren blijven daarmee werken.
#:
#: Een ALLOW-list en niet een deny-list: een afwijzingsgrond die later
#: bijkomt en hier niet in staat wordt niet hersteld. Dat is de veilige kant
#: -- de omgekeerde fout laat een event stil terugkeren dat een verplicht
#: criterium niet haalde, en dat is exact de fout die deze constante repareert.
#:
#: Het stabiele-ademhalingsfilter staat er BEWUST niet in. Dat filter ziet
#: alleen events die hun desaturatie al hadden; het is een kwaliteitsveto
#: bovenop de AASM, geen ontbrekend criterium. Zo'n veto via de arousal-tak
#: ongedaan maken zou het filter uitschakelen voor elk event met toevallig een
#: arousal in de buurt, zonder dat iets dat meldt.
REINSTATABLE_REJECTIONS: frozenset[str] = frozenset({"", "no_desaturation"})


def reinstate_rule1a_arousal_hypopneas(
    rejected:       list,
    arousal_events: list,
    resp_events:    list,
    hypno:          list,
    breaths:        list | None = None,
    arousal_window_s: float | None = None,
    gap_max_breaths: int = 1,
    stats:          dict | None = None,
    graded_candidates: list | None = None,
    graded_min_proba: float = 0.50,
    min_flow_reduction_pct: float | None = None,
    max_duration_s: float | None = None,
    min_local_reduction_pct: float | None = None,
) -> tuple[list, list]:
    """
    Reinstate hypopnea candidates that are coupled to an arousal
    (the arousal limb of AASM Rule 1A; older text and the output key
    `rule1b_reinstated` call it 1B).

    v0.8.1 improvement: if more than one complete breath cycle occurs between
    event termination and arousal onset, the coupling is classified as
    coincidental and the candidate is *not* reinstated.

    Parameters
    ----------
    rejected       : candidates from detect_respiratory_events. Alleen
                     kandidaten waarvan de ``reject_reason`` in
                     ``REINSTATABLE_REJECTIONS`` staat worden beoordeeld: de
                     arousal vervangt het BEVESTIGINGSCRITERIUM, niet de
                     flowreductie of de duur. Wat er buiten valt komt met
                     reden in ``stats["ineligible_by_reason"]``.
    arousal_events : detected arousals (from arousal_analysis module)
    resp_events    : existing Rule 1A events (list to extend)
    hypno          : string hypnogram
    breaths        : breath dicts from the respiratory analysis (optional)

    Returns
    -------
    (reinstated_events, all_events_sorted)
    """
    if not rejected or (not arousal_events and not graded_candidates):
        return [], resp_events

    arousal_times = [
        (float(a.get("onset_s", 0)), float(a.get("duration_s", 3)))
        for a in arousal_events
    ]
    # Gegradeerde Rule 1B: kandidaten met p >= graded_min_proba mogen een
    # hypopneu BEVESTIGEN maar komen nergens anders binnen -- niet in de
    # arousal-index, niet in de eventlijst. Een bevestiging vraagt minder
    # zekerheid dan een telling; de provenance (coupled_arousal_proba) houdt
    # elk gegradeerd gekoppeld event herkenbaar. Volle events winnen altijd.
    graded_times = sorted(
        (float(c.get("onset_s", 0.0)), float(c.get("proba", 0.0)))
        for c in (graded_candidates or [])
        if float(c.get("proba", 0.0)) >= float(graded_min_proba))
    breath_onsets = (
        sorted(b["onset_s"] for b in breaths if b.get("amplitude", 0) > 0)
        if breaths else None
    )
    # v0.5.0: profile-aware arousal-coupling window. Caller may pass an
    # explicit value via `arousal_window_s` (mesa_shhs profile sets 5.0);
    # otherwise the legacy module-level constant is used.
    _arousal_win = (RULE1B_AROUSAL_WINDOW_S if arousal_window_s is None
                    else float(arousal_window_s))

    n_tested = n_coupled = n_graded = 0
    n_ineligible = 0
    ineligible: dict[str, int] = {}
    n_gate = 0
    gate_by_reason: dict[str, int] = {}
    reinstated: list[dict] = []
    for cand in rejected:
        reden = str(cand.get("reject_reason") or "")
        if reden not in REINSTATABLE_REJECTIONS:
            n_ineligible += 1
            ineligible[reden] = ineligible.get(reden, 0) + 1
            continue
        # Kandidaatpoort (orakel-decompositie 17-09-2026): een arousal mag
        # alleen een kandidaat bevestigen waarvan de debietdaling zelf
        # overtuigend is en die niet te lang is. Vóór de koppeling, zodat de
        # koppelstatistiek de tak niet zwakker laat lijken dan hij is. Een
        # ontbrekend debietveld haalt de poort NIET: een poort die bij
        # ontbrekende invoer openstaat is geen poort.
        _gate_reden = None
        if min_flow_reduction_pct is not None:
            _fr = cand.get("flow_reduction_pct")
            if _fr is None:
                _gate_reden = "flow_reduction_missing"
            elif float(_fr) < float(min_flow_reduction_pct):
                _gate_reden = "flow_reduction"
        if _gate_reden is None and max_duration_s is not None \
                and float(cand["duration_s"]) > float(max_duration_s):
            _gate_reden = "duration"
        if _gate_reden is None and min_local_reduction_pct is not None:
            _lr = cand.get("local_reduction_pct")
            if _lr is None:
                _gate_reden = "local_reduction_missing"
            elif float(_lr) < float(min_local_reduction_pct):
                _gate_reden = "local_reduction"
        if _gate_reden is not None:
            n_gate += 1
            gate_by_reason[_gate_reden] = gate_by_reason.get(_gate_reden, 0) + 1
            continue
        n_tested += 1
        onset = float(cand["onset_s"])
        dur   = float(cand["duration_s"])
        end   = onset + dur

        matched_arousal = next(
            (a_onset for a_onset, _ in arousal_times
             if onset <= a_onset <= end + _arousal_win),
            None,
        )
        graded_proba = None
        if matched_arousal is None and graded_times:
            _g = next((g for g in graded_times
                       if onset <= g[0] <= end + _arousal_win), None)
            if _g is not None:
                matched_arousal, graded_proba = _g[0], _g[1]
                n_graded += 1
        if matched_arousal is None:
            continue
        n_coupled += 1

        # Breath-cycle gap check (v0.8.1). Profielinstelbaar sinds v0.12.3+:
        # fase 1 liet zien dat op SN3 maar 17% van de kandidaten een arousal
        # binnen het venster heeft, dus venster en gap zijn de knoppen die
        # fase 4 empirisch moet bepalen -- niet op gevoel.
        if breath_onsets and matched_arousal > end + 2.0:
            n_in_gap = sum(1 for bo in breath_onsets if end <= bo < matched_arousal)
            if n_in_gap > int(gap_max_breaths):
                continue

        reinstated.append({
            "type":             "hypopnea",
            "onset_s":          cand["onset_s"],
            "duration_s":       cand["duration_s"],
            "stage":            cand["stage"],
            "desaturation_pct": cand.get("desat"),
            "min_spo2":         cand.get("min_spo2"),
            # Verhouding onder `flow_reduction`, zoals de cascade; het
            # percentage ernaast. Tot 0.35.2 stond hier het percentage onder
            # de sleutel van de verhouding, en droeg een herstelde hypopneu
            # 47,5 waar een cascade-hypopneu 0,475 droeg.
            "flow_reduction":   (None if cand.get("flow_reduction_pct") is None
                                 else safe_r(float(cand["flow_reduction_pct"]) / 100.0, 3)),
            "flow_reduction_pct": cand.get("flow_reduction_pct"),
            "local_reduction_pct": cand.get("local_reduction_pct"),
            "confidence":       0.7,
            # v0.12.3+: 1A is de correcte AASM-regel. `rule_legacy` en de
            # vlag `rule1b` blijven staan als deprecatie-alias — die laatste
            # is bovendien een feature van de getrainde LightGBM-classifier
            # (ml_classifier.py leest candidate["rule1b"]), dus weghalen zou
            # het model stil een kenmerk ontnemen.
            "classify_detail":  {"rule": "1A_arousal", "rule_legacy": "1B_arousal"},
            "epoch":            cand["epoch"],
            "rule1a_arousal":   True,
            "rule1b":           True,   # deprecated alias
            **({"coupled_arousal_proba": graded_proba}
               if graded_proba is not None else {}),
        })

    if n_ineligible:
        logger.info(
            "Rule 1A: %d van %d afgewezen kandidaten komen niet in aanmerking "
            "(criterium niet gehaald of kwaliteitsveto): %s",
            n_ineligible, len(rejected), ineligible)

    if stats is not None:
        stats.update({
            # Alleen de kandidaten die de tak WERKELIJK heeft beoordeeld.
            "n_candidates_tested": n_tested,
            "n_graded_coupled": n_graded,
            "n_arousal_coupled":   n_coupled,
            "n_qualified":         len(reinstated),
            # ... en wat er buiten viel, met reden. Een tak die op nul staat
            # moet laten zien of dat komt doordat er niets was of doordat
            # alles werd geweerd.
            "n_ineligible":        n_ineligible,
            "ineligible_by_reason": ineligible,
            "n_gate_rejected":     n_gate,
            "gate_rejected_by_reason": gate_by_reason,
        })

    if reinstated:
        all_ev = resp_events + reinstated
        all_ev.sort(key=lambda x: float(x["onset_s"]))
        return reinstated, all_ev

    return [], resp_events


# ---------------------------------------------------------------------------
# Private pipeline helpers
# ---------------------------------------------------------------------------

def _compute_mmsd_norm(
    flow_data: np.ndarray,
    sf_flow: float,
    result: dict,
    denoise: bool = False,
) -> np.ndarray | None:
    """Bereken genormaliseerde MMSD (Mean Magnitude Second Derivative) van flowsignaal.

    De MMSD versterkt snelle oscillaties via de tweede afgeleide, en dat is
    precies de vorm van een impulsief artefact. Dit is dus de consument die het
    meest van denoising verandert -- en de reden dat hem overslaan geen
    conservatieve keuze zou zijn maar een inconsistente.
    """
    try:
        filt       = bandpass_flow(flow_data, sf_flow, denoise=denoise)
        mmsd       = compute_mmsd(filt, sf_flow, window_s=1.0)
        stable     = mmsd[mmsd > np.percentile(mmsd, 10)]
        mmsd_bl    = float(np.median(stable)) if len(stable) > 100 else 1.0
        result["mmsd_available"] = True
        return mmsd / max(mmsd_bl, 1e-9)
    except Exception as e:
        result["mmsd_available"] = False
        logger.debug("MMSD failed: %s", e)
        return None


def _apply_stage_baseline(
    flow_env, sf_flow, hypno, artifact_epochs, baseline, result,
    partial_epochs=True,
):
    """Pas stadium-specifieke basislijn toe (REM vs NREM ademhalingspatroon)."""
    try:
        stage_bl = compute_stage_baseline(
            flow_env, sf_flow, hypno, artifact_epochs,
            dynamic_baseline=baseline,  # hergebruik — geen extra berekening
            partial_epochs=partial_epochs,
        )
        result["stage_baseline_used"] = True
        return (baseline + stage_bl) / 2
    except Exception as e:
        logger.debug("Stage baseline fallback: %s", e)
        result["stage_baseline_used"] = False
        return baseline


def _apply_position_reset(
    baseline, flow_env, sf_flow, pos_data, sf_pos, result
):
    """Herbereken basislijn na positieverandering (eerste 60s van nieuw segment)."""
    try:
        pos_changes = detect_position_changes(pos_data, sf_pos)
        if pos_changes:
            pc_flow = [
                {**pc, "sample": int(pc["time_s"] * sf_flow)}
                for pc in pos_changes
            ]
            baseline = reset_baseline_at_position_changes(
                baseline, flow_env, sf_flow, pc_flow
            )
            result["n_position_changes"] = len(pos_changes)
        return baseline, pos_changes
    except Exception as e:
        logger.debug("Position reset fallback: %s", e)
        return baseline, []


def _setup_hypop_channel(
    hypop_flow, sf_hypop, flow_env, baseline, flow_norm,
    sf_flow, hypno, artifact_epochs, pos_changes, pos_data, sf_pos, result,
    precomputed_hypop_baseline=None,
    baseline_window_s=300.0, baseline_percentile=95.0,
    hypop_is_same_channel=None,
    force_linearisation=False,
    envelope_method="hilbert", envelope_fs=None,
    denoise=False, denoise_info=None,
    stage_baseline_partial_epochs=True,
    linearise_after_dc_removal=False,
):
    """Return (hypop_env, hypop_norm, hypop_baseline, sf_hy)."""
    if hypop_flow is not None and sf_hypop is not None:
        # Als hypop zelfde signaal is als flow (zelfde array-object of zelfde sf+lengte):
        # sla herberekening over, gebruik flow_env direct maar met √-normalisatie markering
        # hypop_is_same_channel komt van de aanroeper, die als enige weet of
        # apneu en hypopnee daadwerkelijk hetzelfde kanaal gebruiken. De oude
        # heuristiek (gelijke lengte + samplefrequentie) is geen identiteit:
        # twee kanalen uit dezelfde EDF voldoen daar altijd aan, waardoor de
        # hypopnee-envelope de basislijn van de thermistor kreeg.
        # None = oud gedrag, voor aanroepers die de vlag niet meegeven.
        same_signal = (
            precomputed_hypop_baseline is not None
            and sf_hypop == sf_flow
            and len(hypop_flow) == len(flow_env)
            and (hypop_is_same_channel is None or hypop_is_same_channel)
        )
        # `same_signal` zegt of het OM HETZELFDE KANAAL gaat; `reuse` zegt of we
        # de reeds berekende apneu-envelope mogen hergebruiken. Die twee vielen
        # samen tot HYPOPNEA_FORCE_LINEARISATION bestond: met dat veld aan is
        # het kanaal nog steeds gedeeld, maar de envelope moet opnieuw — mét
        # wortellinearisatie — en dan is `flow_env` (zonder) niet bruikbaar.
        reuse = same_signal and not force_linearisation

        if reuse:
            # Hergebruik flow_env envelope (al berekend), sla preprocess opnieuw over
            hypop_env = flow_env
        else:
            hypop_env = preprocess_flow(
                hypop_flow, sf_hypop, is_nasal_pressure=True,
                envelope_method=envelope_method, envelope_fs=envelope_fs,
                denoise=denoise, denoise_info=denoise_info,
                linearise_after_dc_removal=linearise_after_dc_removal)

        # De wortellinearisatie (AASM Regel 3) wordt op DEZE tak toegepast en
        # op de andere niet: bij één flowkanaal is hypop_env identiek aan
        # flow_env, dat met is_nasal_pressure=False is berekend. Dat is
        # verdedigbaar — een gedeeld kanaal is niet noodzakelijk een
        # drukopnemer — maar het betekent dat dezelfde profielnaam op een
        # één-kanaals montage een ANDERE voorbewerking draait dan op een
        # twee-kanaals montage.
        #
        # Dat verschil is niet neutraal. Zonder linearisatie meet een echte
        # flowreductie van 50% als 75% amplitudereductie: reducties worden
        # stelselmatig overschat en meer kandidaten halen het 30%-criterium.
        # Een operating point dat op een niet-gelineariseerde cohort is
        # gekalibreerd, is op een gelineariseerde cohort dus te streng.
        # Zolang dit niet gerapporteerd wordt, is het onzichtbaar in elke
        # cross-cohortvergelijking. Vandaar: uitsluitend metadata, geen
        # gedragswijziging.
        if isinstance(result, dict):
            result["hypopnea_linearised"] = not reuse
            result["hypopnea_channel_shared"] = bool(same_signal)
            # Afzonderlijk veld: "gedeeld kanaal én toch gelineariseerd" is de
            # nieuwe tak, en een run moet achteraf te herkennen zijn zonder de
            # twee andere velden te moeten combineren.
            result["hypopnea_linearisation_forced"] = bool(
                same_signal and force_linearisation)

        # Hergebruik de voorberekende basislijn alleen bij HETZELFDE signaal.
        #
        # Deze tak toetste eerder alleen op gelijke samplefrequentie. Bij twee
        # flowkanalen uit dezelfde EDF is die per definitie gelijk, dus kreeg
        # de hypopnee-envelope — correct uit de neusdruk berekend, mét
        # wortellinearisatie — de basislijn van de THERMISTOR eroverheen. De
        # verhouding hypop_env / hypop_bl mengde daarmee twee sensoren met
        # verschillende amplitudeschaal.
        #
        # Zichtbaar op MESA: opnames met NUL apneus in beide armen hielden een
        # AHI-verschil van 34,0 tegen 5,7 en 2,6 tegen 19,1 - een verschil dat
        # alleen van de hypopnees kon komen, terwijl die in beide armen op de
        # neusdruk gescoord werden. Enkelkanaals opnames (PSG-IPA, de golden
        # cases) raakten dit nooit, want daar is same_signal waar.
        # `reuse`, niet `same_signal`: de voorberekende basislijn staat op de
        # ONGELINEARISEERDE schaal. Met geforceerde linearisatie hoort de
        # basislijn bij de nieuwe envelope, anders deelt de code een
        # gelineariseerde teller door een ongelineariseerde noemer en meet de
        # verhouding iets anders dan een flowreductie.
        if reuse:
            hypop_bl = precomputed_hypop_baseline
        else:
            # Andere sf (bv. 2Hz SpO₂ vs 256Hz flow): apart berekenen.
            # Honor the profile baseline window/percentile (mesa_shhs uses
            # 120 s / 85th, not the 300 s / 95th defaults) on this branch too.
            hypop_bl = compute_dynamic_baseline(
                hypop_env, sf_hypop,
                window_s=baseline_window_s, percentile=baseline_percentile,
            )
            try:
                hyp_stage_bl = compute_stage_baseline(
                    hypop_env, sf_hypop, hypno, artifact_epochs,
                    partial_epochs=stage_baseline_partial_epochs,
                )
                hypop_bl = (hypop_bl + hyp_stage_bl) / 2
            except Exception:
                pass

        if pos_data is not None and sf_pos is not None and pos_changes:
            try:
                pc_hy = [
                    {**pc, "sample": int(pc["time_s"] * sf_hypop)}
                    for pc in pos_changes
                ]
                hypop_bl = reset_baseline_at_position_changes(
                    hypop_bl, hypop_env, sf_hypop, pc_hy
                )
            except Exception:
                pass
        result["dual_sensor"] = True
        return hypop_env, np.clip(hypop_env / hypop_bl, 0, 2), hypop_bl, sf_hypop
    else:
        result["dual_sensor"] = False
        return flow_env, flow_norm, baseline, sf_flow


def _run_breath_analysis(hypop_raw, hypop_sf, hypno, result, denoise=False,
                         phase_split="midpoint"):
    """Voer breath-by-breath analyse uit: detecteer ademhalingen en bereken amplitudes.

    `phase_split` bepaalt waar een ademcyclus in inspiratie en expiratie
    gesplitst wordt (zie profiles.breath_phase_split); dat raakt
    `insp_segment` en dus de afvlakkingsindex die naar de classificatie gaat.
    """
    try:
        filt   = bandpass_flow(hypop_raw, hypop_sf, denoise=denoise)
        breaths = detect_breaths(filt, hypop_sf, phase_split=phase_split)
        if len(breaths) > 10:
            ratios = compute_breath_amplitudes(breaths, hypop_sf)
            for b_i, br in enumerate(breaths):
                seg = br.get("insp_segment")
                breaths[b_i]["flattening"] = (
                    compute_flattening_index(seg)
                    if seg is not None and len(seg) > 3 else None
                )
            bb_ap, bb_hy = detect_breath_events(breaths, ratios, hypop_sf, hypno)
            result["breath_analysis"] = {
                "n_breaths":      len(breaths),
                "n_bb_apneas":    len(bb_ap),
                "n_bb_hypopneas": len(bb_hy),
                "avg_flattening": safe_r(float(np.mean([
                    b["flattening"] for b in breaths
                    if b.get("flattening") is not None
                ])), 3) if any(b.get("flattening") is not None for b in breaths) else None,
            }
            result["_breaths"] = [
                {"onset_s": b["onset_s"], "duration_s": b["duration_s"],
                 "amplitude": b["amplitude"],
                 "flattening": b.get("flattening")}
                for b in breaths
            ]
            return breaths, bb_ap, bb_hy
        else:
            result["breath_analysis"] = {"n_breaths": len(breaths), "fallback": True}
            return breaths, [], []
    except Exception as e:
        result["breath_analysis"] = {"error": str(e), "fallback": True}
        return [], [], []


def _compute_effort_baseline(thorax_env, abdomen_env, flow_norm, sf):
    """Bereken effort-basislijn op stabiele ademhalingsperiodes (niet tijdens events)."""
    stable_mask = (flow_norm > 0.60) & (flow_norm < 1.30)
    bl: list[float] = []
    for env in (thorax_env, abdomen_env):
        if env is not None:
            seg = env[stable_mask]
            if len(seg) > int(sf * 30):
                bl.append(float(np.percentile(seg, 75)))
    return float(np.mean(bl)) if bl else 1.0


def _global_spo2_baseline(spo2_data, sf_spo2, hypno, artifact_epochs):
    """Bereken globale SpO2-basislijn: 95e percentiel over stabiele slaapperiodes."""
    if spo2_data is None:
        return None
    spo2_mask  = build_sleep_mask(hypno, sf_spo2, len(spo2_data), artifact_epochs)
    spo2_clean = spo2_data[(spo2_data >= 50) & (spo2_data <= 100) & spo2_mask]
    return float(np.percentile(spo2_clean, 95)) if len(spo2_clean) > 100 else None


# ---------------------------------------------------------------------------
# v0.8.22: Split overly long events at partial recovery points
# ---------------------------------------------------------------------------

def _split_long_region(
    idx: np.ndarray,
    flow_env: np.ndarray,
    sf: float,
    max_dur_s: float,
    min_dur_s: float = 10.0,
) -> list[np.ndarray]:
    """Split een contiguous index-regio als die > max_dur_s duurt.

    Zoekt het punt met de hoogste flow-amplitude (= beste partiële recovery)
    en splitst daar. Recursief als sub-regio's nog te lang zijn.

    Parameters
    ----------
    idx : np.ndarray        Indices in de flow-array (aaneengesloten)
    flow_env : np.ndarray   Flow-envelope voor recovery-detectie
    sf : float              Samplerate
    max_dur_s : float       Maximale event-duur in seconden
    min_dur_s : float       Minimale event-duur in seconden

    Returns
    -------
    list[np.ndarray]  — Lijst van (sub-)regio indices, elk ≥ min_dur_s
    """
    dur_s = len(idx) / sf
    if dur_s <= max_dur_s:
        return [idx]

    min_samples = int(min_dur_s * sf)
    seg = flow_env[idx[0]:idx[-1] + 1]

    if len(seg) < 2 * min_samples:
        # Te kort om te splitsen in twee geldige events → neem hele regio
        return [idx]

    # Zoek de partiële recovery: hoogste flow in het midden
    # (niet in de eerste/laatste min_dur_s samples — die moeten elk event vormen)
    search_start = min_samples
    search_end   = len(seg) - min_samples
    if search_start >= search_end:
        return [idx]

    search_seg = seg[search_start:search_end]
    split_local = int(np.argmax(search_seg))
    split_abs   = search_start + split_local

    left_idx  = idx[:split_abs]
    right_idx = idx[split_abs:]

    # Recursief splitsen als nog te lang
    result = []
    for sub in [left_idx, right_idx]:
        if len(sub) / sf >= min_dur_s:
            result.extend(_split_long_region(sub, flow_env, sf, max_dur_s, min_dur_s))
    return result if result else [idx]


# ---------------------------------------------------------------------------
# v0.2.5: Breath boundary snapping
# ---------------------------------------------------------------------------

def _snap_to_breath_boundaries(
    onset: int,
    end: int,
    flow_filt: np.ndarray,
    sf: float,
    max_shift_s: float = 3.0,
) -> tuple[int, int]:
    """Snap event onset/end to the nearest zero-crossing of the flow signal.

    Human scorers delineate events at breath transitions (inspiration onset
    or expiration end).  This function adjusts the algorithmically detected
    boundaries to the nearest zero-crossing within *max_shift_s* seconds,
    improving per-event concordance with manual scoring.

    Parameters
    ----------
    onset, end : int
        Sample indices of the detected event.
    flow_filt : array
        Bandpass-filtered flow signal (not envelope).
    sf : float
        Sampling frequency.
    max_shift_s : float
        Maximum allowed shift in seconds.

    Returns
    -------
    (snapped_onset, snapped_end) : tuple of int
    """
    max_shift = int(max_shift_s * sf)
    n = len(flow_filt)

    def _nearest_zero_crossing(idx: int, direction: int) -> int:
        """Find nearest negative-to-positive zero crossing near idx.
        direction: -1 = search backward, +1 = search forward."""
        best = idx
        limit = max(0, idx - max_shift) if direction < 0 else min(n - 1, idx + max_shift)
        rng = range(idx, limit, direction)
        for i in rng:
            if 0 < i < n and flow_filt[i - 1] <= 0 < flow_filt[i]:
                best = i
                break
        return best

    snapped_onset = _nearest_zero_crossing(onset, -1)
    snapped_end   = _nearest_zero_crossing(end,   +1)

    # Ensure minimum event duration is preserved
    if (snapped_end - snapped_onset) < int(10 * sf):
        return onset, end

    return snapped_onset, snapped_end


APNEU_TYPEN = ("obstructive", "central", "mixed", "uncertain")


def apply_two_pass_gate(events: list,
                        central_fraction: float = 0.15,
                        min_apneas: int = 5) -> tuple[list, dict]:
    """Tweepassagepoort over de apneu-subtypering (gebruikersbesluit 2026-09-04).

    Passage 1 is de classificatie ZONDER gradering; elk apneu-event draagt het
    gegradeerde alternatief in ``_graded_alt``. Ziet passage 1 op deze opname
    meer dan ``central_fraction`` centrale apneus bij ten minste
    ``min_apneas`` apneus, dan gelden de gegradeerde oordelen; anders blijven
    de passage-1-oordelen staan.

    WAAROM DE POORT OP ONZE EIGEN EERSTE PASSAGE WERKT
    --------------------------------------------------
    De gradering is basiskansafhankelijk (Simpson over vijf runs): winst
    alleen op periodieke-ademhalingsnachten (ruil 1:0,5 boven 15 % centrale
    prevalentie), schade daaronder (1:11 tot 1:21). De VLF-CSR-detector kan de
    poort niet dragen (kappa vlak over elke drempel), maar de centrale fractie
    die passage 1 zelf vindt volgt de menselijke prevalentie met rho 0,456
    (p=2,3e-06). Gerepliceerd op een verse set als RUIL: kappa 0,180 tegen
    0,191 voor s=0,25-overal, valse centrale 271 tegen 344. Die ruil is een
    klinische keuze en is expliciet zo genomen: valse centrale apneus in de
    gewone kliniek wegen zwaarder dan 0,01 kappa.

    Drempels 0,15 en 5 liggen vast uit de afleiding (450-run, per opname).
    Hypopneus blijven onaangeraakt; dit gaat uitsluitend over apneu-subtypen.
    """
    apneus = [e for e in events
              if e.get("type") in APNEU_TYPEN and "_graded_alt" in e]
    n = len(apneus)
    frac = (sum(1 for e in apneus if e["type"] == "central") / n) if n else 0.0
    gated = n >= min_apneas and frac > central_fraction
    for e in events:
        alt = e.pop("_graded_alt", None)
        if gated and alt is not None:
            e["type"], e["confidence"], e["classify_detail"] = alt
    prov = {"gated": gated, "n_apneas": n,
            "pass1_central_fraction": round(frac, 3),
            "central_fraction_threshold": central_fraction,
            "min_apneas": min_apneas}
    return events, prov


def _detect_apneas(
    apnea_raw, sleep_mask_ap, flow_env, flow_norm, baseline,
    sf_flow, sf_spo2, hypno,
    thorax_env, abdomen_env, thorax_raw, abdomen_raw, effort_bl,
    spo2_data, global_spo2_bl, mmsd_norm,
    max_dur_s: float = APNEA_MAX_DUR_S,
    ecg_data=None, tecg=None, r_peaks=None, sf_ecg=None,
    flow_filt: np.ndarray | None = None,
    signal_quality: dict | None = None,
    # v0.22.0: ritmiek-as, default uit.
    use_rhythm: bool = False,
    rhythm_amp_floor: float | None = None,
    # v0.31.0: duurtolerantie, default uit (0 s = ongewijzigd masker).
    gap_tolerance_s: float = 0.0,
    min_qualifying_fraction: float = 0.90,
    gap_stats: dict | None = None,
    # None = altijd overnemen = bestaand gedrag; zie profiles.
    desat_global_bl_min_local_pct: float | None = None,
    desat_global_bl_min_local_drop_pct: float | None = None,
    # Nadir-zoekvenster na het eventeinde, uit het profiel (POST_EVENT_WINDOW_S).
    post_event_win_s: float = 45,
    phase_angle_needs_effort: bool = False,
    shape_evidence: tuple[bool, float] = (False, 1.0),
    two_pass: bool = False,
    # Audit van kandidaten die op MMSD sneuvelen; None = niet bijhouden.
    rejected: list | None = None,
    # Review 11-10-2026: nadir-regel op de tijdas en spectrale effortresolutie
    # komen uit het profiel (spo2.nadir_time_axis_from_profile,
    # ecg_effort.spectral_resolution_from_profile).
    nadir_time_axis: bool = True,
    spectral_resolution: str = "event",
) -> list[dict]:
    """Detecteer apnea-events: ≥90% flow-reductie gedurende ≥10s (AASM)."""
    events: list[dict] = []
    labeled, n_ap = label(bridge_event_gaps(
        apnea_raw & sleep_mask_ap, sf_flow,
        gap_tolerance_s, APNEA_MIN_DUR_S, min_qualifying_fraction,
        stats=gap_stats))
    slices_ap = find_objects(labeled)
    for i, sl in enumerate(slices_ap):
        if sl is None:
            continue
        sl0  = sl[0]
        idx  = np.where(labeled[sl0] == (i + 1))[0] + sl0.start
        dur_s = len(idx) / sf_flow
        if dur_s < APNEA_MIN_DUR_S:
            continue
        # MMSD validation
        if mmsd_norm is not None:
            _mmsd_mean = float(np.mean(mmsd_norm[idx[0] : idx[-1] + 1]))
            if _mmsd_mean > MMSD_APNEA_THRESH:
                # Niet stil laten verdwijnen: elke andere afwijzing in dit
                # bestand laat een kandidaat met reden achter, en zonder dit
                # was in een review niet te zien dat hier >= 10 s onder 10 %
                # had gestaan. Zelfde sleutels als de hypopneekandidaten
                # (type/stage/epoch), maar in een EIGEN lijst.
                if rejected is not None:
                    _on = idx[0] / sf_flow
                    _ep = int(_on // EPOCH_LEN_S)
                    rejected.append({
                        "type":       "apnea",
                        "onset_s":    safe_r(_on),
                        "duration_s": safe_r(dur_s),
                        "stage":      hypno[_ep] if _ep < len(hypno) else "W",
                        "epoch":      _ep,
                        "indices":    (int(idx[0]), int(idx[-1]) + 1),
                        "mmsd_mean":  safe_r(_mmsd_mean, 3),
                        "reject_reason": f"mmsd_{safe_r(_mmsd_mean, 3)}",
                    })
                continue

        # v0.8.22: split events die te lang zijn
        sub_regions = _split_long_region(idx, flow_env, sf_flow, max_dur_s, APNEA_MIN_DUR_S)
        for sub_idx in sub_regions:
            # v0.2.5: snap to nearest breath boundary
            if flow_filt is not None:
                s0, s1 = _snap_to_breath_boundaries(
                    sub_idx[0], sub_idx[-1], flow_filt, sf_flow)
                sub_idx = np.arange(s0, s1 + 1)
            sub_dur = len(sub_idx) / sf_flow
            onset_s    = sub_idx[0] / sf_flow
            ep_idx     = int(onset_s // EPOCH_LEN_S)
            stage      = hypno[ep_idx] if ep_idx < len(hypno) else "W"
            pre_bl     = _pre_event_baseline(flow_env, sub_idx[0], sf_flow, baseline)
            flow_mean  = float(np.mean(flow_env[sub_idx[0] : sub_idx[-1] + 1]))
            flow_red   = safe_r((1 - flow_mean / pre_bl) * 100) if pre_bl > 0 else None

            _ecg_ass = _get_ecg_assessment(
                ecg_data, tecg, r_peaks, thorax_raw, abdomen_raw,
                sf_flow, sf_ecg or sf_flow, sub_idx[0], sub_idx[-1] + 1,
                spectral_resolution=spectral_resolution,
            ) if tecg is not None else None
            _cls = dict(
                onset_idx=sub_idx[0], end_idx=sub_idx[-1] + 1,
                thorax_env=thorax_env, abdomen_env=abdomen_env,
                thorax_raw=thorax_raw, abdomen_raw=abdomen_raw,
                effort_baseline=effort_bl, sf=sf_flow,
                ecg_assessment=_ecg_ass,
                signal_quality=signal_quality,  # v0.3.001 BUG2 gate
                use_rhythm=use_rhythm,
                rhythm_amp_floor=rhythm_amp_floor,
                phase_angle_needs_effort=phase_angle_needs_effort,
            )
            if two_pass and shape_evidence[0]:
                # Tweepassagepoort: passage 1 is ONgegradeerd, het gegradeerde
                # oordeel reist mee als alternatief. `apply_two_pass_gate`
                # beslist straks over de HELE opname welk stel geldt -- de
                # classificatie zelf is goedkoop rekenwerk op al berekende
                # envelopes, dus twee keer roepen kost vrijwel niets.
                ev_type, conf, detail = classify_apnea_type(
                    **_cls, shape_evidence_grading=False,
                    shape_evidence_scale=shape_evidence[1])
                _alt = classify_apnea_type(
                    **_cls, shape_evidence_grading=True,
                    shape_evidence_scale=shape_evidence[1])
            else:
                ev_type, conf, detail = classify_apnea_type(
                    **_cls, shape_evidence_grading=shape_evidence[0],
                    shape_evidence_scale=shape_evidence[1])
                _alt = None
            desat, min_spo2 = get_desaturation(
                spo2_data, onset_s, sub_dur, sf_spo2, global_spo2_bl,
                post_win_s=post_event_win_s,
                global_baseline_min_local_pct=desat_global_bl_min_local_pct,
                global_baseline_min_local_drop_pct=desat_global_bl_min_local_drop_pct,
                nadir_time_axis=nadir_time_axis,
            )
            events.append({
                "type":               ev_type,
                "onset_s":            safe_r(onset_s),
                "duration_s":         safe_r(sub_dur),
                "stage":              stage,
                "desaturation_pct":   desat,
                "min_spo2":           min_spo2,
                "flow_nadir":         safe_r(float(np.min(flow_norm[sub_idx[0] : sub_idx[-1] + 1])), 3),
                "flow_reduction_pct": flow_red,
                "pre_baseline":       safe_r(pre_bl, 2),
                "confidence":         conf,
                "classify_detail":    detail,
                "epoch":              ep_idx,
                **({"_graded_alt": _alt} if _alt is not None else {}),
            })
    return events


# Onder deze bemonsteringsfrequentie kan een kanaal de snurkband niet dragen.
#
# Snurken is akoestische/vibratie-energie met een grondtoon rond 30-250 Hz. Om
# de ONDERrand van die band te representeren moet Nyquist boven 30 Hz liggen,
# dus sf boven 60 Hz. Dat is geen gekozen marge maar de bemonsteringsstelling.
#
# Gemeten aanleiding: het MESA-kanaal dat `Snore` heet staat op 32 Hz -- uit de
# EDF-kop, want MNE tilt bij een gemengde-frequentie-EDF alle kanalen naar de
# hoogste (256 Hz) en dan lijkt het kanaal breed. Nyquist ligt er op 16 Hz.
# Alles wat wij aan dat kanaal maten (AUC 0,486 / 0,566 / 0,543 tegen
# menselijke apneu-subtypes op 37 opnames) ging over een laagfrequente
# envelope, niet over snurken.
SNORE_MIN_SF_HZ = 60.0


def _snore_during(snore_data, sf_snore, onset_s, duration_s,
                  baseline_s: float = 120.0,
                  ratio: float = 1.30) -> bool | None:
    """Neemt het snurken TOE ten opzichte van de ademhaling ervóór?

    AASM v3 VIII.D.2 noemt drie obstructiekenmerken, en alle drie zijn
    CONTRASTEN met de pre-event-ademhaling:

        a. snoring during the event
        b. INCREASED inspiratory flattening COMPARED TO baseline breathing
        c. paradox during the event but NOT during pre-event breathing

    Criterium 1 hoort dus dezelfde vorm te hebben als 2 en 3.

    WAAROM EEN ABSOLUTE DREMPEL NIET WERKT
    --------------------------------------
    De eerste versie gebruikte het 60e percentiel van de RMS over de hele
    nacht, dezelfde drempel als `analyze_snore`. Gemeten op 24 MESA-opnames:

        menselijke hypopneus   2512 events,  30,1 % "snurkt"
        normale ademhaling     1440 vensters, 39,7 % "snurkt"

    Snurken kwam VAKER voor buiten de events dan erin. De reden is dat snurken
    een eigenschap van de NACHT is, niet van het event: een snurkende patiënt
    snurkt vrijwel doorlopend, en een drempel op het nachtpercentiel markeert
    dan overal "snurkt". In de keten leverde dat 45,3 % centrale hypopneus
    tegen een menselijk ijkpunt van 5,9 %.

    DE MAAT
    -------
    Mediane RMS tijdens het event tegen de mediane RMS van de twee minuten
    ervóór -- hetzelfde basislijnvenster als AASM VIII.B Note 1. De verhouding
    is schaalvrij, dus een montage met dubbele versterking geeft hetzelfde
    antwoord; de RIP-poort maakte die fout drie keer.

    `ratio` is 1,30: het snurken moet met dertig procent toenemen. De manual
    kwantificeert "snoring during the event" niet, dus dit is een KEUZE en
    hoort geijkt te worden -- net als de afvlakkingsratio in
    `HYPOPNEA_FLATTENING_RATIO`.

    Geeft `None` wanneer er geen kanaal is OF geen bruikbare basislijn: dat
    betekent "niet gemeten", en dat is iets anders dan "niet gesnurkt". Het
    verschil bepaalt of `classify_hypopnea_type` een centrale hypopnee mág
    aanwijzen.
    """
    if snore_data is None or not sf_snore or len(snore_data) < 2:
        return None
    # Weigeren, niet raden. `None` betekent hier "niet gemeten"; een berekende
    # onwaarde zou als "niet gesnurkt" doorwerken en criterium 1 stilzwijgend
    # laten vuren op een kanaal dat het verschijnsel niet kan bevatten.
    if float(sf_snore) <= SNORE_MIN_SF_HZ:
        return None
    win = max(1, int(sf_snore))                       # 1 s-vensters
    n_win = len(snore_data) // win
    if n_win < 10:
        return None
    rms = np.sqrt(np.mean(
        snore_data[:n_win * win].reshape(n_win, win) ** 2, axis=1))

    ev0, ev1 = int(onset_s), int(np.ceil(onset_s + duration_s))
    bl0 = int(max(0, onset_s - baseline_s))
    if ev1 > n_win or ev0 < 0 or ev1 <= ev0:
        return None
    # Zonder pre-event-ademhaling is er niets om tegen af te zetten. Minstens
    # 20 s basislijn, anders is de mediaan een toevalstreffer.
    if ev0 - bl0 < 20:
        return None

    ev = float(np.median(rms[ev0:ev1]))
    bl = float(np.median(rms[bl0:ev0]))
    if bl <= 1e-12:
        return None
    return bool(ev >= ratio * bl)


def _detect_hypopneas(
    hypopnea_raw, sleep_mask_hy, hypop_env, hypop_norm, hypop_baseline,
    sf_hy, sf_flow, sf_spo2, hypno,
    thorax_env, abdomen_env, thorax_raw, abdomen_raw, effort_bl,
    spo2_data, global_spo2_bl, existing_events,
    apply_spo2_crosscontam_fix: bool = True,
    desat_pct: float = 3.0,
    contam_win_s: float = 15.0,
    post_event_win_s: float = 45,
    max_dur_s: float = HYPOPNEA_MAX_DUR_S,
    ecg_data=None, tecg=None, r_peaks=None, sf_ecg=None,
    flow_filt: np.ndarray | None = None,
    breaths: list | None = None,
    signal_quality: dict | None = None,
    # v0.22.0: ritmiek-as, default uit.
    use_rhythm: bool = False,
    rhythm_amp_floor: float | None = None,
    baseline_mode: str = "rolling",             # v0.12.3+: "rolling" | "pre_event"
    flow_reduction_threshold: float = 0.30,     # AASM: >=30% daling
    pre_event_window_s: float = 120.0,
    pre_event_stability_cv: float = 0.25,
    pre_event_n_largest: int = 3,
    local_bl_cv_threshold: float = 0.30,        # v0.4.2: profile-aware
    local_bl_strict_reduction: float = 30.0,    # v0.4.2: profile-aware
    local_bl_recovery_anchor: bool = False,     # verliesrekening 2026-09-04
    local_bl_min_reduction_pct: float = 20.0,   # v0.5.0: profile-aware
    local_bl_pre_win_s: float = 30.0,           # v0.5.0: profile-aware
    # v0.31.0: duurtolerantie, default uit (0 s = ongewijzigd masker).
    gap_tolerance_s: float = 0.0,
    min_qualifying_fraction: float = 0.90,
    gap_stats: dict | None = None,
    desat_global_bl_min_local_pct: float | None = None,
    desat_global_bl_min_local_drop_pct: float | None = None,
    hypopnea_subtype_aasm: bool = False,
    phase_angle_needs_effort: bool = False,
    shape_evidence: tuple[bool, float] = (False, 1.0),
    snore_data: np.ndarray | None = None,
    sf_snore: float | None = None,
    nadir_time_axis: bool = True,
    spectral_resolution: str = "event",
) -> tuple[list[dict], list[dict]]:
    """Return (all_events_including_new_hypopneas, rejected_candidates)."""
    # Build apnea exclusion mask (±5 s around each confirmed apnea)
    excl = np.zeros(len(hypop_norm), dtype=bool)
    for ev in existing_events:
        margin  = int(5 * sf_hy)
        eo      = int(ev["onset_s"] * sf_hy)
        ee      = int((ev["onset_s"] + ev["duration_s"]) * sf_hy)
        excl[max(0, eo - margin) : min(len(excl), ee + margin)] = True

    labeled, n_hy = label(bridge_event_gaps(
        hypopnea_raw & sleep_mask_hy & ~excl, sf_hy,
        gap_tolerance_s, HYPOPNEA_MIN_DUR_S, min_qualifying_fraction,
        stats=gap_stats))
    new_events = list(existing_events)
    rejected:  list[dict] = []
    slices_hy = find_objects(labeled)

    for i, sl in enumerate(slices_hy):
        if sl is None:
            continue
        sl0  = sl[0]
        idx  = np.where(labeled[sl0] == (i + 1))[0] + sl0.start
        dur_s = len(idx) / sf_hy
        if dur_s < HYPOPNEA_MIN_DUR_S:
            continue

        # v0.8.22: split events die te lang zijn
        sub_regions = _split_long_region(idx, hypop_env, sf_hy, max_dur_s, HYPOPNEA_MIN_DUR_S)
        for sub_idx in sub_regions:
            # v0.2.5: snap to nearest breath boundary
            if flow_filt is not None and sf_hy == sf_flow:
                s0, s1 = _snap_to_breath_boundaries(
                    sub_idx[0], sub_idx[-1], flow_filt, sf_hy)
                sub_idx = np.arange(s0, s1 + 1)
            sub_dur   = len(sub_idx) / sf_hy
            onset_s   = sub_idx[0] / sf_hy
            ep_idx    = int(onset_s // EPOCH_LEN_S)
            stage     = hypno[ep_idx] if ep_idx < len(hypno) else "W"
            pre_bl    = _pre_event_baseline(hypop_env, sub_idx[0], sf_hy, hypop_baseline)
            flow_mean = float(np.mean(hypop_env[sub_idx[0] : sub_idx[-1] + 1]))
            flow_red  = safe_r((1 - flow_mean / pre_bl) * 100) if pre_bl > 0 else None

            # v0.12.3+: AASM-conforme pre-event baseline, alleen wanneer het
            # profiel daarom vraagt. Beide kanten van de verhouding komen uit
            # de ademteug-segmentatie, zodat ze dezelfde grootheid meten.
            # Levert de baseline None (geen bruikbare ademhaling vóór het
            # event), dan valt dit event terug op de rolling-validatie
            # hieronder — bewust, niet stilzwijgend.
            pe_decided = False
            if baseline_mode == "pre_event":
                bl_pe = compute_pre_event_baseline(
                    onset_s, breaths or [], sf_hy,
                    window_s=pre_event_window_s,
                    stability_cv=pre_event_stability_cv,
                    n_largest=pre_event_n_largest,
                    hypno=hypno,
                )
                cand_amp = _breath_amp_between(breaths, onset_s, onset_s + sub_dur)
                if bl_pe is not None and cand_amp is not None and bl_pe > 0:
                    pe_red = (1.0 - cand_amp / bl_pe) * 100.0
                    pe_decided = True
                    if pe_red < flow_reduction_threshold * 100.0:
                        rejected.append({
                            "type":       "hypopnea",
                            "onset_s":    safe_r(onset_s),
                            "duration_s": safe_r(sub_dur),
                            "stage":      stage,
                            "desat":      None,
                            "min_spo2":   None,
                            "indices":    (sub_idx[0], sub_idx[-1] + 1),
                            "epoch":      ep_idx,
                            "reject_reason":
                                f"pre_event_reduction_{safe_r(pe_red)}pct<"
                                f"{safe_r(flow_reduction_threshold * 100.0)}pct",
                        })
                        continue

            # v0.8.22: Lokale basislijn-validatie — vergelijk met directe
            # pre-event ademhaling. Voorkomt false positives door opgeblazen
            # rollende basislijn (post-apnea recovery hyperpnea).
            local_valid, local_red, local_floor = (
                (True, None, None) if pe_decided else _validate_local_reduction(
                hypop_env, sub_idx[0], sub_idx[-1] + 1, sf_hy,
                min_reduction_pct=local_bl_min_reduction_pct,
                pre_win_s=local_bl_pre_win_s,
                stability_cv_threshold=local_bl_cv_threshold,
                stability_strict_reduction=local_bl_strict_reduction,
                recovery_anchor=local_bl_recovery_anchor,
            ))
            if not local_valid:
                rejected.append({
                    "type":       "hypopnea",
                    "onset_s":    safe_r(onset_s),
                    "duration_s": safe_r(sub_dur),
                    "stage":      stage,
                    "desat":      None,
                    "min_spo2":   None,
                    "indices":    (sub_idx[0], sub_idx[-1] + 1),
                    "epoch":      ep_idx,
                    "reject_reason": f"local_reduction_{local_red}pct<{local_floor}pct",
                })
                continue

            # Fix 2 — SpO2 kruiscontaminatie (v0.8.14: flag only, niet blokkeren)
            contaminated = (
                apply_spo2_crosscontam_fix
                and contam_win_s > 0 and _spo2_cross_contaminated(onset_s, new_events, post_event_window_s=contam_win_s)
            )
            desat, min_spo2 = get_desaturation(
                spo2_data, onset_s, sub_dur, sf_spo2, global_spo2_bl,
                post_win_s=post_event_win_s,
                global_baseline_min_local_pct=desat_global_bl_min_local_pct,
                global_baseline_min_local_drop_pct=desat_global_bl_min_local_drop_pct,
                nadir_time_axis=nadir_time_axis,
            )
            rule1a = desat is not None and desat >= desat_pct

            if not rule1a:
                rejected.append({
                    "type":       "hypopnea",
                    "onset_s":    safe_r(onset_s),
                    "duration_s": safe_r(sub_dur),
                    "stage":      stage,
                    "desat":      desat,
                    "min_spo2":   min_spo2,
                    "indices":    (sub_idx[0], sub_idx[-1] + 1),
                    "epoch":      ep_idx,
                    # Deze kandidaat haalde de amplitude- en duurcriteria WEL
                    # en struikelde alleen over het bevestigingscriterium. Dat
                    # is precies de vorm die de arousal-tak van Rule 1A mag
                    # herbeoordelen -- zie REINSTATABLE_REJECTIONS. Zonder
                    # deze reden was "geen reden" de enige aanwijzing, en dat
                    # is geen aanwijzing: elke nieuwe afwijzingsgrond die
                    # vergeet zichzelf te benoemen zou stilzwijgend
                    # kwalificeren.
                    "reject_reason": "no_desaturation",
                    # Debietbewijs mee: de kandidaatpoort van de arousaltak
                    # (rule1a_arousal_min_*) leest dit, en zonder deze velden
                    # is elke uitspraak over "zwakke" herstellingen achteraf
                    # niet te controleren.
                    "flow_reduction_pct": flow_red,
                    "local_reduction_pct": local_red,
                })
                continue

            # Subtype classification
            if sf_hy != sf_flow:
                hy_oi = int(onset_s * sf_flow)
                hy_ei = int((onset_s + sub_dur) * sf_flow)
            else:
                hy_oi, hy_ei = sub_idx[0], sub_idx[-1] + 1

            # v0.8.30: compute mean flattening index for overlapping breaths
            _ev_flat = None
            if breaths:
                _overlapping = [
                    b.get("flattening", None) for b in breaths
                    if b["onset_s"] >= onset_s and b["onset_s"] < onset_s + sub_dur
                       and b.get("flattening") is not None
                ]
                if _overlapping:
                    _ev_flat = float(np.mean(_overlapping))

            hy_sub, hy_conf, hy_det = classify_apnea_type(
                onset_idx=hy_oi, end_idx=hy_ei,
                thorax_env=thorax_env, abdomen_env=abdomen_env,
                thorax_raw=thorax_raw, abdomen_raw=abdomen_raw,
                effort_baseline=effort_bl, sf=sf_flow,
                ecg_assessment=_get_ecg_assessment(
                    ecg_data, tecg, r_peaks, thorax_raw, abdomen_raw,
                    sf_flow, sf_ecg or sf_flow, hy_oi, hy_ei,
                    spectral_resolution=spectral_resolution,
                ) if tecg is not None else None,
                flattening_index=_ev_flat,
                signal_quality=signal_quality,  # v0.3.001 BUG2 gate
                use_rhythm=use_rhythm,
                rhythm_amp_floor=rhythm_amp_floor,
                phase_angle_needs_effort=phase_angle_needs_effort,
                shape_evidence_grading=shape_evidence[0],
                shape_evidence_scale=shape_evidence[1],
            )
            # AASM v3 §6.1: hypopneus hebben een EIGEN subtyperingsregel,
            # omgekeerd ontworpen (drie obstructiekenmerken, centraal als
            # rest). `classify_apnea_type` hierboven beslist op
            # effort-vlakheid, en die bestaat bij een hypopneu niet -- daar
            # vuurt hij vrijwel alleen op een zwak effortkanaal.
            if hypopnea_subtype_aasm:
                from .classify import classify_hypopnea_type

                # De RUWE banden, niet de envelopes: criterium 3 is een
                # fasehoek en die bestaat alleen op een oscillerend signaal.
                hy_sub, hy_conf, hy_det = classify_hypopnea_type(
                    onset_s=onset_s, duration_s=sub_dur, breaths=breaths,
                    thorax_raw=thorax_raw, abdomen_raw=abdomen_raw, sf=sf_flow,
                    snore_present=_snore_during(
                        snore_data, sf_snore, onset_s, sub_dur),
                )
            hy_label = f"hypopnea_{hy_sub}" if hy_sub != "obstructive" else "hypopnea"
            flow_red_ratio = safe_r(
                1.0 - float(np.mean(hypop_norm[sub_idx[0] : sub_idx[-1] + 1])), 3
            )
            new_events.append({
                "type":                   hy_label,
                "onset_s":                safe_r(onset_s),
                "duration_s":             safe_r(sub_dur),
                "stage":                  stage,
                "desaturation_pct":       desat,
                "min_spo2":               min_spo2,
                "flow_reduction":         flow_red_ratio,
                "flow_reduction_pct":     flow_red,
                "pre_baseline":           safe_r(pre_bl, 2),
                "confidence":             hy_conf,
                "classify_detail":        hy_det,
                "epoch":                  ep_idx,
                "spo2_cross_contaminated": contaminated,
            })

    return new_events, rejected


def _pre_event_baseline(
    env: np.ndarray,
    onset_idx: int,
    sf: float,
    fallback_bl: np.ndarray,
) -> float:
    """
    Geef de lokale basislijn op het tijdstip van het event.

    Gebruikt een directe opzoeking in de voorberekende dynamische basislijn
    (O(1)) in plaats van een apart percentiel over een 120s venster per event.
    De dynamische basislijn is al berekend met een 5 min glijdend venster en
    95e percentiel, wat nauwkeuriger is dan een eenvoudige 75e percentiel over
    120 s.
    """
    if np.ndim(fallback_bl) > 0 and onset_idx < len(fallback_bl):
        val = float(fallback_bl[onset_idx])
        return max(val, 1e-6)
    return float(fallback_bl) if np.ndim(fallback_bl) == 0 else 1.0


# Deprecatie-alias. Verwijderen pas wanneer YASAFlaskified (pneumo_analysis.py)
# en externe callers over zijn op de 1A-naam.
reinstate_rule1b_hypopneas = reinstate_rule1a_arousal_hypopneas


def _breath_amp_between(breaths, t0: float, t1: float):
    """Gemiddelde ademteug-amplitude in [t0, t1). None als er geen zijn.

    Zelfde grootheid als compute_pre_event_baseline teruggeeft (peak-to-trough
    per ademteug), zodat de verhouding tussen beide betekenis heeft. De
    envelope uit hypop_env is een andere schaal en mag hier niet doorheen
    gemengd worden.
    """
    if not breaths:
        return None
    a = [float(b["amplitude"]) for b in breaths
         if b.get("onset_s") is not None and t0 <= b["onset_s"] < t1
         and b.get("amplitude") is not None
         and np.isfinite(b["amplitude"]) and b["amplitude"] > 0]
    return float(np.mean(a)) if a else None


def _validate_local_reduction(
    env: np.ndarray,
    event_start: int,
    event_end: int,
    sf: float,
    min_reduction_pct: float = 20.0,
    pre_win_s: float = 30.0,
    stability_cv_threshold: float = 0.30,    # v0.4.2: profile-aware
    stability_strict_reduction: float = 30.0,  # v0.4.2: profile-aware
    recovery_anchor: bool = False,
) -> tuple[bool, float]:
    """v0.8.22/v0.2.8: validate that an event shows a real flow reduction
    relative to immediately-preceding breathing.

    NOT in AASM/v3 — this is a deliberate refinement on top of the
    AASM ≥30% envelope-baseline criterion, intended to reject scoring
    normal breath-to-breath variability as hypopnea on patients with
    very stable breathing (low CV). It approximates the intuitive
    behaviour of a careful human scorer.

    Stability-aware threshold (v0.2.8):
        if local CV < stability_cv_threshold:
            min_reduction_pct ← max(min_reduction_pct, stability_strict_reduction)

    To **disable** the stability-aware tightening for a given profile,
    set ``stability_strict_reduction == min_reduction_pct`` in the
    profile's ``PostProcessingRules`` so the ``max(..., ...)`` is a no-op.
    Sensitive UARS profiles do this implicitly by setting a low
    ``local_baseline_cv_threshold`` so the stability branch rarely fires.

    Parameters
    ----------
    env : np.ndarray         Flow envelope
    event_start, event_end : int  Sample-indices of the candidate event
    sf : float               Sample rate (Hz)
    min_reduction_pct : float
        Minimum required local reduction (default 20%). The AASM
        envelope-baseline reduction (≥30%) is checked elsewhere; this
        function only confirms the candidate is also locally reduced
        relative to the immediate pre-event baseline.
    pre_win_s : float
        Pre-event window in seconds (default 30 s). Note: AASM allows
        a 2-minute baseline if periodicity is present; we use 30 s for
        robustness against post-apnea recovery artefacts. Profile-tunable
        if longer windows are needed.
    stability_cv_threshold : float
        CV threshold below which the surrounding 120 s segment is deemed
        "stable breathing" and the stricter reduction requirement applies
        (default 0.30). Profile-overridable.
    stability_strict_reduction : float
        Minimum local reduction (%) required when stable breathing is
        detected (default 30%). Profile-overridable; equal to
        ``min_reduction_pct`` to disable the tightening.

    Returns
    -------
    (is_valid, local_reduction_pct, effective_min_pct)
        ``local_reduction_pct`` is the measured reduction (%) when valid;
        ``float('nan')`` when validation could not be measured (insufficient
        pre-event data or flat-line baseline). Callers expecting a numeric
        percentage MUST guard against NaN.

        ``effective_min_pct`` is de vloer die WERKELIJK gehanteerd is, dus na
        de stabiliteitsverscherping. Hij hoort erbij omdat de aanroeper hem
        anders niet kan kennen: de verscherping gebeurt hierbinnen. De
        afwijzingsreden noemde daardoor jarenlang een hardgecodeerde 20 terwijl
        de werkelijke vloer 25 of 30 kon zijn -- er zijn afwijzingen
        `local_reduction_28.6pct<20pct` gezien, die er onzinnig uitzien en het
        niet zijn. `event_review._rejection_nearness` in YASAFlaskified deelt
        die twee getallen op elkaar om te bepalen hoe dicht een kandidaat bij
        scoren kwam; met een verkeerde noemer is die rangschikking scheef.
    """
    # De vloer zoals hij BINNENKOMT. De stabiliteitsverscherping hieronder kan
    # hem verhogen; wat we teruggeven is wat er werkelijk gegolden heeft.
    effective_min = float(min_reduction_pct)
    pre_samples = int(pre_win_s * sf)
    pre_start   = max(0, event_start - pre_samples)

    # Minimum 3 s of pre-event signal required to compute a meaningful baseline.
    # If less is available (recording start, fragmented sleep) we don't reject
    # the event but we explicitly mark the reduction as "not measured" so
    # downstream consumers don't treat the missing measurement as 100%.
    if event_start - pre_start < int(3 * sf):
        return True, float("nan"), effective_min

    pre_seg   = env[pre_start:event_start]
    event_seg = env[event_start:event_end]

    if len(pre_seg) == 0 or len(event_seg) == 0:
        return True, float("nan"), effective_min

    if recovery_anchor:
        # Herstel-anker (verliesrekening 2026-09-04): op een dichte nacht
        # bestaat het pre-venster grotendeels uit vórige events en zakt het
        # kale gemiddelde in -- 62,8 % van de terughaalbare verliezen op de
        # 15 zwaarste hoge-AHI-nachten, ruim een kwart met een NEGATIEVE
        # reductie. Exact dezelfde beveiliging als compute_dynamic_baseline
        # al jaren draagt: 95e-percentiel-anker, samples <= 30 % daarvan
        # (event-ademhaling) uitgesloten.
        _anchor = float(np.percentile(pre_seg, 95))
        _adem = pre_seg[pre_seg > 0.30 * _anchor]
        if len(_adem) < int(3 * sf):
            # Geen 3 s herkenbare ademhaling in het venster: niet gemeten,
            # niet afgewezen -- zelfde filosofie als de dropout-tak.
            return True, float("nan"), effective_min
        pre_mean = float(np.mean(_adem))
    else:
        pre_mean = float(np.mean(pre_seg))
    event_mean = float(np.mean(event_seg))

    if pre_mean < 1e-9:
        # Pre-event flat-lined — likely sensor dropout, not a true baseline.
        # Don't reject the event but do not pretend we measured a reduction.
        return True, float("nan"), effective_min

    local_reduction = (1.0 - event_mean / pre_mean) * 100.0

    # v0.2.8: Stability-aware threshold.
    # Use a wider window (120 s) for stability assessment so a single
    # long apnea cluster does not skew the CV computation.
    stability_win = int(120 * sf)
    stab_start = max(0, event_start - stability_win)
    stab_end = min(len(env), event_end + stability_win)
    stab_seg = env[stab_start:stab_end]

    if len(stab_seg) > int(10 * sf) and np.mean(stab_seg) > 1e-9:
        local_cv = float(np.std(stab_seg) / np.mean(stab_seg))
        # v0.4.2: profile-aware. Strict profile uses a tighter reduction
        # requirement (30%) when surrounding breathing is stable;
        # sensitive UARS profile lowers the CV threshold so this branch
        # rarely fires.
        if local_cv < stability_cv_threshold:
            min_reduction_pct = max(min_reduction_pct, stability_strict_reduction)
            effective_min = float(min_reduction_pct)

    return (local_reduction >= min_reduction_pct, safe_r(local_reduction),
            safe_r(effective_min))


# ---------------------------------------------------------------------------
# Summary statistics
# ---------------------------------------------------------------------------

MIN_STAGE_MIN_FOR_INDEX = 30.0
"""Minimale hoeveelheid slaap in een stadium voordat de stadium-specifieke AHI
als betrouwbaar geldt. Dezelfde grens die _compute_phenotypes gebruikt voordat
het REM-predominant fenotype gesteld mag worden — één drempel voor dezelfde
vraag, in plaats van twee die uiteen kunnen lopen."""


def _compute_summary(
    events: list,
    hypno: list,
    artifact_epochs: list | None = None,
    csr_info: dict | None = None,
    denominator: str = "artifact_free_sleep",
) -> dict:
    """Compute all AHI-family indices from the event list.

    `denominator` (profielveld `index_denominator`): "artifact_free_sleep" telt
    de slaapepochs min de artefact-epochs als noemer (gedrag tot 0.37.0);
    "sleep" telt alle slaapepochs, zoals een menselijke scoorder door de TST
    deelt (klinische profielen sinds 02-11-2026). De artefacttelling blijft in
    beide standen in de uitvoer staan; de detectie zelf verandert hier niet.
    """
    if denominator not in INDEX_DENOMINATORS:
        raise ValueError(
            f"denominator={denominator!r}; verwacht een van {INDEX_DENOMINATORS}")
    artifact_set  = set(artifact_epochs or [])
    # De verzameling epochs die uit de NOEMER valt: onder "sleep" leeg.
    den_set       = artifact_set if denominator == "artifact_free_sleep" else set()
    sleep_s_all   = sum(EPOCH_LEN_S for s in hypno if is_sleep(s))
    sleep_s_clean = sum(EPOCH_LEN_S for i, s in enumerate(hypno)
                        if is_sleep(s) and i not in artifact_set)
    total_sleep_s = sum(
        EPOCH_LEN_S for i, s in enumerate(hypno)
        if is_sleep(s) and i not in den_set
    )
    # GEEN ondergrens op de noemer. Hier stond `max(..., 0.001)` als
    # bescherming tegen deling door nul, en dat is precies de verkeerde vorm
    # van bescherming: 0,001 uur is 3,6 seconden, dus de index werd het
    # AANTAL MAAL DUIZEND. Op een echte opname leverde dat REI 81000,0/u bij
    # 81 hypopnees, netjes door de ernstclassificatie gehaald tot "Ernstig
    # SAS - therapie CPAP". Een getal dat niet berekend kan worden hoort geen
    # getal te zijn; zie idx().
    #
    # 0 teruggeven is geen alternatief: "AHI 0,0" leest als "geen events" en
    # is daarmee geruststellend fout, wat klinisch erger is dan zichtbaar fout.
    total_sleep_h = total_sleep_s / 3600
    rem_h  = sum(EPOCH_LEN_S for i, s in enumerate(hypno)
                 if is_rem(s) and i not in den_set) / 3600
    nrem_h = sum(EPOCH_LEN_S for i, s in enumerate(hypno)
                 if is_nrem(s) and i not in den_set) / 3600

    apneas    = [e for e in events if e["type"] in ("obstructive", "central", "mixed")]
    hypopneas = [e for e in events if "hypopnea" in e["type"]]
    obstr     = [e for e in events if e["type"] == "obstructive"]
    central   = [e for e in events if e["type"] == "central"]
    mixed     = [e for e in events if e["type"] == "mixed"]
    # "uncertain" = an apnea the effort-based classifier could not subtype
    # (obstructive/central/mixed), typically when the RIP/effort signal is
    # degraded. It is still a scored apnea, so it belongs in the AHI. ahi_total
    # historically excludes it (conservative, flag-for-review); apneas_incl
    # restores it for the scorer-calibrated ahi_incl_uncertain (validated to
    # ~0 bias vs scorer reference; ahi_total runs ~1.5/h lower).
    uncertain_ap = [e for e in events if e["type"] == "uncertain"]
    apneas_incl  = apneas + uncertain_ap

    def idx(n, h):
        """Index (events/uur), of None als de noemer nul is.

        None betekent "niet te berekenen", en dat is iets anders dan nul.
        Geen REM-slaap geeft geen REM-AHI van 0 — er is domweg geen REM om
        events per uur van uit te drukken. De aanroeper hoort dat verschil
        te tonen, niet weg te ronden.
        """
        if not h or h <= 0:
            return None
        return safe_r(n / h)

    def split_rn(lst):
        """Splits events in REM- en NREM-subgroepen."""
        return (
            [e for e in lst if is_rem(e["stage"])],
            [e for e in lst if is_nrem(e["stage"])],
        )

    obstr_r,   obstr_n   = split_rn(obstr)
    central_r, central_n = split_rn(central)
    mixed_r,   mixed_n   = split_rn(mixed)
    hyp_r,     hyp_n     = split_rn(hypopneas)

    ahi        = idx(len(apneas) + len(hypopneas), total_sleep_h)
    ahi_incl_uncertain = idx(len(apneas_incl) + len(hypopneas), total_sleep_h)
    confs      = [e.get("confidence", 0.5) for e in apneas if e.get("confidence")]
    avg_conf   = safe_r(float(np.mean(confs))) if confs else None

    # ── Confidence-gestratificeerde OAHI (conf > 0.60) ─────────────────
    # OAHI_CONF60 is de officiële OAHI: obstructieve apneas met
    # betrouwbaarheid > 0.60 plus ALLE hypopneas. Dit is de klinisch
    # relevante index. oahi_all = alle events ongeacht confidence.
    #
    # De stratificatie gaat uitsluitend over apneus. `confidence` is daar de
    # zekerheid van de subtypering (obstructief/centraal/gemengd). Bij een
    # hypopneu betekent het veld iets anders: op de envelope-detector de
    # subtypeerzekerheid van classify_apnea_type (0,3 zonder effortkanalen),
    # op de ademteugdetector `p_scored` (0,30-1,0, hoe goed het event aan de
    # AASM-conjunctie voldoet). Geen van beide zegt of het een hypopneu IS --
    # dat heeft de detector al beslist. Tot 0.35.2 filterde deze index er
    # toch op, zodat op `aasm_v3_breath` elke hypopneu met p_scored < 0,60 uit
    # de OAHI viel terwijl hij wel in ahi_total stond.
    CONF_THRESHOLD = 0.60
    obstr_conf = [e for e in obstr     if (e.get("confidence") or 0) >  CONF_THRESHOLD]
    oahi_conf60 = idx(len(obstr_conf) + len(hypopneas), total_sleep_h)
    oahi_all    = idx(len(obstr) + len(hypopneas), total_sleep_h)

    # Confidence-verdeling per categorie (alleen apneus, zie hierboven)
    def _conf_band(events_list):
        """Tel events per confidence-band (hoog/matig/grens/laag)."""
        bands = {"high": 0, "moderate": 0, "borderline": 0, "low": 0}
        for e in events_list:
            c = e.get("confidence") or 0
            if   c >= 0.85: bands["high"]       += 1
            elif c >= 0.60: bands["moderate"]   += 1
            elif c >= 0.40: bands["borderline"] += 1
            else:           bands["low"]        += 1
        return bands

    conf_bands = _conf_band(apneas)

    # OAHI per drempel (voor drempelgevoeligheidstabel in rapport)
    def _oahi_at(threshold):
        """Bereken OAHI bij een gegeven confidence-drempel (apneus; alle hypopneas)."""
        ob = [e for e in obstr if (e.get("confidence") or 0) > threshold]
        return idx(len(ob) + len(hypopneas), total_sleep_h)

    # v0.4.1: 3-punt klinisch gekalibreerde confidence sweep
    # Kalibratie op PSG-IPA: gemiddelde breedte ~3.9/h (matches AASM
    # inter-scorer variabiliteit ~10-20%). De vorige 4-punt sweep
    # [0.0, 0.40, 0.60, 0.85] gaf ~9.3/h breedte (te breed voor
    # klinische interpretatie).
    #
    # Drempels (smal gekalibreerd rond het eigen werkpunt 0.60; de AASM kent
    # geen betrouwbaarheidsdrempel):
    #   lenient  (c≥0.55): inclusief net-borderline events
    #   primary  (c≥0.60): het eigen werkpunt
    #   strict   (c≥0.70): conservatief, hoger dan het werkpunt
    # Smal venster bevordert grade A voor evidente cases (concordantie van scoringsstrengheid).
    oahi_sweep_3pt = {
        "lenient": _oahi_at(0.55),
        "primary": _oahi_at(0.60),
        "strict":  _oahi_at(0.70),
    }
    # Zonder noemer bestaan deze indices niet, en dan bestaat hun verschil
    # ook niet. Een breedte van 0 zou hier "volkomen stabiel" betekenen en
    # dus grade A opleveren op een opname waar niets berekend kon worden —
    # de omgekeerde wereld.
    if oahi_sweep_3pt["lenient"] is None or oahi_sweep_3pt["strict"] is None:
        sweep_width = None
        robustness_grade = None
    else:
        sweep_width = oahi_sweep_3pt["lenient"] - oahi_sweep_3pt["strict"]
        # Robustness grade A/B/C op basis van sweep width
        if sweep_width < 5.0:
            robustness_grade = "A"  # robuust: diagnose stabiel
        elif sweep_width < 10.0:
            robustness_grade = "B"  # waarschijnlijk: klinische correlatie aanbevolen
        else:
            robustness_grade = "C"  # onzeker: manuele review aanbevolen

    # Backward-compat: behoud 4-punt dict voor bestaande consumers
    oahi_thresholds = {
        "0.85": _oahi_at(0.85),   # alleen hoge zekerheid
        "0.60": oahi_conf60,       # officieel (matige + hoge zekerheid)
        "0.40": _oahi_at(0.40),   # incl. grensgebied
        "0.00": oahi_all,          # alle events
    }

    return {
        "n_obstructive":   len(obstr),
        "n_central":       len(central),
        "n_mixed":         len(mixed),
        "n_apnea_total":   len(apneas),
        "n_hypopnea":      len(hypopneas),
        "n_hypopnea_obstr":  len([e for e in hypopneas if e["type"] == "hypopnea"]),
        "n_hypopnea_central": len([e for e in hypopneas if e["type"] == "hypopnea_central"]),
        "n_hypopnea_mixed":  len([e for e in hypopneas if e["type"] == "hypopnea_mixed"]),
        "n_ah_total":      len(apneas) + len(hypopneas),

        # Waarop elke index hierboven gedeeld is, en of dat kon. Zonder dit
        # is een lege AHI niet te onderscheiden van een AHI die toevallig
        # nul is, en kan het rapport niet uitleggen wat er ontbreekt.
        "index_denominator_h": safe_r(total_sleep_h, 3),
        # Welke slaaptijd de noemer is (profielveld `index_denominator`), en
        # beide tijden ernaast zodat een rapport het verschil kan tonen.
        "index_denominator": denominator,
        "sleep_minutes": safe_r(sleep_s_all / 60),
        "artifact_free_sleep_minutes": safe_r(sleep_s_clean / 60),
        "indices_computable":  total_sleep_h > 0,
        "index_unavailable_reason": (
            None if total_sleep_h > 0 else
            ("geen slaapepochs over na artefactuitsluiting "
             f"({len(artifact_set)} van {len(hypno)} epochs als artefact)"
             if hypno and den_set else
             "geen hypnogram" if not hypno else
             "hypnogram bevat uitsluitend wake")
        ),

        "ahi_total":       ahi,
        # Zelfde ondergrens als de REM- en segmentindices: drie minuten slaap
        # met één apneu is AHI 20,0 "moderate". Het getal blijft staan; dit
        # veld zegt of het een nachtindex mag heten.
        "ahi_reliable":    bool(total_sleep_h * 60 >= MIN_STAGE_MIN_FOR_INDEX),
        "ahi_incl_uncertain": ahi_incl_uncertain,  # scorer-calibrated: also counts unsubtyped ("uncertain") apneas (~0 bias vs scorers)
        "n_uncertain_apnea":  len(uncertain_ap),    # apneas detected but not subtyped (degraded effort signal)
        # Welk DEEL van alle gedetecteerde events niet getypeerd kon worden.
        # Bij een falende effort-band loopt dat op tot boven de helft, en dan
        # is `ahi_total` geen milde AHI maar een onvolledige telling. Het
        # rapport hoort dat te tonen in plaats van het getal te presenteren
        # alsof er niets aan de hand is.
        "uncertain_fraction": (
            safe_r(len(uncertain_ap) /
                   (len(apneas_incl) + len(hypopneas)), 3)
            if (len(apneas_incl) + len(hypopneas)) else 0.0),
        "oahi":            oahi_all,      # officieel: ALLE obstructief + hypopneas (AASM-conform)
        "oahi_conf60":     oahi_conf60,   # supplementair: enkel conf > 0.60 (informatief)
        "oahi_all":        oahi_all,      # alias voor backward compat
        "oahi_thresholds": oahi_thresholds,  # {"0.85":x, "0.60":x, "0.40":x, "0.00":x} (legacy 4-punt)
        # v0.4.1: 3-punt klinisch gekalibreerde sweep + robustness grade
        "oahi_sweep":         oahi_sweep_3pt,    # {"lenient":x, "primary":x, "strict":x}
        "oahi_sweep_width":   sweep_width,       # /h
        "robustness_grade":   robustness_grade,  # "A" | "B" | "C"
        # STADIUM-AHI's TELLEN DEZELFDE EVENTS ALS ahi_total.
        #
        # Tot v0.27.7 telden deze twee over de VOLLEDIGE eventlijst, inclusief
        # de kale `uncertain`-apneus die `ahi_total` juist uitsluit. Op een
        # klinisch rapport van 26-08-2026 leverde dat een tegenspraak op die
        # niemand kan rijmen: "Mild SAS, AHI 10,1/u" in de kop en "NREM-AHI
        # 30,9/u" twee bladzijden verderop. Nagerekend: 56 kwalificerende
        # events / 5,533 u = 10,1 en alle 128 events / 5,533 u = 23,1.
        #
        # Een stadium-AHI is de AHI beperkt tot één stadium. Telt hij andere
        # events dan de AHI zelf, dan is het geen deelverzameling meer maar een
        # ander getal met dezelfde naam.
        "ahi_rem":         idx(len(hyp_r) + len(split_rn(apneas)[0]),  rem_h),
        "ahi_nrem":        idx(len(hyp_n) + len(split_rn(apneas)[1]), nrem_h),
        # En dezelfde uitsplitsing voor de scoorder-gekalibreerde variant, zodat
        # wie `ahi_incl_uncertain` leest ook per stadium verder kan.
        "ahi_rem_incl_uncertain":
            idx(len(hyp_r) + len(split_rn(apneas_incl)[0]),  rem_h),
        "ahi_nrem_incl_uncertain":
            idx(len(hyp_n) + len(split_rn(apneas_incl)[1]), nrem_h),
        # Hoeveel slaap er onder die twee indices ligt, en of dat genoeg is.
        #
        # Bij 22,5 minuten REM is één event al 2,7/u. Dat getal is wiskundig
        # correct en klinisch onbruikbaar: het leest als een meting terwijl het
        # de afronding van een handvol events is. Dit is niet hetzelfde als
        # "niet te berekenen" — de index BESTAAT, hij is alleen niet te
        # vertrouwen — dus hij wordt gekwalificeerd, niet weggelaten.
        #
        # 30 minuten is niet verzonnen: het is de ondergrens die
        # _compute_phenotypes al hanteert voordat het REM-predominant fenotype
        # überhaupt gesteld mag worden. Eén drempel voor dezelfde vraag.
        "rem_min":         safe_r(rem_h * 60, 1),
        "nrem_min":        safe_r(nrem_h * 60, 1),
        "ahi_rem_reliable": bool(rem_h * 60 >= MIN_STAGE_MIN_FOR_INDEX),
        "ahi_rem_caveat": (
            None if rem_h * 60 >= MIN_STAGE_MIN_FOR_INDEX else
            (f"slechts {rem_h * 60:.0f} min REM "
             f"(< {MIN_STAGE_MIN_FOR_INDEX:.0f} min) — de REM-AHI berust op te "
             "weinig slaap om betrouwbaar te zijn")
        ),
        "obstructive_index": idx(len(obstr),   total_sleep_h),
        "central_index":   idx(len(central),   total_sleep_h),
        "mixed_index":     idx(len(mixed),     total_sleep_h),
        "hypopnea_index":  idx(len(hypopneas), total_sleep_h),

        "obstructive_rem":  len(obstr_r),   "obstructive_nrem": len(obstr_n),
        "central_rem":      len(central_r), "central_nrem":     len(central_n),
        "mixed_rem":        len(mixed_r),   "mixed_nrem":       len(mixed_n),
        "hypopnea_rem":     len(hyp_r),     "hypopnea_nrem":    len(hyp_n),

        "max_apnea_dur_s":
            safe_r(max((e["duration_s"] for e in apneas), default=0)),
        "avg_apnea_dur_s":
            safe_r(float(np.mean([e["duration_s"] for e in apneas]))) if apneas else None,
        "max_hypopnea_dur_s":
            safe_r(max((e["duration_s"] for e in hypopneas), default=0)),
        "avg_hypopnea_dur_s":
            safe_r(float(np.mean([e["duration_s"] for e in hypopneas]))) if hypopneas else None,

        "avg_desaturation": safe_r(float(np.mean([
            e["desaturation_pct"] for e in events
            if e.get("desaturation_pct") is not None
        ]))) if any(e.get("desaturation_pct") for e in events) else None,

        "avg_classification_confidence": avg_conf,
        "n_low_confidence": sum(
            1 for e in apneas if (e.get("confidence") or 1) < 0.5
        ),
        "confidence_bands": conf_bands,  # {"high":N, "moderate":N, "borderline":N, "low":N}

        "severity":       _classify_ahi(ahi),
        "oahi_severity":  _classify_ahi(idx(len(obstr) + len(hypopneas), total_sleep_h)),

        "tst_hours":   safe_r(total_sleep_h),
        "tst_minutes": safe_r(total_sleep_s / 60),
        "n_artifact_epochs_excluded": len(artifact_set),

        # ── Overschatting-correctie indices (v0.8.11) ──────────────────
        # Fix 2: SpO₂ kruiscontaminatie
        "n_spo2_cross_contaminated": sum(
            1 for e in events if e.get("spo2_cross_contaminated")
        ),
        # Fix 3: CSR-gerelateerde events
        "n_csr_flagged": sum(1 for e in events if e.get("csr_flagged")),
        # Zelfde eventset als `ahi_total` (apneus + hypopneeën), min de
        # CSR-gevlagde. Hier stond `events`, dus mét de kale `uncertain`
        # die de AHI uitsluit: de "gecorrigeerde" index kon drie keer zo
        # hoog uitkomen als de index die hij corrigeert.
        "ahi_csr_corrected": idx(
            len([e for e in (apneas + hypopneas) if not e.get("csr_flagged")]),
            total_sleep_h,
        ),
        "oahi_csr_corrected": idx(
            len([e for e in (obstr + hypopneas) if not e.get("csr_flagged")]),
            total_sleep_h,
        ),
        # Fix 4: Lage confidence (borderline default obstructief)
        "n_low_conf_borderline": sum(
            1 for e in apneas if 0.40 <= (e.get("confidence") or 0) < 0.60
        ),
        "n_low_conf_noise": sum(
            1 for e in apneas if (e.get("confidence") or 0) < 0.40
        ),
        # AHI zonder de events die de classifier als ruis aanmerkt.
        #
        # Dit telde over ALLE events, terwijl ahi_total alleen apneus +
        # hypopneeën telt en `uncertain` bewust uitsluit (een apneu die de
        # effort-classifier niet kon subtyperen). Op een opname met zulke
        # events kwam de GEFILTERDE index dus hoger uit dan de ongefilterde —
        # "AHI excl. ruis 14,2 naast AHI 12,8", wat onmogelijk lijkt en de
        # lezer laat twijfelen aan allebei.
        #
        # De noemer was nooit het probleem: die is dezelfde `total_sleep_h`.
        # Het was de teller, en die hoort dezelfde populatie te hebben als
        # ahi_total zodat het verschil uitsluitend de ruisfilter is.
        #
        # De ruisfilter gaat alleen over apneus: hypopneeën dragen geen
        # classifier-confidence (zie de OAHI-stratificatie hierboven).
        "ahi_excl_noise": idx(
            len([e for e in apneas if (e.get("confidence") or 1) >= 0.40])
            + len(hypopneas),
            total_sleep_h,
        ),

        "warnings": _generate_warnings(
            len(central), len(obstr), len(mixed), ahi, avg_conf, total_sleep_h
        ),
    }


def _classify_ahi(ahi: float | None) -> str:
    """Classificeer AHI-ernst: normaal (<5), licht (5-15), matig (15-30), ernstig (>30)."""
    if ahi is None:
        return "unknown"
    if ahi < 5:   return "normal"
    if ahi < 15:  return "mild"
    if ahi < 30:  return "moderate"
    return "severe"


def _generate_warnings(
    n_central, n_obstr, n_mixed, ahi, avg_conf, sleep_h
) -> list[dict]:
    """Genereer klinische waarschuwingen op basis van event-patronen en AHI-ernst."""
    warnings: list[dict] = []
    total_ap = n_central + n_obstr + n_mixed

    if total_ap > 0:
        central_pct = n_central / total_ap * 100
        if central_pct > 50:
            warnings.append({
                "level": "warning", "code": "CENTRAL_DOMINANT",
                "msg": (
                    f"Central apneas predominate ({central_pct:.0f}%). "
                    "Consider CSA / Cheyne-Stokes. Cardiology / neurology workup recommended."
                ),
            })
        elif central_pct > 25:
            warnings.append({
                "level": "info", "code": "CENTRAL_SIGNIFICANT",
                "msg": (
                    f"Significant central apneas ({central_pct:.0f}%). "
                    "nCPAP may worsen centrals — consider ASV."
                ),
            })

    if n_mixed > 5:
        warnings.append({
            "level": "info", "code": "MIXED_APNEAS",
            "msg": (
                f"{n_mixed} mixed apneas. Classic pattern in severe OSAS. "
                "Good CPAP response expected."
            ),
        })

    if avg_conf is not None and avg_conf < 0.5:
        warnings.append({
            "level": "warning", "code": "LOW_CONFIDENCE",
            "msg": (
                "Low classification confidence. Possible causes: poor effort-signal quality, "
                "movement artefacts, or missing thorax/abdomen channels. Manual review advised."
            ),
        })

    if sleep_h < 2:
        warnings.append({
            "level": "warning", "code": "SHORT_SLEEP",
            "msg": f"Short sleep time ({sleep_h:.1f} h). AHI estimate less reliable.",
        })

    return warnings
