"""
psgscoring.pipeline
===================
MNE-facing master function that orchestrates the full pneumological analysis
on a single EDF recording.

This is the only module that imports MNE.  All signal-processing modules
below it work exclusively with NumPy arrays and sample rates.

Call graph
----------
run_pneumo_analysis
  ├─ utils.channel_map_from_user
  ├─ respiratory.detect_respiratory_events
  ├─ spo2.analyze_spo2
  ├─ ancillary.analyze_position / heart_rate / snore / detect_cheyne_stokes
  ├─ plm.analyze_plm
  ├─ arousal.run_arousal_respiratory_analysis   (als er EEG is)
  └─ respiratory.reinstate_rule1a_arousal_hypopneas
"""

from __future__ import annotations
import copy
import logging
import os
import re

import numpy as np

from .utils import _token_matches, channel_map_from_user, is_sleep
from .constants import EPOCH_LEN_S
from .signal import (
    compute_dynamic_baseline, preprocess_flow,
)
from .indices import per_hour, tst_hours
from .respiratory import (
    detect_respiratory_events, reinstate_rule1a_arousal_hypopneas, _compute_summary,
)
from .spo2 import (
    analyze_spo2, compute_hypoxic_burden, compute_hypoxic_burden_oximetry,
)
from .beyond_ahi import compute_arousal_burden, compute_endotype_clues
from .spo2 import index_denominator_from_profile as spo2_index_denominator_from_profile
from .indices import index_denominator_from_profile
from .signal_quality import THERMISTOR_BAND_POWER_DEAD
from .ancillary import (
    csr_period_rectified_from_profile,
    analyze_position, analyze_heart_rate, analyze_snore, detect_cheyne_stokes,
    compute_event_delta_hr,
    compute_event_hr_surge,
)
from .plm import EVENT_LIST_CAP, analyze_plm, plm_resp_exclusion_from_profile
from .ventilation import VB_METHOD, compute_ventilatory_burden

# Arousal & RERA detection — in-package as of v0.8.0 (ported from YASAFlaskified).
# Kept behind a guard so a broken optional dep (e.g. lightgbm) never aborts scoring.
try:
    from .arousal import run_arousal_respiratory_analysis
    _AROUSAL_AVAILABLE = True
except Exception:  # noqa: BLE001
    _AROUSAL_AVAILABLE = False

logger = logging.getLogger("psgscoring.pipeline")



class _IntervalArmFailed(Exception):
    """Interne vlag: het AHI-interval is al geschreven met een gefaalde arm."""

def _breath_env_overrides() -> dict:
    """Env-overrides voor de drie experimentele scoringswijzigingen.

    Ze staan default UIT omdat aanzetten het op PSG-IPA geijkte werkpunt
    verlaat. Deze haak bestaat om dat te kunnen METEN zonder profielen te
    muteren; hetzelfde patroon als PSGSCORING_BASELINE_MODE.

      PSGSCORING_BREATH_CAND_MIN_DUR   sec, laat kortere runs de gradering halen
      PSGSCORING_BREATH_AROUSAL_LATENCY  1 = arousal graderen op latentie
      PSGSCORING_BREATH_TEMPLATE_DUR     1 = sjabloon gebruikt ook de duur
    """
    out: dict = {}
    v = os.environ.get("PSGSCORING_BREATH_CAND_MIN_DUR")
    if v:
        try:
            out["candidate_min_duration_s"] = float(v)
        except ValueError:
            logger.warning("[pneumo 7b] ongeldige CAND_MIN_DUR %r, genegeerd", v)
    if os.environ.get("PSGSCORING_BREATH_AROUSAL_LATENCY") == "1":
        out["arousal_latency_grading"] = True
    if os.environ.get("PSGSCORING_BREATH_TEMPLATE_DUR") == "1":
        out["template_use_duration"] = True
    if out:
        logger.info("[pneumo 7b] experimentele overrides actief: %s", out)
    return out


def _normalise_arousal_block(block: dict) -> dict:
    """Zorg dat ``output["arousal"]["events"]`` altijd bestaat.

    Twee producenten met een verschillende vorm: de externe tak zet de events
    plat op ``["events"]``; run_arousal_respiratory_analysis() geeft ze genest
    terug in ``["arousals"]["events"]`` en zet geen platte sleutel. Alle
    consumenten lezen de PLATTE sleutel -- de Rule 1A-reinstatement hieronder,
    en in YASAFlaskified de EDF+-export en de event-API. In het
    auto-detectiepad kregen die dus stil een lege lijst (issue #16).
    """
    if not isinstance(block, dict):
        return block
    if not block.get("events"):
        nested = block.get("arousals")
        block["events"] = (list(nested.get("events") or [])
                           if isinstance(nested, dict) else [])
    return block



def _cached_envelope(precomp: dict, prefix: str):
    """De effort-envelope uit de voorbewerkingscache van de primaire pas, of
    None als die er niet in staat (dan rekent postprocess hem zelf). De
    sleutel draagt de envelope-instellingen en de cachesleutel als suffix;
    de primaire pas levert er precies een per band."""
    for k, v in (precomp or {}).items():
        if isinstance(k, str) and k.startswith(prefix) and v is not None:
            return v
    return None

def _run_step(step_name: str, fn):
    """Run an ancillary analysis, degrading to a ``{success: False, error}`` dict
    on any exception instead of crashing the whole run.

    Mirrors the ``try/except`` already used by the AHI-interval, ML, CSR,
    hypoxic-burden and post-processing steps: one malformed/unexpected channel
    (e.g. a NaN-laden leg-EMG) must not abort the entire respiratory analysis.
    On success the return value is exactly ``fn()`` (output-preserving).
    """
    try:
        return fn()
    except Exception as e:  # noqa: BLE001 — deliberate graceful degradation
        logger.warning("[pneumo] step '%s' failed, continuing: %s", step_name, e)
        return {"success": False, "error": f"{step_name}_failed: {e}", "summary": {}}


def run_pneumo_analysis(
    raw,                                 # mne.io.BaseRaw
    hypno: list,
    channel_map: dict | None = None,
    artifact_epochs: list | None = None,
    scoring_profile: str = "aasm_v3_rec",
    arousal_events: list | None = None,
    split_night: str | None = None,
    split_night_breakpoint_s: float | None = None,
    position_code_map: dict | None = None,
) -> dict:
    """
    Run the full pneumological analysis on a single PSG recording.

    Parameters
    ----------
    raw             : MNE Raw object (EDF already loaded)
    hypno           : string hypnogram list ['W','N1','N2','N3','R',...]
    channel_map     : optional manual channel overrides (UI selection)
    artifact_epochs : list of epoch indices with artefacts (from YASA)
    scoring_profile : Profile name; the registry in ``psgscoring.profiles``
                      is the source of truth (``list_profiles()``,
                      ``list_profile_groups()``). An unknown name raises
                      ``KeyError``. Names at this writing (22):
                        - 'aasm_v3_rec' (default), 'aasm_v3_strict',
                          'aasm_v3_sensitive', 'aasm_v2_rec', 'aasm_v1_rec',
                          'cms_medicare'
                        - 'mesa_shhs', 'chicago_1999' (frozen reproduction
                          profiles: pinned to published behaviour)
                        - 'aasm_v3_dual', 'aasm_v3_breath',
                          'aasm_v3_breath_dual', 'aasm_v3_breath_dual_v2',
                          'aasm_v3_prob', 'aasm_v3_prob_dual',
                          'aasm_v3_pressure', 'aasm_v3_amplitude',
                          'aasm_v3_fusion', 'aasm_v3_pair_scalefree',
                          'aasm_v3_env_breath', 'aasm_v3_env_chunked',
                          'aasm_v3_env_decimated', 'aasm_v3_env_rectify'
                      Legacy aliases (deprecated, still resolve):
                        - 'strict', 'standard', 'sensitive'
    arousal_events  : optional list of pre-scored arousals to use for
                      Rule 1B reinstatement, bypassing internal
                      EEG-based detection. Each item must be a dict
                      with at least ``onset_s`` and ``duration_s``
                      keys (seconds). Use this for dataset-faithful
                      validation against scorer-derived AHI variants
                      that include arousal-coupled hypopneas
                      (e.g. NSRR ``ahi_hp3u``).
    split_night     : None or 'off' (default) = no split-night analysis;
                      'auto' = detect the diagnostic/therapeutic breakpoint
                      from flow and SpO2; 'manual' = use
                      ``split_night_breakpoint_s``. The whole-night indices
                      stay as AASM prescribes; segment indices come
                      alongside under ``output["split_night"]``.
    split_night_breakpoint_s : breakpoint in seconds from recording start,
                      read only when ``split_night == 'manual'``.
    position_code_map : dict | None, codetabel van de recorder voor het
        houdingskanaal ({code: naam} met namen uit POSITION_MAP, in de
        eenheid van de EDF); None = rangorde-gok met eerlijk label.

    Returns
    -------
    Nested dict with top-level keys:
      meta, channel_availability, signal_quality, respiratory, ahi_interval,
      channel_quality, anchor_baseline, spo2, position, heart_rate, snore,
      plm, arousal, cheyne_stokes, hypoxic_burden, postprocess, and
      split_night (only when requested).
    """
    # v0.4.0: resolve legacy aliases (strict/standard/sensitive) with
    # DeprecationWarning. New names pass through unchanged.
    from .profiles import resolve_profile_name
    resolved_name = resolve_profile_name(scoring_profile)

    from .constants import SCORING_PROFILES
    # Geen stille terugval op aasm_v3_rec: een typefout in de profielnaam
    # scoorde dan op het defaultprofiel en schreef de VERKEERDE naam in
    # meta["scoring_profile"]. Dezelfde fout als profiles.get_profile gooit.
    if resolved_name not in SCORING_PROFILES:
        raise KeyError(
            f"Unknown profile '{scoring_profile}'. "
            f"Available: {', '.join(sorted(SCORING_PROFILES))}")
    profile = SCORING_PROFILES[resolved_name]
    # Noemer van de AHI-familie, RERA/RDI en PLM-index (profielveld
    # `index_denominator`): "sleep" op de klinische profielen sinds 02-11-2026.
    _den_mode = index_denominator_from_profile(profile)
    _den_art  = artifact_epochs if _den_mode == "artifact_free_sleep" else None
    # Knoppen die de hypopneedetector van dit profiel niet leest, zijn een
    # stille no-op (de HYPOPNEA_STRICTNESS-les van v0.16.0). Zeg het.
    from .profiles import profile_inert_fields
    _inert = profile_inert_fields(resolved_name)
    if _inert:
        logger.warning("[pneumo] profiel %s zet knoppen die zijn hypopneedetector "
                       "(%s) niet leest: %s", resolved_name,
                       profile.get("HYPOPNEA_DETECTOR"), ", ".join(_inert))
    logger.info(
        "[pneumo] Scoring profile: %s (%s)",
        resolved_name,
        profile["label"],
    )

    # v0.19.0: the envelope axis. The ancillary detectors below (baseline
    # anchoring, Cheyne-Stokes) build their own envelope; they have to use the
    # profile's method too, or a run would score its events on one envelope and
    # its CSR on another without saying so anywhere in the output.
    _env_method = profile.get("ENVELOPE_METHOD", "hilbert")
    _env_fs     = profile.get("ENVELOPE_FS", None)
    _denoise    = bool(profile.get("FLOW_WAVELET_DENOISE", False))

    # ── Hypnogramlengte tegen signaalduur (codelezing 11-12-2026) ──
    # De noemer van elke index komt uit het hypnogram, de events uit het
    # signaal. Een hypnogram van 360 epochs op 90 minuten signaal halveerde de
    # AHI zonder één melding. Eén epoch verschil is afronding; daarboven wordt
    # het overschot afgekapt (er is geen signaal bij) en het tekort gemeld.
    _hyp_check: dict = {"mismatch": False, "truncated": False}
    try:
        _dur_s = float(raw.n_times) / float(raw.info["sfreq"])
        _n_sig = int(np.ceil(_dur_s / 30.0 - 1e-9))
        _n_giv = len(hypno) if hypno is not None else 0
        _hyp_check.update({
            "n_epochs_given": _n_giv, "n_epochs_signal": _n_sig,
            "signal_duration_s": round(_dur_s, 1),
            "unscored_signal_min": round(max(0.0, _dur_s - _n_giv * 30.0) / 60.0, 1),
        })
        if not _n_giv:
            _hyp_check["mismatch"] = _n_sig > 0
        elif abs(_n_giv - _n_sig) > 1:
            _hyp_check["mismatch"] = True
            if _n_giv > _n_sig:
                hypno = list(hypno)[:_n_sig]
                _hyp_check["truncated"] = True
                if artifact_epochs is not None:
                    artifact_epochs = [
                        e for e in artifact_epochs
                        if not (isinstance(e, (int, np.integer)) and e >= _n_sig)]
                if arousal_events:
                    # Arousals voorbij het signaaleinde horen bij het
                    # afgekapte stuk; ze bleven anders in de teller staan
                    # boven een gehalveerde noemer.
                    _n_ar = len(arousal_events)
                    arousal_events = [
                        a for a in arousal_events
                        if float(a.get("onset_s", 0.0) or 0.0) < _dur_s]
                    _hyp_check["n_arousal_events_dropped"] = _n_ar - len(arousal_events)
            logger.warning(
                "[pneumo] hypnogram telt %d epochs, het signaal %d (%.0f s)%s",
                _n_giv, _n_sig, _dur_s,
                "; overschot afgekapt" if _hyp_check["truncated"]
                else "; het einde van de opname is niet gescoord")
    except Exception as e:  # noqa: BLE001 — een controle laat de run niet vallen
        _hyp_check["error"] = str(e)

    ch = channel_map_from_user(channel_map, raw.ch_names)
    # Natieve frequentie per kanaal, uit de EDF-kop waar die er is. MNE
    # bemonstert op naar de hoogste, dus `get()` hieronder geeft terecht
    # info["sfreq"] voor de ARRAY -- maar de SpO2-toets verderop moet weten
    # wat de oximeter werkelijk leverde.
    _rates, _rates_src = _native_channel_rates(raw)

    output: dict = {
        "meta": {
            # Welke versie deze uitslag heeft geproduceerd. Zonder dit stempel
            # kan een rapport dat later gerenderd wordt niet zeggen wat er
            # gescoord heeft -- en dat is precies wat er misging: YASAFlaskified
            # legde de versie alleen vast in een `comparison`-blok, dat bij een
            # gewone run met EEN profiel niet eens bestaat, dus stond er
            # permanent een onzekerheidsteken in het klinische rapport.
            "psgscoring_version": _psgscoring_version(),
            "channels_used": ch,
            # Overrides naar een onbestaand kanaal (utils.ChannelMap.ignored):
            # de gebruiker koos iets anders dan wat er gescoord is.
            "channel_overrides_ignored": list(getattr(ch, "ignored", []) or []),
            "all_channels":  raw.ch_names,
            "sfreq":         raw.info["sfreq"],
            "channel_rates": _rates,
            "channel_rates_source": _rates_src,
            "duration_min":  round(raw.times[-1] / 60, 1),
            "scoring_profile": resolved_name,
            "scoring_label":   profile["label"],
            # Env-overrides die profielwaarden overrulen. Zonder dit betekent
            # dezelfde profielnaam op twee machines iets anders, en het
            # herkomstblok — dat juist bestaat om de UITVOERING te tonen —
            # zwijgt erover. Leeg is het normale geval.
            "env_overrides":   _breath_env_overrides(),
            "scoring_input_name": scoring_profile,  # ← what user actually passed (may be legacy)
            # v0.11.0 (A5): explicit hypopnea scoring criterion for the report
            # (AASM v3 VIII.D Note 1 — the criterion used must be stated).
            "hypopnea_criterion": _hypopnea_criterion_str(profile),
            "patient_info":  _parse_edf_patient_info(raw),
            # 18-10-2026: therapiedruk aanwezig? Informatief, zie _detect_cpap_pressure.
            "cpap_pressure": _detect_cpap_pressure(raw),
        },
        "channel_availability": {k: (v in raw.ch_names) for k, v in ch.items()},
    }

    def get(ch_type):
        """Haal een kanaal op uit de MNE raw data op basis van de kanaalmap."""
        name = ch.get(ch_type)
        if name and name in raw.ch_names:
            return raw.get_data(picks=[name])[0], raw.info["sfreq"]
        return None, None

    output["meta"]["hypnogram_check"] = _hyp_check

    # ── Flow channels ──────────────────────────────────────────────────────
    flow_data,          sf_flow  = get("flow")
    flow_pressure_data, sf_fp    = get("flow_pressure")
    flow_therm_data,    sf_ft    = get("flow_thermistor")

    # Niet-eindige samples één keer overbruggen, vóór ELKE afnemer van flow
    # (detectie, intervalsweep, anker-basislijn, CSR). Een kanaal dat voor
    # meer dan de helft niet-eindig is blijft staan: de detectie weigert het
    # dan luid in plaats van een nul te rapporteren.
    from .utils import nonfinite_gap_epochs as _nf_gap_epochs
    from .utils import repair_nonfinite as _repair_nf
    # Lange gaten vóór het overbruggen vastleggen (zie NONFINITE_GAP_MIN_S).
    _nf_gaps = {
        "flow": _nf_gap_epochs(flow_data, sf_flow),
        "flow_pressure": _nf_gap_epochs(flow_pressure_data, sf_fp),
        "flow_thermistor": _nf_gap_epochs(flow_therm_data, sf_ft),
    }
    _nf_flow: dict = {}
    flow_data, _nf_flow["flow"], _ = _repair_nf(flow_data)
    flow_pressure_data, _nf_flow["flow_pressure"], _ = _repair_nf(flow_pressure_data)
    flow_therm_data, _nf_flow["flow_thermistor"], _ = _repair_nf(flow_therm_data)
    _nf_flow = {k: v for k, v in _nf_flow.items() if v}

    apnea_flow, hypop_flow, sf_apnea, sf_hypop = _resolve_flow_channels(
        flow_data, sf_flow,
        flow_pressure_data, sf_fp,
        flow_therm_data, sf_ft,
        ch, output,
        # Bij additief gebruik hoeft de kwaliteitstoets niet te blokkeren;
        # zie de toelichting bij _resolve_flow_channels.
        additive_thermistor=profile.get("DUAL_SENSOR_APNEA", False),
        thermistor_gate=_thermistor_gate(profile),
        # Review 11-10-2026: de bandvermogenpoort decimeert met anti-aliasfilter;
        # de bevroren profielen pinnen de oude decimatie.
        thermistor_band_power_antialias=bool(
            profile.get("THERMISTOR_BAND_POWER_ANTIALIAS", True)),
    )

    # De helper herbindt bij een afkeuring alleen zijn EIGEN
    # `flow_therm_data`; hier bleef het ruwe kanaal staan en de tweede
    # sensorpas hieronder gebruikte het gewoon (codelezing 11-12-2026: 90
    # `thermistor_only`-apneus op een thermistor zonder ademsignaal, AHI 60
    # tegen 0 op de neusdruk, met `thermistor_rejected` in dezelfde uitvoer).
    _therm_rejected = (output["meta"].get("flow_channels") or {}).get(
        "thermistor_rejected")
    if _therm_rejected:
        flow_therm_data, sf_ft = None, None

    # Alleen de kanalen die werkelijk gescoord worden tellen: een afgekeurde
    # thermistor vol NaN hoort geen epochs van de neusdruk uit te sluiten.
    _nf_used = [k for k, d in (("flow_pressure", flow_pressure_data),
                               ("flow_thermistor", flow_therm_data))
                if d is not None]
    if flow_data is not None and (not _nf_used or apnea_flow is flow_data
                                  or hypop_flow is flow_data):
        _nf_used.append("flow")
    _nf_flow = {k: v for k, v in _nf_flow.items() if k in _nf_used}
    _gap_eps: set = set()
    for _k in _nf_used:
        _gap_eps |= _nf_gaps[_k][0]
    if _gap_eps:
        artifact_epochs = sorted(set(artifact_epochs or []) | _gap_eps)
        if _den_mode == "artifact_free_sleep":
            _den_art = artifact_epochs
        logger.warning("[pneumo] %d epochs met een flowgat (niet-eindig, ≥ 3 s) "
                       "als artefact uitgesloten", len(_gap_eps))
    output["meta"]["input_checks"] = {
        "flow_nonfinite_by_channel": dict(_nf_flow),
        "flow_longest_nonfinite_run_s": max(
            [_nf_gaps[_k][1] for _k in _nf_used] or [0.0]),
        "n_flow_gap_epochs_excluded": len(_gap_eps),
    }

    # Dual-sensor gevraagd maar niet uitvoerbaar: terugvallen op een sensor en
    # dat vastleggen, zodat het rapport het kan melden in plaats van stil een
    # ander algoritme te draaien dan de gebruiker koos.
    if profile.get("DUAL_SENSOR_APNEA", False) and (
            flow_therm_data is None or flow_pressure_data is None):
        _only = (output["meta"].get("channels_used", ch).get("flow_pressure")
                 or output["meta"].get("channels_used", ch).get("flow_thermistor")
                 or ch.get("flow") or "—")
        output["meta"]["dual_sensor_fallback"] = {
            "requested": True, "performed": False, "channel": _only,
            "reason": ("thermistor_rejected" if _therm_rejected
                       else "single_flow_channel"),
        }
        logger.warning("[pneumo] dual-sensor gevraagd maar er is maar een "
                       "flowkanaal (%s); teruggevallen op een sensor", _only)
    elif profile.get("DUAL_SENSOR_APNEA", False):
        output["meta"]["dual_sensor_fallback"] = {
            "requested": True, "performed": True, "channel": None,
            "reason": None,
        }

    # ── Flow-referentiekanaal (v0.14.1) ────────────────────────────────────
    # Apneudetectie is niet de enige afnemer van een flowsignaal: de
    # AHI-intervalsweep, de anker-basislijn, de arousal/RERA-koppeling, de
    # Cheyne-Stokes-detectie en de ventilatory burden lezen er ook een. Die
    # lazen allemaal het apneukanaal. Onder een additief profiel is dat de
    # thermistor — bewust ook wanneer die de kwaliteitstoets niet haalt, want
    # de tweede detectiepas maakt hem ongevaarlijk vóór de apneutelling. Die
    # vijf kennen geen tweede pas en erfden zo precies het vervangende falen
    # dat de additieve opzet vermijdt.
    #
    # Default "apnea" = ongewijzigd gedrag; golden blijft byte-identiek.
    _flow_ref = str(profile.get("FLOW_REFERENCE", "apnea") or "apnea").lower()
    if _flow_ref == "hypopnea":
        ref_flow, sf_ref = hypop_flow, sf_hypop
    else:
        ref_flow, sf_ref = apnea_flow, sf_apnea
    if ref_flow is None:                       # montage zonder bruikbaar kanaal
        ref_flow, sf_ref = apnea_flow, sf_apnea
    output["meta"]["flow_channels"]["reference_sensor"] = (
        output["meta"]["flow_channels"].get("hypopnea_sensor")
        if ref_flow is hypop_flow and _flow_ref == "hypopnea"
        else output["meta"]["flow_channels"].get("apnea_sensor"))

    # ── Other channels ─────────────────────────────────────────────────────
    thorax_data,  _        = get("thorax")
    abdomen_data, _        = get("abdomen")
    spo2_data,    sf_spo2  = get("spo2")
    # Profielveld `spo2_dropout_margin_s` (default None = ongewijzigd).
    _spo2_margin = profile.get("SPO2_DROPOUT_MARGIN_S")
    if _spo2_margin and spo2_data is not None:
        from .spo2 import mask_dropout_margin
        spo2_data = mask_dropout_margin(spo2_data, sf_spo2, _spo2_margin)
    pulse_data,   sf_pulse = get("pulse")
    pleth_data,   sf_pleth = get("pleth")
    pos_data,     sf_pos   = get("position")
    # Het houdingskanaal terug naar recordercodes voor de houdingsANALYSE
    # (nachttabel en split-night). De schaal is het omgekeerde van de factor
    # die MNE werkelijk toepaste, niet een lezing van de eenheidstekst: MNE
    # rekent alleen om bij exact `uV`/`µV`/`mV`, en `_orig_units` kan `UV`
    # (niet omgerekend) niet van `uV` onderscheiden.
    #
    # De respiratoire detectie krijgt bewust het RUWE kanaal, zoals altijd.
    # Daar ziet `detect_position_changes` op een mV-kanaal nul wissels en
    # blijft de basislijnreset uit; dat rechtzetten verandert de detectie op
    # zulke nachten en hoort dus eerst gemeten (codelezing 11-12-2026, C7).
    _pos_factor = _mne_unit_factor(raw, ch.get("position"))
    _pos_scale = (1.0 / _pos_factor if _pos_factor in (1e-6, 1e-3) else 1.0)
    pos_codes = (pos_data * _pos_scale
                 if pos_data is not None and _pos_scale != 1.0 else pos_data)
    snore_data,   sf_snore = get("snore")
    leg_l_data,   sf_leg   = get("leg_l")
    leg_r_data,   _        = get("leg_r")
    # Ongezijderd beenkanaal (MESA's kale `Leg`). Alleen gebruiken als er geen
    # gezijderde kanalen zijn: waar links en rechts apart bestaan is de
    # bilaterale ontdubbeling van _merge_bilateral de betere informatie.
    leg_uni_data, sf_leg_uni = (None, None)
    if leg_l_data is None and leg_r_data is None:
        leg_uni_data, sf_leg_uni = get("leg")
        if leg_uni_data is not None:
            sf_leg = sf_leg_uni
    # Welke beenkanalen de PLM-stap gebruikt heeft, en of het er twee waren.
    # Een LM-telling uit één kanaal is niet zonder meer vergelijkbaar met een
    # telling uit twee -- `_merge_bilateral` kan op één kanaal niet draaien --
    # en dat hoort in de provenance te staan in plaats van verzwegen.
    output["meta"]["plm_channels"] = {
        "leg_l":     ch.get("leg_l") if leg_l_data is not None else None,
        "leg_r":     ch.get("leg_r") if leg_r_data is not None else None,
        "unsided":   ch.get("leg") if leg_uni_data is not None else None,
        "bilateral": leg_l_data is not None and leg_r_data is not None,
    }

    # v0.5.1: optional RIPsum fallback for hypopnea channel when nasal
    # pressure is degraded (mesa_shhs profile). Clinical profiles default
    # to FLOW_FALLBACK_STRATEGY="none" and this is a no-op.
    sf_rip = raw.info["sfreq"]
    hypop_flow, sf_hypop = _maybe_apply_ripsum_fallback(
        hypop_flow, sf_hypop,
        thorax_data, abdomen_data, sf_rip,
        profile, output,
    )

    eeg_data, sf_eeg = _pick_eeg(raw, ch)
    # Eén keer oplossen, twee keer gebruiken: _pick_emg() zou dezelfde
    # zoektocht (en dezelfde waarschuwing) nog eens doen.
    _emg_name        = _resolve_emg_name(raw, ch)
    emg_data         = (raw.get_data(picks=[_emg_name])[0]
                        if _emg_name else None)
    # Welk kin-EMG de arousalstap werkelijk gebruikt, of dat er geen is. Zonder
    # dit veld is een arousal-index niet te lezen: de LGBM-classifier draait
    # met en zonder EMG-kanaal, maar niet met dezelfde betekenis, en het
    # rapport kon het verschil niet tonen. Zie ook
    # summary["lgbm_skipped_reason"] in de arousalstap.
    output["meta"]["arousal_emg_channel"] = _emg_name
    if _emg_name is None:
        logger.warning(
            "[pneumo] geen kin-EMG gevonden in %s -- REM-arousals zijn per "
            "AASM niet conform scoorbaar en de LGBM-classifier wordt "
            "overgeslagen", raw.ch_names)

    # v0.3.001 BUG2 MARKER: RIP pair quality gate (moved BEFORE event detection)
    # Detects failed thorax or abdomen RIP sensors before classification.
    # Prevents false obstructive-default when one sensor fails
    # (cf. index case, 2026).
    logger.info("[pneumo 1b+] RIP pair quality assessment...")
    try:
        from .signal_quality import compare_rip_pair
        if thorax_data is not None and abdomen_data is not None:
            output["signal_quality"] = compare_rip_pair(
                thorax_data, abdomen_data, sf_rip,
                scale_free=bool(profile.get("RIP_QUALITY_SCALE_FREE", False)),
                pair_scale_free=bool(profile.get("RIP_PAIR_SCALE_FREE", False)),
            )
            sq_mode = output["signal_quality"].get("recommended_mode")
            sq_ratio = output["signal_quality"].get("energy_ratio", 1.0)
            if sq_mode != "bilateral":
                logger.warning(
                    "[RIP quality] mode=%s, ratio=%.1fx, working=%s",
                    sq_mode, sq_ratio,
                    output["signal_quality"].get("working_channel"),
                )
                for w in output["signal_quality"].get("warnings", []):
                    logger.warning("[RIP quality] %s", w)
        else:
            logger.info("[RIP quality] thorax or abdomen not available - skip")
            output["signal_quality"] = None
    except Exception as e:
        logger.warning("RIP pair quality check failed: %s", e)
        output["signal_quality"] = {"error": str(e)}

    # ── Step 1: Respiratory events ─────────────────────────────────────────
    logger.info("[pneumo 1/9] Apnea / hypopnea detection (AASM)...")
    # Extract ECG for effort-based apnea type classification (v0.8.23)
    ecg_data_resp, sf_ecg_resp = get("ecg")
    # perf (v0.7.x): shared-preprocessing cache reused by the primary call and
    # the 3-profile AHI-interval reruns below — envelopes / dynamic baseline /
    # position changes are computed once (byte-identical, same signals + params).
    _precomp: dict = {}

    # ── CSR-poort op de gegradeerde vormmaten (`shape_evidence_csr_gate`) ──
    #
    # De gradering is basiskansafhankelijk: winst alleen op opnames met
    # periodieke ademhaling (450-run: ruil 1:0,5 boven 15 % centrale
    # prevalentie, 1:11 tot 1:21 daaronder). Staat de poort aan, dan beslist
    # een CSR-voorcontrole VOOR de classificatie of er gegradeerd wordt.
    #
    # De voorcontrole spiegelt stap 9 (zelfde preprocess, zelfde detector)
    # maar draait op `apnea_flow` -- het signaal waarop de classificatie
    # straks werkt. Beide uitkomsten worden gerapporteerd; ze kunnen
    # verschillen wanneer stap 9 een andere referentie kiest.
    _se = _shape_evidence(profile)
    _se_gate_info = None
    _csr_gate = bool(profile.get("SHAPE_EVIDENCE_CSR_GATE", False))
    _env_gate = os.environ.get("PSGSCORING_SHAPE_EVIDENCE_CSR_GATE")
    if _env_gate is not None:
        _csr_gate = _env_gate == "1"
    if _se[0] and _csr_gate and apnea_flow is not None:
        try:
            _csr_pre = detect_cheyne_stokes(
                preprocess_flow(apnea_flow, sf_apnea,
                                envelope_method=_env_method,
                                envelope_fs=_env_fs, denoise=_denoise),
                sf_apnea, hypno,
                period_rectified=csr_period_rectified_from_profile(profile),
                band_fixed_rate=bool(profile.get("CSR_BAND_FIXED_RATE", False)))
        except Exception as _e:                                  # noqa: BLE001
            # Onmeetbaar is NIET hetzelfde als "geen CSR". Zonder oordeel
            # valt de poort terug op niet graderen -- de kant met de kleinste
            # gemeten schade -- en zegt dat erbij.
            logger.warning("[pneumo] CSR-voorcontrole mislukt (%s); "
                           "gradering uit voor deze opname", _e)
            _csr_pre = {"success": False, "csr_detected": False,
                        "error": str(_e)[:120]}
        _graded = bool(_csr_pre.get("csr_detected"))
        _se_gate_info = {
            "enabled": True,
            "csr_detected": _graded,
            "graded": _graded,
            "csr_periodicity_s": _csr_pre.get("periodicity_s"),
            "csr_pct_sleep": _csr_pre.get("csr_pct_sleep"),
            "precheck_success": bool(_csr_pre.get("success")),
        }
        if not _graded:
            _se = (False, _se[1])
        logger.info("[pneumo] CSR-poort: csr_detected=%s -> gradering %s",
                    _graded, "AAN" if _graded else "UIT")

    if apnea_flow is not None:
        resp = detect_respiratory_events(
            # Draagt de thermistor de apneus? Dan mag een profiel er een
            # eigen drempel voor zetten; zonder die verandert er niets.
            #
            # NIET `flow_therm_data is not None`: dat is het RUWE kanaal van
            # vóór de poort. Keurt de poort de thermistor af, dan scoort
            # `apnea_flow` op de neusdruk terwijl die test nog True zegt, en
            # dan zou een thermistordrempel op een druksignaal worden losgelaten.
            # `apnea_flow is flow_therm_data` is de vraag die er staat; dezelfde
            # idioom als een paar regels verderop.
            apnea_on_thermistor = apnea_flow is flow_therm_data,
            # AASM v3 §6.1 -- de eigen subtyperingsregel voor hypopneus.
            # Profielvlag, env-override zoals bij de andere meetvlaggen.
            hypopnea_subtype_aasm=_hypopnea_subtype_aasm(profile),
            phase_angle_needs_effort=_phase_angle_needs_effort(profile),
            shape_evidence=_se,
            two_pass=_two_pass(profile),
            two_pass_central_fraction=float(
                profile.get("TWO_PASS_CENTRAL_FRACTION", 0.15)),
            two_pass_min_apneas=int(profile.get("TWO_PASS_MIN_APNEAS", 5)),
            # AASM v3 VIII.D.2.a: snurken tijdens het event.
            snore_data=snore_data, sf_snore=sf_snore,
            flow_data    = apnea_flow,
            hypop_flow   = hypop_flow,
            sf_hypop     = sf_hypop,
            thorax_data  = thorax_data,
            abdomen_data = abdomen_data,
            spo2_data    = spo2_data,
            sf_flow      = sf_apnea,
            sf_spo2      = sf_spo2 or sf_flow or 1.0,
            hypno        = hypno,
            artifact_epochs = artifact_epochs,
            pos_data     = pos_data,
            sf_pos       = sf_pos,
            scoring_profile = profile,
            ecg_data     = ecg_data_resp,
            sf_ecg       = sf_ecg_resp,
            signal_quality = output.get("signal_quality"),  # v0.3.001 BUG2
            _precomputed = _precomp,
        )
    else:
        resp = {
            "success": False,
            "error":   "No flow channel found",
            "events":  [], "summary": {},
        }
    if _nf_flow and isinstance(resp, dict):
        # De pijplijn overbrugde de niet-eindige samples al vóór de detectie;
        # die zag er dus nul. Het aantal hoort toch in de uitslag.
        _ic = resp.setdefault("input_checks", {})
        _ic["flow_nonfinite_samples"] = max(
            int(_ic.get("flow_nonfinite_samples") or 0), max(_nf_flow.values()))
        _ic.setdefault("flow_nonfinite_repaired", True)
        _ic["nonfinite_by_channel"] = dict(_nf_flow)
        _ic["flow_longest_nonfinite_run_s"] = output["meta"]["input_checks"][
            "flow_longest_nonfinite_run_s"]
        _ic["n_flow_gap_epochs_excluded"] = len(_gap_eps)
    # ── Tweede sensorpas: apneus op het ANDERE flowkanaal ────────────────
    # Kiezen tussen thermistor en neusdruk is een valse keuze. De neusdruk
    # mist mondademhaling, de thermistor is te traag voor korte events. Dit
    # profiel detecteert apneus op beide en ontdubbelt op overlap, zodat
    # dezelfde gebeurtenis niet twee keer in de AHI belandt.
    #
    # Falsifieren gebeurt NIET tenzij DUAL_SENSOR_CORROBORATION aan staat:
    # een event dat maar een sensor ziet blijft staan. Bij twijfel wint
    # goedkeuren, want een gemiste centrale apneu weegt zwaarder.
    #
    # Hypopneeen komen ongewijzigd uit de eerste pas: die horen per AASM op
    # de neusdruk en hebben sinds de basislijnfix hun eigen basislijn.
    _second = None
    if (profile.get("DUAL_SENSOR_APNEA", False)
            and resp.get("success")
            and flow_therm_data is not None and flow_pressure_data is not None):
        _alt = (flow_pressure_data if apnea_flow is flow_therm_data
                else flow_therm_data)
        _alt_sf = (sf_fp if apnea_flow is flow_therm_data else sf_ft) or sf_apnea
        try:
            logger.info("[pneumo] tweede sensorpas voor apneus...")
            _second = detect_respiratory_events(
                flow_data=_alt, hypop_flow=hypop_flow, sf_hypop=sf_hypop,
                thorax_data=thorax_data, abdomen_data=abdomen_data,
                spo2_data=spo2_data, sf_flow=_alt_sf,
                sf_spo2=sf_spo2 or sf_flow or 1.0, hypno=hypno,
                artifact_epochs=artifact_epochs, pos_data=pos_data,
                sf_pos=sf_pos, scoring_profile=profile,
                ecg_data=ecg_data_resp, sf_ecg=sf_ecg_resp,
                signal_quality=output.get("signal_quality"),
            )
        except Exception as e:  # noqa: BLE001 — nooit de hele run laten vallen
            logger.warning("[pneumo] tweede sensorpas mislukt: %s", e)
            _second = {"success": False, "error": str(e)}
        if not _second.get("success"):
            # `performed` stond bij een mislukte pas nog op True.
            output["meta"]["dual_sensor_fallback"] = {
                "requested": True, "performed": False, "channel": None,
                "reason": "second_pass_failed: " + str(_second.get("error")),
            }
            _second = None

    if _second is not None and _second.get("success"):
        from .postprocess import corroborate_apnea_events

        def _is_apnea(e):
            t = str(e.get("type", ""))
            return "hypopnea" not in t and (
                t in ("obstructive", "central", "mixed", "uncertain", "apnea")
                or "apnea" in t)

        _prim_ap = [e for e in resp.get("events", []) if _is_apnea(e)]
        _sec_ap = [e for e in _second.get("events", []) if _is_apnea(e)]
        _rest = [e for e in resp.get("events", []) if not _is_apnea(e)]
        _therm_first = apnea_flow is flow_therm_data
        _apneas, _cd = corroborate_apnea_events(
            _prim_ap if _therm_first else _sec_ap,
            _sec_ap if _therm_first else _prim_ap,
            corroboration_licensed=profile.get(
                "DUAL_SENSOR_CORROBORATION", False),
        )
        # v0.35.0: voorwaardelijke vereniging (opt-in). Fase 1 hier — de
        # thermistordaling en de desaturatie zijn nu bekend; de arousal pas
        # na stap 7, dus "pending" wacht daar (zie resolve_pending_apneas).
        _conf_policy = _dual_sensor_confirmation(profile)
        if _conf_policy:
            from .postprocess import (confirm_single_sensor_apneas,
                                      flow_envelope)
            _tc = (((output.get("meta") or {}).get("flow_channels") or {})
                   .get("thermistor_check") or {})
            _usable = bool(_tc.get("usable"))
            _drop_min = _dual_sensor_confirm_drop(profile)
            _desat_min = float(profile.get("DUAL_SENSOR_CONFIRM_DESAT_PCT", 3.0))
            _env_t = (flow_envelope(flow_therm_data, sf_ft)
                      if flow_therm_data is not None and sf_ft else None)
            _apneas, _cc = confirm_single_sensor_apneas(
                _apneas, therm_env=_env_t, sf_therm=sf_ft or 1.0,
                thermistor_usable=_usable, drop_min=_drop_min,
                desat_pct=_desat_min)
            _cd["confirmation"] = {
                "policy": _conf_policy, "thermistor_usable": _usable,
                "drop_min": _drop_min, "desat_pct": _desat_min,
                "arousal_window_s": float(profile.get(
                    "DUAL_SENSOR_CONFIRM_AROUSAL_WINDOW_S", 15.0)),
                "envelope_available": _env_t is not None, **_cc}
            logger.info("[pneumo] voorwaardelijke vereniging: %d alleen-druk "
                        "(%d thermistor, %d desat, %d wacht op arousal), "
                        "thermistor %s",
                        _cc["n_pressure_only"], _cc["n_thermistor"],
                        _cc["n_desat"], _cc["n_pending"],
                        "goedgekeurd" if _usable else "afgekeurd")
        # v0.14.4 (§3.1): de overeenstemming als GEWICHT in plaats van poort.
        # assess_flow_sensor_agreement levert een continue envelope-correlatie
        # en die werd gereduceerd tot usable ja/nee — dezelfde vorm als de
        # arousal-as vóór deze versie: een drempel in een continu model. Hier
        # blijft het getal staan op elk event, en een apneu waarvan de
        # thermistor de enige steun is draagt de twijfel over die sensor mee
        # in zijn confidence in plaats van hem te verzwijgen.
        if profile.get("THERMISTOR_AGREEMENT_WEIGHTING", False):
            _agr = ((output.get("meta", {}) or {}).get("flow_channels", {})
                    or {}).get("thermistor_check") or {}
            _w = _agr.get("agreement")
            if isinstance(_w, (int, float)):
                _w = float(max(0.0, min(1.0, _w)))
                _n_w = 0
                for _e in _apneas:
                    _e["sensor_agreement"] = round(_w, 3)
                    if _e.get("corroboration") == "thermistor_only":
                        _c = _e.get("confidence")
                        if isinstance(_c, (int, float)):
                            _e["confidence"] = round(float(_c) * _w, 3)
                            _e["confidence_weighted_by"] = "sensor_agreement"
                            _n_w += 1
                logger.info("[pneumo] sensorovereenstemming %.2f als gewicht: "
                            "%d thermistor-only apneus herwogen", _w, _n_w)

        merged = sorted(_apneas + _rest,
                        key=lambda e: float(e.get("onset_s") or 0.0))
        output["respiratory"] = resp
        resp["events"] = merged
        resp["summary"] = _compute_summary(merged, hypno, artifact_epochs, denominator=_den_mode)
        resp["dual_sensor_apnea"] = _cd
        logger.info("[pneumo] dual-sensor apneus: %d beide, %d alleen "
                    "thermistor, %d alleen druk -> %d behouden",
                    _cd["n_both"], _cd["n_thermistor_only"],
                    _cd["n_pressure_only"], _cd["n_kept"])

    # ── Apneu zonder amplitudedaling op de eigen sensor (opt-in) ──────────
    # Vóór stap 7b en vóór de uitvalbevestiging: een vervallen apneu mag
    # verderop niets meer verdringen.
    _veto_ratio = profile.get("APNEA_AMPLITUDE_VETO_RATIO")
    if _veto_ratio is not None and resp.get("success"):
        from .postprocess import veto_apneas_without_amplitude_drop
        _dual = flow_therm_data is not None and flow_pressure_data is not None
        _kept, _vi = veto_apneas_without_amplitude_drop(
            resp.get("events", []) or [],
            flow_pressure_data if _dual else apnea_flow,
            (sf_fp or sf_apnea) if _dual else sf_apnea,
            flow_therm_data if _dual else None,
            (sf_ft or sf_apnea) if _dual else None,
            ratio_max=float(_veto_ratio))
        resp["apnea_amplitude_veto"] = _vi
        if _vi["n_dropped"]:
            resp["events"] = _kept
            resp["summary"] = _compute_summary(
                _kept, hypno, artifact_epochs, denominator=_den_mode)
        logger.info("[pneumo] apneu zonder amplitudedaling: %d getoetst, %d "
                    "vervallen, %d niet meetbaar", _vi["n_checked"],
                    _vi["n_dropped"], _vi["n_unmeasurable"])

    # ── Sensoruitval, werkwijze confirm_desat: fase 1, de apneus ──────────
    # Vóór stap 7b: een vervallen apneu mag daar geen hypopnee meer
    # verdringen. De hypopneeën volgen in stap 8b2, op de definitieve lijst.
    _drop_iv = _dropout_sensor_intervals(
        resp, _second, apnea_flow is flow_therm_data)
    _drop_uniq = str(profile.get("FLOW_DROPOUT_CONFIRM_UNIQUE") or "strict")
    _drop_basis = str(profile.get("FLOW_DROPOUT_CONFIRM_BASELINE") or "event")
    _drop_nadir = bool(profile.get("SPO2_NADIR_TIME_AXIS", True))
    if _drop_iv is not None and resp.get("success"):
        from .postprocess import confirm_dropout_events
        _kept, _weg, _ds = confirm_dropout_events(
            resp.get("events", []) or [], _drop_iv, spo2_data,
            sf_spo2 or sf_flow or 1.0, hypno, only="apnea",
            drop_pct=float(profile.get("DESATURATION_DROP_PCT", 3.0)),
            post_win_s=float(profile.get("POST_EVENT_WINDOW_S", 45.0)),
            post_s=float(resp["flow_dropout"].get("post_s") or 0.0),
            unique=_drop_uniq, baseline=_drop_basis,
            nadir_time_axis=_drop_nadir)
        resp["flow_dropout"]["confirm_unique"] = _drop_uniq
        resp["flow_dropout"]["confirm_baseline"] = _drop_basis
        resp["flow_dropout"]["confirmation"] = {"apneas": _ds}
        resp["flow_dropout"]["dropped"] = _dropout_compact(_weg)
        if _weg:
            resp["events"] = _kept
            resp["summary"] = _compute_summary(
                _kept, hypno, artifact_epochs, denominator=_den_mode)
        logger.info("[pneumo] sensoruitval (confirm_desat): %d apneus in "
                    "uitval, %d bevestigd, %d vervallen",
                    _ds["n_in_dropout"], _ds["n_confirmed"], _ds["n_dropped"])

    output["respiratory"] = resp



    # `dual_sensor` betekent: apneus en hypopneeën zijn op VERSCHILLENDE
    # sensoren gescoord. respiratory.py zette de vlag op True zodra er
    # überhaupt een hypopnee-kanaal was, zonder te vergelijken — en omdat
    # _resolve_flow_channels() bij een ontbrekende thermistor terugvalt op
    # hetzelfde kanaal, stond hij praktisch altijd aan. De enige consument
    # is de rapportnoot "apneu op thermistor, hypopneu op nasale druk", die
    # daardoor een methodiek claimde die niet was toegepast.
    #
    # meta["flow_channels"]["dual_sensor"] is wél correct berekend (beide
    # kanalen aanwezig); die is hier de bron van waarheid.
    _fc = (output.get("meta", {}) or {}).get("flow_channels", {}) or {}
    if isinstance(resp, dict) and "dual_sensor" in _fc:
        resp["dual_sensor"] = bool(_fc["dual_sensor"])

    # ── Step 1a (v0.2.8): AHI Confidence Interval ─────────────────────────
    # Run all 3 profiles and compute [strict–sensitive] interval + robustness
    logger.info("[pneumo 1a/11] AHI confidence interval (3 profiles)...")
    try:
        _all_profiles = ["strict", "standard", "sensitive"]
        _failed_arms = {}
        _profile_results = {}
        # Reuse the primary result for whichever interval profile is the same as
        # the primary. Match on the resolved profile name (_PROFILE_NAME), not the
        # legacy alias string — fixes a bug where canonical names like
        # 'aasm_v3_rec' never equalled 'standard', so the primary was needlessly
        # re-scored as a 4th full pass.
        _primary_name = (profile or {}).get("_PROFILE_NAME")
        # De gedeelde voorbewerkingscache geldt alleen bij hetzelfde signaal.
        # Zodra de sweep een ánder kanaal leest dan de primaire pas, zouden de
        # envelope en de dynamische basislijn van het apneukanaal komen terwijl
        # de events op het referentiekanaal gescoord worden. Verse cache dan.
        _sweep_precomp = _precomp if ref_flow is apnea_flow else {}
        for _pname in _all_profiles:
            _alt_profile = SCORING_PROFILES.get(_pname, {})
            if _alt_profile.get("_PROFILE_NAME") == _primary_name:
                # Reuse primary result (identical profile)
                _profile_results[_pname] = resp.get("summary", {})
            else:
                # v0.14.1: het referentiekanaal, niet het apneukanaal. Dit is
                # een enkelsensor-herscoring; op een montage met een dode
                # thermistor stortte de strict-arm in en dat getal belandde als
                # "Rule 1B" in het rapport.
                _alt_resp = detect_respiratory_events(
                    flow_data    = ref_flow,
                    hypop_flow   = hypop_flow,
                    sf_hypop     = sf_hypop,
                    thorax_data  = thorax_data,
                    abdomen_data = abdomen_data,
                    spo2_data    = spo2_data,
                    sf_flow      = sf_ref,
                    sf_spo2      = sf_spo2 or sf_flow or 1.0,
                    hypno        = hypno,
                    artifact_epochs = artifact_epochs,
                    pos_data     = pos_data,
                    sf_pos       = sf_pos,
                    scoring_profile = _alt_profile,
                    ecg_data     = ecg_data_resp,
                    sf_ecg       = sf_ecg_resp,
                    signal_quality = output.get("signal_quality"),  # v0.3.001 BUG2
                    _precomputed = _sweep_precomp,
                )
                if not _alt_resp.get("success", True):
                    # Een gecrashte arm is geen AHI van 0,0. Buiten het
                    # interval houden en zeggen waarom (review 11-10-2026).
                    logger.warning("[pneumo] intervalarm %s mislukt (%s); "
                                   "arm buiten het interval gehouden",
                                   _pname, _alt_resp.get("error"))
                    _failed_arms[_pname] = str(_alt_resp.get("error"))
                    continue
                _profile_results[_pname] = _alt_resp.get("summary", {})

        # Een arm zonder AHI (geen noemer, of een lege samenvatting) is geen
        # arm met AHI 0,0: buiten het interval, met reden.
        for _pname in _all_profiles:
            if (_pname not in _failed_arms and _profile_results.get(
                    _pname, {}).get("ahi_total") is None):
                _failed_arms[_pname] = "geen AHI (geen noemer of lege samenvatting)"
        _ahi_strict    = _profile_results.get("strict", {}).get("ahi_total")
        _ahi_standard  = _profile_results.get("standard", {}).get("ahi_total")
        _ahi_sensitive = _profile_results.get("sensitive", {}).get("ahi_total")
        if _failed_arms:
            # Interval, ernst en robuustheid alleen over de armen die liepen.
            _ok = {k: v for k, v in (("strict", _ahi_strict),
                                     ("standard", _ahi_standard),
                                     ("sensitive", _ahi_sensitive))
                   if k not in _failed_arms}
            _arm_out = {}
            for _k in ("strict", "standard", "sensitive"):
                if _k in _failed_arms:
                    _arm_out[_k] = {"ahi": None, "oahi": None, "severity": None,
                                    "success": False, "error": _failed_arms[_k]}
                else:
                    _o = _profile_results.get(_k, {}).get("oahi", _ok[_k])
                    _arm_out[_k] = {"ahi": round(_ok[_k], 1), "oahi": round(_o, 1),
                                    "severity": _ahi_severity(_ok[_k])}
            _vals = list(_ok.values())
            output["ahi_interval"] = {
                **_arm_out,
                "interval": [round(min(_vals), 1), round(max(_vals), 1)] if _vals else None,
                "robustness_grade": "C",
                "robustness_label": "Uncertain — an interval arm failed: "
                                    + ", ".join(sorted(_failed_arms)),
                "failed_arms": dict(_failed_arms),
                "primary_profile": scoring_profile,
            }
            output["respiratory"]["profile_comparison"] = {
                _k: {"oahi": _arm_out[_k]["oahi"]} for _k in _arm_out}
            raise _IntervalArmFailed()

        # Dezelfde ernstbanden als de rest van het pakket (_ahi_severity);
        # hier stond een lokale kopie.
        _sev_strict    = _ahi_severity(_ahi_strict)
        _sev_standard  = _ahi_severity(_ahi_standard)
        _sev_sensitive = _ahi_severity(_ahi_sensitive)

        _sevs = [_sev_strict, _sev_standard, _sev_sensitive]
        if _sevs[0] == _sevs[1] == _sevs[2]:
            _robustness = "A"
            _robustness_label = "Robust — all profiles concordant"
        elif _sevs.count(max(set(_sevs), key=_sevs.count)) >= 2:
            _robustness = "B"
            _robustness_label = "Probable — 2/3 profiles concordant"
        else:
            _robustness = "C"
            _robustness_label = "Uncertain — profiles discordant, manual review recommended"

        _oahi_strict    = _profile_results.get("strict", {}).get("oahi", _ahi_strict)
        _oahi_standard  = _profile_results.get("standard", {}).get("oahi", _ahi_standard)
        _oahi_sensitive = _profile_results.get("sensitive", {}).get("oahi", _ahi_sensitive)

        output["ahi_interval"] = {
            "strict":    {"ahi": round(_ahi_strict, 1),    "oahi": round(_oahi_strict, 1),    "severity": _sev_strict},
            "standard":  {"ahi": round(_ahi_standard, 1),  "oahi": round(_oahi_standard, 1),  "severity": _sev_standard},
            "sensitive": {"ahi": round(_ahi_sensitive, 1), "oahi": round(_oahi_sensitive, 1), "severity": _sev_sensitive},
            "interval":  [round(min(_ahi_strict, _ahi_standard, _ahi_sensitive), 1),
                          round(max(_ahi_strict, _ahi_standard, _ahi_sensitive), 1)],
            "robustness_grade": _robustness,
            "robustness_label": _robustness_label,
            "primary_profile":  scoring_profile,
        }
        # Backward compat: populate profile_comparison for PDF report
        output["respiratory"]["profile_comparison"] = {
            "strict":    {"oahi": round(_oahi_strict, 1)},
            "standard":  {"oahi": round(_oahi_standard, 1)},
            "sensitive": {"oahi": round(_oahi_sensitive, 1)},
        }
        logger.info("[pneumo] AHI interval: [%.1f – %.1f] (%s → %s → %s), robustness: %s",
                     _ahi_strict, _ahi_sensitive, _sev_strict, _sev_standard,
                     _sev_sensitive, _robustness)
    except _IntervalArmFailed:
        pass
    except Exception as e:
        logger.warning("AHI interval computation failed: %s", e)
        output["ahi_interval"] = {"error": str(e)}

    # ── Step 1b (v0.8.16): Signal quality assessment ─────────────────────
    logger.info("[pneumo 1b/11] Signal quality assessment...")
    try:
        from .signal_quality_channels import assess_signal_quality
        # v0.8.41: renamed output key signal_quality -> channel_quality
        # to avoid naming conflict with new RIP pair quality module.
        output["channel_quality"] = assess_signal_quality(raw, ch, hypno)
        cq = output["channel_quality"]
        if cq.get("montage_warnings"):
            for w in cq["montage_warnings"]:
                logger.warning("[quality] MONTAGE: %s", w)
        if cq.get("overall_grade") == "poor":
            logger.warning("[quality] Overall signal quality: POOR")
    except Exception as e:
        logger.warning("Channel quality assessment failed: %s", e)
        output["channel_quality"] = {"overall_grade": "unknown", "error": str(e)}



    # ── Step 1c (v0.8.11): Baseline Anchoring ─────────────────────────────
    if ref_flow is not None:
        try:
            from .signal import compute_anchor_baseline  # not in the top-level import
            _anchor_env = preprocess_flow(
                ref_flow, sf_ref, is_nasal_pressure=False,
                envelope_method=_env_method, envelope_fs=_env_fs,
                denoise=_denoise)
            anchor_info = compute_anchor_baseline(
                _anchor_env, sf_ref, hypno,
                events=resp.get("events", []),
                artifact_epochs=artifact_epochs,
            )
            output["anchor_baseline"] = anchor_info
            if anchor_info.get("mouth_breathing_suspected"):
                logger.warning(
                    "Mond-ademen verdacht: anchor_ratio=%.2f — hypopnea-confidence mogelijk verlaagd",
                    anchor_info.get("anchor_ratio", 0),
                )
        except Exception as e:  # noqa: BLE001
            # Op WARNING, met de reden: op DEBUG was een gefaalde ankerbasislijn
            # in productie onzichtbaar, en het rapport meldde dan alleen
            # "niet betrouwbaar" zonder dat iemand kon zien waarom.
            logger.warning("[pneumo 1c] ankerbasislijn mislukt (%s): %s",
                           type(e).__name__, e)
            output["anchor_baseline"] = {"anchor_reliable": False,
                                         "error": str(e)}
    else:
        output["anchor_baseline"] = {"anchor_reliable": False}

    # ── Step 2: SpO2 ───────────────────────────────────────────────────────
    logger.info("[pneumo 2/11] SpO2 analysis...")
    if spo2_data is not None:
        output["spo2"] = _run_step("spo2", lambda: analyze_spo2(
            spo2_data, sf_spo2, hypno, artifact_epochs=artifact_epochs,
            index_denominator=spo2_index_denominator_from_profile(profile),
            desat_lookback=bool(profile.get("DESAT_LOOKBACK_WINDOW", False))))
        # v0.8.16: SpO2-frequentietoets (AASM: hooguit 3 s middeling). Op de
        # NATIEVE frequentie uit de EDF-kop: `sf_spo2` is de frequentie van de
        # array na MNE's opbemonstering en kon de drempel nooit raken.
        _sf_spo2_native = _rates.get(ch.get("spo2"), sf_spo2)
        if _sf_spo2_native is not None and _sf_spo2_native < 0.33:
            output["spo2"]["spo2_low_samplerate"] = True
            logger.warning("[pneumo] SpO2 samplerate %.2f Hz < 0.33 Hz "
                           "(>3s averaging — may underestimate ODI)",
                           _sf_spo2_native)
        output["spo2"]["spo2_samplerate"] = sf_spo2
        output["spo2"]["spo2_native_samplerate"] = _sf_spo2_native
    else:
        output["spo2"] = {"success": False, "error": "No SpO2 channel", "summary": {}}

    # (Positie en PLM: zie stap 8c, op de definitieve eventlijst.)

    # ── Step 4: Heart rate ─────────────────────────────────────────────────
    logger.info("[pneumo 4/9] Heart rate...")
    # Zonder pulse-kanaal valt dit terug op het ruwe ECG. Dat is geen bpm: de
    # golfvorm gaat ongewijzigd door het plausibiliteitsfilter en alles tussen
    # 20 en 250 in ADC-eenheden overleeft als "hartfrequentie". De rol gaat mee
    # naar analyze_heart_rate, dat de uitkomst dan als onbetrouwbaar markeert.
    # hr_data zelf blijft ongewijzigd — de arousal-analyse leest hetzelfde
    # signaal, en dat mag hier niet verschuiven.
    if pulse_data is not None:
        hr_data, sf_hr, _hr_source = pulse_data, sf_pulse, "pulse"
    else:
        hr_data, sf_hr = get("ecg")
        _hr_source = "ecg"
    output["heart_rate"] = (
        _run_step("heart_rate",
                  lambda: analyze_heart_rate(hr_data, sf_hr, hypno,
                                             source=_hr_source))
        if hr_data is not None
        else {"success": False, "error": "No HR/ECG channel", "summary": {}}
    )

    # ── Step 5: Snore ──────────────────────────────────────────────────────
    logger.info("[pneumo 5/9] Snore analysis...")
    output["snore"] = (
        _run_step("snore", lambda: analyze_snore(snore_data, sf_snore, hypno))
        if snore_data is not None
        else {"success": False, "error": "No snore channel", "summary": {}}
    )

    # ── Step 7: Arousal detection ──────────────────────────────────────────
    # De arousalkoppeling heeft de events als INVOER nodig en draait vóór stap
    # 7b, dus zij ziet per definitie niet de definitieve lijst. Dat is bewust
    # en staat hier expliciet; alle INDICES over de lijst (positie, PLM) komen
    # na de laatste mutatie, in stap 8c.
    _resp_events_for_arousal = list(resp.get("events", []) or [])
    # Eén slaaptijd-noemer voor de randindices (externe arousal-index,
    # CSR-dichtheid): zie PostProcessingRules.ancillary_tst_excludes_artifacts.
    _tst_art = bool(profile.get("ANCILLARY_TST_EXCLUDES_ARTIFACTS", True))
    if arousal_events is not None:
        logger.info(
            "[pneumo 7/9] Using %d externally provided arousals "
            "(EEG-based detection skipped)",
            len(arousal_events),
        )
        ext = _empty_arousal("external_arousals")
        ext["success"] = True
        ext["error"]   = None
        ext["source"]  = "external"
        ext["events"]  = list(arousal_events)
        # Arousal-index op dezelfde noemer als de AHI-familie: slaapepochs
        # min artefact-epochs. Hier werd door de VOLLEDIGE slaaptijd gedeeld.
        # Profielvlag `ancillary_tst_excludes_artifacts` (reproductieprofielen
        # op het oude gedrag).
        tst_h = tst_hours(hypno, artifact_epochs if _tst_art else None)
        ext["summary"]["arousal_index"] = (
            round(len(arousal_events) / tst_h, 2) if tst_h > 0 else None
        )
        output["arousal"] = ext
    elif eeg_data is not None and _AROUSAL_AVAILABLE:
        logger.info("[pneumo 7/9] Arousal detection & respiratory coupling...")
        flow_env_norm = _compute_flow_norm(ref_flow, sf_ref,
                                           _env_method, _env_fs, _denoise)
        # v0.9.0: arousal-afleidingsmodus. Clinical profielen defaulten naar 'multi'
        # (centraal + occipitaal + frontaal, event-level union + EOG-reject); dataset-
        # profielen (mesa_shhs) blijven 'single' voor NSRR-reproductie. Env
        # `PSGSCORING_AROUSAL_DERIVATION` overschrijft het profiel; bij < 2 bruikbare
        # afleidingen degradeert 'multi' vanzelf naar single (byte-identiek).
        _ar_mode = (os.environ.get("PSGSCORING_AROUSAL_DERIVATION")
                    or profile.get("AROUSAL_DERIVATION_MODE", "single")).lower()
        # v0.23.0: schaalvrij arousalcriterium (spectrale verschuiving i.p.v.
        # vermogen). Profielvlag `arousal_spectral_shift`, env-override
        # PSGSCORING_AROUSAL_SPECTRAL_SHIFT=0/1 zoals bij de afleidingsmodus.
        _ar_shift = bool(profile.get("AROUSAL_SPECTRAL_SHIFT", False))
        _ar_shift_env = os.environ.get("PSGSCORING_AROUSAL_SPECTRAL_SHIFT")
        if _ar_shift_env is not None:
            _ar_shift = _ar_shift_env == "1"
        # v0.23.0: hybride LGBM-pad. Tot nu toe ALLEEN via een env-variabele
        # bereikbaar, waardoor de keuze voor de hele installatie gold en
        # `mesa_shhs` niet gepind kon blijven terwijl klinische profielen hem
        # gebruiken. De env blijft werken en wint, zodat een meting kan
        # aantonen dat hij niet actief was.
        _ar_lgbm = bool(profile.get("AROUSAL_LGBM", False))
        # Env-override, zoals bij hysterese en de PLM-tijdbasis. Die ontbrak
        # hier als enige arousalvlag, en daardoor was de classifier niet per
        # run te schakelen: een meting die de classifier op een RERA-dragend
        # profiel wilde vergelijken, mat op 23-08-2026 stil NUL verschil op
        # 30/30 opnames. `arousal.py` kent de env wel, maar de pipeline geeft
        # een expliciete bool door en dan komt die code niet aan bod.
        _ar_lgbm_env = os.environ.get("PSGSCORING_AROUSAL_LGBM")
        if _ar_lgbm_env is not None:
            _ar_lgbm = _ar_lgbm_env == "1"
        _ar_hyst = bool(profile.get("AROUSAL_HYSTERESIS", False))
        _ar_hyst_env = os.environ.get("PSGSCORING_AROUSAL_HYSTERESIS")
        if _ar_hyst_env is not None:
            _ar_hyst = _ar_hyst_env == "1"
        _derivations = None
        _eog_arousal = None
        _eog_reject = False
        _gen_verruimd = False       # ook gedefinieerd in single-modus
        if _ar_mode == "multi":
            # Profielvlag `arousal_generic_derivations`, env-override
            # PSGSCORING_AROUSAL_GENERIC_DERIVATIONS=0/1 om beide armen op één
            # cohort te meten zonder de registry te muteren.
            _gen = bool(profile.get("AROUSAL_GENERIC_DERIVATIONS", False))
            _gen_env = os.environ.get("PSGSCORING_AROUSAL_GENERIC_DERIVATIONS")
            if _gen_env is not None:
                _gen = _gen_env == "1"
            _multi = _pick_eeg_multi(raw, ch, include_generic=_gen)
            # De drempel hoort bij het PAD. Alleen wanneer de terugval de
            # afleidingsset daadwerkelijk verruimde geldt het generieke
            # werkpunt (0,80): drie afleidingen op 0,70 overtellen (MESA
            # set 3: index 25,2 tegen menselijk 20,9), terwijl 0,80 op een
            # klinische montage 19 % te laag telt (PSG-IPA 30-08, regel aan).
            # De env-override op de drempel wint van beide, zodat een
            # meetharnas twee armen op een cohort kan draaien.
            if _gen and len(_multi) > 1:
                _basis = arousal_derivation_channels(raw.ch_names, ch)
                _gen_verruimd = len(_basis) < len(_multi)
                if _gen_verruimd:
                    logger.info(
                        "[pneumo] generieke EEG-afleidingen meegenomen: %s",
                        [n for n, _d, _s in _multi])
            if len(_multi) > 1:
                _derivations = _multi
                _eog_arousal = _pick_eog(raw, ch)
                # v0.23.1: default UIT, na meting. Op vijf PSG-IPA-opnames met
                # de hybride aan was deze verwerping nul keer beter, twee keer
                # identiek en drie keer slechter; op SN3 zakte de recall van
                # 0,383 naar 0,350. Hij haalde echte events weg zonder iets
                # terug te geven. Profielvlag `arousal_eog_reject`, met
                # PSGSCORING_AROUSAL_EOG_REJECT als override in beide
                # richtingen.
                _eog_env = os.environ.get("PSGSCORING_AROUSAL_EOG_REJECT")
                _eog_want = (_eog_env == "1" if _eog_env is not None
                             else bool(profile.get("AROUSAL_EOG_REJECT", False)))
                _eog_reject = _eog_want and _eog_arousal is not None
                logger.info("[pneumo] multi-derivatie arousal over %s (eog_reject=%s)",
                            [n for n, _d, _s in _multi], _eog_reject)
        try:
            # Profielvlag `arousal_uses_artifact_epochs`, env-override
            # PSGSCORING_AROUSAL_USES_ARTIFACT_EPOCHS=0/1 om beide armen op
            # één cohort te meten zonder de registry te muteren.
            _ar_thr = profile.get("AROUSAL_LGBM_THRESHOLD")
            _env_thr = os.environ.get("PSGSCORING_AROUSAL_LGBM_THRESHOLD")
            if _env_thr:
                try:
                    _ar_thr = float(_env_thr)
                except ValueError:
                    logger.warning(
                        "[pneumo] PSGSCORING_AROUSAL_LGBM_THRESHOLD=%r is geen "
                        "getal; profielwaarde aangehouden", _env_thr)
            if _gen_verruimd and _env_thr is None:
                _thr_gen = profile.get("AROUSAL_LGBM_THRESHOLD_GENERIC")
                if _thr_gen is not None:
                    _ar_thr = float(_thr_gen)
                    logger.info("[pneumo] generiek afleidingspad: werkpunt %s",
                                _ar_thr)
            _ar_use_art = bool(profile.get("AROUSAL_USES_ARTIFACT_EPOCHS", True))
            _env_art = os.environ.get("PSGSCORING_AROUSAL_USES_ARTIFACT_EPOCHS")
            if _env_art is not None:
                _ar_use_art = _env_art == "1"
            if not _ar_use_art and artifact_epochs:
                logger.info(
                    "[pneumo] arousalstap negeert %d artefact-epochs "
                    "(profielvlag)", len(artifact_epochs))
            _ar_detector = _arousal_detector(profile)
            if _ar_detector.startswith("unet_") and _eog_arousal is None:
                # Het U-Net (v1 of v2) heeft EOG nodig, ook buiten de multi-afleidingsmodus.
                _eog_arousal = _pick_eog(raw, ch)
            output["arousal"] = run_arousal_respiratory_analysis(
                eeg_data    = eeg_data,
                sf_eeg      = sf_eeg,
                flow_data   = ref_flow,
                flow_norm   = flow_env_norm,
                sf_flow     = sf_ref,
                resp_events = _resp_events_for_arousal,
                hypno       = hypno,
                emg_data    = emg_data,
                # Alleen de AROUSALSTAP; de lijst blijft elders doen wat ze
                # doet (TST-noemers, andere stappen). Onderdrukken kost hier
                # op MESA n=30 arousal-F1 0,421 -> 0,338, slechter op 30 van
                # 30, en `yasa.art_detect` doet het met 2,1 % gevlagd niet
                # beter dan de eigen regel met 19,9 %: het probleem is de
                # onderdrukking, niet de detector.
                artifact_epochs = (artifact_epochs if _ar_use_art else None),
                hr_data     = hr_data,
                sf_hr       = sf_hr or 1.0,
                derivations = _derivations,
                eog_data    = _eog_arousal,
                eog_reject  = _eog_reject,
                spectral_shift = _ar_shift,
                hysteresis  = _ar_hyst,
                lgbm        = _ar_lgbm,
                lgbm_threshold = _ar_thr,
                event_locked_threshold = _arousal_event_locked_threshold(profile),
                onset_offset_s = _arousal_onset_offset_s(profile),
                min_interval_s = _arousal_min_interval_s(profile),
                rem_alpha_baseline = bool(
                    profile.get("AROUSAL_REM_BASELINE_ALPHA", False)),
                # AASM v3 V.A Note 3: arousals in wake-epochs tellen mee.
                score_wake_arousals = _score_wake_arousals(profile),
                # AASM v3 V.A.1: alfa zonder versmalling.
                alpha_band_wide = _alpha_band_wide(profile),
                # Pleth fase 1: autonome re-ranker (opt-in). Zonder Pleth-
                # of hartslagkanaal weigert de selectie zelf, met reden in
                # summary["autonomic_rerank"].
                pleth_data = pleth_data,
                sf_pleth = sf_pleth,
                autonomic_rerank = _autonomic_rerank(profile),
                arousal_detector = _ar_detector,
                unet_threshold = _arousal_unet_threshold(profile, _ar_detector),
            )
        except Exception as e:  # noqa: BLE001 — arousal failure must not abort the run
            logger.warning("[pneumo] arousal analysis failed, continuing: %s", e)
            output["arousal"] = _empty_arousal(f"arousal_failed: {e}")
    else:
        reason = "No EEG channel" if eeg_data is None else "arousal_analysis not loaded"
        output["arousal"] = _empty_arousal(reason)

    # Eén vorm voor alle consumenten, ongeacht welke producent hierboven liep.
    output["arousal"] = _normalise_arousal_block(output["arousal"])

    # v0.35.0: fase 2 van de voorwaardelijke vereniging — nu de arousals er
    # zijn, beslist een arousal in [t0, t1 + venster] over de "pending"
    # enkelsensor-apneus; de rest vervalt en het venster valt terug op de
    # hypopneeroute (stap 7b of de envelope-detector heeft het al gezien).
    _conf_block = ((output.get("respiratory") or {}).get("dual_sensor_apnea")
                   or {}).get("confirmation")
    if _conf_block and _conf_block.get("n_pending"):
        from .postprocess import resolve_pending_apneas
        _resp_c = output["respiratory"]
        _aro_on = [float(a["onset_s"])
                   for a in ((output.get("arousal") or {}).get("events") or [])
                   if a.get("onset_s") is not None]
        _kept, _dropped, _cc2 = resolve_pending_apneas(
            _resp_c.get("events", []) or [], _aro_on,
            window_s=float(_conf_block.get("arousal_window_s", 15.0)))
        _conf_block.update(_cc2)
        _conf_block["dropped"] = [
            {k: e.get(k) for k in ("type", "onset_s", "duration_s",
                                   "corroboration", "thermistor_drop",
                                   "desaturation_pct")}
            for e in _dropped]
        if _dropped:
            _resp_c["events"] = _kept
            _resp_c["summary"] = _compute_summary(_kept, hypno, artifact_epochs, denominator=_den_mode)
        logger.info("[pneumo] voorwaardelijke vereniging: %d door arousal "
                    "bevestigd, %d vervallen", _cc2["n_arousal"],
                    _cc2["n_dropped"])

    # ── Step 7b: ademteug-gebaseerde hypopnee-detector (opt-in) ───────────
    # Vervangt ALLEEN de hypopneeën; apneus blijven uit de bestaande detector
    # (die haalt F1 0,83-0,93 op PSG-IPA en doet de effort-subtypering).
    if str(profile.get("HYPOPNEA_DETECTOR", "envelope")) == "breath_graded":
        _graded_applied = False
        try:
            from .breath_scoring import score_hypopneas_breathwise
            _resp = output.get("respiratory", {}) or {}
            _all = _resp.get("events", []) or []
            _apneas = [e for e in _all
                       if "hypopnea" not in str(e.get("type", "")).lower()]
            _excl = [(float(e["onset_s"]),
                      float(e["onset_s"]) + float(e.get("duration_s") or 0))
                     for e in _apneas if e.get("onset_s") is not None]
            # Sensoruitval op het hypopneekanaal: de teugen daar zijn ruis op een
            # losse sensor. Zonder dit kwam er op de plaats van een geschrapte
            # apneu een hypopnee terug (gemeten op MESA, 14-11-2026).
            _excl = _excl + _dropout_exclude_intervals(_resp)
            _ar = (output.get("arousal") or {}).get("events") or []
            _hyps, _bdiag = score_hypopneas_breathwise(
                breaths=_resp.get("_breaths", []),
                hypno=hypno,
                spo2=spo2_data,
                sf_spo2=sf_spo2 or 1.0,
                arousals=_ar,
                exclude_intervals=_excl,
                flow_reduction_threshold=1.0 - float(profile.get("HYPOPNEA_THRESHOLD", 0.70)),
                min_duration_s=float(profile.get("HYPOPNEA_MIN_DUR_S", 10.0)),
                max_duration_s=float(profile.get("HYPOPNEA_MAX_DUR_S", 60.0)),
                desat_threshold_pct=float(profile.get("DESATURATION_DROP_PCT", 3.0)),
                desat_low_baseline_relaxation=bool(
                    profile.get("DESAT_LOW_BASELINE_RELAXATION", False)),
                desat_measure=str(
                    profile.get("HYPOPNEA_DESAT_MEASURE", "lag_window")),
                strictness=float(profile.get("HYPOPNEA_STRICTNESS", 0.50)),
                # v0.14.4: de arousal-tak is nu profielgestuurd. Hij was de
                # enige as die niet gegradeerd was — p_arousal sprong naar het
                # gewicht zodra er een arousal in het venster lag, waardoor
                # p_confirm nooit onder dat gewicht kwam ongeacht de
                # desaturatie. Zie hypopnea_arousal_weight.
                arousal_weight=float(profile.get("HYPOPNEA_AROUSAL_WEIGHT", 0.90)),
                desat_width=float(profile.get("HYPOPNEA_DESAT_WIDTH", 0.80)),
                arousal_latency_grading=bool(
                    profile.get("HYPOPNEA_AROUSAL_LATENCY", False)),
                # Het koppelvenster was op DEZE tak niet profielgestuurd: het
                # profielveld bereikte alleen de Rule 1B-herstelpas (regel ~900),
                # terwijl `score_hypopneas_breathwise` op zijn eigen default van
                # 15 s draaide. Dezelfde grootheid stond dus op twee plekken en
                # kon uiteenlopen zonder dat iets dat merkte.
                #
                # Doorbedraden is byte-identiek: het enige profiel met een
                # afwijkend venster is `mesa_shhs` (5 s), en dat draait de
                # envelope-detector, niet deze tak.
                arousal_window_s=float(
                    profile.get("RULE1B_AROUSAL_WINDOW_S", 15.0)),
                # Env-overrides voor de drie scoringswijzigingen, zodat ze
                # gemeten kunnen worden zonder profielen te muteren —
                # zelfde patroon als PSGSCORING_BASELINE_MODE. Ze staan NA de
                # profielwaarden en winnen dus, zodat bestaande metingen
                # blijven werken. Niet gezet = gedrag van v0.13.0.
                **_breath_env_overrides(),
            )
            # Subtypering overerven. De envelope-detector classificeerde
            # dezelfde tijdvensters al met classify_apnea_type() — effort,
            # ECG, flattening — en die events worden hier weggegooid. Dat
            # label opnieuw berekenen zou de enveloppes moeten reconstrueren
            # die alleen binnen respiratory.py bestaan; overerven kost niets
            # en behoudt hypopnea_central / hypopnea_mixed in het rapport.
            # Waar geen envelope-event overlapt blijft het "hypopnea".
            _env_sub = [
                (float(e["onset_s"]),
                 float(e["onset_s"]) + float(e.get("duration_s") or 0.0),
                 str(e.get("type", "")))
                for e in _all
                if "hypopnea" in str(e.get("type", "")).lower()
                and str(e.get("type", "")) != "hypopnea"
                and e.get("onset_s") is not None
            ]
            _n_sub = 0
            for _h in _hyps:
                _a = float(_h["onset_s"])
                _b = _a + float(_h["duration_s"])
                _best, _ov = None, 0.0
                for _sa, _sb, _lab in _env_sub:
                    _o = min(_b, _sb) - max(_a, _sa)
                    if _o > _ov:
                        _best, _ov = _lab, _o
                if _best is not None:
                    _h["type"] = _best
                    _h["subtype_source"] = "inherited_from_envelope_detector"
                    _n_sub += 1
            _bdiag["n_subtyped"] = _n_sub
            _bdiag["n_envelope_subtyped"] = len(_env_sub)

            merged = sorted(_apneas + _hyps, key=lambda e: float(e["onset_s"]))
            output["respiratory"]["events"] = merged
            output["respiratory"]["summary"] = _compute_summary(
                merged, hypno, artifact_epochs, denominator=_den_mode)
            output["respiratory"]["breath_detector"] = _bdiag
            _graded_applied = True
            logger.info("[pneumo 7b] breath-graded hypopneas: %d scored from "
                        "%d candidates (SpO2 lag %.0fs)",
                        _bdiag.get("n_scored", 0), _bdiag.get("n_candidates", 0),
                        _bdiag.get("spo2_lag_s") or -1)
            # De positie- en PLM-indices volgen in stap 8c, op de lijst zoals
            # die na ALLE mutaties is; hier hoeft niets herrekend te worden.
        except Exception as e:  # noqa: BLE001 — nooit de hele run laten vallen
            logger.warning("[pneumo] breath-graded detector failed, keeping "
                           "envelope result: %s", e)
            # De terugval hoort in de UITVOER, niet alleen in het log: zonder
            # dit droeg de uitslag een breath-profielnaam en een breath-conform
            # `ahi_rule` terwijl de envelope-detector gedraaid had. Stap 9b
            # leest `detector_fallback` voor het regeloordeel.
            if not _graded_applied:
                output["respiratory"]["breath_detector"] = {
                    "status": "exception", "error": str(e),
                    "fallback": "envelope"}
                output["meta"]["detector_fallback"] = "envelope"

    # ── Step 8: Rule 1B reinstatement ─────────────────────────────────────
    logger.info("[pneumo 8/10] Rule 1B reinstatement...")
    rejected  = resp.get("rejected_hypopneas", [])
    # Zie PostProcessingRules.arousal_limb_wired. De plumbing is gerepareerd
    # (issue #16), maar WELK profiel daarop reageert is een profielkeuze met
    # het bestaande gedrag als default: arousal-afhankelijke stappen -
    # Rule 1B-reinstatement, FRI-RERA en de LightGBM-features - zouden anders
    # bestaande klinische en dataset-uitkomsten veranderen zonder dat elk
    # onderdeel afzonderlijk opnieuw gevalideerd is.
    #
    # Step 7b hierboven leest output["arousal"]["events"] rechtstreeks en
    # heeft zijn arousal-tak dus wel, ongeacht deze vlag.
    _ar_block = output.get("arousal", {}) or {}
    if _ar_block.get("source") == "external":
        # Door de aanroeper meegegeven arousals zijn nooit door issue #16
        # geraakt en worden altijd gehonoreerd: wie ze expliciet meegeeft,
        # vraagt erom. Dit is het pad dat cms_arousal in de golden dekt.
        arousals = list(_ar_block.get("events") or [])
        _rera_measured = True
    elif _arousal_limb_wired(profile):
        arousals = list(_ar_block.get("events") or [])
        _rera_measured = bool(_ar_block.get("success"))
    else:
        arousals = []
        _rera_measured = False
    # Rule 1B reinstates arousal-coupled hypopneas that lacked a qualifying
    # desaturation. Profiles that score hypopneas on desaturation ONLY (no
    # arousal qualifier) — cms_medicare, aasm_v1_rec (DESAT_OR_AROUSAL=False) —
    # must not do this, or their AHI is inflated by arousal-only events.
    allow_arousal = profile.get("DESAT_OR_AROUSAL", True)
    # Env-override zodat fase 4 de 2x2 kan meten zonder profielen te
    # muteren; zelfde patroon als PSGSCORING_BASELINE_MODE.
    _limb_env = os.environ.get("PSGSCORING_RULE1A_AROUSAL")
    limb_enabled  = (_limb_env.strip().lower() in ("1", "true", "yes", "on")
                     if _limb_env is not None
                     else bool(profile.get("RULE1A_AROUSAL_ENABLED", False)))

    # v0.12.3+: expliciete telling. De tak stond jarenlang op nul zonder dat
    # iets dat meldde; vanaf nu is 'nul' altijd zichtbaar mét reden.
    ar_stats = {
        "enabled":              limb_enabled,
        "n_arousals_available": len(arousals),
        "n_candidates_tested":  0,
        "n_arousal_coupled":    0,
        "n_qualified":          0,
        "skipped_reason":       None,
    }
    if not limb_enabled:
        ar_stats["skipped_reason"] = "disabled_by_profile"
    elif not allow_arousal:
        ar_stats["skipped_reason"] = "profile_scores_desaturation_only"
    elif not arousals:
        ar_stats["skipped_reason"] = "no_arousals_detected"
    elif not rejected:
        ar_stats["skipped_reason"] = "no_rejected_candidates"

    if rejected and arousals and allow_arousal and limb_enabled:
        reinstated, updated_events = reinstate_rule1a_arousal_hypopneas(
            rejected       = rejected,
            arousal_events = arousals,
            resp_events    = resp.get("events", []),
            hypno          = hypno,
            breaths        = resp.get("_breaths", []),
            arousal_window_s = profile.get("RULE1B_AROUSAL_WINDOW_S"),
            gap_max_breaths  = int(profile.get("RULE1A_GAP_MAX_BREATHS", 1)),
            min_flow_reduction_pct = _rule1a_gate_param(
                profile.get("RULE1A_AROUSAL_MIN_FLOW_RED_PCT"),
                os.environ.get("PSGSCORING_RULE1A_GATE_MIN_RED")),
            max_duration_s = _rule1a_gate_param(
                profile.get("RULE1A_AROUSAL_MAX_DUR_S"),
                os.environ.get("PSGSCORING_RULE1A_GATE_MAX_DUR")),
            min_local_reduction_pct = _rule1a_gate_param(
                profile.get("RULE1A_AROUSAL_MIN_LOCAL_RED_PCT"),
                os.environ.get("PSGSCORING_RULE1A_GATE_MIN_LOCAL_RED")),
            stats            = ar_stats,
            graded_candidates = _rule1b_graded_kandidaten(
                profile, output.get("arousal") or {}),
            graded_min_proba  = float(profile.get("RULE1B_MIN_PROBA", 0.50)),
        )
        if reinstated:
            logger.info("[pneumo 8] Rule 1B: %d hypopneas reinstated", len(reinstated))
            output["respiratory"]["events"]           = updated_events
            output["respiratory"]["summary"]          = _compute_summary(
                updated_events, hypno, artifact_epochs, denominator=_den_mode
            )
            # v0.12.3+: 1A is de correcte AASM-regel; de 1B-sleutel blijft
            # als alias omdat YASAFlaskified hem in twee rapporten leest.
            output["respiratory"]["rule1a_arousal_reinstated"] = len(reinstated)
            output["respiratory"]["rule1b_reinstated"] = len(reinstated)
    else:
        output["respiratory"].setdefault("rule1a_arousal_reinstated", 0)
        output["respiratory"].setdefault("rule1b_reinstated", 0)
    output["respiratory"]["rule1a_arousal_stats"] = ar_stats

    # ── Step 8a (v0.6.0): LightGBM candidate re-classification ────────────
    ml_path = profile.get("ML_CLASSIFIER_PATH")
    if ml_path:
        logger.info("[pneumo 8a/10] LightGBM re-classification...")
        try:
            from .ml_classifier import apply_ml_reclassification
            cur_accepted = output["respiratory"].get("events", [])
            cur_rejected = output["respiratory"].get("rejected_hypopneas", [])
            # Compute median SpO2 + thermistor type for context features
            _spo2_for_med = spo2_data
            if _spo2_for_med is not None:
                valid = _spo2_for_med[(_spo2_for_med > 50) & (_spo2_for_med <= 100)]
                _median_spo2 = float(np.median(valid)) if len(valid) else 95.0
            else:
                _median_spo2 = 95.0
            _therm_name = ch.get("flow_thermistor", "") or ""
            _therm_type = 0 if "therm" in _therm_name.lower() else 1
            # overall_qual5 not generally available; pass 0 as neutral
            _qual5 = 0
            # Zie PostProcessingRules.ml_arousal_features: dit model is
            # getraind terwijl de arousal-features aan de inferentiekant
            # altijd nul waren (issue #16). v0.13.0 repareert die plumbing,
            # maar het model heeft nooit een niet-nulwaarde gezien. Tot het
            # opnieuw getraind is krijgt het wat het kent — dat houdt ook de
            # NSRR/paper-v31-reproductie exact.
            _ml_arousals = (arousals
                            if profile.get("ML_AROUSAL_FEATURES", False)
                            else [])
            new_acc, new_rej, ml_meta = apply_ml_reclassification(
                accepted=cur_accepted,
                rejected=cur_rejected,
                arousals=_ml_arousals,
                hypno=hypno,
                sig_dur_s=raw.times[-1],
                # ZONDER artefact-epochs, met opzet: zo is dit model getraind
                # en zo zijn de NSRR/paper-cijfers gemaakt. Met de artefact-
                # gecorrigeerde slaaptijd zou de feature verschuiven.
                tst_h=tst_hours(hypno),
                overall_qual5=_qual5,
                median_spo2=_median_spo2,
                thermistor_type=_therm_type,
                booster_path=ml_path,
                threshold=profile.get("ML_THRESHOLD", 0.65),
            )
            if ml_meta.get("status") == "ok":
                output["respiratory"]["events"]               = new_acc
                output["respiratory"]["rejected_hypopneas"]   = new_rej
                output["respiratory"]["summary"]              = _compute_summary(
                    new_acc, hypno, artifact_epochs, denominator=_den_mode
                )
                output["respiratory"]["ml_reclassification"]  = ml_meta
            else:
                output["respiratory"]["ml_reclassification"] = ml_meta
                logger.warning("[ml] Skipped: %s", ml_meta.get("status"))
        except Exception as e:
            logger.warning("[ml] Re-classification failed: %s", e)
            output["respiratory"]["ml_reclassification"] = {"status": f"exception: {e}"}

    # ── Step 8b0: splits lange events op fysiologische ankers ─────────────
    # Vóór de desaturatielimiet: splitsen gebeurt juist ÓP desaturaties, dus
    # elk deel heeft daarna zijn eigen anker en de limiter hoort niet te vuren.
    # Default None = geen splitsing; zie PostProcessingRules.
    _split_s = profile.get("SPLIT_EVENTS_LONGER_THAN_S")
    if _split_s is not None and output["respiratory"].get("success"):
        try:
            from .respiratory import split_long_events
            from .spo2 import detect_desaturations
            _des = []
            if spo2_data is not None:
                _sf_s = sf_spo2 or sf_flow or 1.0
                _sleep = np.zeros(len(spo2_data), dtype=bool)
                for _ep, _st in enumerate(hypno):
                    if is_sleep(_st):
                        _a = int(_ep * EPOCH_LEN_S * _sf_s)
                        _b = int((_ep + 1) * EPOCH_LEN_S * _sf_s)
                        if _a < len(_sleep):
                            _sleep[_a:min(_b, len(_sleep))] = True
                if _sleep.any():
                    _des = [d["onset_s"] for d in detect_desaturations(
                        np.asarray(spo2_data, dtype=float), _sf_s, _sleep,
                        drop_pct=float(profile.get("DESATURATION_DROP_PCT", 3.0)))]
            _aro = [float(a.get("onset_s", 0.0)) for a in (arousals or [])]
            _acc, _rej, _sstats = split_long_events(
                output["respiratory"].get("events", []),
                output["respiratory"].get("rejected_hypopneas", []),
                threshold_s=float(_split_s),
                desat_onsets=_des, arousal_onsets=_aro,
            )
            if _sstats["n_split"]:
                output["respiratory"]["events"] = _acc
                output["respiratory"]["rejected_hypopneas"] = _rej
                output["respiratory"]["summary"] = _compute_summary(
                    _acc, hypno, artifact_epochs, denominator=_den_mode)
                logger.info(
                    "[pneumo 8b0] %d lange events gesplitst in %d delen "
                    "(%d op desaturatie, %d op arousal), %d fragmenten afgewezen",
                    _sstats["n_split"], _sstats["n_parts"],
                    _sstats["anchor_desat"], _sstats["anchor_arousal"],
                    _sstats["n_fragments_rejected"])
            output["respiratory"]["long_event_split"] = _sstats
        except Exception as e:
            logger.warning("[pneumo 8b0] splitsing overgeslagen: %s", e)
            output["respiratory"]["long_event_split"] = {"status": f"exception: {e}"}

    # ── Step 8b: begrens hergebruik van één desaturatie ───────────────────
    # Na 8a, zodat ook door de ML gepromoveerde kandidaten meetellen. Default
    # None = geen begrenzing = byte-identiek; zie PostProcessingRules.
    _desat_limit = profile.get("MAX_EVENTS_PER_DESATURATION")
    if _desat_limit is not None and output["respiratory"].get("success"):
        try:
            from .respiratory import limit_events_per_desaturation
            _acc, _rej, _dstats = limit_events_per_desaturation(
                output["respiratory"].get("events", []),
                output["respiratory"].get("rejected_hypopneas", []),
                spo2_data, sf_spo2 or sf_flow or 1.0, hypno,
                max_events=int(_desat_limit),
                drop_pct=float(profile.get("DESATURATION_DROP_PCT", 3.0)),
                post_win_s=float(profile.get("POST_EVENT_WINDOW_S", 45.0)),
            )
            if _dstats["n_degraded"]:
                output["respiratory"]["events"] = _acc
                output["respiratory"]["rejected_hypopneas"] = _rej
                output["respiratory"]["summary"] = _compute_summary(
                    _acc, hypno, artifact_epochs, denominator=_den_mode
                )
                logger.info(
                    "[pneumo 8b/10] desaturatiehergebruik begrensd op %d: "
                    "%d events gedegradeerd over %d groepen",
                    int(_desat_limit), _dstats["n_degraded"],
                    _dstats["n_groups_over_limit"])
            output["respiratory"]["desat_reuse_limit"] = _dstats
        except Exception as e:
            logger.warning("[pneumo 8b/10] begrenzing overgeslagen: %s", e)
            output["respiratory"]["desat_reuse_limit"] = {"status": f"exception: {e}"}

    # ── Step 8b2: sensoruitval, werkwijze confirm_desat, fase 2 ───────────
    # Na 7b, Rule 1B, de ML-promotie en 8b: de hypopneeën op de lijst zoals
    # die nu is. Bevestigde apneus uit fase 1 dragen hun desaturatie al.
    if _drop_iv is not None and output["respiratory"].get("success"):
        try:
            from .postprocess import confirm_dropout_events
            _fd = output["respiratory"].setdefault("flow_dropout", {})
            _kept, _weg, _ds = confirm_dropout_events(
                output["respiratory"].get("events", []) or [], _drop_iv,
                spo2_data, sf_spo2 or sf_flow or 1.0, hypno,
                drop_pct=float(profile.get("DESATURATION_DROP_PCT", 3.0)),
                post_win_s=float(profile.get("POST_EVENT_WINDOW_S", 45.0)),
                post_s=float(_fd.get("post_s") or 0.0),
                unique=_drop_uniq, baseline=_drop_basis,
                nadir_time_axis=_drop_nadir)
            _fd.setdefault("confirmation", {})["final"] = _ds
            _fd["dropped"] = (_fd.get("dropped") or []) + _dropout_compact(_weg)
            if _weg:
                output["respiratory"]["events"] = _kept
                output["respiratory"]["summary"] = _compute_summary(
                    _kept, hypno, artifact_epochs, denominator=_den_mode)
            logger.info("[pneumo 8b2] sensoruitval (confirm_desat): %d events "
                        "in uitval, %d bevestigd, %d vervallen",
                        _ds["n_in_dropout"], _ds["n_confirmed"], _ds["n_dropped"])
        except Exception as e:  # noqa: BLE001 — nooit de hele run laten vallen
            logger.warning("[pneumo 8b2] bevestiging overgeslagen: %s", e)
            output["respiratory"].setdefault("flow_dropout", {})[
                "confirmation_error"] = str(e)

    # ── Stap 8c: positie en PLM op de DEFINITIEVE eventlijst ──────────────
    # Beide nemen de eventlijst als invoer: de AHI per houding telt events per
    # epoch, de PLM-stap sluit beenbewegingen binnen 0,5 s van een eventeinde
    # uit. Tot 11-10-2026 draaiden ze als stap 3 en 6, op de lijst van stap 1,
    # terwijl de voorwaardelijke vereniging, stap 7b, Rule 1B, de LightGBM-
    # herclassificatie, het splitsen van lange events en de desaturatie-
    # begrenzing die lijst daarna nog veranderden. Alleen 7b rekende de
    # positie opnieuw; de PLM-exclusie nooit. Hier staat de lijst vast: stap 9
    # markeert alleen nog (csr_flagged) en stap 11 verandert alleen labels, en
    # geen van beide analyses kijkt naar het type.
    #
    # Profielvlag `indices_on_final_event_list`; `mesa_shhs` en `chicago_1999`
    # staan op het oude gedrag en rekenen op de momentopname van stap 1 --
    # dezelfde lijst die stap 3 en 6 destijds zagen.
    _final_events = (output["respiratory"].get("events", []) or []
                     if profile.get("INDICES_ON_FINAL_EVENT_LIST", True)
                     else _resp_events_for_arousal)
    logger.info("[pneumo 8c/11] Position analysis...")
    # `pos_codes` is bij het inlezen al naar recordercodes geschaald.
    output["position"] = (
        _run_step("position", lambda: analyze_position(
            pos_codes, sf_pos, hypno, _final_events,
            position_code_map=position_code_map,
            position_unit_scale=1.0))
        if pos_data is not None
        else {"success": False, "error": "No position channel", "summary": {}}
    )

    logger.info("[pneumo 8c/11] PLM detection...")
    if (leg_l_data is not None or leg_r_data is not None
            or leg_uni_data is not None):
        # v0.23.0: tijdbasis van de RMS-vensters. Profielvlag `plm_time_base`,
        # env-override PSGSCORING_PLM_TIME_BASE=0/1.
        _plm_tb = bool(profile.get("PLM_TIME_BASE", False))
        _plm_tb_env = os.environ.get("PSGSCORING_PLM_TIME_BASE")
        if _plm_tb_env is not None:
            _plm_tb = _plm_tb_env == "1"
        # Het ongezijderde kanaal gaat door de linkertak -- die is niet
        # links-specifiek, ze is gewoon de eerste van de twee. De provenance
        # in meta["plm_channels"] zegt wat het werkelijk was.
        output["plm"] = _run_step("plm", lambda: analyze_plm(
            leg_l_data if leg_l_data is not None else leg_uni_data,
            leg_r_data,
            sf_leg or raw.info["sfreq"], hypno,
            resp_events=_final_events,
            artifact_epochs=_den_art,            # alleen de noemer (profielveld index_denominator)
            time_base_fix=_plm_tb,
            # Niet hier afkappen: `plm_arousal_index` moet over de hele nacht
            # rekenen. De payloadgrens gaat er in _cap_plm_event_list() af,
            # na _compute_arousal_etiology().
            event_list_cap=None,
            offset_aasm=_plm_offset_aasm(profile),
            leg_unit=_leg_unit(raw, [ch.get("leg_l"), ch.get("leg_r"),
                                     ch.get("leg")]),
            bilateral_window_s=_plm_bilateral_window_s(profile),
            resp_exclusion=plm_resp_exclusion_from_profile(profile),
        ))
    else:
        output["plm"] = {"success": False, "error": "No leg-EMG channels", "summary": {}}

    # ── Step 9: Cheyne-Stokes ──────────────────────────────────────────────
    logger.info("[pneumo 9/10] Cheyne-Stokes detection...")
    if ref_flow is not None:
        try:
            flow_env_csr = preprocess_flow(
                ref_flow, sf_ref,
                envelope_method=_env_method, envelope_fs=_env_fs,
                denoise=_denoise)
            # De envelope is van het REFERENTIEkanaal gebouwd; de frequentie
            # hoort daar dan ook bij, niet bij het apneukanaal.
            output["cheyne_stokes"] = detect_cheyne_stokes(
                flow_env_csr, sf_ref, hypno,
                period_rectified=csr_period_rectified_from_profile(profile),
                band_fixed_rate=bool(profile.get("CSR_BAND_FIXED_RATE", False)),
            )
        except Exception as e:
            logger.warning("CSR detection failed: %s", e)
            output["cheyne_stokes"] = {"success": False, "csr_detected": False, "error": str(e)}
    else:
        output["cheyne_stokes"] = {"success": False, "csr_detected": False}

    # ── Fix 3: Retroactief CSR-event markering na CSR-detectie ────────────
    csr_info = output.get("cheyne_stokes", {})
    if csr_info.get("csr_detected") and output["respiratory"].get("success"):
        from .respiratory import _flag_csr_events
        events_flagged = _flag_csr_events(
            output["respiratory"]["events"], csr_info
        )
        output["respiratory"]["events"] = events_flagged
        # Herbereken summary met CSR-info
        output["respiratory"]["summary"] = _compute_summary(
            events_flagged,
            hypno,
            artifact_epochs,
            csr_info=csr_info,
            denominator=_den_mode,
        )
        n_flagged = sum(1 for e in events_flagged if e.get("csr_flagged"))
        logger.info("Fix3 (pipeline): %d events gemarkeerd als CSR-gerelateerd", n_flagged)

    # De CSR-poort-provenance NA de herberekening hierboven aanhechten:
    # eerder gezet zou zij precies in het csr_detected-geval verloren gaan.
    if _se_gate_info is not None and isinstance(
            output.get("respiratory", {}).get("summary"), dict):
        output["respiratory"]["summary"]["shape_evidence_gate"] = _se_gate_info
    # Tweepassagepoort-provenance: zelfde aanhechtpunt en om dezelfde reden
    # (stap 9 herberekent de summary precies in het csr_detected-geval).
    _tp = output.get("respiratory", {}).get("two_pass_gate")
    if _tp is not None and isinstance(
            output.get("respiratory", {}).get("summary"), dict):
        output["respiratory"]["summary"]["two_pass_gate"] = _tp

    # ── Step 9b (v0.8.16): RERA index and RDI ─────────────────────────────
    # MUST run AFTER the CSR summary recompute above: Fix 3 replaces
    # output["respiratory"]["summary"] with a fresh _compute_summary() dict on
    # CSR-positive nights, which would otherwise drop the RERA/RDI/REM-NREM keys
    # this adds. On non-CSR nights Fix 3 does not fire and nothing between the
    # old (step 8b) and this position touches the summary, so the values are
    # unchanged; on CSR nights the keys are now retained (bug fix, v0.7.4).
    # Hoe zeker is een index bij DEZE ziektelast? Naast het getal, want een
    # AHI van 8 en een AHI van 40 dragen niet dezelfde zekerheid en het rapport
    # zei dat nergens. Zie indices.expected_scorer_agreement.
    try:
        _rs = (output.get("respiratory") or {}).get("summary")
        if _rs is not None:
            from .indices import expected_scorer_agreement
            _rs["scorer_agreement_expectation"] = expected_scorer_agreement(
                _rs.get("n_ah_total"))
    except Exception as e:  # noqa: BLE001
        logger.warning("[pneumo] overeenstemmingsverwachting mislukt (%s): %s",
                       type(e).__name__, e)

    # Welke regel draagt deze AHI? Naast het getal, niet in het herkomstblok:
    # `hypopnea_criterion` staat daar al sinds v0.11.0 en werd door geen enkele
    # consument gelezen. Zie docs/AASM_v3_conformiteit.md §1.1.
    try:
        if (output.get("respiratory") or {}).get("summary") is not None:
            # Het oordeel over de RUN, niet alleen over het profiel: een
            # gefaalde arousalstap of de detectorterugval van stap 7b maakt
            # van een breath-profiel een desaturatie-only uitslag, en dan
            # hoort `hypopnea_criterion` in het herkomstblok hetzelfde te
            # zeggen. In het normale geval verandert hier niets.
            output["respiratory"]["summary"]["ahi_rule"] = ahi_rule_conformity(
                profile, output)
            _limb_ran, _limb_nota = _arousal_limb_as_run(profile, output)
            if not _limb_ran and arousal_limb_is_effective(profile):
                output["meta"]["hypopnea_criterion"] = _hypopnea_criterion_str(
                    profile,
                    as_run_reason=(_limb_nota
                                   or "arousal step produced no detection"))
    except Exception as e:  # noqa: BLE001
        logger.warning("[pneumo] AHI-regeloordeel mislukt (%s): %s",
                       type(e).__name__, e)

    logger.info("[pneumo 9b/11] RERA and RDI computation...")
    _compute_rera_rdi(output, hypno, arousals, _den_art,
                      rera_measured=_rera_measured,
                      arousal_window_s=float(
                          profile.get("RERA_AROUSAL_WINDOW_S", 15.0)),
                      rem_alias_excludes_uncertain=bool(
                          profile.get("REM_AHI_ALIAS_EXCLUDES_UNCERTAIN", True)))

    # ── Step 9c: clinical phenotype flags (POSA, REM-predominant) — v0.10.0 ──
    # Output-additive; derived from the already-computed position + REM/NREM indices.
    _compute_phenotypes(output, hypno)

    # ── Step 9d: ventilatory burden (AJRCCM 2023) — v0.10.0, recalibrated v0.12.0 ──
    # VB = % of sleep with airflow < 50% of the eupneic baseline (proportion of
    # "small breaths"); bounded 0–100%, normative ≈ ≤25%. Replaces the earlier
    # %·min/h area integral.
    if ref_flow is not None and output["respiratory"].get("success"):
        try:
            _vb_fn = _compute_flow_norm(ref_flow, sf_ref,
                                        _env_method, _env_fs, _denoise)
            output["respiratory"]["summary"]["ventilatory_burden"] = (
                compute_ventilatory_burden(
                    _vb_fn, sf_ref,
                    output["respiratory"].get("_breaths", []), hypno))
            output["respiratory"]["summary"]["ventilatory_burden_method"] = (
                VB_METHOD)
        except Exception as e:  # noqa: BLE001 — VB failure must not abort scoring
            logger.warning("[pneumo] ventilatory burden failed: %s", e)

    # ── Step 10: Hypoxic burden (Azarbarzin et al., Eur Heart J 2019) ─────
    _hb_percentile = _hb_azarbarzin = None
    if spo2_data is not None and output["respiratory"].get("success"):
        try:
            resp_events = output["respiratory"].get("events", [])
            _hb_percentile = compute_hypoxic_burden(
                spo2_data, sf_spo2, resp_events, hypno,
                local_baseline_only=bool(
                    profile.get("HYPOXIC_BURDEN_LOCAL_BASELINE", False)),
                cap_at_next_event=bool(
                    profile.get("HYPOXIC_BURDEN_CAP_AT_NEXT_EVENT", False)),
            )
            _hb_aza_fout = None
            try:
                _hb_azarbarzin = compute_hypoxic_burden(
                    spo2_data, sf_spo2, resp_events, hypno,
                    baseline_method="azarbarzin", window_method="flanking")
                if _hb_azarbarzin.get("error"):
                    _hb_aza_fout = str(_hb_azarbarzin["error"])
                    _hb_azarbarzin = None
            except Exception as e:  # noqa: BLE001
                _hb_aza_fout = str(e)
                _hb_azarbarzin = None
                logger.warning("Hypoxic burden (azarbarzin) failed: %s", e)
            # Welke van de twee het GERAPPORTEERDE getal is, bepaalt het
            # profiel (hypoxic_burden_method; klinische profielen sinds
            # 29-11-2026 "azarbarzin", de bevroren profielen "percentile").
            _hb_method = str(profile.get("HYPOXIC_BURDEN_METHOD", "percentile"))
            if _hb_method not in ("percentile", "azarbarzin"):
                raise ValueError(f"HYPOXIC_BURDEN_METHOD={_hb_method!r}")
            # Mislukt de gepubliceerde definitie, dan blijft er een getal: de
            # eigen methode, met haar eigen label en de reden van de terugval.
            if _hb_method == "azarbarzin" and _hb_azarbarzin is not None:
                hb = copy.deepcopy(_hb_azarbarzin)
            else:
                hb = copy.deepcopy(_hb_percentile)
                if _hb_method == "azarbarzin":
                    hb["fallback_reason"] = (
                        f"gepubliceerde definitie mislukt: {_hb_aza_fout}")
            output["hypoxic_burden"] = hb
            if output.get("spo2", {}).get("summary"):
                output["spo2"]["summary"]["hypoxic_burden"] = hb.get("hypoxic_burden")
                output["spo2"]["summary"]["hypoxic_burden_unit"] = hb.get("unit")
                # v0.23.0: WELKE definitie het getal opleverde. De burden kan op
                # vier manieren berekend worden en die geven op dezelfde opname
                # waarden die een factor 0,29 tot 2,34 uiteenlopen (gemeten op
                # acht MESA-opnames, docs/hypoxic_burden_bevinding.md). Een
                # consument -- rapport, export, vergelijking tussen centra --
                # kan zonder dit veld niet weten wat hij voor zich heeft, en de
                # gepubliceerde afkapwaarden gelden alleen voor "azarbarzin".
                output["spo2"]["summary"]["hypoxic_burden_method"] = (
                    hb.get("baseline_method"))
                # De reden van een leeg getal (signaaltoets) hoort bij het
                # getal, net als het aandeel onbruikbare SpO2 waarop ze steunt.
                output["spo2"]["summary"]["hypoxic_burden_spo2_bad_fraction"] = (
                    hb.get("spo2_bad_fraction"))
                if hb.get("hypoxic_burden_unreliable"):
                    output["spo2"]["summary"]["hypoxic_burden_unreliable"] = (
                        hb["hypoxic_burden_unreliable"])
            logger.info("[pneumo 10/10] Hypoxic burden: %.1f %%·min/h (%d events)",
                        hb.get("hypoxic_burden") or 0, hb.get("n_events_with_burden", 0))
        except Exception as e:
            logger.warning("Hypoxic burden failed: %s", e)
            output["hypoxic_burden"] = {"hypoxic_burden": None, "error": str(e)}
    else:
        output["hypoxic_burden"] = {"hypoxic_burden": None}

    # ── Step 10b: hartslagstijging per respiratoir event (Huang e.a., JACC
    # Asia 2026) — rapportmaat naast hypoxic en ventilatory burden, op
    # dezelfde eventlijst als de hypoxic burden. Verandert geen index. De
    # hartslagreeks is die van stap 4 (pulse; een ruw ECG geeft None met
    # reden). Falen mag de scoring nooit afbreken.
    try:
        _hs_events = (output["respiratory"].get("events", [])
                      if output["respiratory"].get("success") else [])
        hs = compute_event_hr_surge(hr_data, sf_hr, _hs_events, hypno,
                                    source=_hr_source)
        output["hr_surge"] = hs
        _hr_blok = output.get("heart_rate") or {}
        if _hr_blok.get("success") and isinstance(_hr_blok.get("summary"), dict):
            _hr_blok["summary"]["event_hr_surge_bpm"] = hs.get("hr_surge_mean_bpm")
            _hr_blok["summary"]["event_hr_surge_method"] = hs.get("method")
            _hr_blok["summary"]["event_hr_surge_n"] = hs.get("n_events_valid")
        if hs.get("hr_surge_mean_bpm") is not None:
            logger.info("[pneumo 10b/11] HR surge: %.1f bpm (%d events)",
                        hs["hr_surge_mean_bpm"], hs.get("n_events_valid", 0))
    except Exception as e:  # noqa: BLE001 — rapportmaat, nooit blokkerend
        logger.warning("HR surge failed: %s", e)
        output["hr_surge"] = {"hr_surge_mean_bpm": None, "error": str(e)}

    # ── Step 10c: alle definities van de hypoxic burden naast elkaar; het
    # gerapporteerde getal is er één van (zie stap 10).
    #   - "azarbarzin": de gepubliceerde eventgebonden definitie; alleen
    #     daarvoor gelden de gepubliceerde afkapwaarden.
    #   - "percentile": de eigen methode van de bibliotheek.
    #   - "oximetry" (desaturaties >= 2 %, de gepubliceerde drempel) en
    #     "oximetry_3pct": uit de oximetrie alleen (Esmaeili 2023),
    #     onafhankelijk van de respiratoire scoring.
    # Rapportmaten; falen mag de scoring nooit afbreken.
    _hb_var: dict = {}
    if spo2_data is not None:
        try:
            _hb_var["oximetry"] = compute_hypoxic_burden_oximetry(
                spo2_data, sf_spo2, hypno)
            _hb_var["oximetry_3pct"] = compute_hypoxic_burden_oximetry(
                spo2_data, sf_spo2, hypno, drop_pct=3.0)
        except Exception as e:  # noqa: BLE001
            logger.warning("Hypoxic burden (oximetry) failed: %s", e)
            _hb_var["oximetry"] = {"hypoxic_burden": None, "error": str(e)}
        if _hb_percentile is not None:
            _hb_var["percentile"] = _hb_percentile
        if _hb_azarbarzin is not None:
            _hb_var["azarbarzin"] = _hb_azarbarzin
    output["hypoxic_burden_variants"] = _hb_var

    # ── Step 10d: ΔHR volgens Azarbarzin (AJRCCM 2021), naast de
    # hartslagstijging van stap 10b: hoogste puls na het event in een
    # patiënt-eigen venster min laagste puls tijdens het event.
    try:
        dh = compute_event_delta_hr(
            hr_data, sf_hr,
            (output["respiratory"].get("events", [])
             if output["respiratory"].get("success") else []),
            hypno, source=_hr_source)
        output["delta_hr"] = dh
        _hr_blok = output.get("heart_rate") or {}
        if (dh.get("delta_hr_mean_bpm") is not None and _hr_blok.get("success")
                and isinstance(_hr_blok.get("summary"), dict)):
            _hr_blok["summary"]["event_delta_hr_bpm"] = dh["delta_hr_mean_bpm"]
            _hr_blok["summary"]["event_delta_hr_method"] = dh.get("method")
            _hr_blok["summary"]["event_delta_hr_n"] = dh.get("n_events_valid")
    except Exception as e:  # noqa: BLE001
        logger.warning("Delta HR failed: %s", e)
        output["delta_hr"] = {"delta_hr_mean_bpm": None, "error": str(e)}

    # ── Step 10e: arousal burden (Shahrbabaki, Eur Heart J 2021) ───────────
    try:
        _ar = output.get("arousal") or {}
        output["arousal_burden"] = compute_arousal_burden(
            _ar.get("events") if _ar.get("success") else None, hypno)
        if (output["arousal_burden"].get("arousal_burden_pct") is not None
                and isinstance(_ar.get("summary"), dict)):
            _ar["summary"]["arousal_burden_pct"] = output[
                "arousal_burden"]["arousal_burden_pct"]
    except Exception as e:  # noqa: BLE001
        logger.warning("Arousal burden failed: %s", e)
        output["arousal_burden"] = {"arousal_burden_pct": None, "error": str(e)}

    # ── Step 11: Post-processing — central/mixed refinement ───────────────
    if output["respiratory"].get("success"):
        try:
            from .postprocess import postprocess_respiratory_events
            pp = postprocess_respiratory_events(
                events=output["respiratory"].get("events", []),
                csr_info=output.get("cheyne_stokes"),
                thorax_data=thorax_data,
                abdomen_data=abdomen_data,
                sf_effort=sf_apnea or sf_flow or 0,
                # Het interval staat op `output`, niet in de samenvatting:
                # de index was daardoor altijd leeg.
                ahi_interval=output.get("ahi_interval"),
                csr_reclassification=_csr_reclassification(profile),
                csr_confidence_floor=profile.get("CSR_CONFIDENCE_FLOOR"),
                # Het profiel beslist of de gemengde-apneudecompositie op de
                # effort-envelope rekent (review 11-10-2026); de bevroren
                # profielen pinnen het oude |ruw|-pad.
                scoring_profile=profile,
                # De enveloppen staan al in de voorbewerkingscache van stap 1
                # (zelfde `preprocess_effort`, zelfde invoer); opnieuw rekenen
                # kostte +17 % looptijd op breath_dual (profilering 12-10-2026).
                thorax_env=_cached_envelope(_precomp, "thorax_env|"),
                abdomen_env=_cached_envelope(_precomp, "abdomen_env|"),
            )
            output["respiratory"]["events"] = pp["events"]
            output["postprocess"] = {
                "n_csr_reclassified": pp["n_csr_reclassified"],
                "n_mixed_decomposed": pp["n_mixed_decomposed"],
                "n_mixed_to_central": pp["n_mixed_to_central"],
                "central_instability": pp["central_instability"],
                "cai_change": pp["cai_change"],
            }
            logger.info("[pneumo 11/11] Post-processing: CSR-recl=%d, mixed-decomp=%d",
                        pp["n_csr_reclassified"], pp["n_mixed_to_central"])

            # Issue #18: de laatste _compute_summary() staat op stap 9, hierna
            # wisselen events van type. De n-kolom beschreef daardoor de
            # toestand VOOR de herklassificatie en de confidence-uitsplitsing
            # die erna — zichtbaar als een verschil dat exact gelijk is aan
            # n_csr_reclassified. Alleen de labels bewegen (ahi_total blijft
            # gelijk), maar oahi schoof op één echte opname 32,2 -> 28,6, over
            # de grens ernstig/matig heen.
            #
            # We MERGEN in plaats van te vervangen: stap 9b/9c hebben RERA,
            # RDI, REM/NREM-indices en fenotypes aan dezelfde dict toegevoegd,
            # en een kale vervanging gooide die weg (dezelfde val als in v0.7.4).
            if profile.get("SUMMARY_AFTER_RECLASSIFICATION"):
                _old = output["respiratory"].get("summary") or {}
                _fresh = _compute_summary(
                    pp["events"], hypno, artifact_epochs,
                    csr_info=output.get("cheyne_stokes"), denominator=_den_mode,
                )
                _moved = [k for k in ("n_obstructive", "n_central", "n_mixed",
                                      "oahi", "ahi_total")
                          if _old.get(k) != _fresh.get(k)]
                output["respiratory"]["summary"] = {**_old, **_fresh}
                logger.info("[pneumo 11/11] summary herberekend na "
                            "herklassificatie; gewijzigd: %s",
                            ", ".join(_moved) or "niets")
        except Exception as e:
            logger.warning("Post-processing failed: %s", e)
            output["postprocess"] = {"error": str(e)}

    # ── Split-night ───────────────────────────────────────────────
    # Bij een split-night wordt de eerste helft diagnostisch geregistreerd en
    # gaat de patiënt daarna aan CPAP. Eén AHI over die hele nacht verdunt de
    # diagnose: op de casus die dit aanleiding gaf las het rapport "Mild SAS,
    # AHI 10,1/u" terwijl het diagnostische deel ODI3 ~60/u had.
    #
    # De nacht-AHI blijft staan zoals AASM hem voorschrijft; de segmentindices
    # komen ERNAAST. Een detector die stilzwijgend de hoofdindex herdefinieert
    # lost één fout op door een tweede te maken.
    #
    # STAAT HIER EN NIET EERDER. In 0.29.0 draaide dit blok vlak na de
    # eventdetectie, dus vóór Rule 1A-herstel, CSR-herklassificatie en de
    # post-processing. Op de aanleidende opname zag het 71 events in het
    # diagnostische venster waar er uiteindelijk 108 gerapporteerd werden:
    # een segment-AHI van 83,5/u naast een eventlijst die 127,1/u draagt.
    # Precies de fout die de stadium-AHI-reparatie moest wegnemen -- een
    # index op een andere eventset dan er getoond wordt -- en ik maakte hem
    # opnieuw, twee bestanden verderop.
    if split_night and split_night != "off":
        try:
            from .split_night import detect_split_night, segment_indices
            _sn = detect_split_night(
                flow=ref_flow, sf_flow=sf_ref,
                spo2=spo2_data, sf_spo2=(sf_spo2 or sf_ref or 1.0),
                manual_breakpoint_s=(split_night_breakpoint_s
                                     if split_night == "manual" else None),
            )
            if _sn.get("detected") and hypno:
                _ev = output["respiratory"].get("events") or []
                _bp = _sn["breakpoint_s"]
                # Elke segmentindex op de noemer van het profiel, zoals de
                # nacht (`index_denominator`, `spo2_index_denominator`).
                _sn["segments"] = segment_indices(
                    _ev, hypno, _bp, artifact_epochs=artifact_epochs,
                    denominator=_den_mode)
                # De VOLLEDIGE indexfamilie per deel. Bij een split-night is
                # het diagnostische deel de meting waarop de diagnose rust; dan
                # hoort daar alles bij wat een diagnose draagt -- OAHI,
                # stadium-AHI's, de uncertain-boekhouding -- en niet één los
                # getal naast een nacht-AHI die iets anders telt.
                from .split_night import segment_spo2, segment_summaries
                _sn["summaries"] = segment_summaries(
                    _ev, hypno, _bp, artifact_epochs=artifact_epochs,
                    denominator=_den_mode)
                # En de saturatie op hetzelfde venster, anders staat er een
                # diagnostische AHI naast een ODI over de hele nacht.
                _sn["spo2"] = segment_spo2(
                    spo2_data, sf_spo2, hypno, _bp,
                    artifact_epochs=artifact_epochs,
                    index_denominator=spo2_index_denominator_from_profile(
                        profile),
                    desat_lookback=bool(profile.get("DESAT_LOOKBACK_WINDOW", False)))
                # En de rest van de indexfamilie. Tot 0.31.3 bleven de
                # arousalindex, de RDI en de PLM-index over de HELE nacht
                # staan naast een diagnostische AHI. Een geslaagde titratie
                # drukt elk van die getallen omlaag, dus de fout maakte de
                # meting waarop de diagnose rust stelselmatig milder.
                from .split_night import (
                    segment_arousals,
                    segment_plm,
                    segment_rdi,
                )
                _ar_ev = (output.get("arousal") or {}).get("events") or []
                _sn["arousal"] = segment_arousals(
                    _ar_ev, hypno, _bp, artifact_epochs=artifact_epochs,
                    denominator=_den_mode)
                _sn["rdi"] = segment_rdi(
                    _ev, output["respiratory"].get("rera_onsets_s") or [],
                    hypno, _bp, artifact_epochs=artifact_epochs,
                    denominator=_den_mode,
                    rera_measured=bool((output["respiratory"].get("summary")
                                        or {}).get("rera_measured", True)))
                _sn["plm"] = segment_plm(
                    (output.get("plm") or {}).get("events") or [],
                    hypno, _bp, artifact_epochs=artifact_epochs,
                    denominator=_den_mode)
                # Houding en snurken horen er ook bij. Ligt de patiënt
                # diagnostisch vooral op de rug en onder therapie op de zij,
                # dan verklaart de HOUDING een deel van de daling die aan de
                # CPAP wordt toegeschreven -- en één positie-AHI over de hele
                # nacht maakt dat onzichtbaar.
                from .split_night import segment_position, segment_snore
                _sn["position"] = segment_position(
                    pos_codes, sf_pos, _ev, hypno, _bp,
                    artifact_epochs=artifact_epochs,
                    position_code_map=position_code_map)
                _sn["snore"] = segment_snore(
                    snore_data, sf_snore, hypno, _bp,
                    artifact_epochs=artifact_epochs)
                _d = _sn["segments"]["diagnostic"]; _t = _sn["segments"]["therapeutic"]
                logger.warning(
                    "[pneumo] split-night op %.0f s (%s): diagnostisch AHI %s/u "
                    "(%.1f u), onder therapie %s/u (%.1f u)",
                    _sn["breakpoint_s"], _sn["method"], _d["ahi"], _d["sleep_h"],
                    _t["ahi"], _t["sleep_h"])
            output["split_night"] = _sn
        except Exception as e:  # noqa: BLE001 — mag de run nooit breken
            logger.warning("[pneumo] split-night-detectie mislukt: %s", e)
            output["split_night"] = {"detected": False, "error": str(e)}

        # De therapiehelft is het enige ONAFHANKELIJKE signaal over de
        # subtypering dat de scoring niet gebruikt. Hier alleen waargenomen,
        # niets herclassificeerd: zie postprocess.csr_therapy_contradiction.
        try:
            from .postprocess import csr_therapy_contradiction
            _contra = csr_therapy_contradiction(
                output["respiratory"].get("events", []),
                output.get("split_night"))
            if _contra:
                output["respiratory"]["csr_therapy_contradiction"] = _contra
                logger.warning("[pneumo] %s", _contra["message"])
        except Exception as e:  # noqa: BLE001
            logger.debug("[pneumo] tegenspraakcheck overgeslagen: %s", e)

    # ── Step 12 (v0.11.0): AASM v3 clinical enrichments (output-additive) ──
    # Run last, after every summary recompute + central/CSR reclassification, so
    # the fields survive and reflect the final events. None of these touch the
    # AHI / OSAS grade (golden regression stays byte-identical).
    _annotate_interval_headline(output)                # kop-AHI tegenover het interval
    _compute_dual_ahi(output, profile)                 # A1: Rule 1A vs 1B (4%) AHI
    _annotate_csr_density(output, hypno,               # A2: CSR density criterion G.1(b)
                          artifact_epochs=(artifact_epochs if _tst_art else None))
    _compute_arousal_etiology(output, hypno)           # A3: resp/spont/PLM arousal indices
    _cap_plm_event_list(output, _plm_event_cap(profile))  # payloadgrens, NA A3
    _flag_apneas_at_cap(output, profile)               # A4: possible long-central-apnea truncation
    _mark_hypoventilation_not_assessed(output)         # A6: explicit scope statement

    # ── Step 13: endotype-aanwijzingen (output-additive) ───────────────────
    # Als laatste: leest de samenvatting, de fenotypevlaggen en het
    # Cheyne-Stokes-blok. Schrijft niets terug. De fracties komen uit DEZELFDE
    # tellingen als ahi_total (bij een profiel zonder
    # summary_after_reclassification zijn dat de tellingen van vóór stap 11);
    # de eventduur komt uit de definitieve eventlijst.
    try:
        output["endotype_clues"] = compute_endotype_clues(output, hypno)
    except Exception as e:  # noqa: BLE001 — rapportmaat, nooit blokkerend
        logger.warning("Endotype clues failed: %s", e)
        output["endotype_clues"] = {"reason": str(e)}

    logger.info("Pneumo analysis complete.")
    return output


# ---------------------------------------------------------------------------
# Private helpers
# ---------------------------------------------------------------------------

def _maybe_apply_ripsum_fallback(
    hypop_flow, sf_hypop,
    thorax_data, abdomen_data, sf_rip,
    profile_dict, output,
):
    """v0.5.1: when profile requests it AND nasal pressure quality is
    poor (sensor flat / unplugged / extreme attenuation), substitute
    the thoracoabdominal RIP sum as the hypopnea-detection input.

    Quality test: per-30-second peak-to-trough excursions on the
    Pres signal; trigger fallback if median excursion is below 0.5%
    of the signal's 99th-percentile absolute amplitude (essentially
    flat) OR excursion-CV across the night is below 0.10
    (signal not modulated by breathing).

    Reference: Vaquerizo-Villar et al. DRIVEN, npj Dig Med 2024;
    Nassi et al. IEEE TBME 2022.
    """
    strategy = profile_dict.get("FLOW_FALLBACK_STRATEGY", "none")
    if strategy != "ripsum_on_nasal_failure":
        output["meta"]["flow_fallback"] = {"strategy": strategy, "triggered": False}
        return hypop_flow, sf_hypop
    if (hypop_flow is None or thorax_data is None or abdomen_data is None
            or sf_hypop is None or sf_rip is None):
        output["meta"]["flow_fallback"] = {
            "strategy": strategy, "triggered": False,
            "reason": "channels_unavailable",
        }
        return hypop_flow, sf_hypop

    try:
        seg_n  = max(1, int(sf_hypop * EPOCH_LEN_S))
        n_segs = len(hypop_flow) // seg_n
        if n_segs < 5:
            output["meta"]["flow_fallback"] = {
                "strategy": strategy, "triggered": False,
                "reason": "recording_too_short",
            }
            return hypop_flow, sf_hypop
        excursions = np.array([
            float(hypop_flow[i*seg_n:(i+1)*seg_n].max()
                  - hypop_flow[i*seg_n:(i+1)*seg_n].min())
            for i in range(n_segs)
        ])
        median_exc = float(np.median(excursions))
        amp99      = float(np.percentile(np.abs(hypop_flow), 99))
        rel_exc    = (median_exc / amp99) if amp99 > 1e-9 else 0.0
        cv = (float(np.std(excursions) / median_exc)
              if median_exc > 1e-9 else 0.0)
        nasal_failed = (rel_exc < 0.005) or (cv < 0.10)
    except Exception as e:
        logger.warning("Nasal pressure quality check failed: %s", e)
        output["meta"]["flow_fallback"] = {
            "strategy": strategy, "triggered": False,
            "reason": f"qc_exception: {e!s}",
        }
        return hypop_flow, sf_hypop

    if not nasal_failed:
        output["meta"]["flow_fallback"] = {
            "strategy":            strategy,
            "triggered":           False,
            "nasal_excursion_cv":  round(cv, 3),
            "nasal_relative_excursion": round(rel_exc, 4),
        }
        return hypop_flow, sf_hypop

    # Build RIPsum at sf_hypop sample rate
    if sf_rip != sf_hypop:
        from scipy import signal as sp_signal
        n_target = int(len(thorax_data) * sf_hypop / sf_rip)
        thorax_r  = sp_signal.resample(thorax_data,  n_target)
        abdomen_r = sp_signal.resample(abdomen_data, n_target)
    else:
        thorax_r  = thorax_data
        abdomen_r = abdomen_data
    L = min(len(thorax_r), len(abdomen_r))
    ripsum = thorax_r[:L] + abdomen_r[:L]
    output["meta"]["flow_fallback"] = {
        "strategy":           strategy,
        "triggered":          True,
        "nasal_excursion_cv": round(cv, 3),
        "nasal_relative_excursion": round(rel_exc, 4),
        "fallback_signal":    "thorax+abdomen_sum",
    }
    logger.info(
        "[pneumo] RIPsum fallback: nasal-pressure quality poor "
        "(rel_exc=%.4f, cv=%.3f) → using thorax+abdomen sum as hypopnea input",
        rel_exc, cv,
    )
    return ripsum, sf_hypop


_CPAP_PRESSURE_NAME = re.compile(r"cpap|^pressur$|pressur(?!e)|mask\s*pres|\bpap\b|p\.?mask", re.I)
_CPAP_PRESSURE_UNITS = {"mbar", "cmh2o", "hpa"}
CPAP_PRESSURE_MIN = 4.0      # mbar/cmH2O: daaronder is het geen therapiedruk
CPAP_PRESSURE_MIN_MINUTES = 30.0


def _detect_cpap_pressure(raw) -> dict:
    """Is er een CPAP-drukkanaal en staat de druk een half uur aaneengesloten
    boven 4 mbar? Informatief: het verandert geen index, het zet in `meta`
    dat (een deel van) de nacht onder therapie stond. 18-10-2026: een
    titratienacht werd als diagnostische nacht gescoord; het drukkanaal
    (`Pressur`, mbar, 7-9 mbar vanaf uur 2) stond er de hele tijd bij."""
    uit = {"detected": False, "channel": None, "onset_s": None,
           "therapy_fraction": 0.0, "max": None}
    try:
        units = getattr(raw, "_orig_units", {}) or {}
        kandidaten = [n for n in raw.ch_names
                      if _CPAP_PRESSURE_NAME.search(n)
                      or str(units.get(n, "")).lower() in _CPAP_PRESSURE_UNITS]
        kandidaten = [n for n in kandidaten
                      if not re.search(r"pressure\s*(flow|snore)", n, re.I)]
        if not kandidaten:
            return uit
        naam = kandidaten[0]
        x = raw.get_data(picks=[naam])[0]
        sf = float(raw.info["sfreq"])
        spe = max(1, int(round(EPOCH_LEN_S * sf)))
        n_ep = x.size // spe
        if n_ep == 0:
            return uit
        ep_mean = x[:n_ep * spe].reshape(n_ep, spe).mean(axis=1)
        boven = ep_mean > CPAP_PRESSURE_MIN
        uit["channel"] = naam
        uit["max"] = round(float(np.nanmax(x)), 2)
        uit["therapy_fraction"] = round(float(np.mean(boven)), 3)
        nodig = int(np.ceil(CPAP_PRESSURE_MIN_MINUTES * 60 / EPOCH_LEN_S))
        run = 0
        for i, b in enumerate(boven):
            run = run + 1 if b else 0
            if run >= nodig:
                uit["detected"] = True
                uit["onset_s"] = float((i - run + 1) * EPOCH_LEN_S)
                break
    except Exception as e:  # noqa: BLE001 -- informatief, nooit de run laten vallen
        uit["error"] = str(e)[:120]
    return uit


def _resolve_flow_channels(
    flow_data, sf_flow,
    flow_pressure_data, sf_fp,
    flow_therm_data, sf_ft,
    ch, output, additive_thermistor=False,
    thermistor_gate="envelope_agreement",
    thermistor_band_power_antialias=True,
):
    """Assign apnea (thermistor) and hypopnea (pressure) channels per AASM.

    ``additive_thermistor`` — gebruikt het profiel de thermistor NAAST de
    neusdruk (dual-sensor) in plaats van in plaats ervan?

    ``thermistor_gate`` — welke toets beslist. "envelope_agreement" is de
    bestaande poort en de default; "respiratory_band" kijkt naar het
    thermistorkanaal alleen. Zie PostProcessingRules.thermistor_gate.
    """
    # De AASM schrijft de thermistor voor apneus voor, maar alleen een
    # thermistor die de ademhaling volgt is de juiste sensor. Op een montage
    # waar het kanaal aanwezig is maar geen bruikbaar signaal draagt, zakte
    # het aantal apneus op een echte opname van 93 naar 0 en verschoof de
    # uitkomst van matig CSAS — bevestigd door menselijke scoring — naar
    # mild SAS.
    #
    # Of die toets BLOKKEERT hangt af van hoe het profiel de thermistor
    # gebruikt, en dat onderscheid is wezenlijk:
    #
    #   VERVANGEND (aasm_v3_rec e.d.) — de thermistor wordt DE apneu-sensor
    #       en verdringt de neusdruk. Een onbruikbaar kanaal is dan
    #       destructief: het neemt events weg die er wel zijn. Hier blijft de
    #       toets blokkeren.
    #
    #   ADDITIEF (aasm_v3_dual) — beide sensoren worden gebruikt en er wordt
    #       niets afgewezen. Een onbruikbaar kanaal draagt dan hooguit nul
    #       apneus bij, wat op de echte opname ook precies gebeurde.
    #       Blokkeren voegt hier alleen risico toe, temeer omdat de drempel
    #       aantoonbaar niets voorspelt: op 25 MESA-opnames is de correlatie
    #       tussen overeenstemming en dubbele bevestiging r = +0,07, en boven
    #       en onder de drempel is dat aandeel identiek 0,13. Hier meet en
    #       rapporteert de toets alleen.
    _therm_check = None
    # Welke poort draaide, en of die BLOKKEERDE, is niet af te leiden uit het
    # getal alleen. Onder een additief profiel meet dezelfde poort wel en
    # weigert niet — een lezer die alleen `agreement: 0.31` ziet, concludeert
    # ten onrechte dat de thermistor geweigerd is. Dit legt de beslissing
    # vast in plaats van alleen de meting.
    _gate_meta = {
        "gate": (str(thermistor_gate)
                 if str(thermistor_gate) in ("respiratory_band",
                                             "breath_coherence")
                 else "envelope_agreement"),
        "mode": "informational" if additive_thermistor else "blocking",
        "threshold": None,
    }
    if flow_therm_data is not None and flow_pressure_data is not None:
        try:
            if str(thermistor_gate) == "respiratory_band":
                from .signal_quality import (assess_thermistor_band_power,
                                             THERMISTOR_BAND_POWER_MIN)
                _gate_meta["threshold"] = float(THERMISTOR_BAND_POWER_MIN)
                _therm_check = assess_thermistor_band_power(
                    flow_therm_data, sf_ft or 0.0,
                    antialias=thermistor_band_power_antialias)
            elif str(thermistor_gate) == "breath_coherence":
                from .signal_quality import (assess_breath_coherence,
                                             THERMISTOR_COHERENCE_MIN)
                _gate_meta["threshold"] = float(THERMISTOR_COHERENCE_MIN)
                _therm_check = assess_breath_coherence(
                    flow_pressure_data, sf_fp or 0.0,
                    flow_therm_data, sf_ft or 0.0)
            else:
                from .signal_quality import (assess_flow_sensor_agreement,
                                             THERMISTOR_AGREEMENT_MIN)
                _gate_meta["threshold"] = float(THERMISTOR_AGREEMENT_MIN)
                _therm_check = assess_flow_sensor_agreement(
                    flow_pressure_data, sf_fp or 0.0,
                    flow_therm_data, sf_ft or 0.0)
            # 18-10-2026: "additief wijst niets af" gold voor een LAGE
            # overeenstemming, niet voor afwezigheid van signaal. Een sensor
            # zonder ademhaling kan de vereniging alleen valse apneus geven
            # (CPAP-nacht: 165 thermistor-only apneus op een vlakke lijn).
            # Daarom hier, voor elke poort, een eigen dode-vloer-toets.
            if additive_thermistor and not _therm_check["usable"]:
                from .signal_quality import assess_thermistor_band_power as _atbp
                _dood = _atbp(flow_therm_data, sf_ft or 0.0,
                              min_fraction=THERMISTOR_BAND_POWER_DEAD,
                              antialias=thermistor_band_power_antialias)
                if not _dood["usable"]:
                    _therm_check = {**_therm_check, "dead": True,
                                    "band_power": _dood.get("band_power"),
                                    "reason": ("dood kanaal, ook additief niet "
                                               "gebruikt: " + str(_dood["reason"]))}
                    logger.warning("[pneumo] thermistor niet gebruikt als "
                                   "apneu-sensor: %s", _therm_check["reason"])
                    flow_therm_data, sf_ft = None, None
                    ch = {**ch, "flow_thermistor_rejected": ch.get("flow_thermistor")}
                    ch.pop("flow_thermistor", None)
                else:
                    logger.warning(
                        "[pneumo] lage sensorovereenstemming, thermistor WEL "
                        "gebruikt (additief, wijst niets af): %s",
                        _therm_check["reason"])
            elif not _therm_check["usable"]:
                logger.warning(
                    "[pneumo] thermistor niet gebruikt als apneu-sensor: %s",
                    _therm_check["reason"])
                flow_therm_data, sf_ft = None, None
                ch = {**ch, "flow_thermistor_rejected": ch.get("flow_thermistor")}
                ch.pop("flow_thermistor", None)
            else:
                logger.info("[pneumo] thermistor bruikbaar als apneu-sensor: %s",
                            _therm_check["reason"])
        except Exception as e:  # noqa: BLE001 — nooit de run laten vallen
            logger.warning("[pneumo] thermistortoets mislukt, neusdruk "
                           "aangehouden: %s", e)
            flow_therm_data, sf_ft = None, None
            # Ook hier de afwijzing vastleggen. Dit pad liet het kanaal
            # verdwijnen zonder spoor, waarna het rapport "thermistor niet in
            # montage" toonde terwijl hij in het EDF zat en de toets alleen
            # niet uit te voeren was. Een mislukte toets is geen afwezig
            # kanaal, en de reden hoort mee: alleen een leeg veld is erger dan
            # een fout veld. Uitsluitend metadata — de scoring verandert niet.
            _therm_check = {
                "agreement": None,
                "usable":    False,
                "reason":    f"thermistortoets mislukt: {e}",
            }
            ch = {**ch, "flow_thermistor_rejected": ch.get("flow_thermistor")}
            ch.pop("flow_thermistor", None)

    if flow_pressure_data is not None or flow_therm_data is not None:
        # v0.8.4 FIX: Python 'or' crashes on numpy arrays ("truth value ambiguous").
        # Use explicit None-checks instead.
        apnea_flow = (flow_therm_data if flow_therm_data is not None
                       else flow_pressure_data if flow_pressure_data is not None
                       else flow_data)
        hypop_flow = (flow_pressure_data if flow_pressure_data is not None
                       else flow_therm_data if flow_therm_data is not None
                       else flow_data)
        sf_apnea   = sf_ft if flow_therm_data  is not None else (sf_fp or sf_flow)
        sf_hypop   = sf_fp if flow_pressure_data is not None else (sf_ft or sf_flow)
        if flow_data is None:
            flow_data = (flow_pressure_data if flow_pressure_data is not None
                         else flow_therm_data)
        output["meta"]["flow_channels"] = {
            "apnea_sensor":    ch.get("flow_thermistor")  or ch.get("flow_pressure") or ch.get("flow"),
            "hypopnea_sensor": ch.get("flow_pressure") or ch.get("flow_thermistor") or ch.get("flow"),
            "dual_sensor":     flow_pressure_data is not None and flow_therm_data is not None,
            # Zichtbaar maken waarom de thermistor er niet is: aanwezig maar
            # afgekeurd is iets anders dan afwezig, en dat verschil hoort in
            # het rapport te kunnen landen.
            "thermistor_check":   _therm_check,
            "thermistor_rejected": ch.get("flow_thermistor_rejected"),
            "thermistor_gate":    _gate_meta,
        }
    else:
        apnea_flow = flow_data
        hypop_flow = flow_data
        sf_apnea   = sf_flow
        sf_hypop   = sf_flow
        output["meta"]["flow_channels"] = {
            "apnea_sensor":    ch.get("flow", "-"),
            "hypopnea_sensor": ch.get("flow", "-"),
            "dual_sensor":     False,
            "thermistor_check":   _therm_check,
            "thermistor_rejected": ch.get("flow_thermistor_rejected"),
            "thermistor_gate":    _gate_meta,
        }
    # De kanaalmap zoals hij GEBRUIKT is, dus na de thermistorpoort. De
    # aanroeper legde `channels_used` vast vóór deze functie `ch` herbond, en
    # toonde een afgekeurde thermistor als gebruikt apneukanaal.
    output["meta"]["channels_used"] = dict(ch)
    return apnea_flow, hypop_flow, sf_apnea, sf_hypop


def _mne_unit_factor(raw, name):
    """De factor waarmee MNE dit kanaal naar SI omrekende, of None.

    1e-6 (µV → V), 1e-3 (mV → V) of 1.0 (niet omgerekend). De EDF/BDF-lezer
    bewaart hem in ``_raw_extras[0]["units"]``. ``_orig_units`` is hier niet
    bruikbaar: die normaliseert hoofdletters (`UV` → `µV`) terwijl de lezer
    alleen bij de exacte schrijfwijze omrekent.
    """
    try:
        if not name or name not in raw.ch_names:
            return None
        units = np.asarray(raw._raw_extras[0]["units"], dtype=float)
        if len(units) != len(raw.ch_names):
            return None
        return float(units[raw.ch_names.index(name)])
    except Exception:  # noqa: BLE001 — RawArray, andere lezer
        return None


def _leg_unit(raw, names) -> str:
    """Eenheid van het beenkanaal zoals de PIJPLIJN hem kent.

    Rekende MNE het kanaal om (factor 1e-6 of 1e-3), dan staat het in volt en
    is de eenheid een feit: ``"V"``. De amplitudeheuristiek (``"auto"``) las
    één elektrodesprong van 20 mV als "dit kanaal staat in mV", schaalde
    1000× te klein en gaf PLMI 0,0 "normal". Zonder bewezen omrekening
    (RawArray, onbekende of afwijkend gespelde eenheid) blijft het ``"auto"``.
    """
    factoren = [_mne_unit_factor(raw, n) for n in names
                if n and n in getattr(raw, "ch_names", [])]
    if factoren and all(f in (1e-6, 1e-3) for f in factoren):
        return "V"
    return "auto"


def _native_channel_rates(raw) -> tuple[dict, str]:
    """Bemonsteringsfrequentie per kanaal zoals het BESTAND ze draagt.

    MNE bemonstert een EDF met gemengde frequenties op naar de hoogste, dus
    `raw.info["sfreq"]` zegt niets over het kanaal zelf: een SpO2 van 0,25 Hz
    komt als 256 Hz binnen en de AASM-toets "SpO2 < 0,33 Hz" kon nooit vuren.
    De natieve waarde staat in de EDF-kop en MNE bewaart haar in
    `_raw_extras[0]` (`n_samps` per geselecteerd kanaal, `record_length` in
    seconden). Zonder die kop -- een RawArray -- is `info["sfreq"]` het
    eerlijke antwoord, en de bron zegt dat erbij.

    Returns ``({kanaalnaam: Hz}, "edf_header" | "info_sfreq")``.
    """
    sfreq = float(raw.info["sfreq"])
    try:
        extras = (getattr(raw, "_raw_extras", None) or [{}])[0] or {}
        n_samps = extras.get("n_samps")
        rec = extras.get("record_length")
        names = list(extras.get("ch_names") or [])
        if n_samps is not None and rec is not None and names:
            rec_s = float(np.asarray(rec, dtype=float).ravel()[0])
            n_samps = np.asarray(n_samps, dtype=float).ravel()
            if rec_s > 0 and len(n_samps) == len(names):
                per_naam = {n: float(s) / rec_s for n, s in zip(names, n_samps)}
                # Alleen wat nu nog in de raw zit (na drop/pick).
                rates = {n: per_naam[n] for n in raw.ch_names if n in per_naam}
                if rates:
                    return rates, "edf_header"
    except Exception as e:  # noqa: BLE001 -- provenance mag de run niet breken
        logger.debug("[pneumo] natieve kanaalfrequenties niet leesbaar: %s", e)
    return {n: sfreq for n in raw.ch_names}, "info_sfreq"


def _pick_eeg(raw, ch) -> tuple:
    """Selecteer het beste EEG-kanaal uit de beschikbare kanalen."""
    name = ch.get("eeg")
    if not name:
        for c in raw.ch_names:
            if any(p in c.upper() for p in ("EEG", "C3", "C4", "F3", "F4", "CZ")):
                name = c
                break
    if name and name in raw.ch_names:
        return raw.get_data(picks=[name])[0], raw.info["sfreq"]
    return None, None


# Kanalen die nooit een EEG-afleiding zijn, hoe hun naam ook toevallig
# overlapt. "SPO2" bevat "O2", en het kale "O2" in de occipitale zoeklijst
# pikte daardoor de saturatiecurve op: op een klinische opname draaide de
# arousaldetectie een volledige analyse op SpO2 en meldde de provenance
# `n_derivations: 2` alsof multi gewerkt had. Dat het daar nul events gaf is
# geluk, geen ontwerp -- een saturatiecurve met dalingen levert "arousals" die
# als onzin niet herkenbaar zijn.
#
# Zelfde val als in detect_channels, waar _ROLE_MAY_NOT_TAKE["eeg"] hem al
# afvangt; deze functie had haar eigen zoektocht en die guard ontbrak.
_NOT_EEG_TOKENS = ("SPO2", "SAO2", "SAT", "PLETH", "OXIM", "OXY")


def _is_not_eeg(upper_name: str) -> bool:
    return any(t in upper_name for t in _NOT_EEG_TOKENS)


# Zoekvolgorde per regio, na de element-0-pick. AASM V.A Note 1 schrijft
# frontale, centrale EN occipitale informatie voor, en de meting laat zien
# waarom: op PSG-IPA (n=5, 12 scoorders) haalt de union van drie regio's
# F1 0,514 tegen 0,439-0,442 voor de beste enkele, en GEEN regio wint overal --
# op SN4 is occipitaal de sterkste (0,59) waar hij gemiddeld de zwakste is.
_EEG_REGION_ORDER = (
    ("C4-M1", "C3-M2", "C4-A1", "C3-A2", "C4", "C3", "CZ"),   # centraal
    ("O2-M1", "O1-M2", "O2-A1", "O1-A2", "O2", "O1", "OZ"),   # occipitaal
    ("F4-M1", "F3-M2", "F4-A1", "F3-A2", "F4", "F3"),         # frontaal
)


def arousal_derivation_channels(ch_names: list, channel_map: dict | None = None,
                                include_generic: bool = False) -> list[str]:
    """De EEG-kanalen die de arousalstap als afleidingen zou kiezen.

    Publiek, en met opzet op NAMEN in plaats van op een geladen ``raw``: een
    aanroeper moet kunnen bepalen welke kanalen hij moet inlezen VOORDAT hij
    ze inleest.

    YASAFlaskified bouwt zijn pneumo-raw uit ``detect_channels``, dat één
    kanaal per rol teruggeeft. Op een klinische opname stonden daar C3 en C4 in
    -- twee kanalen uit DEZELFDE regio -- terwijl het EDF ook O1/O2 en F3/F4
    droeg. De arousalstap kiest uit wat er is, dus die zag nooit een frontale
    of occipitale afleiding.

    De kennis hoort hier en niet bij de aanroeper: laat die raden welke kanalen
    de picker straks kiest, en het loopt mis zodra de picker verandert.
    """
    namen = [c for c in (ch_names or []) if c]
    ch = channel_map or {}
    naam0 = ch.get("eeg")
    if naam0 not in namen:
        naam0 = None
    if not naam0:
        for c in namen:
            u = c.upper()
            if _is_not_eeg(u):
                continue
            if any(p in u for p in ("EEG", "C3", "C4", "F3", "F4", "CZ")):
                naam0 = c
                break
    if not naam0:
        return []
    uit, gebruikt = [naam0], {naam0}
    for keys in _EEG_REGION_ORDER:
        for k in keys:
            m = next((c for c in namen
                      if k in c.upper() and c not in gebruikt
                      and not _is_not_eeg(c.upper())), None)
            if m:
                uit.append(m)
                gebruikt.add(m)
                break

    # ── Terugval voor generieke namen (`include_generic`) ────────────────
    #
    # De regiovolgorde hierboven werkt op namen. Een opname die zijn kanalen
    # EEG1/EEG2/EEG3 noemt draagt geen enkele regiosleutel, dus blijft het bij
    # de eerste pick -- terwijl er drie afleidingen liggen.
    #
    # Gemeten op 24 MESA-opnames, kandidaatdekking van menselijke arousals:
    #   EEG1 alleen 47,5 %   EEG2 42,5 %   EEG3 47,8 %   alle drie 61,5 %
    # +14,3 procentpunt, beter op 24 van de 24, p < 0,0001.
    #
    # Alleen als de regiovolgorde NIETS vond. Waar zij wel regio's vindt, is
    # haar keuze bewust en mag een terugval er niet stilletjes langs.
    #
    # `_Off` eruit: MESA draagt EEG1_Off/EEG2_Off/EEG3_Off, offsetkanalen op
    # 1 Hz. `_NOT_EEG_TOKENS` vangt die niet, en een gelijkstroomlijn als
    # arousal-afleiding is erger dan één kanaal te weinig.
    #
    # BEPERKING, met opzet zichtbaar: deze functie ziet alleen NAMEN, geen
    # bemonsteringsfrequenties. Zij kan een generiek kanaal dus niet op zijn
    # signaal beoordelen, alleen op hoe het heet.
    if include_generic and len(uit) == 1:
        for c in namen:
            if len(uit) >= 3:
                break
            u = c.upper()
            if c in gebruikt or _is_not_eeg(u) or "EEG" not in u:
                continue
            if u.endswith("_OFF") or u.endswith("-OFF") or u.endswith(" OFF"):
                continue
            uit.append(c)
            gebruikt.add(c)
    return uit


def _pick_eeg_multi(raw, ch, include_generic: bool = False) -> list:
    """Geordende [(naam, data, sf), ...] voor de arousal-afleidingsset in ``raw``.

    Element 0 is de single-channel pick, zodat single-modus een strikte subset
    is; daarna één afleiding per regio. Welke kanalen dat zijn bepaalt
    ``arousal_derivation_channels`` -- één bron, zodat een aanroeper die vooraf
    kanalen opvraagt exact dezelfde set krijgt als de detector gebruikt.
    """
    data0, sf0 = _pick_eeg(raw, ch)
    if data0 is None:
        return []
    namen = arousal_derivation_channels(
        raw.ch_names, ch, include_generic=include_generic)
    if not namen:
        return []
    out = [(namen[0], data0, sf0)]
    for nm in namen[1:]:
        out.append((nm, raw.get_data(picks=[nm])[0], sf0))
    return out



# Labels die NOOIT een kin-EMG aanwijzen, ook al bevatten ze "EMG".
# "EMG Tib L" haalde de oude kin-zoektocht zonder meer, en een tibialissignaal
# als kin-EMG lezen is erger dan geen EMG: het vult emg_var_ratio met
# beenbewegingen en is als fout niet herkenbaar. "leg" dekt ook het
# ongezijderde MESA-kanaal `Leg`.
_LEG_LABEL_TOKENS = ("TIB", "LEG", "PLM", "GASTRO", "BEEN", "JAMBE", "LAT")


def _arousal_event_locked_threshold(profile) -> float | None:
    """Het event-locked werkpunt, met env-override in BEIDE richtingen.

    Een lege string zet hem UIT op een profiel dat hem aan heeft; dat is nodig
    om beide armen op één cohort te meten zonder de registry te muteren.
    """
    val = profile.get("AROUSAL_EVENT_LOCKED_THRESHOLD")
    env = os.environ.get("PSGSCORING_AROUSAL_EVENT_LOCKED_THRESHOLD")
    if env is not None:
        if env.strip() == "":
            return None
        try:
            return float(env)
        except ValueError:
            logger.warning(
                "[pneumo] PSGSCORING_AROUSAL_EVENT_LOCKED_THRESHOLD=%r is geen "
                "getal; profielwaarde aangehouden", env)
    return float(val) if val is not None else None


_AROUSAL_DETECTORS = {"lgbm", "unet_v1", "unet_v2"}


def _arousal_detector(profile) -> str:
    """Kandidaatbron van de arousalstap: profielveld `arousal_detector`, env
    `PSGSCORING_AROUSAL_DETECTOR` wint (meetarmen); onbekend = waarschuwing,
    profielwaarde blijft."""
    val = str(profile.get("AROUSAL_DETECTOR", "lgbm") or "lgbm")
    raw = os.environ.get("PSGSCORING_AROUSAL_DETECTOR")
    if raw:
        r = raw.strip().lower()
        if r in _AROUSAL_DETECTORS:
            return r
        logger.warning("[pneumo] PSGSCORING_AROUSAL_DETECTOR=%r onbekend (%s); "
                       "profielwaarde %r blijft", raw,
                       ", ".join(sorted(_AROUSAL_DETECTORS)), val)
    return val


def _arousal_unet_threshold(profile, detector: str | None = None) -> float:
    """Werkpunt τ van het U-Net: profielveld `arousal_unet_threshold` als dat een
    getal is, anders het eigen werkpunt van het gewicht (`unet_v1` 0,35,
    `unet_v2` 0,30 — `arousal_unet.default_threshold`); env
    `PSGSCORING_AROUSAL_UNET_THRESHOLD` wint. Voor `lgbm` is de waarde inert."""
    from .arousal_unet import default_threshold
    pv = profile.get("AROUSAL_UNET_THRESHOLD", None)
    weight = str(detector or "unet_v1")
    val = float(pv) if pv is not None else default_threshold(weight if weight.startswith("unet_") else "unet_v1")
    raw = os.environ.get("PSGSCORING_AROUSAL_UNET_THRESHOLD")
    if raw:
        try:
            return float(raw)
        except ValueError:
            logger.warning("[pneumo] PSGSCORING_AROUSAL_UNET_THRESHOLD=%r is geen "
                           "getal; werkpunt %.2f blijft", raw, val)
    return val


def _arousal_min_interval_s(profile) -> float:
    """Minimale slaaptijd tussen twee arousals (AASM 10 s), met env-override.

    Zelfde patroon en zelfde reden als `_arousal_onset_offset_s`: beide armen
    moeten te meten zijn zonder de registry te muteren, en een onleesbare
    waarde valt terug op het profiel mét waarschuwing in plaats van stilletjes
    op nul.
    """
    env = os.environ.get("PSGSCORING_AROUSAL_MIN_INTERVAL_S")
    if env is not None:
        try:
            return float(env)
        except ValueError:
            logger.warning(
                "[pneumo] PSGSCORING_AROUSAL_MIN_INTERVAL_S=%r is geen getal; "
                "profielwaarde aangehouden", env)
    try:
        return float(profile.get("AROUSAL_MIN_INTERVAL_S") or 0.0)
    except (TypeError, ValueError):
        return 0.0


def _arousal_onset_offset_s(profile) -> float:
    """Vaste verschuiving van de arousal-onsets, met env-override.

    De env-override bestaat om beide armen op een cohort te meten zonder de
    registry te muteren -- dezelfde reden als bij het event-locked werkpunt.
    Een onleesbare waarde valt terug op het profiel in plaats van te knallen:
    een meting die stilletjes het verkeerde getal draait is erger dan een
    meting die de profielwaarde aanhoudt en dat meldt.
    """
    val = profile.get("AROUSAL_ONSET_OFFSET_S")
    env = os.environ.get("PSGSCORING_AROUSAL_ONSET_OFFSET_S")
    if env is not None:
        try:
            return float(env)
        except ValueError:
            logger.warning(
                "[pneumo] PSGSCORING_AROUSAL_ONSET_OFFSET_S=%r is geen getal; "
                "profielwaarde aangehouden", env)
    try:
        return float(val) if val is not None else 0.0
    except (TypeError, ValueError):
        return 0.0


def _resolve_emg_name(raw, ch) -> str | None:
    """Welk kanaal wordt als kin-EMG gebruikt -- of None, met een reden in het log.

    Apart van _pick_emg zodat de PROVENANCE dezelfde keuze kan melden als de
    analyse maakt. Twee bronnen die elk hun eigen kanaal zoeken zouden een
    rapport opleveren dat een ander kanaal noemt dan er gescoord is.
    """
    name = ch.get("emg")
    if name and name not in raw.ch_names:
        logger.warning(
            "[channels] geconfigureerd EMG-kanaal %r zit niet in deze raw "
            "(aanwezig: %s); patroonzoektocht als terugval",
            name, raw.ch_names)
        name = None
    if not name:
        for c in raw.ch_names:
            u = c.upper()
            if any(_tok in u for _tok in _LEG_LABEL_TOKENS):
                continue
            # Zelfde regel als utils.detect_channels: "kin" en "ment" alleen
            # aan het begin van een woord (niet "Movement" of "Skin Temp").
            if any(_token_matches(p, c.lower(), "emg")
                   for p in ("chin", "ment", "kin", "emg")):
                name = c
                break
    return name if (name and name in raw.ch_names) else None


def _pick_emg(raw, ch) -> np.ndarray | None:
    """Selecteer het beste EMG-kanaal (kin-EMG) uit de beschikbare kanalen.

    v0.27.1: een geconfigureerde-maar-AFWEZIGE naam blokkeerde de
    patroonzoektocht. De functie gaf dan None terwijl er verderop in dezelfde
    raw een "Chin1-Chin2" stond. Een jobconfig met een default "EMG1" uit een
    andere montage was genoeg om de LGBM-arousalclassifier EMG-loos -- en dus
    degenererend -- te laten draaien.
    """
    name = _resolve_emg_name(raw, ch)
    if name:
        return raw.get_data(picks=[name])[0]
    return None


def _pick_eog(raw, ch) -> np.ndarray | None:
    """Selecteer een EOG-kanaal (voor de occipitaal-EOG-reject in multi-modus).

    Zelfde fall-through als _pick_emg: een afwezige geconfigureerde naam mag
    de patroonzoektocht niet overslaan.
    """
    name = ch.get("eog")
    if isinstance(name, (list, tuple)):
        name = name[0] if name else None
    if name and name not in raw.ch_names:
        logger.warning(
            "[channels] geconfigureerd EOG-kanaal %r zit niet in deze raw; "
            "patroonzoektocht als terugval", name)
        name = None
    if not name:
        for c in raw.ch_names:
            if any(p in c.upper() for p in ("EOG", "E1-", "E2-", "LOC", "ROC")):
                name = c
                break
    if name and name in raw.ch_names:
        return raw.get_data(picks=[name])[0]
    return None


def _compute_flow_norm(flow_data, sf_flow,
                       envelope_method="hilbert",
                       envelope_fs=None, denoise=False) -> np.ndarray | None:
    """Normaliseer het flowsignaal voor amplitude-onafhankelijke analyse."""
    if flow_data is None:
        return None
    try:
        env = preprocess_flow(flow_data, sf_flow,
                              envelope_method=envelope_method,
                              envelope_fs=envelope_fs, denoise=denoise)
        bl  = compute_dynamic_baseline(env, sf_flow)
        return np.clip(env / bl, 0, 2)
    except Exception as e:  # noqa: BLE001
        # Niet stil: zonder genormaliseerde flow draait de arousalkoppeling
        # zonder flow-feature en de ventilatory burden valt weg.
        logger.warning("[pneumo] flow-normalisatie mislukt (%s): %s",
                       type(e).__name__, e)
        return None


def _compute_phenotypes(output: dict, hypno: list) -> None:
    """v0.10.0: derive clinical phenotype flags from already-computed indices.

    - **Positional OSA (Cartwright):** supine AHI ≥ 2× non-supine AHI, with OSA
      present (AHI ≥ 5) and ≥ 30 min sleep in both the supine and non-supine groups.
      Also flags positional-therapy candidacy (non-supine AHI < 5).
    - **REM-predominant OSA:** REM-AHI ≥ 2× NREM-AHI, with ≥ 30 min REM.

    Output-additive: writes ``output["respiratory"]["summary"]["phenotypes"]``; the
    AHI and every other index are untouched.
    """
    try:
        summ = output.get("respiratory", {}).get("summary", {})
        if not summ:
            return
        ahi = summ.get("ahi_total")
        ph: dict = {}

        # ---- Positional OSA (Cartwright) ----
        pos = (output.get("position") or {}).get("summary", {}) or {}
        ahi_pos = pos.get("ahi_per_pos", {}) or {}
        st_min = pos.get("sleep_time_min", {}) or {}
        sup_ahi = ahi_pos.get("Supine")
        sup_min = st_min.get("Supine") or 0.0
        # Onder POSITION_MIN_MINUTES geeft analyze_position geen index meer.
        # De POSA-eis van 30 min ruglig is strenger, dus dat blokkeert het
        # fenotype toch al -- maar dan om de juiste reden en niet door een
        # None die verderop als 0 gelezen wordt.
        ns_keys = ("Left", "Right", "Prone")
        ns_min = sum((st_min.get(k) or 0.0) for k in ns_keys)
        # Uit de TELLING, niet uit index x uren. Die omweg liep langs een
        # afronding, en sinds v0.27.1 heeft een houding onder
        # POSITION_MIN_MINUTES helemaal geen index meer: haar events vielen dan
        # weg terwijl haar minuten in de noemer bleven staan. De
        # niet-ruglig-AHI werd te laag, de verhouding te hoog, en het
        # POSA-fenotype kon omslaan van afwezig naar aanwezig -- een
        # klinische uitspraak uit een boekhoudfout.
        n_ev_pos = pos.get("n_events_per_pos") or {}
        if n_ev_pos:
            ns_events = sum((n_ev_pos.get(k) or 0) for k in ns_keys)
        else:   # resultaten van vóór dat veld
            ns_events = sum((ahi_pos.get(k) or 0.0) * ((st_min.get(k) or 0.0) / 60.0)
                            for k in ns_keys)
        ns_ahi = round(ns_events / (ns_min / 60.0), 1) if ns_min > 0 else None
        if (ahi is not None and ahi >= 5 and sup_ahi is not None and ns_ahi is not None
                and sup_min >= 30 and ns_min >= 30):
            ratio = round(sup_ahi / ns_ahi, 1) if ns_ahi > 0 else None
            flag = bool(sup_ahi >= 2 * ns_ahi) if ns_ahi > 0 else True
            ph["positional_osa"] = {
                "flag": flag,
                "ahi_supine": sup_ahi,
                "ahi_non_supine": ns_ahi,
                "supine_non_supine_ratio": ratio,
                "positional_therapy_candidate": bool(flag and ns_ahi < 5),
                "pct_supine": (pos.get("sleep_pct", {}) or {}).get("Supine"),
            }

        # ---- REM-predominant OSA ----
        # Het paar dat dezelfde events telt als ahi_total (respiratory.py);
        # `rem_ahi`/`nrem_ahi` zijn daar aliassen van (zie _compute_rera_rdi).
        # De terugval op de oude sleutels is er voor samenvattingen van vóór
        # dat veld, niet voor de pipeline zelf.
        rem_ahi = summ.get("ahi_rem") if "ahi_rem" in summ else summ.get("rem_ahi")
        nrem_ahi = (summ.get("ahi_nrem") if "ahi_nrem" in summ
                    else summ.get("nrem_ahi"))
        rem_min = sum(1 for s in hypno if s == "R") * (EPOCH_LEN_S / 60.0)
        if (ahi is not None and ahi >= 5 and rem_ahi is not None
                and nrem_ahi is not None and nrem_ahi > 0 and rem_min >= 30):
            ph["rem_predominant"] = {
                "flag": bool(rem_ahi >= 2 * nrem_ahi),
                "rem_ahi": rem_ahi,
                "nrem_ahi": nrem_ahi,
                "rem_nrem_ratio": round(rem_ahi / nrem_ahi, 1),
                "rem_min": round(rem_min, 1),
            }

        summ["phenotypes"] = ph
    except Exception as e:  # noqa: BLE001 — phenotype derivation must not abort scoring
        logger.warning("[pneumo] phenotype computation failed: %s", e)


def _compute_rera_rdi(output: dict, hypno: list, arousals: list,
                      artifact_epochs: list | None = None,
                      arousal_window_s: float = 15.0,
                      rem_alias_excludes_uncertain: bool = True,
                      rera_measured: bool = True) -> None:
    """Compute RERA index and RDI from FRI events + flattening + arousal coupling.

    Two RERA sources (v0.8.16):
      1. **FRI-RERA**: Flow-reduction events (≥30% amplitude drop, no ≥3% desat,
         not reinstated by Rule 1B) WITH arousal within 15s. These are the
         "classical" psgscoring RERAs from v0.8.16.
      2. **Flattening-RERA** (NEW): Breath sequences with flattening index >0.30
         (Hosselet et al., AJRCCM 1998), duration ≥10s, WITHOUT amplitude
         reduction meeting hypopnea threshold, terminated by arousal.
         These represent true upper-airway flow limitation — the "missing"
         RERA type that amplitude-only analysis cannot detect.

    RDI = AHI + RERA index.
    """
    resp = output.get("respiratory", {})
    if not resp.get("success"):
        return

    def _span(e):
        a = float(e.get("onset_s") or 0.0)
        return a, a + float(e.get("duration_s") or 0.0)

    #: Deel van de kandidaat dat binnen een al gescoord event moet vallen om
    #: hem als datzelfde event te beschouwen. Afgeleid, niet gekozen: op de
    #: golden-cases liggen de afgewezen hypopnee-kandidaten die met een event
    #: overlappen op 0,83-1,00, terwijl flattening-reeksen die een event
    #: schampen op 0,06-0,22 liggen. Daartussen zit een gat, en "meer dan de
    #: helft ligt erbinnen" is de leesbare formulering ervan.
    _SAME_EPISODE_FRACTION = 0.50

    def _overlaps(seg, others):
        """Is dit interval in hoofdzaak hetzelfde als een al geteld event?

        Hier stond een toets op ONSET-NABIJHEID: `abs(onset_a - onset_b) < 5`.
        Die mist een kandidaat die zes seconden na een hypopnee begint maar er
        volledig binnen valt, en telt omgekeerd twee dingen als hetzelfde
        wanneer ze toevallig vlak na elkaar beginnen zonder elkaar te raken.

        Elke overlap afwijzen is te grof gebleken: een flattening-reeks die
        voor 6% de rand van een hypopnee raakt is flow-limitatie NAAST dat
        event, geen duplicaat ervan. Vandaar de fractie.
        """
        a0, a1 = seg
        dur = max(a1 - a0, 1e-9)
        for b0, b1 in (_span(o) for o in others):
            if (min(a1, b1) - max(a0, b0)) / dur > _SAME_EPISODE_FRACTION:
                return True
        return False

    # ── Source 1: FRI-based RERAs (amplitude reduction + arousal) ──────
    rejected  = resp.get("rejected_hypopneas", [])
    events = resp.get("events", [])
    # Een afgewezen hypopnee die overlapt met een gescoord event is datzelfde
    # event; de exacte-onset-vergelijking die hier stond liet een verschoven
    # duplicaat door.
    fri_events = [r for r in rejected if not _overlaps(_span(r), events)]

    fri_rera_count = 0
    # De onsets van de MEEGETELDE RERA's. Zonder deze lijst kan een split-night
    # geen RDI per helft rekenen: de telling is een getal, en een getal is niet
    # te verdelen over een breekpunt. `detect_reras()` heeft een eigen, ruimere
    # definitie en is niet-autoritatief -- die lijst zou een andere RDI geven
    # dan de nachtwaarde hier vlak boven.
    rera_onsets: list[float] = []
    if arousals and fri_events:
        arousal_times = [(float(a.get("onset_s", 0)), float(a.get("duration_s", 3)))
                         for a in arousals]
        for fri in fri_events:
            fri_end = float(fri["onset_s"]) + float(fri["duration_s"])
            has_arousal = any(
                fri["onset_s"] <= a_onset <= fri_end + arousal_window_s
                for a_onset, _ in arousal_times
            )
            if has_arousal:
                fri_rera_count += 1
                rera_onsets.append(float(fri["onset_s"]))

    # ── Source 2: Flattening-based RERAs (flow limitation + arousal) ───
    flat_rera_count = 0
    breaths = resp.get("_breaths", [])
    if arousals and breaths:
        arousal_times = [(float(a.get("onset_s", 0)), float(a.get("duration_s", 3)))
                         for a in arousals]
        flat_seqs = _find_flattening_sequences(breaths)
        for seq in flat_seqs:
            seq_end = seq["onset_s"] + seq["duration_s"]
            # Check arousal within 15s of sequence end
            has_arousal = any(
                seq["onset_s"] <= a_onset <= seq_end + arousal_window_s
                for a_onset, _ in arousal_times
            )
            # Al geteld als respiratoir event of als FRI-RERA? Op
            # intervaloverlap, niet op onset-nabijheid — zie _overlaps().
            _seq_span = (seq["onset_s"], seq_end)
            if (has_arousal
                    and not _overlaps(_seq_span, events)
                    and not _overlaps(_seq_span, fri_events)):
                flat_rera_count += 1
                rera_onsets.append(float(seq["onset_s"]))

    rera_count = fri_rera_count + flat_rera_count

    # ── TST and indices ────────────────────────────────────────────────
    # Geen ondergrens: zie psgscoring/indices.py. Hier werd de RERA-index
    # en daarmee de RDI het aantal maal duizend op een opname zonder
    # bruikbare slaaptijd. Eén definitie van slaaptijd (tst_hours), dezelfde
    # noemer als de AHI-familie.
    tst_h = tst_hours(hypno, artifact_epochs)

    _ahi_raw = resp.get("summary", {}).get("ahi_total")
    rera_index = per_hour(rera_count, tst_h)
    # Zonder noemer bestaat de RERA-index niet, en dan bestaat de RDI ook niet:
    # AHI + niets is geen getal.
    rdi = (None if rera_index is None or _ahi_raw is None
           else round(float(_ahi_raw) + rera_index, 1))
    # Een RERA eindigt per definitie op een arousal. Was er geen arousalbron
    # (geen EEG, of een profiel dat de arousaltak niet aansluit), dan is
    # "0 RERA's, RDI = AHI" geen meting maar een ontbrekende meting.
    if not rera_measured:
        rera_index, rdi = None, None
    resp["summary"]["rera_measured"] = bool(rera_measured)

    # Store in respiratory summary
    resp["summary"]["n_rera"]          = rera_count
    resp["summary"]["n_rera_fri"]      = fri_rera_count
    resp["summary"]["n_rera_flattening"] = flat_rera_count
    resp["summary"]["rera_index"]      = rera_index
    resp["summary"]["rdi"]             = rdi
    # Naast de telling ook WAAR ze lagen. Alleen de split-night leest dit; het
    # staat buiten `summary` omdat een samenvatting getallen draagt, geen lijst.
    resp["rera_onsets_s"]              = sorted(rera_onsets)
    resp["summary"]["n_fri"]           = len(fri_events) - fri_rera_count
    # De FRI-INDEX hoort hier, niet in de rapportlaag. Eén klinisch rapport
    # toonde 44,3/u in de RERA-sectie en 43,2/u in sectie 8d, over dezelfde
    # nacht en dezelfde teller: de ene sectie leidde de uren af uit
    # n_rera/rera_index, de andere deelde door de TST uit de
    # YASA-slaapstatistiek. Twee definities van slaaptijd onder één label.
    #
    # `index_denominator_h` staat erbij zodat een consument die tóch zelf iets
    # per uur wil uitrekenen geen derde definitie hoeft te verzinnen. Dit is
    # dezelfde noemer als rera_index, rdi en ahi_total.
    resp["summary"]["fri_index"]       = per_hour(
        resp["summary"]["n_fri"], tst_h)
    resp["summary"]["index_denominator_h"] = round(tst_h, 4)

    # REM- en NREM-AHI: ALIASSEN van `ahi_rem`/`ahi_nrem` uit _compute_summary.
    # Hier stond een eigen berekening over ALLE events, inclusief de kale
    # `uncertain`-apneus die `ahi_total` (en dus `ahi_rem`) juist uitsluit:
    # twee REM-AHI's onder bijna dezelfde naam, en het REM-predominante
    # fenotype las de verkeerde. De sleutels blijven omdat YASAFlaskified ze
    # als terugval en in het fenotypeblok leest. De reproductieprofielen
    # houden het `incl_uncertain`-paar, dat per constructie het oude getal is
    # (PostProcessingRules.rem_ahi_alias_excludes_uncertain).
    _suffix = "" if rem_alias_excludes_uncertain else "_incl_uncertain"
    resp["summary"]["rem_ahi"]  = resp["summary"].get(f"ahi_rem{_suffix}")
    resp["summary"]["nrem_ahi"] = resp["summary"].get(f"ahi_nrem{_suffix}")

    logger.info("[pneumo] RERA: %d (FRI:%d + flattening:%d), index %s/h; "
                "RDI: %s/h; REM-AHI: %s, NREM-AHI: %s",
                rera_count, fri_rera_count, flat_rera_count,
                rera_index, rdi,
                resp["summary"]["rem_ahi"], resp["summary"]["nrem_ahi"])


# ═══════════════════════════════════════════════════════════════════════════
# v0.11.0 — AASM v3 clinical enrichments (output-additive; see docs/aasm)
# ═══════════════════════════════════════════════════════════════════════════

def _ahi_severity(ahi) -> str | None:
    """AASM AHI severity band (5 / 15 / 30)."""
    if ahi is None:
        return None
    if ahi < 5:
        return "normal"
    if ahi < 15:
        return "mild"
    if ahi < 30:
        return "moderate"
    return "severe"


def arousal_limb_is_effective(profile: dict) -> bool:
    """Kwalificeert de arousal-tak van Rule 1A werkelijk hypopneeën?

    Drie voorwaarden, en tot 30-08-2026 loog het rapport hierover: het drukte
    "(>=3% desaturation OR arousal)" af zodra `DESAT_OR_AROUSAL` waar was,
    terwijl die tak op `aasm_v3_rec` helemaal niet draait. Een clinicus las dus
    een criterium dat de software niet toepast.

    De ademteug-gegradeerde detector is het andere geval: stap 7b leest de
    arousals rechtstreeks, langs `rule1a_arousal_enabled` en
    `arousal_limb_wired` heen, dus daar draait de tak altijd. Dat verschil
    tussen `aasm_v3_rec` en `aasm_v3_breath` is precies wat onzichtbaar was.
    """
    if not profile.get("DESAT_OR_AROUSAL"):
        return False
    if str(profile.get("HYPOPNEA_DETECTOR", "envelope")) == "breath_graded":
        return True
    return bool(profile.get("RULE1A_AROUSAL_ENABLED")
                and profile.get("AROUSAL_LIMB_WIRED"))


def _arousal_limb_as_run(profile: dict, output: dict) -> tuple[bool, str | None]:
    """Droeg de arousal-tak in DEZE run? Per profiel effectief is niet genoeg.

    Twee manieren waarop de tak uitvalt zonder dat het profiel verandert: de
    arousalstap leverde niets (geen EEG-kanaal, module niet geladen, exception
    in de detector), of de ademteug-detector faalde en de envelope-detector
    draaide in zijn plaats -- die heeft op de breath-profielen geen tak. Stap
    7b graderde dan op desaturatie alleen, en het oordeel hoort dat te zeggen
    in plaats van de aanbevolen regel te claimen.

    Returns ``(effectief, nota)``. In het normale geval exact
    ``(arousal_limb_is_effective(profile), None)``, zodat het oordeel daar
    byte-identiek blijft.
    """
    prof = profile
    nota: list[str] = []
    fallback = (output.get("meta") or {}).get("detector_fallback")
    if (fallback == "envelope"
            and str(profile.get("HYPOPNEA_DETECTOR", "envelope")) == "breath_graded"):
        prof = {**profile, "HYPOPNEA_DETECTOR": "envelope"}
        nota.append("ademteug-detector faalde, envelope-detector gedraaid")
    if not arousal_limb_is_effective(prof):
        return False, ("; ".join(nota) or None)
    ar = output.get("arousal") or {}
    if not ar.get("success"):
        nota.append("arousalstap zonder detectie "
                    f"({ar.get('error') or 'onbekende reden'})")
        return False, "; ".join(nota)
    return True, ("; ".join(nota) or None)


def ahi_rule_conformity(profile: dict, output: dict | None = None) -> dict:
    """Welke AASM-regel draagt deze AHI, en is dat er een die de manual kent?

    WAAROM DIT NAAST HET GETAL MOET STAAN
    -------------------------------------
    AASM v3 verplaatst het 4 %-criterium van ACCEPTABLE naar OPTIONAL. Daarmee
    is "flowreductie + (desaturatie OF arousal)" de enige AANBEVOLEN regel en
    Rule 1B de enige optionele. Staat de arousal-tak uit, dan is de uitvoer
    "flowreductie + desaturatie zonder arousal-alternatief" -- geen van beide.
    Onder v2.6 was dat een keuze binnen twee toegestane definities; onder v3 is
    het een derde definitie die de manual niet kent.

    Het getal heet niettemin `ahi_total`. `hypopnea_criterion` zegt het al
    correct, maar staat in het herkomstblok en werd door geen enkele consument
    gelezen. Een losse noot onderaan een rapport telt niet: het label reist mee
    met het getal, of het bestaat niet.

    Met ``output`` erbij gaat het oordeel over de RUN: zie
    `_arousal_limb_as_run`. Zonder ``output`` (en in het normale geval mét)
    is het precies het profieloordeel.

    Returns
    -------
    dict met `verdict`, `conform`, `label`, `reason` en `aasm_version`.
    `label` is zelfstandig leesbaar -- wie alleen dat veld ziet, moet weten dat
    het geen gewone AHI is. Week de run af van het profiel, dan staat de reden
    ook los onder `as_run`.
    """
    versie = str(profile.get("_AASM_VERSION") or profile.get("aasm_version")
                 or "AASM v3 (2023)")
    desat = float(profile.get("DESATURATION_DROP_PCT", 3.0))
    if output is None:
        limb, nota = arousal_limb_is_effective(profile), None
    else:
        limb, nota = _arousal_limb_as_run(profile, output)
    if limb:
        rule = {
            "verdict": "v3_recommended",
            "conform": True,
            "label": "AHI",
            "reason": (f"flowreductie + (≥{desat:g}% desaturatie OF arousal) — "
                       f"de aanbevolen regel"),
            "aasm_version": versie,
        }
    elif desat >= 4.0:
        rule = {
            "verdict": "v3_optional_1b",
            "conform": True,
            "label": f"AHI ({desat:g}% desaturatie)",
            "reason": (f"flowreductie + ≥{desat:g}% desaturatie — Rule 1B, "
                       f"in v3 OPTIONAL"),
            "aasm_version": versie,
        }
    else:
        rule = {
            "verdict": "desat_only",
            "conform": False,
            "label": f"AHI ({desat:g}% desaturatie, zonder arousal-tak)",
            "reason": (
                f"flowreductie + ≥{desat:g}% desaturatie zonder arousal-alternatief. "
                f"Dat is niet de aanbevolen v3-regel (die kent de arousal-tak) en "
                f"niet de optionele (die eist ≥4%). Het getal ligt daardoor "
                f"systematisch lager dan een v3-conforme AHI, en de onderschatting "
                f"is selectief: niet-desaturerende, arousal-gekwalificeerde "
                f"hypopneus clusteren bij een herkenbaar fenotype."),
            "aasm_version": versie,
        }
    if nota:
        rule["reason"] = f"{rule['reason']} In deze run: {nota}."
        rule["as_run"] = nota
    return rule


def _hypopnea_criterion_str(profile: dict,
                            as_run_reason: str | None = None) -> str | None:
    """A5: human-readable hypopnea scoring criterion (AASM v3 VIII.D Note 1).

    ``as_run_reason``: de tak is per profiel effectief maar droeg in deze run
    niet (zie `_arousal_limb_as_run`); dan beschrijft de tekst wat er werkelijk
    gescoord is, met die reden erbij. Zonder dit argument: het profiel.
    """
    try:
        flow = round((1.0 - float(profile.get("HYPOPNEA_THRESHOLD", 0.70))) * 100)
        desat = float(profile.get("DESATURATION_DROP_PCT", 3.0))
        rule = str(profile.get("_AASM_RULE") or "")
        prefix = f"{rule}: " if rule[:1].isdigit() else ""
        if arousal_limb_is_effective(profile) and as_run_reason is None:
            return f"{prefix}≥{flow}% flow reduction ≥10 s + (≥{desat:g}% desaturation OR arousal)"
        if profile.get("DESAT_OR_AROUSAL"):
            # Het profiel STAAT de arousal-tak toe, maar hij is niet bedraad
            # -- of hij viel in deze run uit. Zeggen wat er werkelijk gebeurt,
            # met de reden erbij.
            waarom = (f"arousal limb permitted by the rule but not effective "
                      f"in this run: {as_run_reason}" if as_run_reason else
                      "arousal limb permitted by the rule but not enabled in "
                      "this profile")
            return (f"{prefix}≥{flow}% flow reduction ≥10 s + ≥{desat:g}% "
                    f"desaturation ({waarom})")
        if profile.get("DESAT_REQUIRED"):
            return f"{prefix}≥{flow}% flow reduction ≥10 s + ≥{desat:g}% desaturation"
        return f"{prefix}≥{flow}% flow reduction ≥10 s"
    except Exception:  # noqa: BLE001
        return None


#: Rule 1B / CMS requires a ≥4% desaturation, in percentage points — the same
#: unit as the per-event ``desaturation_pct`` field (cf. DESATURATION_DROP_PCT).
RULE_1B_DESAT_PCT = 4.0


def _rule_1b_ahi(events: list, tst_h: float) -> float | None:
    """AHI under AASM v3 Rule 1B: every apnea, plus hypopneas reaching ≥4% desat.

    Filtering the Rule 1A event list is *exact* here, not an approximation. The
    two rules share the flow-reduction (≥30%) and duration (≥10 s) criteria and
    differ only in the qualifier, and a ≥4% desaturation is by definition also a
    ≥3% one — so every Rule 1B hypopnea is already present in the Rule 1A list.
    What Rule 1B drops is exactly the hypopneas that qualified on arousal alone
    or on a 3–4% desaturation.

    The apnea set matches ``ahi_total``: type in (obstructive, central, mixed),
    with "uncertain" excluded there and therefore here too. Counting it on one
    side only would let Rule 1B exceed Rule 1A, which the rules cannot do.
    """
    if not tst_h or tst_h <= 0:
        return None
    n_apnea = n_hyp = 0
    for e in events:
        t = str(e.get("type", ""))
        if "hypopnea" in t:
            if (e.get("desaturation_pct") or 0.0) >= RULE_1B_DESAT_PCT:
                n_hyp += 1
        elif t in ("obstructive", "central", "mixed"):
            n_apnea += 1
    return (n_apnea + n_hyp) / tst_h


def _compute_dual_ahi(output: dict, profile: dict) -> None:
    """A1: expose AASM v3 hypopnea Rule 1A (≥3% desat OR arousal) and Rule 1B
    (≥4% desat) AHI side by side. Output-additive.

    Rule 1B is derived from the final, fully post-processed event list (see
    ``_rule_1b_ahi``). Rule 1A is the headline AHI when the active profile
    already scores on 3%-or-arousal; for a 4%/CMS profile the roles swap — its
    headline *is* Rule 1B — and Rule 1A comes from the ``standard`` arm of the
    robustness sweep.

    Until v0.14.1 Rule 1B was read from the sweep's ``strict`` arm instead.
    That is wrong twice over. ``aasm_v3_strict`` is a *conservative variant of
    Rule 1A* — it keeps ``desat_or_arousal`` with ``desat_threshold = 0.03``
    and differs in the stability filter, breath-level detection and nadir
    window — so no ≥4% criterion was ever applied to the number printed under a
    "≥4% desat" heading. And because the sweep re-scores on the apnea channel,
    a montage whose thermistor carries no usable signal collapsed that arm: one
    real recording read "Rule 1B 10.3/h — Mild CSAS" beside "Rule 1A 33.9/h —
    Severe CSAS" for the same night, from 78 apneas that both rules count.
    """
    try:
        summ = output.get("respiratory", {}).get("summary", {})
        if not summ:
            return
        resp = output.get("respiratory", {}) or {}
        events = resp.get("events", []) or []
        tst_h = summ.get("tst_hours")

        if profile.get("DESAT_OR_AROUSAL", True):
            ahi_1a = summ.get("ahi_total")
            # Without a successful SpO2 analysis every desaturation is None, so
            # Rule 1B would silently degrade to "apneas only" — a number that
            # looks like a result. Report nothing rather than that.
            if not (output.get("spo2") or {}).get("success"):
                return
            ahi_1b = _rule_1b_ahi(events, tst_h)
        else:
            # The active profile already requires ≥4%: its headline is Rule 1B.
            ahi_1b = summ.get("ahi_total")
            iv = output.get("ahi_interval", {}) or {}
            if "error" in iv:
                return
            ahi_1a = (iv.get("standard", {}) or {}).get("ahi")
        if ahi_1a is None or ahi_1b is None:
            return
        summ["ahi_dual"] = {
            "rule_1a": {
                "ahi": round(float(ahi_1a), 1),
                "severity": _ahi_severity(float(ahi_1a)),
                "criterion": "≥30% flow + (≥3% desat OR arousal)",
                "label": "AASM v3 Rule 1A (recommended)",
            },
            "rule_1b_4pct": {
                "ahi": round(float(ahi_1b), 1),
                "severity": _ahi_severity(float(ahi_1b)),
                "criterion": "≥30% flow + ≥4% desat",
                "label": "AASM v3 Rule 1B / CMS (4%)",
            },
        }
    except Exception as e:  # noqa: BLE001
        logger.warning("[pneumo] dual-AHI computation failed: %s", e)


def _annotate_interval_headline(output: dict) -> None:
    """Zet de definitieve kop-AHI naast het AHI-interval.

    Codelezing 11-12-2026 (C11): de arm "standard" van het interval is de
    momentopname van de eerste detectiestap; latere stappen (tweede sensorpas,
    herclassificatie, nabewerking) kunnen de kop-AHI nog verschuiven. Het
    interval zelf blijft staan zoals het berekend is; hier komt alleen bij
    wat de kop-AHI uiteindelijk is en of die binnen het interval valt.
    """
    try:
        iv = output.get("ahi_interval")
        if not isinstance(iv, dict) or "error" in iv:
            return
        grenzen = iv.get("interval")
        ahi = ((output.get("respiratory") or {}).get("summary") or {}).get("ahi_total")
        if ahi is None or not grenzen or len(grenzen) != 2 or None in grenzen:
            return
        kop = round(float(ahi), 1)
        binnen = bool(float(grenzen[0]) <= kop <= float(grenzen[1]))
        iv["headline_ahi"] = kop
        iv["headline_in_interval"] = binnen
    except (TypeError, ValueError) as e:   # een extra veld mag de run niet breken
        logger.warning("[pneumo] kop-AHI tegenover interval niet bepaald: %s", e)


def _annotate_csr_density(output: dict, hypno: list,
                          artifact_epochs: list | None = None) -> None:
    """A2: add the AASM v3 Cheyne-Stokes *density* criterion G.1(b) — ≥5 central
    apneas/hypopneas per hour of sleep over ≥2 h of monitoring — on top of the
    existing crescendo/decrescendo periodicity criterion G.1(a). Output-additive.

    De uren slaap volgen de vlag die de aanroeper meegeeft (`artifact_epochs`
    alleen als de TST-artefactcorrectie aan staat). Op de profielen waar de
    AHI-noemer `sleep` is, is dat dezelfde noemer als de AHI; op `mesa_shhs`
    en `chicago_1999` (noemer `artifact_free_sleep`) kan hij afwijken
    (codelezing 11-12-2026, C13; niet gewijzigd, de profielen zijn bevroren).
    """
    try:
        csr = output.get("cheyne_stokes", {})
        if not csr or csr.get("error"):
            return
        events = output.get("respiratory", {}).get("events", []) or []
        n_central = sum(1 for e in events
                        if e.get("type") in ("central", "hypopnea_central"))
        tst_h = tst_hours(hypno, artifact_epochs)
        monitoring_h = len(hypno) * EPOCH_LEN_S / 3600.0
        central_idx = round(n_central / tst_h, 1) if tst_h > 0 else 0.0
        density_ok = bool(central_idx >= 5 and monitoring_h >= 2.0)
        csr["central_events"] = n_central
        csr["central_events_per_h"] = central_idx
        csr["monitoring_hours"] = round(monitoring_h, 1)
        csr["density_criterion_met"] = density_ok             # G.1(b)
        csr["criteria_met"] = bool(csr.get("csr_detected") and density_ok)
    except Exception as e:  # noqa: BLE001
        logger.warning("[pneumo] CSR density annotation failed: %s", e)


# De drie poorten die `_resolve_flow_channels` kent. Onbekende namen vallen
# daar stil terug op `envelope_agreement`; hier worden ze geweigerd, zodat een
# typefout in een meting niet als de default-arm doorgaat.
_THERMISTOR_GATES = ("envelope_agreement", "respiratory_band",
                     "breath_coherence")


def _psgscoring_version() -> str:
    """De eigen versie, lui opgehaald om een circulaire import te vermijden."""
    try:
        from . import __version__
        return str(__version__)
    except Exception:  # pragma: no cover - defensief
        return "onbekend"


def _thermistor_gate(profile: dict) -> str:
    """Welke poort beslist of apneus op de thermistor gescoord worden.

    Profielvlag `thermistor_gate`, met env-override
    `PSGSCORING_THERMISTOR_GATE` -- nodig om beide poorten op hetzelfde
    cohort te vergelijken zonder de registry te muteren, net als bij
    `PSGSCORING_PLM_TIME_BASE` en `PSGSCORING_AROUSAL_LGBM`.

    Een onbekende waarde wordt genegeerd MET waarschuwing. Stil terugvallen
    zou een meting ongeldig maken zonder dat iemand het ziet -- precies de
    fout die de drempel van deze poort eerder al maakte, toen een default-
    argument bij functiedefinitie werd geevalueerd en beide armen van een
    vergelijking op hetzelfde kanaal draaiden.
    """
    gate = str(profile.get("THERMISTOR_GATE", "envelope_agreement"))
    raw = os.environ.get("PSGSCORING_THERMISTOR_GATE")
    if raw:
        # strip/lower zoals _arousal_detector: " Respiratory_Band " is
        # dezelfde poort, geen onbekende.
        r = raw.strip().lower()
        if r in _THERMISTOR_GATES:
            gate = r
        else:
            logger.warning(
                "[pneumo] PSGSCORING_THERMISTOR_GATE=%r is geen bekende poort "
                "(%s); profielwaarde %r blijft staan",
                raw, ", ".join(sorted(_THERMISTOR_GATES)), gate)
    return gate


_DUAL_SENSOR_CONFIRMATIONS = {"thermistor_or_consequence"}


def _dropout_exclude_intervals(resp: dict) -> list:
    """Uitvalblokken van het hypopneekanaal als (begin, einde)-paren, met de
    herstelflank erbij. Leeg zonder `flow_dropout_min_s`."""
    d = (resp or {}).get("flow_dropout") or {}
    if d.get("mode") == "confirm_desat":
        # De hypopneeën worden daar wél gezocht en daarna op een eigen
        # desaturatie getoetst (stap 8b2).
        return []
    kanaal = d.get("hypopnea_channel") or {}
    na = float(d.get("post_s") or 0.0)
    return [(float(a), float(a) + float(duur) + na)
            for a, duur in (kanaal.get("intervals_s") or [])]


def _dropout_sensor_intervals(resp, second, therm_first: bool):
    """Uitvalblokken per dragende sensor voor `confirm_dropout_events`, of
    None als de werkwijze niet `confirm_desat` is.

    Eén pas: de apneus hangen aan het apneukanaal ("apnea"). Twee passen: de
    eerste pas draagt het ene flowkanaal, de tweede het andere; welke de
    thermistor is zegt `therm_first`."""
    d = (resp or {}).get("flow_dropout") or {}
    if d.get("mode") != "confirm_desat":
        return None
    eerste = (d.get("apnea_channel") or {}).get("intervals_s") or []
    iv = {"hypopnea": (d.get("hypopnea_channel") or {}).get("intervals_s") or [],
          "apnea": eerste}
    d2 = (second or {}).get("flow_dropout") or {}
    if second is not None and second.get("success") and d2:
        tweede = (d2.get("apnea_channel") or {}).get("intervals_s") or []
        iv["thermistor"], iv["pressure"] = ((eerste, tweede) if therm_first
                                            else (tweede, eerste))
        d["sensor_intervals_s"] = {"thermistor": iv["thermistor"],
                                   "pressure": iv["pressure"]}
    return iv


def _dropout_compact(events) -> list:
    return [{k: e.get(k) for k in ("type", "onset_s", "duration_s",
                                   "corroboration", "desaturation_pct")}
            for e in events]


def _dual_sensor_confirmation(profile: dict) -> str | None:
    """Voorwaardelijke vereniging: profielveld `dual_sensor_confirmation`,
    env-override `PSGSCORING_DUAL_SENSOR_CONFIRMATION` ("off"/"none"/"uit"
    = expliciet uit). Onbekende waarde: waarschuwing, profielwaarde blijft."""
    val = profile.get("DUAL_SENSOR_CONFIRMATION") or None
    raw = os.environ.get("PSGSCORING_DUAL_SENSOR_CONFIRMATION")
    if raw is not None and raw.strip() != "":
        r = raw.strip().lower()
        if r in ("off", "none", "uit", "0"):
            return None
        if r in _DUAL_SENSOR_CONFIRMATIONS:
            return r
        logger.warning(
            "[pneumo] PSGSCORING_DUAL_SENSOR_CONFIRMATION=%r is geen bekend "
            "beleid (%s); profielwaarde %r blijft staan",
            raw, ", ".join(sorted(_DUAL_SENSOR_CONFIRMATIONS)), val)
    return val


def _dual_sensor_confirm_drop(profile: dict) -> float:
    """Bevestigingsdrempel voor de thermistordaling; env
    `PSGSCORING_DUAL_SENSOR_CONFIRM_DROP` wint (voor sweeps)."""
    val = float(profile.get("DUAL_SENSOR_CONFIRM_THERMISTOR_DROP", 0.72))
    raw = os.environ.get("PSGSCORING_DUAL_SENSOR_CONFIRM_DROP")
    if raw:
        try:
            return float(raw)
        except ValueError:
            logger.warning("[pneumo] PSGSCORING_DUAL_SENSOR_CONFIRM_DROP=%r "
                           "is geen getal; profielwaarde %.2f blijft", raw, val)
    return val


def _rule1a_gate_param(profielwaarde, envwaarde: str | None) -> float | None:
    """Kandidaatpoort-parameter: profielwaarde, env wint (leeg = profiel;
    "none"/"off"/"uit" = expliciet uit).

    Zelfde patroon als PSGSCORING_RULE1A_AROUSAL: de meetharnassen zetten de
    poort per arm zonder het profielregister te muteren. De env-reads staan
    letterlijk bij de aanroeper, zodat test_env_overrides_reachable ze ziet."""
    v = profielwaarde
    if envwaarde is not None and envwaarde.strip() != "":
        e = envwaarde.strip().lower()
        if e in ("none", "off", "uit"):
            v = None
        else:
            # Onleesbaar = waarschuwen en profielwaarde aanhouden, zoals elke
            # andere env-helper hier; een typefout in een meetvlag liet
            # anders de hele run omvallen.
            try:
                v = float(e)
            except ValueError:
                logger.warning(
                    "[pneumo] Rule 1A-poortparameter %r is geen getal; "
                    "profielwaarde %r blijft staan", envwaarde, profielwaarde)
    return None if v is None else float(v)


def _rule1b_graded_kandidaten(profile: dict, ar_block: dict) -> list | None:
    """Kandidatenlijst voor de gegradeerde Rule 1B, of None wanneer uit.

    Profielvlag `rule1b_graded`, env `PSGSCORING_RULE1B_GRADED` wint. None in
    plaats van [] wanneer de vlag uit staat: de reinstatement-functie leest
    None als "bestaand gedrag" en een lege lijst als "graded maar niets
    boven de drempel" -- dat onderscheid hoort zichtbaar te blijven.
    """
    v = bool(profile.get("RULE1B_GRADED", False))
    env = os.environ.get("PSGSCORING_RULE1B_GRADED")
    if env is not None:
        v = env == "1"
    if not v:
        return None
    # Het detect-resultaat nest in de wrapper onder ["arousals"] -- de
    # leveringstest ving dit: sleutel op het buitenniveau bestond niet.
    _binnen = ar_block.get("arousals") or {}
    return _binnen.get("lgbm_candidates") or []


def _two_pass(profile: dict) -> bool:
    """Tweepassagepoort aan? Profielvlag, env wint."""
    v = bool(profile.get("SHAPE_EVIDENCE_TWO_PASS", False))
    env = os.environ.get("PSGSCORING_SHAPE_EVIDENCE_TWO_PASS")
    if env is not None:
        v = env == "1"
    return v


def _shape_evidence(profile: dict) -> tuple[bool, float]:
    """Gegradeerde vormmaten? (aan/uit, schaal). Profielvlag, env wint."""
    aan = bool(profile.get("SHAPE_EVIDENCE_GRADING", False))
    env = os.environ.get("PSGSCORING_SHAPE_EVIDENCE_GRADING")
    if env is not None:
        aan = env == "1"
    schaal = float(profile.get("SHAPE_EVIDENCE_SCALE", 1.0))
    env_s = os.environ.get("PSGSCORING_SHAPE_EVIDENCE_SCALE")
    if env_s is not None:
        try:
            schaal = float(env_s)
        except ValueError:
            logger.warning("[pneumo] PSGSCORING_SHAPE_EVIDENCE_SCALE=%r is "
                           "geen getal; %.2f blijft staan", env_s, schaal)
    return aan, schaal


def _autonomic_rerank(profile: dict) -> bool:
    """Autonome arousal-re-ranker (pleth fase 1)? Profielvlag, env wint."""
    v = bool(profile.get("AROUSAL_AUTONOMIC_RERANK", False))
    env = os.environ.get("PSGSCORING_AROUSAL_AUTONOMIC_RERANK")
    if env is not None:
        v = env == "1"
    return v


def _alpha_band_wide(profile: dict) -> bool:
    """Alfaband van de manual (8-13 Hz)? Profielvlag, env wint."""
    v = bool(profile.get("AROUSAL_ALPHA_BAND_WIDE", False))
    env = os.environ.get("PSGSCORING_AROUSAL_ALPHA_BAND_WIDE")
    if env is not None:
        v = env == "1"
    return v


def _score_wake_arousals(profile: dict) -> bool:
    """Arousals in wake-epochs meescoren? Profielvlag, env wint."""
    v = bool(profile.get("SCORE_WAKE_AROUSALS", False))
    env = os.environ.get("PSGSCORING_SCORE_WAKE_AROUSALS")
    if env is not None:
        v = env == "1"
    return v


def _phase_angle_needs_effort(profile: dict) -> bool:
    """Vormmaten alleen bij aanwezige inspanning? Profielvlag, env wint."""
    v = bool(profile.get("PHASE_ANGLE_NEEDS_EFFORT", False))
    env = os.environ.get("PSGSCORING_PHASE_ANGLE_NEEDS_EFFORT")
    if env is not None:
        v = env == "1"
    return v


def _hypopnea_subtype_aasm(profile: dict) -> bool:
    """Subtypeer hypopneus met de manualregel? Profielvlag, env wint.

    `PSGSCORING_HYPOPNEA_SUBTYPE_AASM=0/1`. Zonder override is de arm niet van
    de huidige te scheiden in één run.
    """
    v = bool(profile.get("HYPOPNEA_SUBTYPE_AASM", False))
    env = os.environ.get("PSGSCORING_HYPOPNEA_SUBTYPE_AASM")
    if env is not None:
        v = env == "1"
    return v


def _plm_bilateral_window_s(profile: dict) -> float:
    """Bilateraal venster: profielvlag, env wint.

    `PSGSCORING_PLM_BILATERAL_WINDOW_S`, zoals bij de andere meetvlaggen. Zonder
    override is de manualarm niet van de huidige te scheiden in één run.
    """
    from .plm import BILATERAL_WIN_S

    v = float(profile.get("PLM_BILATERAL_WINDOW_S", BILATERAL_WIN_S))
    env = os.environ.get("PSGSCORING_PLM_BILATERAL_WINDOW_S")
    if env is not None:
        try:
            v = float(env)
        except ValueError:
            logger.warning("[pneumo] PSGSCORING_PLM_BILATERAL_WINDOW_S=%r is "
                           "geen getal; profielwaarde %.2f blijft staan", env, v)
    return v


def _plm_offset_aasm(profile: dict) -> bool:
    """AASM-einde-regel voor beenbewegingen: profielvlag, env wint.

    `PSGSCORING_PLM_OFFSET_AASM=0/1`, zoals bij de andere meetvlaggen. Zonder
    override was een arm niet van de andere te scheiden -- exact het gat dat de
    RDI-meting van 23-08-2026 stil nul liet meten.
    """
    v = bool(profile.get("PLM_OFFSET_AASM", False))
    env = os.environ.get("PSGSCORING_PLM_OFFSET_AASM")
    if env is not None:
        v = env == "1"
    return v


def _plm_event_cap(profile: dict) -> int:
    """Payloadgrens voor `plm["events"]`: profielvlag, env wint.

    `PSGSCORING_PLM_EVENT_LIST_CAP=0` of een negatieve waarde betekent geen
    grens. Onleesbare waarden vallen terug op het profiel, met een
    waarschuwing -- stil de verkeerde grens hanteren is erger dan hem negeren.
    """
    cap = int(profile.get("PLM_EVENT_LIST_CAP", EVENT_LIST_CAP) or 0)
    raw = os.environ.get("PSGSCORING_PLM_EVENT_LIST_CAP")
    if raw is not None:
        try:
            cap = int(raw)
        except ValueError:
            logger.warning(
                "[pneumo] PSGSCORING_PLM_EVENT_LIST_CAP=%r is geen getal; "
                "profielwaarde %d blijft staan", raw, cap)
    return cap if cap > 0 else 10**9


def _cap_plm_event_list(output: dict, cap: int = EVENT_LIST_CAP) -> None:
    """Kap `plm["events"]` af op de payloadgrens -- als laatste stap.

    De grens is een transportbeperking, geen scoringsregel, en mag daarom geen
    enkel afgeleid getal raken. Tot 22-08-2026 kapte `analyze_plm` zelf af,
    vóór `_compute_arousal_etiology`, en dan telde `plm_arousal_index` alleen
    de eerste `EVENT_LIST_CAP` bewegingen van de nacht: op PSG-IPA SN1 200 van
    660, dus een index over het eerste deel van de nacht die als getal over de
    hele nacht in het rapport kwam.

    `plm_index` en `n_plm` waren nooit geraakt -- die komen uit `plm_eligible`
    vóór het afkappen. Alleen wat de pipeline uit `events[]` naderhand
    afleidde, en de EDF+-export, zagen de afgekapte lijst.
    """
    plm = output.get("plm")
    if not isinstance(plm, dict):
        return
    events = plm.get("events")
    if not isinstance(events, list):
        return
    n_trunc = max(0, len(events) - cap)
    if n_trunc:
        logger.warning(
            "[pneumo] PLM: %d van %d bewegingen niet in events[] (grens %d); "
            "afgeleide indices zijn wel over alle %d berekend",
            n_trunc, len(events), cap, len(events),
        )
        plm["events"] = events[:cap]
    summ = plm.get("summary")
    if isinstance(summ, dict):
        summ["n_events_truncated"] = n_trunc


def _compute_arousal_etiology(output: dict, hypno: list) -> None:
    """A3: surface arousal aetiology as per-hour indices (AASM V.A Note 4):
    respiratory-, spontaneous- and PLM-related arousal indices. Output-additive;
    writes into ``output["arousal"]["summary"]``.

    v0.12.0 fix: the aetiology counts (``n_respiratory_arousals`` +
    ``n_spontaneous_arousals``) and the ``arousal_index`` are derived from the *same*
    arousal set, but the index uses the artifact-corrected sleep time as denominator.
    Dividing the raw counts by a differently-computed TST made the sub-indices
    inconsistent with the total. We therefore split the ``arousal_index`` itself by
    aetiology fraction, so ``respiratory + spontaneous == arousal_index`` exactly.
    PLM-related arousals are a SUBSET of the spontaneous group ("of which PLM").
    """
    try:
        ar = output.get("arousal", {})
        summ = ar.get("summary", {})
        if not summ:
            return
        ai = summ.get("arousal_index")
        n_resp = summ.get("n_respiratory_arousals")
        n_spont = summ.get("n_spontaneous_arousals")
        if ai is None or n_resp is None or n_spont is None:
            return
        n_total = n_resp + n_spont
        if n_total <= 0:
            summ["respiratory_arousal_index"] = 0.0
            summ["spontaneous_arousal_index"] = 0.0
            return
        summ["respiratory_arousal_index"] = round(ai * n_resp / n_total, 1)
        summ["spontaneous_arousal_index"] = round(ai * n_spont / n_total, 1)
        # PLMS arousal index (subset of spontaneous): a PLM with an arousal onset
        # within -0.5 .. +3 s of the movement, expressed on the same denominator.
        plm_block = output.get("plm", {}) or {}
        plm_events = plm_block.get("events", []) or []
        # Deze index moet over de HELE nacht rekenen. Staat de payloadgrens er
        # al af, dan is dit stap A3 ná _cap_plm_event_list() en telt hij alleen
        # het begin van de nacht -- de bug van vóór 22-08-2026. Stil mag dat
        # niet zijn.
        _already_capped = (plm_block.get("summary") or {}).get(
            "n_events_truncated") or 0
        if _already_capped:
            logger.warning(
                "[pneumo] plm_arousal_index wordt over een AFGEKAPTE lijst "
                "berekend (%d bewegingen weggelaten): _cap_plm_event_list() "
                "draaide vóór _compute_arousal_etiology()", _already_capped,
            )
        arousals = ar.get("events", []) or []
        if plm_events and arousals:
            a_onsets = sorted(float(a.get("onset_s", 0)) for a in arousals)
            n_plm_ar = 0
            for p in plm_events:
                p0 = float(p.get("onset_s", 0))
                p1 = p0 + float(p.get("duration_s", 0) or 0)
                if any(p0 - 0.5 <= ao <= p1 + 3.0 for ao in a_onsets):
                    n_plm_ar += 1
            summ["n_plm_arousals"] = n_plm_ar
            summ["plm_arousal_index"] = round(ai * min(n_plm_ar, n_total) / n_total, 1)
    except Exception as e:  # noqa: BLE001
        logger.warning("[pneumo] arousal-etiology indices failed: %s", e)


def _csr_reclassification(profile: dict) -> bool:
    """Draait de CSR-herclassificatie? Profielvlag met env-override.

    De override bestaat om dezelfde reden als `PSGSCORING_RULE1A_AROUSAL`: de
    stap moet te meten zijn zonder de registry te muteren. Dat is hier extra
    nodig omdat de meting van 14-08 (kappa 0,091 op CSR-nachten) nooit is
    opgevolgd juist doordat de stap niet uit kon.
    """
    env = os.environ.get("PSGSCORING_CSR_RECLASSIFICATION")
    if env is not None:
        return env.strip().lower() in ("1", "true", "yes", "on")
    return bool(profile.get("CSR_RECLASSIFICATION", True))


def _arousal_limb_wired(profile: dict) -> bool:
    """Bereiken de gedetecteerde arousals Rule 1B-reinstatement?

    Profielvlag `arousal_limb_wired`, met env-override
    `PSGSCORING_AROUSAL_LIMB_WIRED`. Die override bestaat om dezelfde reden als
    `PSGSCORING_RULE1A_AROUSAL`: de 2x2 moet te meten zijn zonder profielen te
    muteren. Zonder hem is de vlag alleen te bewegen door de registry te
    wijzigen, en dan meet je een andere bibliotheek dan die je uitrolt.

    Let op de koppeling: `pipeline.py` vereist arousals EN `limb_enabled`, dus
    deze vlag in zijn eentje aanzetten doet aantoonbaar niets. Dat is geen
    theorie: `scripts/compare_baseline_arousal.py` -- het harnas dat over deze
    tak moest beslissen -- zet alleen `PSGSCORING_RULE1A_AROUSAL` en nooit deze
    vlag, en leverde daardoor een "aan"-kolom die byte-identiek was aan "uit"
    (f1_median 0,3491573033707865 en bias 1,6878 in beide). Wie hiermee meet,
    zet ALLEBEI. Zie docs/rule1a_arousal_20260829.md.

    (De oude verwijzing hier was docs/rule1a_arousal_preregistratie.md; dat
    bestand heeft nooit bestaan.)
    """
    env = os.environ.get("PSGSCORING_AROUSAL_LIMB_WIRED")
    if env is not None:
        return env.strip().lower() in ("1", "true", "yes", "on")
    return bool(profile.get("AROUSAL_LIMB_WIRED", False))


def _flag_apneas_at_cap(output: dict, profile: dict) -> None:
    """A4: count apneas sitting at the max-duration cap (possible split of a
    genuinely long central apnea). Output-additive; no effect on AHI."""
    try:
        cap = float(os.environ.get("PSGSCORING_APNEA_MAX_DUR_S")
                    or profile.get("APNEA_MAX_DUR_S", 90.0))
        events = output.get("respiratory", {}).get("events", []) or []
        apneas = [e for e in events
                  if e.get("type") in ("obstructive", "central", "mixed", "uncertain")]
        at_cap = sum(1 for e in apneas if float(e.get("duration_s", 0) or 0) >= cap - 1.0)
        output["respiratory"]["summary"]["n_apneas_at_max_dur"] = at_cap
        output["respiratory"]["summary"]["apnea_max_dur_s"] = cap
        if at_cap:
            logger.info("[pneumo] A4: %d apnea(s) at the %.0fs duration cap "
                        "(possible split of a long central apnea)", at_cap, cap)
    except Exception as e:  # noqa: BLE001
        logger.warning("[pneumo] apnea-cap flag failed: %s", e)


def _mark_hypoventilation_not_assessed(output: dict) -> None:
    """A6: state explicitly that hypoventilation (AASM VIII.F) is out of scope —
    it requires an arterial/transcutaneous/end-tidal PCO2 channel absent from the
    standard montage. Output-additive."""
    try:
        summ = output.get("respiratory", {}).get("summary")
        if summ is not None and "hypoventilation" not in summ:
            summ["hypoventilation"] = {
                "assessed": False,
                "reason": "no arterial/transcutaneous/end-tidal PCO2 channel in montage",
            }
    except Exception as e:  # noqa: BLE001
        logger.warning("[pneumo] hypoventilation stub failed: %s", e)


def _find_flattening_sequences(breaths: list,
                                min_flat_index: float = 0.30,
                                min_dur_s: float = 10.0,
                                min_consecutive: int = 3) -> list:
    """Find consecutive breath sequences with elevated flattening index.

    AASM: flow limitation = inspiratory flattening ≥10s.
    Hosselet et al.: flattening index >0.30 indicates plateau.

    Parameters
    ----------
    breaths : list of breath dicts with 'flattening', 'onset_s', 'duration_s'
    min_flat_index : threshold for flattening (0.30 = plateau)
    min_dur_s : minimum sequence duration (AASM: ≥10s)
    min_consecutive : minimum consecutive flat breaths

    Returns
    -------
    list of {onset_s, duration_s, avg_flattening, n_breaths}
    """
    sequences = []
    run_start = None
    run_breaths = []

    for b in breaths:
        fi = b.get("flattening")
        if fi is not None and fi >= min_flat_index:
            if run_start is None:
                run_start = float(b["onset_s"])
            run_breaths.append(b)
        else:
            # End of run — check if it qualifies
            if run_breaths and len(run_breaths) >= min_consecutive:
                last = run_breaths[-1]
                dur = float(last["onset_s"]) + float(last["duration_s"]) - run_start
                if dur >= min_dur_s:
                    sequences.append({
                        "onset_s": run_start,
                        "duration_s": round(dur, 1),
                        "avg_flattening": round(float(np.mean([
                            b["flattening"] for b in run_breaths
                            if b.get("flattening") is not None
                        ])), 3),
                        "n_breaths": len(run_breaths),
                    })
            run_start = None
            run_breaths = []

    # Handle trailing run
    if run_breaths and len(run_breaths) >= min_consecutive:
        last = run_breaths[-1]
        dur = float(last["onset_s"]) + float(last["duration_s"]) - run_start
        if dur >= min_dur_s:
            sequences.append({
                "onset_s": run_start,
                "duration_s": round(dur, 1),
                "avg_flattening": round(float(np.mean([
                    b["flattening"] for b in run_breaths
                    if b.get("flattening") is not None
                ])), 3),
                "n_breaths": len(run_breaths),
            })

    return sequences


def _parse_edf_patient_info(raw) -> dict:
    """Extract patient info from EDF/EDF+ header via MNE Raw object.

    EDF+ Patient ID (80 bytes at offset 8):
      patient_code  sex  birthdate  patient_name
      e.g.: "MCH-0234567 F 02-MAY-1951 Haagse_Harry"

    EDF+ Recording ID (80 bytes at offset 88):
      Startdate dd-MMM-yyyy admincode techniciancode equipmentcode

    Fields NOT in EDF: weight, height, BMI (require manual entry).
    """
    from datetime import datetime

    info = {
        "patient_code": None, "sex": None, "birthdate": None,
        "birthday_str": None, "name": None, "recording_date": None,
        "admin_code": None, "technician": None, "equipment": None,
    }

    # Get file path from MNE raw
    fpath = None
    if hasattr(raw, "filenames") and raw.filenames:
        fpath = raw.filenames[0]
    elif hasattr(raw, "_filenames") and raw._filenames:
        fpath = raw._filenames[0]
    if not fpath:
        return info

    try:
        with open(fpath, "rb") as f:
            f.seek(8)
            patient_raw = f.read(80).decode("latin-1").strip()
            recording_raw = f.read(80).decode("latin-1").strip()
    except (OSError, UnicodeDecodeError):
        return info

    # Parse EDF+ patient ID
    parts = patient_raw.split()
    if len(parts) >= 4:
        info["patient_code"] = parts[0] if parts[0] != "X" else None
        info["sex"] = parts[1] if parts[1] in ("M", "F") else None
        if parts[2] != "X":
            try:
                info["birthdate"] = datetime.strptime(parts[2], "%d-%b-%Y").isoformat()
                info["birthday_str"] = parts[2]
            except ValueError:
                info["birthday_str"] = parts[2]
        name_parts = parts[3:]
        raw_name = " ".join(name_parts).replace("_", " ")
        info["name"] = raw_name if raw_name and raw_name != "X" else None
    elif len(parts) >= 1 and patient_raw and patient_raw != "X":
        info["name"] = patient_raw.replace("_", " ")

    # Parse EDF+ recording ID
    rparts = recording_raw.split()
    if len(rparts) >= 2 and rparts[0] == "Startdate":
        try:
            info["recording_date"] = datetime.strptime(rparts[1], "%d-%b-%Y").strftime("%Y-%m-%d")
        except ValueError:
            pass
        if len(rparts) >= 3:
            info["admin_code"] = rparts[2] if rparts[2] != "X" else None
        if len(rparts) >= 4:
            info["technician"] = rparts[3].replace("_", " ") if rparts[3] != "X" else None
        if len(rparts) >= 5:
            info["equipment"] = rparts[4].replace("_", " ") if rparts[4] != "X" else None

    # Geen naam, geslacht of geboortedatum in het log: logs reizen verder dan
    # de uitslag (docker-logs, worker-uitvoer, bugmeldingen). Alleen OF de kop
    # ze droeg -- dat zegt iets over de export -- en het apparaat.
    logger.info("[pneumo] EDF header: name_present=%s, dob_present=%s, "
                "equipment=%s",
                info.get("name") is not None,
                info.get("birthday_str") is not None,
                info.get("equipment"))
    return info


def _empty_arousal(reason: str) -> dict:
    """Geeft een leeg arousal-resultaat terug met foutmelding."""
    return {
        "success": False,
        "error":   reason,
        "summary": {
            "arousal_index": None,
            "n_respiratory_arousals": None,
            "n_spontaneous_arousals": None,
            "pct_respiratory_arousals": None,
            "n_reras": 0,
            "rera_index": 0,
            "rdi": None,
            "clinical_interpretation": [],
        },
    }
