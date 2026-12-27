"""
psgscoring.constants
====================
AASM thresholds, channel-name patterns, and other shared constants.

v0.4.0: SCORING_PROFILES is now derived from psgscoring.profiles. The
dataclass-based registry in profiles.py is the single source of truth.
This module renders those dataclasses into the legacy dict format that
respiratory.py expects, preserving backward compatibility.

All non-profile constants (CHANNEL_PATTERNS, EPOCH_LEN_S, etc.) remain
unchanged from v0.3.2.

Nothing in this module imports from other psgscoring submodules other
than .profiles, so it is safe to import from any layer of the package.
"""

# ---------------------------------------------------------------------------
# AASM respiratory scoring thresholds (used by respiratory.py as fallback)
# ---------------------------------------------------------------------------
APNEA_THRESHOLD        = 0.10   # flow < 10% of baseline -> apnea
HYPOPNEA_THRESHOLD     = 0.70   # flow < 70% of baseline -> hypopnea candidate
HYPOPNEA_SMOOTH_S      = 0.0    # v0.2.8: removed (was 3.0, caused +54 false hyp)
APNEA_MIN_DUR_S        = 10.0   # seconds
HYPOPNEA_MIN_DUR_S     = 10.0   # seconds
APNEA_MAX_DUR_S        = 90.0   # v0.8.22: events >90s are split at partial recovery
HYPOPNEA_MAX_DUR_S     = 60.0   # v0.8.22: events >60s are split at partial recovery
DESATURATION_DROP_PCT  = 3.0    # >= 3% SpO2 drop required for Rule 1A
EFFORT_ABSENT_RATIO    = 0.20   # < 20% of baseline effort -> absent
EFFORT_PRESENT_RATIO   = 0.40   # > 40% of baseline effort -> present
MIXED_SPLIT_FRACTION   = 0.50   # first 50% = central portion of mixed apnea

EPOCH_LEN_S            = 30     # seconds per hypnogram epoch
BASELINE_WINDOW_S      = 300    # 5-minute dynamic baseline window

# Rule 1B coupling window
RULE1B_AROUSAL_WINDOW_S = 15.0  # arousal must follow event end within 15 s

# SpO2 nadir search window (seconds after event end)
POST_EVENT_WINDOW_S    = 45     # v0.8.14: was 30; finger oximetry delay 20-40s

# Cross-contamination window (seconds between events)
CROSS_CONTAM_WINDOW_S  = 15.0   # v0.8.14: was 30; flag only, not blocker

# ---------------------------------------------------------------------------
# Scoring profiles: derived from psgscoring.profiles registry (v0.4.0+)
# ---------------------------------------------------------------------------
# The dataclass-based Profile registry in profiles.py is now the single
# source of truth. This adapter renders them as dicts for backward
# compatibility with respiratory.py.

from .profiles import PROFILES as _PROFILES_REGISTRY

_AROUSAL_DERIVATION_MODES = ("single", "multi")


def _arousal_derivation_mode(explicit, family: str, name: str) -> str:
    """Explicit `PostProcessingRules.arousal_derivation_mode`, else the v0.9.0
    family rule ('single' for dataset profiles, 'multi' otherwise).

    Anything else is refused at import time so a typo in the registry cannot
    degrade silently to 'single' further down the pipeline."""
    if explicit is None:
        return "single" if family == "dataset" else "multi"
    if explicit not in _AROUSAL_DERIVATION_MODES:
        raise ValueError(
            f"profile {name!r}: arousal_derivation_mode must be one of "
            f"{_AROUSAL_DERIVATION_MODES} or None, got {explicit!r}")
    return explicit


def _profile_to_legacy_dict(profile) -> dict:
    """Render a Profile dataclass into the dict format respiratory.py expects.

    Mappings:
      flow_reduction_threshold (0.30 = 30% drop)  -> HYPOPNEA_THRESHOLD = 1 - 0.30 = 0.70
        (respiratory.py uses HYPOPNEA_THRESHOLD as "flow must drop BELOW this fraction
         of baseline" — so a 30% reduction means flow <= 70% baseline)
      desat_threshold (0.03)                       -> DESATURATION_DROP_PCT = 3.0
      flow_smoothing_s                             -> HYPOPNEA_SMOOTH_S
      breath_level_detection                       -> USE_PEAK_DETECTION
      etc.
    """
    h = profile.hypopnea
    pp = profile.post_processing

    return {
        "label":                  profile.display_name,
        "HYPOPNEA_THRESHOLD":     round(1.0 - h.flow_reduction_threshold, 4),
        "DESATURATION_DROP_PCT":  round((h.desat_threshold or 0.03) * 100, 1),
        "POST_EVENT_WINDOW_S":    int(profile.spo2.nadir_search_s),
        "HYPOPNEA_SMOOTH_S":      pp.flow_smoothing_s,
        "CROSS_CONTAM_WINDOW_S":  15.0 if pp.artefact_flank_exclusion else 0.0,
        "USE_PEAK_DETECTION":     pp.breath_level_detection,
        "USE_BREATH_SNAP":        False,  # only enabled in legacy "sensitive" alias
        "PEAK_MIN_CONSECUTIVE_BREATHS": pp.peak_min_consecutive_breaths,
        "HYPOPNEA_MAX_DUR_S":     h.max_duration_s,
        "APNEA_MAX_DUR_S":        profile.apnea.max_duration_s,
        # None = geen aparte drempel; de detector houdt dan APNEA_THRESHOLD
        # aan. Als fractie-van-baseline opgeslagen, net als HYPOPNEA_THRESHOLD,
        # zodat de detector niet hoeft te weten hoe het profiel het opschrijft.
        "APNEA_THRESHOLD_THERMISTOR": (
            None if profile.apnea.flow_reduction_threshold_thermistor is None
            else round(1.0 - profile.apnea.flow_reduction_threshold_thermistor, 4)),
        # NEW in v0.4.0 — exposed for v1/CMS/Chicago profiles
        "DESAT_OR_AROUSAL":       h.desat_or_arousal,
        "DESAT_REQUIRED":         h.desat_required,
        "STABILITY_FILTER_CV":    pp.stability_filter_cv,
        # v0.4.2: profile-aware local baseline validation
        "BASELINE_MODE":          pp.baseline_mode,
        "HYPOPNEA_DETECTOR":      pp.hypopnea_detector,
        "HYPOPNEA_STRICTNESS":    pp.hypopnea_strictness,
        "HYPOPNEA_AROUSAL_WEIGHT":  pp.hypopnea_arousal_weight,
        "HYPOPNEA_DESAT_WIDTH":     pp.hypopnea_desat_width,
        "HYPOPNEA_DESAT_MEASURE":   pp.hypopnea_desat_measure,
        "THERMISTOR_AGREEMENT_WEIGHTING": pp.thermistor_agreement_weighting,
        "THERMISTOR_GATE":          pp.thermistor_gate,
        "HYPOPNEA_FORCE_LINEARISATION": pp.hypopnea_force_linearisation,
        "MAX_EVENTS_PER_DESATURATION": pp.max_events_per_desaturation,
        "RIP_QUALITY_SCALE_FREE": pp.rip_quality_scale_free,
        "RIP_PAIR_SCALE_FREE": pp.rip_pair_scale_free,
        # 11-10-2026: anti-alias in de bandvermogen-poort, stadiumbasislijn
        # op vloerlengte-hypnogrammen, DC-stap vóór de wortellinearisatie.
        "THERMISTOR_BAND_POWER_ANTIALIAS": pp.thermistor_band_power_antialias,
        "STAGE_BASELINE_PARTIAL_EPOCHS": pp.stage_baseline_partial_epochs,
        "LINEARISE_AFTER_DC_REMOVAL": pp.linearise_after_dc_removal,
        # 10-11-2026: teugamplitude en envelope-basislijn op dezelfde schaal.
        "PEAK_MASK_SAME_SCALE": pp.peak_mask_same_scale,
        # 13-11-2026: teugamplitude tegen een basislijn van teugamplitudes.
        "PEAK_MASK_BREATH_BASELINE": pp.peak_mask_breath_baseline,
        # 12-12-2026 (codelezing blok 4): vier meetvlaggen, default uit.
        "SPO2_DROPOUT_MARGIN_S": pp.spo2_dropout_margin_s,
        "DESAT_LOOKBACK_WINDOW": pp.desat_lookback_window,
        "SINGLE_CHANNEL_RHYTHM_AMP_FLOOR": pp.single_channel_rhythm_amp_floor,
        "CSR_BAND_FIXED_RATE": pp.csr_band_fixed_rate,
        "AROUSAL_SPECTRAL_SHIFT": pp.arousal_spectral_shift,
        "AROUSAL_HYSTERESIS": pp.arousal_hysteresis,
        "PLM_TIME_BASE": pp.plm_time_base,
        "INDICES_ON_FINAL_EVENT_LIST": pp.indices_on_final_event_list,
        "ANCILLARY_TST_EXCLUDES_ARTIFACTS": pp.ancillary_tst_excludes_artifacts,
        "REM_AHI_ALIAS_EXCLUDES_UNCERTAIN": pp.rem_ahi_alias_excludes_uncertain,
        "PLM_EVENT_LIST_CAP": pp.plm_event_list_cap,
        "PLM_OFFSET_AASM": pp.plm_offset_aasm,
        "PLM_BILATERAL_WINDOW_S": pp.plm_bilateral_window_s,
        # 11-10-2026: vijf reparaties achter een veld, bevroren profielen oud.
        "PLM_RESP_EXCLUSION": pp.plm_resp_exclusion,
        "SPO2_NADIR_TIME_AXIS": pp.spo2_nadir_time_axis,
        "SPO2_INDEX_DENOMINATOR": pp.spo2_index_denominator,
        "INDEX_DENOMINATOR": pp.index_denominator,
        "HYPOXIC_BURDEN_METHOD": pp.hypoxic_burden_method,
        "CSR_PERIOD_RECTIFIED": pp.csr_period_rectified,
        "SPECTRAL_EFFORT_RESOLUTION": pp.spectral_effort_resolution,
        "HYPOPNEA_SUBTYPE_AASM": pp.hypopnea_subtype_aasm,
        "PHASE_ANGLE_NEEDS_EFFORT": pp.phase_angle_needs_effort,
        "SHAPE_EVIDENCE_GRADING": pp.shape_evidence_grading,
        "SCORE_WAKE_AROUSALS": pp.score_wake_arousals,
        "AROUSAL_GENERIC_DERIVATIONS": pp.arousal_generic_derivations,
        "AROUSAL_LGBM_THRESHOLD_GENERIC": pp.arousal_lgbm_threshold_generic,
        "AROUSAL_ALPHA_BAND_WIDE": pp.arousal_alpha_band_wide,
        "AROUSAL_AUTONOMIC_RERANK": pp.arousal_autonomic_rerank,
        "SHAPE_EVIDENCE_SCALE": pp.shape_evidence_scale,
        "SHAPE_EVIDENCE_CSR_GATE": pp.shape_evidence_csr_gate,
        "SHAPE_EVIDENCE_TWO_PASS": pp.shape_evidence_two_pass,
        "TWO_PASS_CENTRAL_FRACTION": pp.two_pass_central_fraction,
        "TWO_PASS_MIN_APNEAS": pp.two_pass_min_apneas,
        "LOCAL_BASELINE_RECOVERY_ANCHOR": pp.local_baseline_recovery_anchor,
        "RULE1B_GRADED": pp.rule1b_graded,
        "RULE1B_MIN_PROBA": pp.rule1b_min_proba,
        "FLOW_GAP_SCALE_FREE": pp.flow_gap_scale_free,
        "FLOW_DROPOUT_MIN_S": pp.flow_dropout_min_s,
        "FLOW_DROPOUT_MODE": pp.flow_dropout_mode,
        "FLOW_DROPOUT_CONFIRM_UNIQUE": pp.flow_dropout_confirm_unique,
        "FLOW_DROPOUT_CONFIRM_BASELINE": pp.flow_dropout_confirm_baseline,
        "AROUSAL_LGBM": pp.arousal_lgbm,
        "AROUSAL_DETECTOR": pp.arousal_detector,
        "AROUSAL_UNET_THRESHOLD": pp.arousal_unet_threshold,
        "AROUSAL_USES_ARTIFACT_EPOCHS": pp.arousal_uses_artifact_epochs,
        "AROUSAL_LGBM_THRESHOLD": pp.arousal_lgbm_threshold,
        "AROUSAL_EVENT_LOCKED_THRESHOLD": pp.arousal_event_locked_threshold,
        "AROUSAL_ONSET_OFFSET_S": pp.arousal_onset_offset_s,
        "AROUSAL_MIN_INTERVAL_S": pp.arousal_min_interval_s,
        "AROUSAL_REM_BASELINE_ALPHA": pp.arousal_rem_baseline_alpha,
        "CSR_RECLASSIFICATION": pp.csr_reclassification,
        "CSR_CONFIDENCE_FLOOR": pp.csr_confidence_floor,
        "AROUSAL_EOG_REJECT": pp.arousal_eog_reject,
        "HYPOXIC_BURDEN_CAP_AT_NEXT_EVENT":
            pp.hypoxic_burden_cap_at_next_event,
        "SINGLE_CHANNEL_RHYTHM": pp.single_channel_rhythm,
        "STABILITY_FILTER_ALL_HYPOPNEA_SUBTYPES":
            pp.stability_filter_all_hypopnea_subtypes,
        "EVENT_BOUNDARIES": pp.event_boundaries,
        "EVENT_GAP_TOLERANCE_BREATHS": pp.event_gap_tolerance_breaths,
        "EVENT_MIN_QUALIFYING_FRACTION": pp.event_min_qualifying_fraction,
        "SPLIT_EVENTS_LONGER_THAN_S": pp.split_events_longer_than_s,
        "DESAT_LOW_BASELINE_RELAXATION": pp.desat_low_baseline_relaxation,
        "DESAT_GLOBAL_BL_MIN_LOCAL_PCT": pp.desat_global_baseline_min_local_pct,
        "DESAT_GLOBAL_BL_MIN_LOCAL_DROP_PCT": pp.desat_global_baseline_min_local_drop_pct,
        "HYPOXIC_BURDEN_LOCAL_BASELINE": pp.hypoxic_burden_local_baseline,
        "HYPOPNEA_AROUSAL_LATENCY": pp.hypopnea_arousal_latency_grading,
        "RULE1A_AROUSAL_ENABLED": pp.rule1a_arousal_enabled,
        "RULE1A_GAP_MAX_BREATHS": pp.rule1a_gap_max_breaths,
        "RULE1A_AROUSAL_MIN_FLOW_RED_PCT": pp.rule1a_arousal_min_flow_reduction_pct,
        "RULE1A_AROUSAL_MAX_DUR_S": pp.rule1a_arousal_max_duration_s,
        "RULE1A_AROUSAL_MIN_LOCAL_RED_PCT": pp.rule1a_arousal_min_local_reduction_pct,
        "LOCAL_BL_CV_THRESHOLD":  pp.local_baseline_cv_threshold,
        "LOCAL_BL_STRICT_RED":    pp.local_baseline_strict_reduction,
        # v0.5.0: profile-aware floors previously hard-coded in respiratory.py
        "LOCAL_BL_MIN_REDUCTION_PCT": pp.local_baseline_min_reduction_pct,
        "LOCAL_BL_PRE_WIN_S":         pp.local_baseline_pre_win_s,
        "RULE1B_AROUSAL_WINDOW_S":    pp.rule1b_arousal_window_s,
        "RERA_AROUSAL_WINDOW_S":      pp.rera_arousal_window_s,
        # v0.5.1: profile-tunable dynamic baseline parameters
        "BASELINE_WINDOW_S":          pp.baseline_window_s,
        "BASELINE_PERCENTILE":        pp.baseline_percentile,
        "FLOW_FALLBACK_STRATEGY":     pp.flow_fallback_strategy,
        # v0.19.0: how the amplitude envelope is built, and at what rate the
        # analytic-signal transform runs. Default = full-array Hilbert at the
        # acquisition rate, i.e. every published result to date.
        "ENVELOPE_METHOD":            pp.envelope_method,
        "ENVELOPE_FS":                pp.envelope_fs,
        # v0.20.0: wavelet denoising of the flow signal, off everywhere.
        "FLOW_WAVELET_DENOISE":       pp.flow_wavelet_denoise,
        # 11-10-2026: vier reparaties achter een veld. De eerste staat overal
        # op het oude gedrag (True) tot hij gemeten is; de andere drie zijn
        # op mesa_shhs/chicago_1999 op het oude gedrag gepind.
        "HYPOPNEA_MASK_EXCLUDES_APNEA_BAND": pp.hypopnea_mask_excludes_apnea_band,
        "RECOVERY_BASELINE_MODE":     pp.recovery_baseline_mode,
        "MIXED_DECOMPOSITION_ON_ENVELOPE": pp.mixed_decomposition_on_envelope,
        "BREATH_PHASE_SPLIT":         pp.breath_phase_split,
        # v0.14.1: which channel the non-apnea analyses read (sweep, anchoring,
        # arousal coupling, CSR, ventilatory burden). "apnea" = legacy.
        "FLOW_REFERENCE":             pp.flow_reference,
        "SUMMARY_AFTER_RECLASSIFICATION": pp.summary_after_reclassification,
        # v0.6.0: LightGBM candidate re-classifier
        "ML_CLASSIFIER_PATH":         pp.ml_classifier_path,
        "ML_THRESHOLD":               pp.ml_threshold,
        "ML_AROUSAL_FEATURES":        pp.ml_arousal_features,
        "AROUSAL_LIMB_WIRED":         pp.arousal_limb_wired,
        "APNEA_AMPLITUDE_VETO_RATIO": pp.apnea_amplitude_veto_ratio,
        "DUAL_SENSOR_APNEA":          pp.dual_sensor_apnea,
        "DUAL_SENSOR_CORROBORATION":  pp.dual_sensor_corroboration,
        # v0.35.0: voorwaardelijke vereniging (opt-in, default None).
        "DUAL_SENSOR_CONFIRMATION":   pp.dual_sensor_confirmation,
        "DUAL_SENSOR_CONFIRM_THERMISTOR_DROP": pp.dual_sensor_confirm_thermistor_drop,
        "DUAL_SENSOR_CONFIRM_DESAT_PCT":       pp.dual_sensor_confirm_desat_pct,
        "DUAL_SENSOR_CONFIRM_AROUSAL_WINDOW_S": pp.dual_sensor_confirm_arousal_window_s,
        # v0.9.0: arousal-derivation mode. Multi-derivation (central + occipital +
        # frontal, event-level union + EOG-reject) is the DEFAULT for clinical use;
        # dataset profiles stay 'single' so NSRR/MESA reproduction is byte-identical.
        # 11-10-2026: an explicit `arousal_derivation_mode` wins; None keeps the
        # family rule. The frozen profiles pin it to what they rendered before.
        "AROUSAL_DERIVATION_MODE":    _arousal_derivation_mode(
            pp.arousal_derivation_mode, profile.family, profile.name),
        "FAMILY":                     profile.family,
        # Audit metadata — read by pipeline.py for output["meta"]["profile"]
        "_PROFILE_NAME":          profile.name,
        "_AASM_VERSION":          profile.aasm_version,
        "_AASM_RULE":             profile.aasm_rule,
    }


def _build_legacy_profiles() -> dict:
    """Build the legacy SCORING_PROFILES dict from the new Profile registry.

    Includes legacy aliases (strict/standard/sensitive) pointing to the
    canonical v0.4.0 names (aasm_v3_strict/aasm_v3_rec/aasm_v3_sensitive).
    """
    profiles: dict[str, dict] = {}
    for name, p in _PROFILES_REGISTRY.items():
        d = _profile_to_legacy_dict(p)
        # Preserve legacy quirk: only the historical "sensitive" enabled snapping
        if name == "aasm_v3_sensitive":
            d["USE_BREATH_SNAP"] = True
        profiles[name] = d

    # Legacy aliases (same dict content as canonical names; respiratory.py
    # never sees these unless an old caller passes scoring_profile="standard")
    profiles["strict"]    = profiles["aasm_v3_strict"]
    profiles["standard"]  = profiles["aasm_v3_rec"]
    profiles["sensitive"] = profiles["aasm_v3_sensitive"]
    return profiles


SCORING_PROFILES: dict[str, dict] = _build_legacy_profiles()

# MMSD apnea-validation threshold (fraction of baseline)
MMSD_APNEA_THRESH      = 0.40   # MMSD > 40% of baseline -> residual breathing
MMSD_CONFIRM_THRESH    = 0.15   # MMSD < 15% -> breathing truly absent

# ---------------------------------------------------------------------------
# EDF channel-name patterns  (multilingual: EN / NL / DE / FR)
# ---------------------------------------------------------------------------
CHANNEL_PATTERNS: dict[str, list[str]] = {
    # AASM: nasal pressure transducer -> hypopnea (more sensitive)
    "flow_pressure": [
        "nasal pressure", "nasalpressure", "ptaf", "pnasale",
        "cannula", "npt", "nasal pres", "pflow", "np ",
        "naf", "nasal flow",
        # NSRR (MESA/SHHS) noemt de neusdruk simpelweg "Pres". Staat bewust
        # ACHTER de specifieke patronen, zodat "nasal pressure" wint wanneer
        # beide aanwezig zijn.
        "pres",
    ],
    # AASM: oronasal thermistor -> apnea (detects cessation)
    "flow_thermistor": [
        "thermistor", "therm", "thermist", "oronasal",
        "oro-nasal", "airflow", "air flow",
        # Somnomedics/SOMNO noemt de thermistor "Flow Th." — geen van de
        # patronen hierboven matcht dat ("th." is te kort voor "therm").
        # Zonder dit blijft flow_thermistor leeg en scoort de pijplijn
        # apneus op de neusdruk, terwijl de thermistor in de EDF zit.
        "flow th",
        "thermal",
    ],
    # Generic fallback
    "flow":     ["flow", "nasal", "resp flow"],
    "thorax":   ["thorax", "thor", "chest", "thoracic", "ribcage",
                 "effort thor", "rc", "rib", "chest belt", "rcg"],
    "abdomen":  ["abdom", "abd", "belly", "effort abd", "ab",
                 "abdominal", "effort abdom", "abd belt", "abdo"],
    "spo2":     ["spo2", "sao2", "saturation", "o2", "oximetry",
                 "puls spo2", "pulse ox"],
    # "pr" staat ACHTERAAN: het is een substring van "pres" (NSRR-neusdruk) en
    # zou die anders opeisen vóór "hr" ooit geprobeerd wordt. Matching is
    # substring-based en per rol first-match-wins, dus volgorde is semantiek.
    "pulse":    ["pulse", "heart rate", "hr", "puls rate", "pr"],
    "ecg":      ["ecg", "ekg", "cardiac", "einthoven", "ii", "ecg ii"],
    # Vingerplethysmogram (PPG) — voedt de autonome arousal-re-ranker
    # (pleth fase 1). "pleth" is als substring nergens anders in gebruik.
    "pleth":    ["pleth", "ppg", "pulswelle"],
    "position": ["position", "positie", "pos", "body pos", "lage",
                 "body position", "bpos"],
    # SOMNOmedics (Randersacker) exporteert Duitse labels: DOMINO schrijft
    # "Schnarchen" en soms "Mikro". Zonder die patronen bleef het snurkkanaal
    # ongebruikt op precies de opnames waar het WEL aanwezig is -- en daarmee
    # was criterium 1 van de hypopnee-subtypering (AASM v3 VIII.D.2.a)
    # onbereikbaar op de klinische opnames.
    "snore":    ["snore", "snoring", "ronfle", "ronchus", "micro",
                 "snurk", "snore mic", "microphone",
                 "schnarch", "mikro", "geraeusch", "geräusch"],
    # "plml"/"plmr" zonder scheidingsteken: SOMNOmedics exporteert de
    # beenkanalen als "PLMl"/"PLMr", en substring-matching op "plml" vindt
    # geen enkel patroon met een spatie of streepje. Auto-detectie leverde
    # daardoor niets op en de PLM-analyse hing aan een handmatige keuze in de
    # UI. Bewust GEEN kaal "plm": dat matcht beide kanalen, en detect_channels
    # neemt per rol de eerste treffer in EDF-volgorde — dan wijst één kanaal
    # zichzelf aan als linker- én rechterbeen.
    "leg_l":    ["leg l", "lleg", "emg leg l", "tibial l", "left leg",
                 "plo", "pla", "plg l", "lat l", "lats l",
                 "bein l", "bein li", "jambe g", "tib ant l",
                 "emg tib l", "emg tibant l", "plm l", "plm-l", "plml",
                 "emg la", "ta l", "ta li"],
    "leg_r":    ["leg r", "rleg", "emg leg r", "tibial r", "right leg",
                 "pro", "pra", "plg r", "lat r", "lats r",
                 "bein r", "bein re", "jambe d", "tib ant r",
                 "emg tib r", "emg tibant r", "plm r", "plm-r", "plmr",
                 "emg ra", "ta r", "ta re"],
    # ONGEZIJDERD beenkanaal. MESA-EDF's dragen één kaal kanaal `Leg`, dat
    # geen enkel patroon in leg_l/leg_r matcht -- die noemen allemaal een
    # zijde. De pijplijn nam dus de tak "No leg-EMG channels" en de PLM-stap
    # draaide op MESA helemaal niet: geen fout, geen waarschuwing, lege
    # samenvatting. Elke PLM-wijziging was daardoor op dat cohort onmeetbaar.
    #
    # Een DERDE rol, en niet een kaal "leg" in `leg_l`: dat zou van een
    # ongezijderd kanaal het linkerbeen maken, en dat is niet waar. Het
    # verschil is klinisch -- `_merge_bilateral` ontdubbelt bewegingen die
    # beide benen zien, en die regel kan niet draaien op één kanaal.
    #
    # Staat ACHTER leg_l/leg_r en wordt door _ROLE_MAY_NOT_TAKE geblokkeerd
    # voor een kanaal dat een van die twee al heeft opgeeist, zodat "Leg L"
    # het linkerbeen blijft en niet alsnog als ongezijderd wordt gelezen.
    "leg":      ["leg", "tibial", "tib", "plm", "jambe", "bein", "been"],
    # Kin-EMG. Stond hier NIET, en dat was geen omissie zonder gevolg: de
    # arousal-classifier splitst 486 keer op een EMG-feature, en de enige
    # manier waarop het kanaal hem bereikte was een handmatige "emg" in de
    # channel_map. De YASAFlaskified-keten zette die sleutel nooit, dus in
    # productie draaide de classifier structureel EMG-loos.
    #
    # Staat ACHTER leg_l/leg_r en wordt door _ROLE_MAY_NOT_TAKE geblokkeerd
    # voor een kanaal dat een van die twee al heeft opgeeist: "EMG Tib L"
    # bevat "emg", en een tibialissignaal als kin lezen is erger dan geen
    # EMG. Het kale "emg" staat achteraan zodat elk specifieker kin-label
    # wint.
    "emg":      ["chin", "ment", "kin", "emg1", "emg2", "emg"],
    "eeg":      ["eeg", "c3", "c4", "f3", "f4", "o1", "o2"],
}

# Minimale slaaptijd in een houding voordat er een index over gerapporteerd
# wordt. Eén klinisch rapport toonde "AHI Supine 120,0/u": één event in 0,5 min
# ruglig. Die deling is rekenkundig correct en klinisch onbruikbaar -- ze staat
# in dezelfde tabel als de echte indices.
#
# 15 min, niet de 30 die `_compute_phenotypes` voor POSA hanteert: dat is de
# drempel om een FENOTYPE te durven stellen, een zwaardere uitspraak dan een
# index tonen. Twee vragen, twee drempels, allebei genoemd.
POSITION_MIN_MINUTES: float = 15.0

POSITION_MAP: dict[int, str] = {
    0: "Prone", 1: "Left", 2: "Supine", 3: "Right", 4: "Upright",
}
