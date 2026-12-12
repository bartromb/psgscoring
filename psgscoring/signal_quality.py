"""
signal_quality.py — RIP sensor quality validation for psgscoring v0.2.96+

Motivation
----------
Respiratory event classification (obstructive/central/mixed) depends on
bilateral effort signals (thorax + abdomen RIP). When one channel fails
(sensor disconnect, calibration drift, movement artifact), paradoxical
phase detection becomes impossible and the classifier defaults to
obstructive. This module detects such failures BEFORE classification and
provides:

1. Per-channel quality assessment
2. Pair comparison (thorax vs abdomen)
3. Single-channel fallback classification
4. Clinical warning text for reports

Empirically validated
---------------------
Clinical index case (April 2026):
- Thorax MAD: 0.0017, breath-band energy: 3e-04 → classified 'failed'
- Abdomen MAD: 0.046, breath-band energy: 2.0  → classified 'ok'
- Energy ratio: 6862× → pair flagged as unreliable
- Psgscoring v0.2.951 reported: OSAS, AHI 56.6, CAI 3.8
- With abdomen-only fallback: CSAS, CAI 45.1 (217 events reclassified)

References
----------
- AASM Manual 2.6, Chapter 2 (Respiratory signals)
- Kushida et al. 2005 — PSG sensor reliability
- Redline et al. 2004 — Inter-scorer variability due to signal quality
"""

from __future__ import annotations
import logging
from typing import Literal, TypedDict

import numpy as np
from scipy.signal import hilbert, welch

logger = logging.getLogger("psgscoring.signal_quality")


# ════════════════════════════════════════════════════════════════════
#  Type definitions
# ════════════════════════════════════════════════════════════════════

ChannelStatus = Literal["ok", "weak", "failed"]
EventClassification = Literal["obstructive", "central", "uncertain"]


class ChannelQuality(TypedDict):
    mad: float
    breath_energy: float
    peak_freq: float | None
    status: ChannelStatus
    reason: str


class PairQuality(TypedDict):
    thorax: ChannelQuality
    abdomen: ChannelQuality
    energy_ratio: float
    warnings: list[str]
    classification_reliable: bool
    recommended_mode: Literal["bilateral", "single-channel", "unreliable"]
    working_channel: Literal["thorax", "abdomen", "none"] | None


# ════════════════════════════════════════════════════════════════════
#  Thresholds (empirically calibrated)
# ════════════════════════════════════════════════════════════════════

# Per-channel thresholds — ABSOLUTE, en dus afhankelijk van de eenheid waarin
# het EDF is opgeschreven. Zie rip_shape_metrics() voor waarom dat een defect
# is en BREATH_FRACTION_* hieronder voor de schaalvrije tegenhanger.
MAD_FAILED_BELOW      = 0.005   # Below this: sensor is dead
MAD_WEAK_BELOW        = 0.020   # Below this: sensor is weak
ENERGY_FAILED_BELOW   = 0.001   # Breath-band energy (Welch PSD sum)
ENERGY_WEAK_BELOW     = 0.050

# Per-channel thresholds — SCHAALVRIJ (scale_free=True).
#
# Gekalibreerd 12-08-2026 volgens de beslisregel die VOORAF in de CHANGELOG bij
# v0.17.0 stond: midden in het gat tussen een aantoonbaar dood kanaal en de
# waargenomen echte kanalen, en NIET afgesteld op een uitkomstmaat.
#
#   vlakke lijn                              0,000
#   witte ruis / kwantisatieruis / 50 Hz     0,102 – 0,103   (= bandbreedte-
#                                                              verhouding, zoals
#                                                              analytisch verwacht)
#   drift zonder ademhaling                  0,174
#   ---------------------------------------- gat ------------------------------
#   echte kanalen, n=20 over drie cohorten   0,371 – 0,912
#
# Midden in het gat: (0,174 + 0,371) / 2 = 0,2725 -> 0,27.
BREATH_FRACTION_FAILED_BELOW = 0.27
# `weak` is alleen een waarschuwing (de modus blijft bilateraal), gelegd net
# onder het zwakste werkelijk waargenomen kanaal: wie zwakker is dan alles wat
# in drie cohorten is gezien, verdient een melding maar geen afkeuring.
BREATH_FRACTION_WEAK_BELOW   = 0.35
FLAT_FRACTION_FAILED_ABOVE   = 0.50   # halve nacht identieke monsters = dood
#: Stap waarmee `flat_fraction` bemonstert. Groot genoeg dat de
#: kwantisatiestap niet meer meetelt (een ademsignaal beweegt in 0,25 s
#: altijd meer dan één stap), klein genoeg om een echt dode lijn te zien.
FLAT_STEP_S = 0.25

# Pair thresholds
ENERGY_RATIO_WARN     = 10.0    # 10× asymmetry is suspicious
ENERGY_RATIO_FAIL     = 100.0   # 100× means one channel is ~dead

# Breathing band for energy computation
BREATH_FREQ_LOW       = 0.10    # Hz (6 breaths/min minimum)
BREATH_FREQ_HIGH      = 0.50    # Hz (30 breaths/min maximum)

# Single-channel fallback thresholds
FALLBACK_CENTRAL_RATIO      = 0.20   # Event envelope <20% baseline → central
FALLBACK_OBSTRUCTIVE_RATIO  = 0.50   # Event envelope >50% baseline → obstructive
                                     # NOTE (v0.4.4 review): single-channel
                                     # fallback cannot detect paradox, so
                                     # this threshold tolerates events where
                                     # cardiac pulsation alone (20-50% of
                                     # baseline) might pass as "obstructive".
                                     # A stricter threshold (0.70) is more
                                     # conservative but excludes valid
                                     # obstructive events with smaller
                                     # residual envelope. Default kept at
                                     # 0.50 for backward compatibility;
                                     # callers concerned about cardiac
                                     # pulsation should pass an explicit
                                     # higher value or add an explicit
                                     # cardiac-band-power check upstream.
FALLBACK_BASELINE_WINDOW_S  = 120.0  # Baseline = preceding 2 minutes
FALLBACK_BASELINE_PERCENTILE = 75    # Robust to event clusters

# ── Ritmiek-as voor de eenkanaalsfallback (single_channel_rhythm) ────────
# De amplituderegel hierboven kent EEN as en gooit daarmee twee verschillende
# dingen op een hoop: een band die KLEINER wordt (paradox verplaatst volume,
# dus een enkele band zakt terwijl de inspanning doorgaat) en een band die
# AFWEZIG is. Een scorer scheidt die moeiteloos, omdat hij naar ritmiek kijkt:
# gaat de band nog op en neer met ademfrequentie?
#
# De fout is bovendien systematisch, niet toevallig. Obstructief geeft
# verminderde-maar-aanwezige inspanning en belandt in de dode zone
# 0,20-0,50 -> `uncertain`; centraal geeft een vlakke band en wordt met
# vertrouwen gelabeld. De regel is dus scherp waar hij centraal moet zeggen en
# vaag waar hij obstructief moet zeggen -- in een populatie waar obstructief
# overheerst wordt de meest voorkomende diagnose het vaakst weggegooid.
RHYTHM_OBSTRUCTIVE = 0.50   # >=50% van de verwachte ademhalingen -> effort gaat door
RHYTHM_CENTRAL     = 0.15   # <=15% -> de band ligt stil
RHYTHM_MIN_BASELINE_BREATHS = 3   # minder is geen betrouwbare periode


# ════════════════════════════════════════════════════════════════════
#  Core functions
# ════════════════════════════════════════════════════════════════════

def rip_shape_metrics(signal: np.ndarray, sf: float) -> tuple[float, float]:
    """``(breath_fraction, flat_fraction)`` — beide schaalvrij.

    `breath_fraction` is het aandeel van het vermogen in de ademband
    (0,10–0,50 Hz) binnen 0,02–4,0 Hz. Een verhouding van twee vermogens uit
    hetzelfde signaal, dus onafhankelijk van de eenheid waarin het EDF is
    opgeschreven. Witte ruis levert hier ongeveer de bandbreedteverhouding
    (~0,10); een ademsignaal ligt er ver boven.

    `flat_fraction` is het aandeel opeenvolgende monsters dat identiek is,
    gemeten met een vaste STAP VAN 0,25 s in plaats van monster voor monster.

    Die stap is niet cosmetisch. Monster voor monster tellen meet in feite de
    verhouding tussen de kwantisatiestap en de helling per monster, en die
    hangt af van de bemonsteringsfrequentie -- een eigenschap van het BESTAND,
    niet van de sensor. Op een BDF van 250 Hz beweegt een ademsignaal van
    0,18 Hz tussen twee buren vaak minder dan één stap: gemeten op 26-08-2026
    gaf een volstrekt normale thoraxband **0,686** en de abdomenband 0,565,
    ruim boven de faaldrempel van 0,50, terwijl 88 % van hun vermogen in de
    ademband zat en beide op 11,6 ademhalingen per minuut piekten. Beide
    kanalen werden afgekeurd, waardoor 72 apneus ongetypeerd bleven en de AHI
    van een ernstige patiënt als "mild" uit de bus kwam.

    Met een stap van 0,25 s zakken diezelfde kanalen naar 0,031 en 0,019 --
    het bereik van gezonde MESA-banden (0,006-0,033) -- terwijl een werkelijk
    losgeraakte band op 1,000 blijft. Dit is dezelfde faalwijze als de
    MAD-drempel die deze functie moest vervangen: een maat die schaalvrij
    bedoeld was maar een eigenschap van het opnamebestand mat.

    Deze twee bestaan omdat de oude poort op ABSOLUTE amplitude oordeelde
    (`MAD < 0.005`). EDF-eenheden zijn per kanaal vrij: MESA schrijft RIP in
    mV en komt na omrekening ~150x onder die drempel binnen met een volstrekt
    normaal signaal, terwijl PSG-IPA `n/a` schrijft en er duizenden malen
    boven uitkomt. Die drempel mat dus de eenhedendeclaratie, niet de sensor.
    """
    s = np.asarray(signal, dtype=float).squeeze()
    if s.ndim != 1 or s.size < 4:
        return 0.0, 1.0
    finite = np.isfinite(s)
    if not finite.any():
        return 0.0, 1.0
    s = s[finite]
    # Vaste stap in de TIJD, niet in monsters -- zie de uitleg hierboven.
    stap = max(1, int(round(FLAT_STEP_S * sf)))
    d = np.diff(s[::stap])
    flat = float(np.mean(d == 0.0)) if d.size else 1.0

    nperseg = int(min(120 * sf, max(s.size // 4, 64)))
    try:
        f, psd = welch(s, sf, nperseg=nperseg)
    except Exception:
        return 0.0, flat
    band = psd[(f >= BREATH_FREQ_LOW) & (f <= BREATH_FREQ_HIGH)].sum()
    total = psd[(f >= BAND_POWER_TOTAL_HZ[0]) & (f <= BAND_POWER_TOTAL_HZ[1])].sum()
    return (float(band / total) if total > 0 else 0.0), flat


def assess_rip_channel(
    signal: np.ndarray,
    sf: float,
    label: str = "",
    *,
    scale_free: bool = False,
) -> ChannelQuality:
    """
    Assess quality of a single RIP channel.

    Parameters
    ----------
    signal : np.ndarray
        Raw RIP signal (time domain)
    sf : float
        Sample rate in Hz
    label : str
        Optional label for logging
    scale_free : bool
        Oordeel op `rip_shape_metrics` in plaats van op absolute amplitude.
        Default False = bestaand gedrag. Zie `PostProcessingRules.
        rip_quality_scale_free` voor waarom dit een keuze is en geen
        vanzelfsprekende reparatie.

    Returns
    -------
    dict with keys: mad, breath_energy, peak_freq, status, reason
    """
    if signal is None or len(signal) == 0:
        return {
            "mad": 0.0,
            "breath_energy": 0.0,
            "peak_freq": None,
            "status": "failed",
            "reason": "Empty signal",
        }

    # v0.2.963 SQUEEZE2D MARKER: MNE raw.get_data() returns shape (1, N).
    # welch() on 2D produces 2D psd, breaking 1D boolean masking later.
    signal = np.asarray(signal, dtype=float).squeeze()
    if signal.ndim != 1:
        return {
            "mad": 0.0,
            "breath_energy": 0.0,
            "peak_freq": None,
            "status": "failed",
            "reason": f"Expected 1D signal, got {signal.ndim}D shape {signal.shape}",
        }

    mad = float(np.median(np.abs(signal - np.median(signal))))

    # Welch PSD for breath-band energy
    nperseg = int(min(60 * sf, max(len(signal) // 4, 64)))
    try:
        f, psd = welch(signal, sf, nperseg=nperseg)
    except Exception as e:
        logger.debug(f"[{label}] Welch failed: {e}")
        return {
            "mad": mad,
            "breath_energy": 0.0,
            "peak_freq": None,
            "status": "failed",
            "reason": f"PSD computation failed: {e}",
        }

    breath_mask = (f >= BREATH_FREQ_LOW) & (f <= BREATH_FREQ_HIGH)
    breath_energy = float(np.sum(psd[breath_mask]))

    if np.any(breath_mask):
        peak_freq = float(f[breath_mask][np.argmax(psd[breath_mask])])
    else:
        peak_freq = None

    # Classification
    if scale_free:
        bf, flat = rip_shape_metrics(signal, sf)
        if flat > FLAT_FRACTION_FAILED_ABOVE:
            status = "failed"
            reason = (f"vlakke lijn: {100 * flat:.0f}% identieke monsters "
                      f"(>{100 * FLAT_FRACTION_FAILED_ABOVE:.0f}%)")
        elif bf < BREATH_FRACTION_FAILED_BELOW:
            status = "failed"
            reason = (f"ademfractie={bf:.3f} "
                      f"(<{BREATH_FRACTION_FAILED_BELOW}) — geen ademvorm")
        elif bf < BREATH_FRACTION_WEAK_BELOW:
            status = "weak"
            reason = (f"ademfractie={bf:.3f} "
                      f"(<{BREATH_FRACTION_WEAK_BELOW}) — zwak maar bruikbaar")
        else:
            status = "ok"
            reason = f"ademfractie={bf:.3f} — normaal"
        return {
            "mad": mad,
            "breath_energy": breath_energy,
            "breath_fraction": bf,
            "flat_fraction": flat,
            "peak_freq": peak_freq,
            "status": status,
            "reason": reason,
        }

    if mad < MAD_FAILED_BELOW or breath_energy < ENERGY_FAILED_BELOW:
        status = "failed"
        reason = (f"MAD={mad:.4f} (<{MAD_FAILED_BELOW}), "
                  f"energy={breath_energy:.2e} (<{ENERGY_FAILED_BELOW:.0e})")
    elif mad < MAD_WEAK_BELOW or breath_energy < ENERGY_WEAK_BELOW:
        status = "weak"
        reason = (f"MAD={mad:.4f}, energy={breath_energy:.2e} — "
                  f"below normal but above failure threshold")
    else:
        status = "ok"
        reason = (f"MAD={mad:.4f}, energy={breath_energy:.2e} — within normal range")

    if label:
        logger.debug(f"[{label}] quality: {status} — {reason}")

    return {
        "mad": mad,
        "breath_energy": breath_energy,
        "peak_freq": peak_freq,
        "status": status,
        "reason": reason,
    }


def compare_rip_pair(
    thorax: np.ndarray,
    abdomen: np.ndarray,
    sf: float,
    *,
    scale_free: bool = False,
    pair_scale_free: bool = False,
) -> PairQuality:
    """
    Compare thorax + abdomen RIP pair to detect channel failure,
    inversion, or extreme asymmetry.

    Parameters
    ----------
    thorax, abdomen : np.ndarray
        Raw RIP signals (time domain, same length)
    sf : float
        Sample rate in Hz
    scale_free : bool
        Per-channel thresholds scale-free (v0.17.0). Zie
        `rip_quality_scale_free`.
    pair_scale_free : bool
        Laat de ENERGIERATIO geen kanaal meer afkeuren dat zijn eigen
        kwaliteitstoets doorstaat. Zie de uitleg bij de modusbepaling
        hieronder; default False houdt het bestaande gedrag.

    Returns
    -------
    dict with:
        thorax, abdomen: ChannelQuality
        energy_ratio: float (max/min of breath-band energies)
        warnings: list of clinical warning strings
        classification_reliable: bool
        recommended_mode: 'bilateral' | 'single-channel' | 'unreliable'
        working_channel: 'thorax' | 'abdomen' | 'none' (when single-channel)
    """
    thor_q = assess_rip_channel(thorax, sf, "thorax", scale_free=scale_free)
    abd_q = assess_rip_channel(abdomen, sf, "abdomen", scale_free=scale_free)

    # Energy ratio (max / min)
    thor_e = max(thor_q["breath_energy"], 1e-12)
    abd_e = max(abd_q["breath_energy"], 1e-12)
    ratio = max(thor_e, abd_e) / min(thor_e, abd_e)

    warnings_list: list[str] = []
    pair_gate_suspect = False
    thor_ok = thor_q["status"] == "ok"
    abd_ok = abd_q["status"] == "ok"

    # De ademfractie voor de meldingen hieronder. `assess_rip_channel` zet de
    # sleutel alleen op de schaalvrije tak; op de legacy-tak (`mesa_shhs`,
    # `chicago_1999`) gaf de melding een KeyError, die de pijplijn opving door
    # de hele kwaliteitsstap leeg te laten. Hier alleen voor de TEKST
    # uitgerekend: geen status en geen modus hangt ervan af.
    def _ademfractie(q, signaal):
        bf = q.get("breath_fraction")
        return float(bf) if bf is not None else float(rip_shape_metrics(signaal, sf)[0])

    _bf_thor = _ademfractie(thor_q, thorax) if (thor_ok and abd_ok) else float("nan")
    _bf_abd = _ademfractie(abd_q, abdomen) if (thor_ok and abd_ok) else float("nan")
    thor_failed = thor_q["status"] == "failed"
    abd_failed = abd_q["status"] == "failed"

    # Determine mode
    if thor_failed and abd_failed:
        mode = "unreliable"
        working_ch = "none"
        warnings_list.append(
            "Both RIP channels failed. No effort-based classification possible. "
            "Results should be treated as uninterpretable for central/obstructive typing."
        )
    elif thor_failed and not abd_failed:
        mode = "single-channel"
        working_ch = "abdomen"
        warnings_list.append(
            "Thorax RIP failed — abdomen-only classification. "
            "Paradoxical phase detection unavailable."
        )
    elif abd_failed and not thor_failed:
        mode = "single-channel"
        working_ch = "thorax"
        warnings_list.append(
            "Abdomen RIP failed — thorax-only classification. "
            "Paradoxical phase detection unavailable."
        )
    elif ratio > ENERGY_RATIO_FAIL and not (pair_scale_free
                                            and thor_ok and abd_ok):
        # DE ENERGIERATIO IS NIET SCHAALVRIJ, EN DAT IS DE HELE KWESTIE
        #
        # `breath_energy` is de som van de PSD in de ademband: een ABSOLUTE
        # grootheid die kwadratisch meeschaalt met de amplitude. Twee banden
        # met verschillende versterking -- of in verschillende eenheden
        # geexporteerd -- geven daarmee een enorme ratio zonder dat er iets
        # mis is. Dit is dezelfde fout die v0.17.0 vond in de PER-KANAAL
        # drempel ("de poort mat de EDF-eenheid"); die is toen schaalvrij
        # gemaakt, deze paarregel niet.
        #
        # GEMETEN, op een klinische opname (19-08-2026): ratio 1186x, thorax
        # afgekeurd als "disconnected" -- terwijl de per-kanaal-toets voor
        # diezelfde thorax `status=ok` en ademfractie 0,740 ("normaal") gaf,
        # en de band visueel bewoog. Het amplitudeverschil was ~23x, wat in
        # energie ruim 500x wordt.
        #
        # WAT DAT KOSTTE: dezelfde 142 events, Jaccard 1,000 -- de poort
        # verandert geen detectie, alleen labels. Maar 73 van de 142 kregen
        # een ander label zodra de bilaterale analyse mocht draaien:
        #   49 central -> obstructive
        #   16 uncertain -> obstructive
        #    7 uncertain -> central
        # De verdeling ging van 89 centraal / 9 obstructief naar 47 / 74, en
        # ahi_total van 20,0 naar 23,9. Op deze opname draait dat het
        # onderscheid CSAS-versus-OSAS om.
        #
        # DE REGEL, met `pair_scale_free=True`: een kanaal mag alleen
        # "disconnected" heten als het zijn EIGEN, schaalvrije kwaliteitstoets
        # niet doorstaat. Een losgekoppelde band draagt geen ademhaling en
        # valt daar vanzelf op; een band met een andere versterking niet.
        # Halen beide kanalen `ok`, dan blijft de ratio een WAARSCHUWING
        # (hieronder) in plaats van een modusomschakeling.
        mode = "single-channel"
        weak = "thorax" if thor_e < abd_e else "abdomen"
        working_ch = "abdomen" if weak == "thorax" else "thorax"
        warnings_list.append(
            f"RIP energy ratio {ratio:.0f}× — {weak} likely disconnected. "
            f"Using {working_ch}-only classification."
        )
        # ZICHTBAAR MAKEN WANNEER "disconnected" WAARSCHIJNLIJK ONJUIST IS
        #
        # Dit verandert geen enkele beslissing -- de modus blijft
        # single-channel en elke gescoorde waarde blijft gelijk. Het zegt
        # alleen dat het afgekeurde kanaal zijn EIGEN kwaliteitstoets
        # doorstond, en dat het verschil dus even goed versterking of eenheid
        # kan zijn.
        #
        # Zonder deze regel leest een rapport als "89 centrale apneus" zonder
        # dat iemand kan zien dat de bilaterale analyse uitstond en waarom.
        # Op MESA gebeurt dit bij 1 van 150 opnames (0,7 %); op een montage
        # waar de twee banden niet op dezelfde versterking staan aanzienlijk
        # vaker. Wie het ziet, kan de subtypering met de hand nakijken.
        if thor_ok and abd_ok:
            pair_gate_suspect = True
            warnings_list.append(
                f"LET OP: {weak} is afgekeurd op de energieratio, maar "
                f"doorstaat zijn eigen kwaliteitstoets wél (ademfractie "
                f"thorax {_bf_thor:.2f}, abdomen "
                f"{_bf_abd:.2f}). Een losgekoppelde band "
                f"draagt geen ademhaling; dit verschil kan dus even goed "
                f"versterking of eenheid zijn. De paradoxale-fasedetectie "
                f"staat hierdoor UIT en het onderscheid obstructief/centraal "
                f"berust op één kanaal — controleer de subtypering."
            )
    elif ratio > ENERGY_RATIO_FAIL:
        # Alleen bereikbaar met pair_scale_free EN beide kanalen ok: grote
        # amplitude-asymmetrie terwijl beide banden aantoonbaar ademhaling
        # dragen. Bilateraal doorgaan, maar het wel zeggen -- dit is precies
        # de situatie waarin een versterkings- of eenheidsverschil de
        # waarschijnlijkste verklaring is.
        mode = "bilateral"
        working_ch = None
        warnings_list.append(
            f"RIP energy ratio {ratio:.0f}× terwijl beide banden ademhaling "
            f"dragen (thorax {_bf_thor:.2f}, abdomen "
            f"{_bf_abd:.2f}) — waarschijnlijk een "
            f"versterkings- of eenheidsverschil, geen defect. Bilaterale "
            f"classificatie blijft actief."
        )
    elif ratio > ENERGY_RATIO_WARN:
        mode = "bilateral"
        working_ch = None
        warnings_list.append(
            f"RIP energy ratio {ratio:.1f}× — modest asymmetry. "
            f"Classification proceeds bilaterally but review recommended."
        )
    elif not thor_ok or not abd_ok:
        mode = "bilateral"
        working_ch = None
        warnings_list.append(
            f"One or both RIP channels weak (thorax={thor_q['status']}, "
            f"abdomen={abd_q['status']}). Effort classification may be less reliable."
        )
    else:
        mode = "bilateral"
        working_ch = None

    classification_reliable = (mode == "bilateral" and len(warnings_list) == 0)

    return {
        "thorax": thor_q,
        "abdomen": abd_q,
        "energy_ratio": float(ratio),
        "warnings": warnings_list,
        "classification_reliable": classification_reliable,
        # True wanneer de poort een kanaal afkeurde dat zijn eigen
        # kwaliteitstoets doorstond: machineleesbaar, zodat de
        # rapportagelaag het prominent kan tonen in plaats van het in
        # een waarschuwingslijst te laten verdwijnen.
        "pair_gate_suspect": pair_gate_suspect,
        "recommended_mode": mode,
        "working_channel": working_ch,
    }


def _rhythm_ratio(bl_seg, ev_seg, sf, event_dur_s, amp_floor=None):
    """Hoeveel van de verwachte ademhalingen zijn er tijdens het event nog?

    Schaalvrij van opzet: het telt cycli, niet uitslagen. Retourneert None
    wanneer de basislijn te weinig ademhalingen bevat om een periode uit af te
    leiden -- dan valt de aanroeper terug op de amplituderegel in plaats van
    op een gok.
    """
    from .breath import detect_breaths
    from .signal import bandpass_flow
    # `denoise=False` is hier een KEUZE, geen verzuim. De waveletruisreductie
    # uit v0.20.0 is expliciet begrensd tot het FLOWsignaal; effortbanden
    # houden een ongefilterde golfvorm, omdat de artefacten waar die reductie
    # op mikt sensorartefacten van de flowopnemer zijn. `bandpass_flow` heet
    # naar zijn gebruikelijke invoer, maar levert hier de bandpass voor een
    # RIP-band. De structurele test op die vlag vraagt terecht om een
    # expliciete waarde; dit is hem.
    try:
        bl_b = detect_breaths(bandpass_flow(bl_seg, sf, denoise=False), sf)
        if len(bl_b) < RHYTHM_MIN_BASELINE_BREATHS:
            return None
        periods = [b["duration_s"] for b in bl_b if b.get("duration_s")]
        if not periods:
            return None
        period = float(np.median(periods))
        if period <= 0:
            return None
        expected = event_dur_s / period
        if expected < 1.0:
            return None          # te kort voor een zinnig ritme-oordeel
        ev_b = detect_breaths(bandpass_flow(ev_seg, sf, denoise=False), sf)
        if amp_floor:
            # Profielveld `single_channel_rhythm_amp_floor` (default uit): het
            # bandfilter maakt van ruis cycli; alleen teugen boven een fractie
            # van de mediane basislijnteug tellen als ademhaling.
            _bl_amp = float(np.median([b["amplitude"] for b in bl_b]))
            ev_b = [b for b in ev_b if b["amplitude"] >= float(amp_floor) * _bl_amp]
        return len(ev_b) / expected
    except Exception:            # noqa: BLE001 -- nooit de classificatie laten vallen
        return None


def single_channel_fallback_classify(
    apnea_start_s: float,
    apnea_end_s: float,
    effort_signal: np.ndarray,
    sf: float,
    baseline_window_s: float = FALLBACK_BASELINE_WINDOW_S,
    *,
    use_rhythm: bool = False,
    rhythm_amp_floor: float | None = None,
) -> EventClassification:
    """
    Classify event using only ONE effort signal (when bilateral fails).

    Parameters
    ----------
    apnea_start_s, apnea_end_s : event boundaries (seconds)
    effort_signal : array — the working (thorax OR abdomen) signal
    sf : sample rate
    baseline_window_s : pre-event baseline window (default 120s)

    Returns
    -------
    'central' | 'obstructive' | 'uncertain'

    Logic
    -----
    - Event envelope (Hilbert median) compared to baseline P75 envelope
    - <20% of baseline → central
    - >50% of baseline → obstructive
    - Between → uncertain (flagged for manual review)
    """
    i0 = int(apnea_start_s * sf)
    i1 = int(apnea_end_s * sf)
    bl_i0 = max(0, i0 - int(baseline_window_s * sf))

    if i1 - i0 < int(2 * sf):
        return "uncertain"
    if i0 - bl_i0 < int(10 * sf):
        return "uncertain"

    bl_seg = effort_signal[bl_i0:i0]
    ev_seg = effort_signal[i0:i1]

    try:
        bl_env = np.abs(hilbert(bl_seg))
        ev_env = np.abs(hilbert(ev_seg))
    except Exception:
        return "uncertain"

    bl_amp = float(np.percentile(bl_env, FALLBACK_BASELINE_PERCENTILE))
    ev_amp = float(np.median(ev_env))

    if bl_amp < 1e-9:
        return "uncertain"

    ratio = ev_amp / bl_amp

    # ── Ritmiek eerst, wanneer ingeschakeld ─────────────────────────────
    # Beweegt de band nog mee op ademfrequentie, dan gaat de inspanning door
    # en is het obstructief -- ook als de uitslag gehalveerd is. Ligt hij
    # stil, dan is het centraal, ongeacht wat de amplitudeverhouding zegt.
    # Alleen wanneer de ritmiek zelf onduidelijk is, of niet te bepalen valt,
    # beslist de oude amplituderegel.
    if use_rhythm:
        rhythm = _rhythm_ratio(bl_seg, ev_seg, sf, apnea_end_s - apnea_start_s,
                               amp_floor=rhythm_amp_floor)
        if rhythm is not None:
            if rhythm >= RHYTHM_OBSTRUCTIVE:
                return "obstructive"
            if rhythm <= RHYTHM_CENTRAL:
                return "central"
            # tussenin: laat de amplitude beslissen, met een smallere zone dan
            # voorheen omdat de duidelijke gevallen er al uit zijn.

    if ratio < FALLBACK_CENTRAL_RATIO:
        return "central"
    elif ratio > FALLBACK_OBSTRUCTIVE_RATIO:
        return "obstructive"
    else:
        return "uncertain"


def quality_warning_text(quality: PairQuality, lang: str = "en") -> str | None:
    """
    Generate clinical warning text for PDF report / dashboard.
    Multilingual: en, nl, fr, de.

    Returns None if classification is reliable (no warning needed).
    """
    if quality["classification_reliable"]:
        return None

    I18N = {
        "en": {
            "header": "⚠ RESPIRATORY EFFORT SIGNAL QUALITY WARNING",
            "impact": "IMPACT ON SCORING:",
            "impact_items": [
                "Central/mixed apnea classification may be INCORRECT",
                "Obstructive classifications may be FALSE POSITIVES",
                "Manual review of effort signals strongly recommended",
            ],
            "recommendation": "RECOMMENDATION:",
            "rec_text": (
                "Verify sensor placement and calibration. If signal cannot be "
                "salvaged, consider re-study or expert scorer review."
            ),
        },
        "nl": {
            "header": "⚠ WAARSCHUWING — KWALITEIT RESPIRATOIRE EFFORT-SIGNALEN",
            "impact": "IMPACT OP SCORING:",
            "impact_items": [
                "Classificatie centraal/gemengde apneu mogelijk ONJUIST",
                "Obstructieve classificaties mogelijk VALS-POSITIEF",
                "Manuele review van effort-signalen sterk aanbevolen",
            ],
            "recommendation": "AANBEVELING:",
            "rec_text": (
                "Verifieer sensorplaatsing en kalibratie. Als signaal niet "
                "kan worden hersteld: overweeg herhaalstudie of expert-scoring."
            ),
        },
        "fr": {
            "header": "⚠ AVERTISSEMENT — QUALITÉ DES SIGNAUX D'EFFORT RESPIRATOIRE",
            "impact": "IMPACT SUR LE SCORING:",
            "impact_items": [
                "Classification apnée centrale/mixte possiblement INCORRECTE",
                "Classifications obstructives possiblement FAUX POSITIFS",
                "Révision manuelle des signaux d'effort fortement recommandée",
            ],
            "recommendation": "RECOMMANDATION:",
            "rec_text": (
                "Vérifier placement et calibration des capteurs. "
                "Envisager une nouvelle étude si le signal ne peut être récupéré."
            ),
        },
        "de": {
            "header": "⚠ WARNUNG — QUALITÄT DER ATEMANSTRENGUNGSSIGNALE",
            "impact": "AUSWIRKUNG AUF SCORING:",
            "impact_items": [
                "Klassifikation zentraler/gemischter Apnoen möglicherweise FALSCH",
                "Obstruktive Klassifikationen möglicherweise FALSCH-POSITIV",
                "Manuelle Überprüfung der Effort-Signale dringend empfohlen",
            ],
            "recommendation": "EMPFEHLUNG:",
            "rec_text": (
                "Sensorpositionierung und Kalibrierung überprüfen. "
                "Bei irreparablem Signal: Wiederholung oder Experten-Scoring erwägen."
            ),
        },
    }

    t = I18N.get(lang, I18N["en"])

    parts = [t["header"], ""]
    for w in quality["warnings"]:
        parts.append(f"  • {w}")
    parts.extend([
        "",
        t["impact"],
        *(f"  - {item}" for item in t["impact_items"]),
        "",
        t["recommendation"],
        f"  {t['rec_text']}",
    ])
    return "\n".join(parts)


def quality_badge_summary(quality: PairQuality) -> dict:
    """
    Compact badge info for dashboard UI.

    Returns
    -------
    dict with:
        level: 'ok' | 'warning' | 'danger'  — for color coding
        label: short label (single word)
        tooltip: detailed explanation
    """
    mode = quality["recommended_mode"]
    if mode == "bilateral" and quality["classification_reliable"]:
        return {
            "level": "ok",
            "label": "OK",
            "tooltip": "Both RIP channels functioning normally.",
        }
    elif mode == "bilateral":
        return {
            "level": "warning",
            "label": "Weak",
            "tooltip": (quality["warnings"][0]
                        if quality["warnings"]
                        else "One or both effort channels weak."),
        }
    elif mode == "single-channel":
        working = quality["working_channel"] or "unknown"
        return {
            "level": "warning",
            "label": f"{working.capitalize()}-only",
            "tooltip": (quality["warnings"][0]
                        if quality["warnings"]
                        else f"Single-channel fallback using {working}."),
        }
    else:  # unreliable
        return {
            "level": "danger",
            "label": "Failed",
            "tooltip": (quality["warnings"][0]
                        if quality["warnings"]
                        else "Both RIP channels failed — classification unreliable."),
        }


# ════════════════════════════════════════════════════════════════════
#  Public API
# ════════════════════════════════════════════════════════════════════

__all__ = [
    "assess_rip_channel",
    "compare_rip_pair",
    "single_channel_fallback_classify",
    "quality_warning_text",
    "quality_badge_summary",
    "ChannelQuality",
    "PairQuality",
    "ChannelStatus",
    "EventClassification",
]


# ---------------------------------------------------------------------------
# Flow-sensorpaar: mag de thermistor de apneu-sensor worden?
# ---------------------------------------------------------------------------
# De AASM schrijft de oronasale thermistor voor apneus voor, en psgscoring
# wijst die rol toe zodra het kanaal herkend wordt. Dat ging mis op montages
# waar de thermistor aanwezig is maar geen bruikbaar ademsignaal draagt: op
# een echte opname zakte het aantal apneus van 93 naar 0 en verschoof de
# uitkomst van matig CSAS (bevestigd door menselijke scoring) naar mild SAS.
#
# De beslissende eigenschap is niet of de thermistor ademband-energie heeft —
# ruis kan die ook hebben — maar of hij het met de neusdruk EENS is over
# wanneer de ademhaling wegvalt. Dat is wat de envelope-correlatie meet.
#
# LET OP bij de drempel hieronder. Gemeten op 8 opnames scheidden de klassen
# elkaar NIET: bekend-slecht liep tot +0,225, bekend-goed begon op +0,226.
# 0,40 is daarom bewust conservatief gekozen, niet afgeleid: hij ligt boven
# elk gemeten slecht paar en houdt ook enkele bruikbare paren tegen. Dat is
# de veilige kant, want een gemiste centrale apneu weegt zwaarder dan een
# milde overdetectie op de neusdruk. Met meer opnames hoort dit opnieuw
# bepaald te worden.
THERMISTOR_AGREEMENT_MIN = 0.40
# Gekalibreerd 14-08-2026 volgens de beslisregel die VOORAF in de CHANGELOG
# stond: midden in het gat tussen paren die aantoonbaar GEEN ademhaling delen
# en paren die dat wel doen. Alle waarden hieronder zijn NA de bias-correctie
# hierboven.
#
# Drie soorten negatief, van makkelijk naar streng:
#   thermistor omgekeerd in de tijd / fase-surrogaat   max 0,003  (n=50)
#   thermistor van een ANDERE opname                   max 0,006  (n=132)
# ------------------------------- gat --------------------------------
#   echte paren, n=25                                  0,024 – 0,770
#                                                      (mediaan 0,481)
#
# De eerste twee bleken te makkelijk: ze komen uit hetzelfde signaal en
# vernietigen de coherentie volledig. Het kruis-paar is het realistische
# geval — twee sensoren die niet bij dezelfde patient horen — en dat is de
# grens die telt. Midden in dat gat: (0,006 + 0,024) / 2 = 0,015.
#
# TWEE DINGEN OVER DE MARGE, want ze zijn smal.
# 1. Een van de 25 opnames heeft een thermistor die werkelijk slecht meeloopt
#    (0,024). Tussen "echt maar zwak" en "niet gerelateerd" zit hier een
#    factor vier.
# 2. De bias-correctie haalt de duurafhankelijkheid er niet volledig uit. Op
#    een opname van tien minuten scoort pure ruis nog 0,012 — onder de
#    drempel, maar met weinig speling. Op klinische opnames van uren is die
#    speling ruim; op korte fragmenten hoort dit getal met achterdocht
#    gelezen te worden.
#
# Dat de drempel weinig afkeurt IS de bevinding: de envelope-poort keurt 14
# van de 25 opnames af terwijl 24 van de 25 thermistors aantoonbaar dezelfde
# ademhaling volgen. De drempel is niet op de doorlaatverhouding afgesteld —
# dat verbood de beslisregel expliciet.
THERMISTOR_COHERENCE_MIN = 0.015
THERMISTOR_ENV_SMOOTH_S  = 10.0

# ── Alternatieve poort: één kanaal, geen vergelijking ──────────────────────
# De maat hierboven vergelijkt twee sensoren en beantwoordt daarmee een andere
# vraag dan hij lijkt te stellen. Synthetisch aangetoond op zes signalen die
# ALLEMAAL op 0,25 Hz ademen: de uitkomst loopt van -0,985 tot +1,000, puur
# naar gelang hun trage amplitudemodulatie. Of beide sensoren dezelfde
# ademhaling zien telt niet mee; een thermische en een drukopnemer moduleren
# hun amplitude nu eenmaal verschillend.
#
# Deze maat kijkt naar één kanaal en stelt de vraag die er werkelijk toe doet:
# draagt DIT signaal ademhaling? Het aandeel van het vermogen dat in de
# ademband valt. Een losgeraakte of dode sensor haalt dat niet, ongeacht wat
# de andere sensor doet.
THERMISTOR_BAND_POWER_MIN = 0.70
"""Afgeleid, niet gekozen. Gemeten op 9 onderscheiden montages (Somnomedics,
`Pressure Flow` + `Flow Th.`), mediaan over tien vensters per nacht:

    0,982  0,981  0,977  0,970   |   0,441  0,396  0,318  0,036  0,000

Een gat van 0,53 met niets erin. 0,70 ligt op het midden daarvan — de waarde
met de grootste marge naar beide klassen — en laat zich lezen als "minstens
70% van het vermogen van dit kanaal is ademhaling".

Ter vergelijking: de neusdruk haalde op dezelfde opnames 0,566 tot 0,914.
Deze drempel geldt dus UITSLUITEND voor de thermistor; op de neusdruk
toegepast zou hij bruikbare kanalen afwijzen.

n = 9. Klein. Hoort met meer opnames opnieuw bepaald te worden, net als
THERMISTOR_AGREEMENT_MIN — maar anders dan die drempel scheidt deze de
gemeten klassen wél.

**Geijkt MET aliasing.** `respiratory_band_power` decimeerde tot 11-10-2026
zonder anti-aliasfilter (`x[::q]`), dus deze negen getallen bevatten wat er
van boven 4 Hz in de noemer is gevouwen: netbrom, ECG, pulsartefact. Met
het filter aan (`thermistor_band_power_antialias`, default) kunnen beide
klassen opschuiven, vermoedelijk omhoog, en dan ligt het midden van het gat
ergens anders. De drempel blijft tot de herijking op 0,70;
`scripts/calibrate_thermistor_band_power.py` meet dezelfde montages in
beide modi en hoort te draaien op de server waar die opnames staan."""

THERMISTOR_BAND_POWER_DEAD = 0.20
"""Onder deze ademfractie draagt een thermistor GEEN ademhaling meer: een
vlakke lijn geeft 0,00, witte ruis analytisch (0,50-0,10)/(4,0-0,02) = 0,10,
drift zonder ademhaling 0,17. Dit is geen scheidingsdrempel tussen goede en
matige thermistors (die scheiding bestaat op de productiemontage niet, zie
docs/reviewvelden_hermeting_20261012.md §1) maar de vloer waaronder een
sensor ook in ADDITIEVE modus niet mag meedoen. Op 18-10-2026 bleef onder een
CPAP-masker een thermistor met 0,00 de primaire apneusensor: 165 van 166
apneus kwamen van die ene dode sensor (OAHI 21,5 tegen < 4 manueel)."""

THERMISTOR_BAND_POWER_WINDOWS = 10
"""Vensters verspreid over de nacht; de mediaan telt. Eén venster uit het
midden is niet representatief — op echte opnames scheelde dat een factor twee."""

THERMISTOR_BAND_POWER_WIN_S = 600.0

BAND_POWER_TOTAL_HZ = (0.02, 4.0)
"""Noemer: van trager dan ademhaling tot boven de hartslag. Niet tot Nyquist,
anders bepaalt hoogfrequente ruis de breuk in plaats van het signaal."""


def respiratory_band_power(x: np.ndarray, sf: float,
                           n_windows: int = THERMISTOR_BAND_POWER_WINDOWS,
                           win_s: float = THERMISTOR_BAND_POWER_WIN_S,
                           antialias: bool = True) -> dict:
    """Welk deel van het vermogen van dit kanaal valt in de ademband?

    Retourneert ``{"fraction", "peak_hz", "n_windows"}``; ``fraction`` is None
    wanneer er niets te meten valt. Eén kanaal, geen tweede sensor nodig.

    ``antialias`` — decimeer met een FIR-anti-aliasfilter in plaats van met
    ``x[::q]``. Zonder filter vouwt alles boven ~4 Hz terug in de noemer van
    de breuk: een 50 Hz-toon van 0,7x de ademamplitude maakt van 1,000 een
    0,671, bij elke bemonsteringsfrequentie. ``False`` is het gedrag van vóór
    11-10-2026, gepind op ``mesa_shhs``/``chicago_1999``; zie het profielveld
    ``thermistor_band_power_antialias`` (legacy-sleutel
    ``THERMISTOR_BAND_POWER_ANTIALIAS``, door de aanroeper gelezen).
    """
    from scipy.signal import decimate, welch

    out = {"fraction": None, "peak_hz": None, "n_windows": 0}
    x = np.asarray(x, dtype=float).squeeze()
    if x.ndim != 1 or sf <= 0 or x.size < int(sf * win_s):
        return out

    q = max(1, int(sf // 8))              # ~8 Hz volstaat en is veel sneller
    if q > 1 and antialias:
        # ftype="fir" met zero_phase, zoals _decimated_hilbert_envelope: geen
        # faseverschuiving, en de polyfase-implementatie blijft op een hele
        # nacht snel. Het filter snijdt bij ~0,8x de nieuwe Nyquist (3,2 Hz),
        # ruim boven de ademband en onder de rand van de noemer.
        d = decimate(x, q, ftype="fir", zero_phase=True)
    else:
        d = x[::q]
    sfd = sf / q
    n = int(win_s * sfd)
    if d.size < n:
        return out

    starts = np.unique(np.linspace(0, d.size - n, n_windows).astype(int))
    fracs, peaks = [], []
    for s in starts:
        seg = d[s:s + n]
        # Relatieve toets, niet ``== 0``: filtfilt/welch op een constante geeft
        # numerieke ruis van orde 1e-15, en een exacte nulvergelijking laat die
        # door. Zo kreeg een volledig plat kanaal een berekende correlatie over
        # ruis toebedeeld in plaats van te worden afgewezen.
        if np.std(seg) <= 1e-9 * max(1.0, float(np.max(np.abs(seg)))):
            fracs.append(0.0)
            continue
        f, p = welch(seg - seg.mean(), fs=sfd, nperseg=min(2048, n))
        band = (f >= BREATH_FREQ_LOW) & (f <= BREATH_FREQ_HIGH)
        total = (f >= BAND_POWER_TOTAL_HZ[0]) & (f <= BAND_POWER_TOTAL_HZ[1])
        tot = float(p[total].sum())
        if tot <= 0 or not band.any():
            fracs.append(0.0)
            continue
        fracs.append(float(p[band].sum() / tot))
        peaks.append(float(f[band][int(np.argmax(p[band]))]))

    if not fracs:
        return out
    out["fraction"] = round(float(np.median(fracs)), 3)
    out["peak_hz"] = round(float(np.median(peaks)), 3) if peaks else None
    out["n_windows"] = len(fracs)
    return out


def _breath_envelope(x: np.ndarray, sf: float,
                     smooth_s: float = THERMISTOR_ENV_SMOOTH_S) -> np.ndarray:
    """Gladgestreken ademband-amplitude: 'hoeveel wordt er nu geademd'."""
    from scipy.signal import butter, filtfilt
    x = np.asarray(x, dtype=float).squeeze()
    if x.ndim != 1 or x.size < int(sf * 60):
        return np.empty(0)
    x = x - np.median(x)
    nyq = sf / 2.0
    hi = min(BREATH_FREQ_HIGH / nyq, 0.99)
    lo = BREATH_FREQ_LOW / nyq
    if not (0 < lo < hi < 1):
        return np.empty(0)
    b, a = butter(2, [lo, hi], btype="band")
    y = np.abs(filtfilt(b, a, x))
    n = max(1, int(smooth_s * sf))
    return np.convolve(y, np.ones(n) / n, mode="same")


def assess_breath_coherence(
    pressure: "np.ndarray", sf_pressure: float,
    thermistor: "np.ndarray", sf_thermistor: float,
    min_coherence: float | None = None,
) -> dict:
    """Zien beide sensoren DEZELFDE ademteugen? Een timingvraag.

    `assess_flow_sensor_agreement` correleert de amplitude-ENVELOPPES. Dat is
    de verkeerde grootheid: een thermistor is een thermische sensor met
    verzadigend bereik en neusdruk schaalt vóór linearisatie ongeveer als het
    kwadraat van de flow. Hun amplitudedynamiek verschilt dus legitiem, ook
    wanneer beide dezelfde ademhaling trouw volgen — en een thermistor met
    correcte timing maar samengedrukt bereik zakt voor een toets die hij
    hoort te halen.

    Deze toets meet in plaats daarvan de magnitude-squared coherentie over de
    ademband (0,10–0,50 Hz), gewogen met het vermogen van de neusdruk.
    Coherentie is invariant voor een constante amplitudeverhouding tussen de
    kanalen — precies de storende factor hierboven — maar blijft gevoelig voor
    de vraag of beide een consistente fase-relatie op de ademfrequentie delen.
    Schaalvrij, om dezelfde reden als de gerepareerde effortpoort.

    Retourneert ``{"coherence", "usable", "reason"}``.
    """
    out = {"coherence": None, "usable": False, "reason": ""}
    if min_coherence is None:
        min_coherence = THERMISTOR_COHERENCE_MIN
    if pressure is None or thermistor is None:
        out["reason"] = "een van beide kanalen ontbreekt"
        return out
    if abs(sf_pressure - sf_thermistor) > 1e-6:
        out["reason"] = (f"verschillende samplefrequenties "
                         f"({sf_pressure:g} vs {sf_thermistor:g} Hz)")
        return out

    a = np.asarray(pressure, dtype=float).squeeze()
    b = np.asarray(thermistor, dtype=float).squeeze()
    n = min(a.size, b.size)
    if n < int(sf_pressure * 300):
        out["reason"] = "signaal te kort voor een betrouwbare coherentie"
        return out
    a, b = a[:n], b[:n]
    ok = np.isfinite(a) & np.isfinite(b)
    if ok.sum() < int(sf_pressure * 300):
        out["reason"] = "te weinig eindige monsters"
        return out
    a, b = a[ok], b[ok]
    if float(np.std(a)) == 0 or float(np.std(b)) == 0:
        out["reason"] = "kanaal zonder variatie"
        return out

    try:
        from scipy.signal import coherence as _coh
        from scipy.signal import welch as _welch
        nper = int(min(120 * sf_pressure, a.size // 8))
        f, cxy = _coh(a, b, fs=sf_pressure, nperseg=nper)
        _fp, pxx = _welch(a, fs=sf_pressure, nperseg=nper)
    except Exception as e:
        out["reason"] = f"coherentie niet berekenbaar: {e}"
        return out

    # BIAS-CORRECTIE. Magnitude-squared coherentie is omhoog vertekend bij
    # weinig middelingsvensters: voor K onafhankelijke segmenten ligt de
    # verwachting onder de nulhypothese op ~1/K, niet op nul. Zonder correctie
    # hangt de drempel dus aan de OPNAMEDUUR — een opname van 10 minuten geeft
    # acht segmenten en daarmee een ruisvloer van ~0,04, terwijl een nacht van
    # acht uur er honderden geeft en op ~0,008 uitkomt.
    #
    # Dat is precies dezelfde fout als de poorten die deze module elders
    # repareert: een drempel op een grootheid die van iets anders afhangt dan
    # wat hij beweert te meten. Gemeten op de testmontage met een thermistor
    # van pure ruis gaf de ongecorrigeerde vorm 0,037 en liet die ruis door.
    K = max(1, int(2 * a.size / nper) - 1)     # Welch, 50 % overlap
    nul = 1.0 / K
    cxy = np.clip((cxy - nul) / (1.0 - nul), 0.0, 1.0)
    out["n_segments"] = K

    band = (f >= BREATH_FREQ_LOW) & (f <= BREATH_FREQ_HIGH)
    if not np.any(band):
        out["reason"] = "ademband valt buiten de frequentie-as"
        return out
    # Wegen met het neusdrukvermogen: coherentie op een frequentie waar
    # nauwelijks ademhaling zit, zegt niets over deze opname.
    w = pxx[band]
    w = w / w.sum() if w.sum() > 0 else np.ones(w.size) / w.size
    val = float(np.sum(cxy[band] * w))

    out["coherence"] = round(val, 3)
    out["usable"] = bool(val >= min_coherence)
    out["reason"] = (f"coherentie {val:.3f} "
                     f"{'>=' if out['usable'] else '<'} {min_coherence}")
    return out


def assess_flow_sensor_agreement(
    pressure: np.ndarray, sf_pressure: float,
    thermistor: np.ndarray, sf_thermistor: float,
    min_agreement: float | None = None,
) -> dict:
    """Is de thermistor bruikbaar als apneu-sensor naast deze neusdruk?

    Retourneert ``{"agreement", "usable", "reason"}``. ``usable=False``
    betekent: val terug op de neusdruk voor apneus, en zeg dat erbij.
    """
    # De drempel wordt HIER opgezocht, niet als default-argument: een default
    # wordt bij functiedefinitie geevalueerd, waardoor de constante achteraf
    # overschrijven geen effect heeft. Dat maakte een meting stil ongeldig —
    # de poort bleef aan terwijl hij uit leek te staan, en beide armen van de
    # vergelijking draaiden op hetzelfde kanaal.
    if min_agreement is None:
        min_agreement = THERMISTOR_AGREEMENT_MIN
    out = {"agreement": None, "usable": False, "reason": ""}
    if pressure is None or thermistor is None:
        out["reason"] = "een van beide kanalen ontbreekt"
        return out
    if abs(sf_pressure - sf_thermistor) > 1e-6:
        out["reason"] = (f"verschillende samplefrequenties "
                         f"({sf_pressure:g} vs {sf_thermistor:g} Hz)")
        return out

    # Vlakke kanalen eruit VOOR de envelope. De bewaking hieronder testte
    # `np.std(envelope) == 0`, maar `filtfilt` op een constante geeft
    # numerieke ruis, en op een kanaal met eenheden-dither (+-1 LSB) is de std
    # sowieso niet nul. Dan werd er een correlatie over ruis berekend en als
    # "de thermistor volgt de ademhaling niet" gerapporteerd -- een uitspraak
    # over de ademhaling, over een kanaal dat niets meet. Op `artefacten.edf`
    # gaf dat agreement 0,026; dat het onder de drempel viel was toeval.
    #
    # De toets is een numerieke-ruisvloertoets, geen fysiologische: een kanaal
    # waarvan de variatie op de resolutie van zijn eigen waarden ligt, draagt
    # geen signaal. Schaalvrij, dus onafhankelijk van de EDF-eenheid -- zie de
    # RIP-poort, waar een absolute drempel in feite de eenhedendeclaratie mat.
    for _naam, _x in (("neusdruk", pressure), ("thermistor", thermistor)):
        _x = np.asarray(_x, dtype=float)
        if _x.size == 0:
            out["reason"] = f"{_naam}: leeg kanaal"
            return out
        _sd = float(np.std(_x))
        _mx = float(np.max(np.abs(_x))) if _x.size else 0.0
        if _sd <= max(1e-9 * _mx, 0.0) or _sd == 0.0:
            out["reason"] = (
                f"{_naam}: kanaal is vlak (std {_sd:.3g} op amplitude "
                f"{_mx:.3g}); geen signaal om te vergelijken")
            return out

    ep = _breath_envelope(pressure, sf_pressure)
    et = _breath_envelope(thermistor, sf_thermistor)
    if ep.size == 0 or et.size == 0:
        out["reason"] = "signaal te kort voor een envelope"
        return out

    n = min(ep.size, et.size)
    step = max(1, int(sf_pressure))          # 1 Hz volstaat en is stabieler
    a, b = ep[:n:step], et[:n:step]
    if a.size < 30 or float(np.std(a)) == 0 or float(np.std(b)) == 0:
        out["reason"] = "envelope zonder variatie"
        return out

    corr = float(np.corrcoef(a, b)[0, 1])
    if not np.isfinite(corr):
        out["reason"] = "correlatie niet berekenbaar"
        return out

    out["agreement"] = round(corr, 3)
    if corr >= min_agreement:
        out["usable"] = True
        out["reason"] = (f"envelope-overeenstemming {corr:.2f} "
                         f">= {min_agreement:.2f}")
    else:
        out["reason"] = (f"envelope-overeenstemming {corr:.2f} "
                         f"< {min_agreement:.2f}: de thermistor volgt de "
                         f"ademhaling niet zoals de neusdruk")
    return out


def assess_thermistor_band_power(thermistor: np.ndarray, sf_thermistor: float,
                                 min_fraction: float | None = None,
                                 antialias: bool = True) -> dict:
    """Draagt DIT kanaal ademhaling? Eén sensor, geen vergelijking.

    ``antialias`` gaat door naar :func:`respiratory_band_power`; de aanroeper
    leest hem uit ``THERMISTOR_BAND_POWER_ANTIALIAS`` van het profiel.

    Dezelfde vraag als ``assess_flow_sensor_agreement`` — is de thermistor
    bruikbaar als apneu-sensor — maar zonder de neusdruk als maatstaf te
    nemen. Dat verschil is niet cosmetisch. De overeenstemmingsmaat keurde op
    negen montages acht thermistors af, waaronder drie die 98% van hun
    vermogen in de ademband hebben en hun ademfrequentie tot op 0,002 Hz met
    de neusdruk delen. Twee fysisch verschillende opnemers hoeven hun
    amplitude niet gelijk te moduleren; dat ze dat niet doen zegt niets over
    de vraag of de thermistor werkt.

    Retourneert dezelfde sleutels als ``assess_flow_sensor_agreement``, zodat
    het rapport en de meta-blokken niet hoeven te weten welke poort er draaide.
    ``agreement`` blijft None: dit is geen overeenstemmingsmaat, en er een
    getal in schrijven dat op een andere schaal leeft zou het rapport laten
    liegen. ``band_power`` draagt de eigenlijke waarde.
    """
    if min_fraction is None:
        min_fraction = THERMISTOR_BAND_POWER_MIN
    out = {"agreement": None, "band_power": None, "peak_hz": None,
           "usable": False, "reason": "", "gate": "respiratory_band"}
    if thermistor is None:
        out["reason"] = "thermistorkanaal ontbreekt"
        return out
    if not sf_thermistor or sf_thermistor <= 0:
        out["reason"] = "geen bruikbare samplefrequentie"
        return out

    m = respiratory_band_power(thermistor, sf_thermistor, antialias=antialias)
    if m["fraction"] is None:
        out["reason"] = "signaal te kort voor een spectrum"
        return out

    out["band_power"] = m["fraction"]
    out["peak_hz"] = m["peak_hz"]
    if m["fraction"] >= min_fraction:
        out["usable"] = True
        out["reason"] = (f"ademband-vermogen {m['fraction']:.2f} "
                         f">= {min_fraction:.2f}")
        if m["peak_hz"]:
            out["reason"] += f" (piek {m['peak_hz'] * 60:.0f}/min)"
    else:
        out["reason"] = (f"ademband-vermogen {m['fraction']:.2f} "
                         f"< {min_fraction:.2f}: dit kanaal draagt "
                         f"overwegend geen ademhaling")
    return out
