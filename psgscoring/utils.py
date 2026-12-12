"""
psgscoring.utils
================
Pure-Python helpers used across all other submodules.

Dependencies: numpy, psgscoring.constants
No imports from other psgscoring modules.
"""

from __future__ import annotations

import re
import hashlib
import json
import logging
from pathlib import Path
from typing import Any

import numpy as np
from .constants import CHANNEL_PATTERNS, EPOCH_LEN_S

logger = logging.getLogger("psgscoring.utils")


# ---------------------------------------------------------------------------
# Numeric helpers
# ---------------------------------------------------------------------------

def safe_r(val, dec: int = 1):
    """Round *val* to *dec* decimal places; return None for None/NaN."""
    try:
        if val is None or (isinstance(val, float) and np.isnan(val)):
            return None
        return round(float(val), dec)
    except Exception:
        return None


def fmt_time(seconds: float) -> str:
    """Format seconds as HH:MM:SS string."""
    if seconds is None:
        return "--:--:--"
    s = int(seconds)
    return f"{s // 3600:02d}:{(s % 3600) // 60:02d}:{s % 60:02d}"


def epoch_bounds(ep_i: int, sf: float, n: int) -> tuple[int, int]:
    """Sample-grenzen ``[start, einde)`` van epoch ``ep_i`` in een signaal van
    ``n`` samples op ``sf`` Hz.

    Zes maskerbouwers rekenden ``spe = int(sf * 30)`` en vermenigvuldigden die
    met de epochindex. Bij 255,74 Hz is dat 7672 waar een epoch 7672,2 samples
    duurt: de fout loopt lineair op, twintig samples per honderd epochs. Bij
    0,25 Hz (een houdingskanaal) is int(7,5) = 7 en zit de drift na vijftien
    epochs op een volle epoch. Hier wordt per epoch afgerond, zodat de grens
    de tijd volgt in plaats van een afgekapt aantal samples. Waar ``sf * 30``
    geheel is, is dit byte-identiek aan de oude regel.
    """
    s = int(round(ep_i * EPOCH_LEN_S * sf))
    e = int(round((ep_i + 1) * EPOCH_LEN_S * sf))
    return min(s, n), min(e, n)


# ---------------------------------------------------------------------------
# Eenheden
# ---------------------------------------------------------------------------

def to_microvolts(x, unit: str = "auto", label: str = "signaal") -> np.ndarray:
    """Breng een EEG/EMG-signaal naar microvolt.

    ``unit`` is 'V', 'mV', 'uV' of 'auto'. De heuristiek achter 'auto' komt
    uit ``plm._detect_lm_channel`` (de enige plaats die een mV-trap had;
    ``arousal.py`` deed drie keer alleen ``max|x| < 0.01 -> x * 1e6``):

      max|x - gemiddelde| < 0,01   -> volt       (x1e6)
      max|x - gemiddelde| < 10     -> millivolt  (x1e3, met waarschuwing)
      anders                       -> al microvolt

    De amplitude wordt gemeten NA het aftrekken van de gelijkspanning. Een
    gelijkspanning-gekoppelde opname met een offset van 145 mV (de BDF-casus
    van 2026-08) las anders als "mV" en kreeg x1e3 waar x1e6 hoorde: het EEG
    van 50 uV werd 0,05 uV. De offset zelf blijft in het signaal staan; de
    aanroepers filteren hem er zelf uit. Op uV- en V-invoer zonder offset is
    dit byte-identiek aan de oude regel.

    Een signaal dat de hele nacht onder de 10 uV blijft, bestaat klinisch
    niet (artefacten, K-complexen); een synthetisch signaal dat zo stil is,
    leest als millivolt. Geef dan ``unit`` expliciet mee.
    """
    data = np.asarray(x, dtype=float).copy()
    if unit == "V":
        return data * 1e6
    if unit == "mV":
        return data * 1e3
    if unit == "uV":
        return data
    if unit != "auto":
        raise ValueError(
            f"Unknown unit={unit!r}; expected 'V', 'mV', 'uV', or 'auto'")
    if not data.size:
        return data
    max_abs = float(np.max(np.abs(data - np.mean(data))))
    if max_abs < 1e-12:
        # Dood of kortgesloten kanaal: laten staan.
        return data
    if max_abs < 0.01:
        logger.info("%s: amplitude %.2e leest als volt; x1e6 naar uV",
                    label, max_abs)
        return data * 1e6
    if max_abs < 10:
        logger.warning(
            "%s: amplitude max=%.3f leest als mV; x1000 naar uV. Geef de "
            "eenheid expliciet mee om deze waarschuwing te onderdrukken.",
            label, max_abs)
        return data * 1e3
    return data


def repair_nonfinite(data, max_fraction: float = 0.5):
    """Niet-eindige samples (NaN, inf) lineair overbruggen.

    Geeft ``(reeks, n_niet_eindig, hersteld)``. ``filtfilt`` maakt van een
    enkele NaN een volledig NaN-signaal, waarna elke drempel "niet gehaald"
    leest en de uitkomst een nette nul is: AHI 0,0 "normal", PLMI 0,0
    "normal", ``success=True``. Een handvol samples overbruggen verandert aan
    een schoon signaal niets; boven ``max_fraction`` is er geen signaal om te
    overbruggen en komt de reeks ONGEWIJZIGD terug met ``hersteld=False`` --
    de aanroeper hoort dan luid te falen.
    """
    if data is None:
        return data, 0, True
    x = np.asarray(data, dtype=float)
    bad = ~np.isfinite(x)
    n_bad = int(bad.sum())
    if n_bad == 0:
        return data, 0, True
    if x.size == 0 or n_bad / x.size > max_fraction:
        return data, n_bad, False
    idx = np.arange(x.size)
    uit = x.copy()
    uit[bad] = np.interp(idx[bad], idx[~bad], x[~bad])
    return uit, n_bad, True


#: Een aaneengesloten niet-eindig stuk vanaf deze duur is een SIGNAALGAT en
#: geen handvol kapotte samples. Overbruggen maakt er een vlakke lijn van, en
#: een vlakke lijn van 10 s is een apneu (verificatie 12-12-2026: 30 gaten
#: van 20 s gaven 30 apneus, AHI 20,0 op normale ademhaling). De epochs die
#: zo'n gat raken worden daarom als artefact uitgesloten.
NONFINITE_GAP_MIN_S = 3.0


def nonfinite_gap_epochs(data, sf, min_run_s: float = NONFINITE_GAP_MIN_S,
                         epoch_len_s: float = EPOCH_LEN_S):
    """``(epochs, langste_run_s)`` voor niet-eindige stukken van ≥ ``min_run_s``."""
    if data is None or not sf:
        return set(), 0.0
    bad = ~np.isfinite(np.asarray(data, dtype=float))
    if not bad.any():
        return set(), 0.0
    d = np.diff(np.concatenate(([0], bad.astype(np.int8), [0])))
    starts, ends = np.flatnonzero(d == 1), np.flatnonzero(d == -1)
    epochs: set = set()
    langste = 0.0
    for a, b in zip(starts, ends):
        duur = (b - a) / float(sf)
        langste = max(langste, duur)
        if duur >= min_run_s:
            e0 = int((a / float(sf)) // epoch_len_s)
            e1 = int(((b - 1) / float(sf)) // epoch_len_s)
            epochs.update(range(e0, e1 + 1))
    return epochs, round(langste, 2)


# ---------------------------------------------------------------------------
# Modelidentiteit
# ---------------------------------------------------------------------------

#: Eén manifest voor de vijf gebundelde modellen: bestand, sha256,
#: feature-namen, trainingsbron en bevriesdatum. ``arousal_unet.available``
#: had als enige een checksumwacht; de twee LightGBM-boosters laadden elk
#: bestand met de juiste naam, en de samenvatting zei nergens welk model er
#: gedraaid had.
MODELS_MANIFEST_PATH = Path(__file__).parent / "data" / "models.json"
_MODELS_MANIFEST: dict | None = None


def models_manifest() -> dict:
    """Het manifest, één keer gelezen."""
    global _MODELS_MANIFEST
    if _MODELS_MANIFEST is None:
        _MODELS_MANIFEST = json.loads(MODELS_MANIFEST_PATH.read_text(encoding="utf-8"))
    return _MODELS_MANIFEST


def file_sha256(path) -> str:
    h = hashlib.sha256()
    with Path(path).open("rb") as fh:
        for blok in iter(lambda: fh.read(1 << 20), b""):
            h.update(blok)
    return h.hexdigest()


def check_model_file(key: str, path) -> dict:
    """Identiteit van het modelbestand op ``path`` tegen manifestitem ``key``.

    Geeft ``{"file", "sha256", "manifest"}`` terug. ``manifest`` is True als
    het bestand heet zoals het manifest zegt én de checksum klopt. Heet het
    anders (een eigen model via een env-pad), dan wordt het niet geweigerd
    maar wel benoemd: ``manifest`` False, met de echte sha. Heet het WEL zo
    en wijkt de checksum af, dan is dat een stil ander gewicht onder een
    bekende naam -- en dat is precies wat de wacht moet tegenhouden.
    """
    p = Path(path)
    sha = file_sha256(p)
    item = models_manifest().get(key) or {}
    if p.name != item.get("file"):
        return {"file": p.name, "sha256": sha, "manifest": False}
    if sha != item.get("sha256"):
        raise ValueError(
            f"{p.name}: sha256 {sha[:12]}… wijkt af van het manifest "
            f"({str(item.get('sha256'))[:12]}…); een ander gewicht onder een "
            f"bekende naam wordt niet geladen")
    return {"file": p.name, "sha256": sha, "manifest": True}


# ---------------------------------------------------------------------------
# Hypnogram helpers
# ---------------------------------------------------------------------------

_HYPNO_MAP = {"W": 0, "N1": 1, "N2": 2, "N3": 3, "R": 4}


def hypno_to_numeric(hypno: list) -> np.ndarray:
    """Convert a hypnogram to a numeric array (W=0, N1..N3=1..3, R=4, else -1).

    Tekstlabels via de tabel; een hypnogram dat al numeriek is (0-4) gaat
    ongewijzigd door. Tot 10-11-2026 werd elk numeriek label -1, zodat
    `build_sleep_mask` op een numeriek hypnogram geen enkele slaapsample gaf.
    """
    def _een(s):
        if isinstance(s, str):
            return _HYPNO_MAP.get(s, -1)
        if isinstance(s, (int, np.integer)) and not isinstance(s, bool) and 0 <= s <= 4:
            return int(s)
        return -1
    return np.array([_een(s) for s in hypno])


def is_nrem(stage) -> bool:
    """Controleer of een slaapstadium NREM is (N1, N2 of N3)."""
    return stage in (1, 2, 3, "N1", "N2", "N3")


def is_rem(stage) -> bool:
    """Controleer of een slaapstadium REM is."""
    return stage in (4, "R")


def is_sleep(stage) -> bool:
    """Slaap = N1, N2, N3 of R (of 1-4). Al het andere is geen slaap.

    De definitie per label; `hypno_to_numeric` (voor de samplemaskers) kent
    dezelfde labels. Tot 10-11-2026 stond hier
    `not in (0, -1, "W")`, waardoor "ART", "?" en None als slaap telden, naast
    `indices.SLEEP_STAGES` (alleen tekstlabels) en de ongelijk-aan-W-toets in de respiratoire
    samenvatting, de PLM-stap en de houdingsanalyse (numeriek waak = 0 telde
    daar als slaap). Op de vijf labels die YASA levert geven alle varianten
    hetzelfde; ze liepen uiteen op elk ander label.
    """
    return is_nrem(stage) or is_rem(stage)


# ---------------------------------------------------------------------------
# Sleep / artifact mask
# ---------------------------------------------------------------------------

def build_sleep_mask(
    hypno: list,
    sf: float,
    total_samples: int,
    artifact_epochs: list | None = None,
) -> np.ndarray:
    """
    Build a sample-level boolean mask: True = valid sleep.

    Excludes Wake (stage 0) and artifact epochs supplied by YASA's artifact
    detector.

    Parameters
    ----------
    hypno           : string hypnogram list
    sf              : sample rate of the target signal
    total_samples   : length of the target signal
    artifact_epochs : list of epoch indices containing artefacts
    """
    hypno_num   = hypno_to_numeric(hypno)
    artifact_set = set(artifact_epochs or [])
    mask = np.zeros(total_samples, dtype=bool)
    for ep_i, stage in enumerate(hypno_num):
        s, e = epoch_bounds(ep_i, sf, total_samples)
        if stage > 0 and ep_i not in artifact_set:
            mask[s:e] = True
    return mask


# ---------------------------------------------------------------------------
# Channel detection
# ---------------------------------------------------------------------------

# Rol -> rollen waarvan hij het kanaal niet mag overnemen. Zie de toelichting
# in detect_channels(); beide gevallen komen van een patroon van twee tekens.
# Bewust géén algemene regel "een kanaal hoort bij één rol": "flow" en
# "flow_thermistor" wijzen op een montage met één flowkanaal terecht naar
# hetzelfde kanaal.
_ROLE_MAY_NOT_TAKE: dict[str, tuple[str, ...]] = {
    "pulse": ("flow_pressure", "flow_thermistor", "flow"),
    # "emg" draagt een kaal "emg", substring van "EMG Tib L"/"EMG La": op een
    # montage zonder kin-EMG kreeg de rol anders het beenkanaal, en
    # emg_var_ratio zou dan op beenbewegingen draaien in plaats van op de
    # kin. Dat is geen ontbrekend EMG maar een fout EMG -- niet herkenbaar
    # als fout in de output.
    "leg":   ("leg_l", "leg_r"),
    "emg":   ("leg_l", "leg_r", "leg"),
    "eeg":   ("flow_pressure", "flow_thermistor", "flow", "thorax", "abdomen",
              "spo2", "pulse", "ecg", "position", "snore", "leg_l", "leg_r",
              "leg", "emg"),
}


def _channel_patterns() -> dict[str, list[str]]:
    """CHANNEL_PATTERNS, optioneel uitgebreid met dataset-specifieke namen.

    Aanleiding: de MESA/NSRR-documentatie vermeldt dat het Sleep Reading
    Center in de eerste maanden vaststelde dat de thermistor onbetrouwbaar
    was en overstapte op een ThermiSense-unit. De oude configuratie draagt
    een kanaal ``Therm``, de nieuwe een kanaal ``Aux_AC``. Geen enkel
    patroon in ``flow_thermistor`` matcht ``Aux_AC``, dus op die opnames
    blijft de rol leeg en reduceert elk duaal profiel stilzwijgend tot zijn
    één-sensor-ouder. Een gemeten thermistor-passage van 45% op MESA kan
    daardoor evengoed een kanaalnaam als een sensoreigenschap zijn.

    ``Aux_AC`` is echter een generieke hulpkanaalnaam: bij een andere
    fabrikant kan er van alles op staan. De uitbreiding staat daarom UIT
    tenzij expliciet gevraagd, volgens dezelfde conventie als
    ``PSGSCORING_BASELINE_MODE``::

        PSGSCORING_NSRR_AUX_AC=1

    Ook aan blijft de bestaande thermistorpoort beslissen of het kanaal als
    apneu-sensor toelaatbaar is; deze vlag maakt het kanaal alleen
    zichtbaar. Default uit betekent: elk bestaand profiel is byte-identiek.
    """
    import os
    if os.environ.get("PSGSCORING_NSRR_AUX_AC", "").strip().lower() not in (
            "1", "true", "yes", "on"):
        return CHANNEL_PATTERNS
    patterns = {k: list(v) for k, v in CHANNEL_PATTERNS.items()}
    # Achteraan: elke specifieke thermistornaam wint hiervan.
    patterns["flow_thermistor"].append("aux_ac")
    return patterns


# Korte kin-EMG-tokens die als deelwoord in andere kanaalnamen zitten
# ("Movement", "Statement", "Skin Temp", "Akin"). Ze tellen alleen aan het
# begin van een woord; "submental" blijft een kin-EMG. Codelezing 11-12-2026 (D12).
_WORD_START_TOKENS = {"emg": ("kin", "ment")}
# Voorvoegsels waarna het token wél een kin-EMG is: "Submental",
# "Sousmental", "Onderkin", "Unterkinn", "Linkerkin", "LKin", "RMent".
_WORD_START_PREFIXES = ("sub", "sous", "supra", "inter", "onder", "unter",
                        "boven", "linker", "rechter", "l", "r")


def _only_prefixes(voor: str) -> bool:
    """Bestaat `voor` volledig uit toegestane voorvoegsels ("l" + "sub")?"""
    if not voor:
        return True
    return any(voor.startswith(pre) and _only_prefixes(voor[len(pre):])
               for pre in _WORD_START_PREFIXES)


def _token_matches(pat: str, name_lc: str, role: str) -> bool:
    """Substring-match, behalve voor de korte tokens in `_WORD_START_TOKENS`."""
    if pat not in _WORD_START_TOKENS.get(role, ()):
        return pat in name_lc
    for m in re.finditer(re.escape(pat), name_lc):
        i = m.start()
        j = i
        while j > 0 and name_lc[j - 1].isalpha():
            j -= 1
        if _only_prefixes(name_lc[j:i]):     # leeg = begin van een woord
            return True
    return False


def detect_channels(ch_names: list[str]) -> dict[str, str]:
    """
    Pattern-match EDF channel names to functional roles.

    Returns a dict mapping role -> original channel name for the first match
    found per role.  Matching is case-insensitive substring search.
    """
    ch_lower = {ch.lower(): ch for ch in ch_names}
    found: dict[str, str] = {}
    patterns_by_role = _channel_patterns()
    for ch_type, patterns in patterns_by_role.items():
        # Twee rollen dragen een patroon dat te kort is om alleen te staan, en
        # allebei zijn ze een kanaal gaan opeisen dat al een andere betekenis
        # had. De rollen die ze mogen inpikken staan vóór hen in
        # CHANNEL_PATTERNS en zijn hier dus al ingevuld — die volgorde is
        # semantiek, geen cosmetica.
        #
        # "pulse" draagt "pr", substring van "Pres" en "Pressure Flow": op een
        # montage zonder eigen hartslagkanaal kreeg de rol de neusdruk, waarna
        # analyze_heart_rate een flowsignaal als bpm behandelde en er een
        # "minimale hartfrequentie" uitrolde die op de filterondergrens lag.
        #
        # "eeg" draagt "o2", substring van "SpO2" en "SaO2": op een montage
        # zonder EEG-kanaal kreeg de rol de saturatie. _pick_eeg() leest die rol
        # rechtstreeks, dus de arousal-detectie zou op de SpO2-curve draaien.
        # Geblokkeerd valt _pick_eeg terug op zijn eigen, striktere lijst
        # (EEG/C3/C4/F3/F4/CZ, zonder O1/O2) of op niets — allebei beter dan
        # een saturatiecurve die als EEG wordt gelezen.
        blocked = {
            found[r] for r in _ROLE_MAY_NOT_TAKE.get(ch_type, ()) if found.get(r)
        }
        for pat in patterns:
            match = next(
                (orig for lc, orig in ch_lower.items()
                 if _token_matches(pat, lc, ch_type) and orig not in blocked),
                None,
            )
            if match:
                found[ch_type] = match
                break

    # Eén kanaal kan niet allebei de benen zijn. Matching is substring-based en
    # per rol first-match-wins, dus een patroon dat op beide rollen past (of een
    # kanaalnaam die beide patronen bevat) wijst hetzelfde kanaal twee keer toe
    # en verdubbelt de PLM-telling. Liever één been dan twee keer hetzelfde.
    if found.get("leg_l") and found.get("leg_l") == found.get("leg_r"):
        taken = found["leg_l"]
        alt = next(
            (orig for lc, orig in ch_lower.items()
             if orig != taken and any(p in lc for p in CHANNEL_PATTERNS["leg_r"])),
            None,
        )
        if alt:
            found["leg_r"] = alt
        else:
            found.pop("leg_r")

    return found


class ChannelMap(dict):
    """Rol -> kanaalnaam, plus wat er van de handmatige keuzes is genegeerd.

    Voor elke consument een gewone dict (``isinstance(m, dict)``, JSON-
    serialiseerbaar). ``ignored`` draagt de overrides die niet in het bestand
    voorkwamen, zodat de pijplijn ze in ``meta["channel_overrides_ignored"]``
    kan zetten in plaats van ze stil te laten verdwijnen.
    """

    def __init__(self, *args: Any, **kwargs: Any) -> None:
        super().__init__(*args, **kwargs)
        self.ignored: list[dict[str, Any]] = []


def channel_map_from_user(
    user_map: dict | None,
    ch_names: list[str],
) -> ChannelMap:
    """
    Merge auto-detected channel map with optional manual overrides.

    Manual overrides take precedence. Een override naar een kanaal dat niet
    in het bestand staat (typefout, andere montage dan gedacht) verdween tot
    11-10-2026 stil: de analyse draaide dan op het automatisch gekozen kanaal
    alsof de gebruiker dat zo had gewild, en aan de map was niets te zien.
    Nu wordt dat op WARNING gemeld en op de teruggegeven map geregistreerd
    (``.ignored``: rol, gevraagd kanaal, terugval, reden). ``None`` of ""
    betekent "geen keuze" en telt niet als fout.
    """
    auto   = detect_channels(ch_names)
    merged = ChannelMap(auto)
    for k, v in (user_map or {}).items():
        if not v:
            continue
        if v in ch_names:
            merged[k] = v
            continue
        fallback = auto.get(k)
        merged.ignored.append({
            "role": k, "channel": v, "fallback": fallback,
            "reason": "kanaal staat niet in het bestand",
        })
        logger.warning(
            "[channels] override %s=%r genegeerd: kanaal staat niet in het "
            "bestand; %s", k, v,
            f"terugval op {fallback!r}" if fallback else "rol blijft leeg")
    return merged
