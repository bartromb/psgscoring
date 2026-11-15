"""Sensoruitval op een flowkanaal telt niet als een reeks apneus (14-11-2026).

Aanleiding: bij de herrekening van 03-11 lag op 9 klinische nachten de thermistor meer dan 20 % van de
opname vlak terwijl de thermistorpoort hem goedkeurde. De vereniging van thermistor- en drukapneus telde
op die vlakke stukken honderden apneus van 10 s (een nacht: 4 -> 492 apneus bij een ODI van 4).

Een echte apneu maakt het kanaal ook vlak. Het onderscheid is de DUUR: een apneu duurt hoogstens
`apnea.max_duration_s` (90 s), een losse sensor minuten. Veld `flow_dropout_min_s` (default `None` = uit):
een stuk dat langer dan die duur vlak ligt, is uitval en doet niet mee aan de eventdetectie op dat kanaal.
"Vlak" is schaalvrij en dezelfde maat als de kanaalkwaliteit (std in 2 s onder FLAT_REL_STD x de robuuste
schaal van het kanaal zelf).
"""
import numpy as np
import pytest

from psgscoring.constants import SCORING_PROFILES
from psgscoring.profiles import PROFILES, PostProcessingRules
from psgscoring.respiratory import _sensor_dropout_mask, detect_respiratory_events

SF = 32.0


def _adem(duur_s, seed=1, schaal=1.0):
    n = int(duur_s * SF)
    t = np.arange(n) / SF
    rng = np.random.default_rng(seed)
    return schaal * (np.sin(2 * np.pi * 0.25 * t) + 0.02 * rng.normal(0, 1, n)), t


def _vlak(x, t, van, tot, ruis=1e-4, seed=7, schaal=1.0):
    """Een losse sensor: bijna nul met een beetje ruis (geen exacte nul, geen bevroren waarde)."""
    m = (t >= van) & (t < tot)
    x[m] = schaal * ruis * np.random.default_rng(seed).normal(0, 1, int(m.sum()))
    return x


# ── het masker zelf ──────────────────────────────────────────────────────────────
def test_vijf_minuten_vlak_is_uitval():
    x, t = _adem(1200)
    x = _vlak(x, t, 400, 700)
    masker, stukken = _sensor_dropout_mask(x, SF, min_s=120.0)
    assert len(stukken) == 1
    begin, duur = stukken[0]
    assert abs(begin - 400) < 3 and abs(duur - 300) < 6
    assert masker[(t > 405) & (t < 695)].all()
    assert not masker[t < 395].any()


def test_een_apneu_van_veertig_seconden_is_geen_uitval():
    x, t = _adem(1200)
    x = _vlak(x, t, 400, 440)
    masker, stukken = _sensor_dropout_mask(x, SF, min_s=120.0)
    assert stukken == [] and not masker.any()


def test_gewone_ademhaling_heeft_geen_uitval():
    x, _ = _adem(1200)
    masker, stukken = _sensor_dropout_mask(x, SF, min_s=120.0)
    assert stukken == [] and not masker.any()


@pytest.mark.parametrize("schaal", [1e-6, 1e-3, 1.0, 1e3])
def test_het_oordeel_hangt_niet_van_de_eenheid_af(schaal):
    x, t = _adem(1200, schaal=schaal)
    x = _vlak(x, t, 400, 700, schaal=schaal)
    _, stukken = _sensor_dropout_mask(x, SF, min_s=120.0)
    assert len(stukken) == 1 and abs(stukken[0][1] - 300) < 6


def test_een_korte_storing_breekt_een_uitvalblok_niet_in_stukken():
    """Een losse sensor geeft af en toe een tik. Zonder overbrugging vallen er stukken onder de minimumduur."""
    x, t = _adem(1500)
    x = _vlak(x, t, 300, 900)
    for s in (400, 500, 610, 720, 810):                      # vijf tikken van een halve seconde
        m = (t >= s) & (t < s + 0.5)
        x[m] = 0.8
    masker, stukken = _sensor_dropout_mask(x, SF, min_s=120.0)
    assert len(stukken) == 1 and abs(stukken[0][1] - 600) < 8
    assert masker[(t > 305) & (t < 895)].mean() > 0.99


def test_na_het_blok_volgt_een_korte_uitsluiting_voor_de_herstelflank():
    x, t = _adem(1200)
    x = _vlak(x, t, 400, 700)
    masker, _ = _sensor_dropout_mask(x, SF, min_s=120.0, post_s=15.0)
    assert masker[(t > 702) & (t < 712)].all() and not masker[t > 720].any()


def test_een_kanaal_dat_de_hele_nacht_vlak_ligt_is_een_blok():
    n = int(900 * SF)
    x = 1e-4 * np.random.default_rng(0).normal(0, 1, n)
    # zonder ademhaling is de robuuste schaal die van de ruis zelf: dan is er geen "vlak tegenover eigen
    # activiteit" en hoort de functie niets te beweren. De thermistorpoort (ademband) vangt dit geval.
    masker, stukken = _sensor_dropout_mask(x, SF, min_s=120.0)
    assert stukken == [] and not masker.any()


# ── in de detector ───────────────────────────────────────────────────────────────
def _opname():
    """20 minuten slaap; van 400 tot 700 s ligt het flowkanaal vlak (losse sensor), de banden ademen door."""
    x, t = _adem(1200)
    x = _vlak(x, t, 400, 700)
    banden = np.sin(2 * np.pi * 0.25 * t + 0.1)
    return x, banden, ["N2"] * 40


def _score(profiel):
    flow, banden, hypno = _opname()
    return detect_respiratory_events(
        flow_data=flow, thorax_data=banden, abdomen_data=banden.copy(), spo2_data=None,
        sf_flow=SF, sf_spo2=1.0, hypno=hypno, scoring_profile=profiel)


def _apneus_in_blok(uit):
    return [e for e in uit["events"]
            if e["type"] in ("obstructive", "central", "mixed", "uncertain") and 395 <= e["onset_s"] <= 705]


def test_zonder_het_veld_telt_het_vlakke_blok_als_apneus():
    uit = _score(dict(SCORING_PROFILES["aasm_v3_rec"]))
    assert uit["success"] and len(_apneus_in_blok(uit)) >= 3, "dit is de fout die het veld moet wegnemen"
    assert uit.get("flow_dropout") is None


def test_met_het_veld_telt_het_vlakke_blok_niet():
    uit = _score(dict(SCORING_PROFILES["aasm_v3_rec"], FLOW_DROPOUT_MIN_S=120.0))
    assert uit["success"] and _apneus_in_blok(uit) == []
    d = uit["flow_dropout"]
    assert d["min_s"] == 120.0 and d["apnea_channel"]["n"] == 1 and abs(d["apnea_channel"]["total_s"] - 300) < 8


def test_een_echte_apneu_buiten_het_blok_blijft_staan():
    flow, banden, hypno = _opname()
    t = np.arange(len(flow)) / SF
    flow = _vlak(flow, t, 900, 930, seed=11)                 # 30 s zonder flow: een apneu
    kw = dict(flow_data=flow, thorax_data=banden, abdomen_data=banden.copy(), spo2_data=None,
              sf_flow=SF, sf_spo2=1.0, hypno=hypno)
    for veld in (None, 120.0):
        uit = detect_respiratory_events(scoring_profile=dict(SCORING_PROFILES["aasm_v3_rec"], FLOW_DROPOUT_MIN_S=veld), **kw)
        apneus = [e for e in uit["events"] if e["type"] in ("obstructive", "central", "mixed", "uncertain")
                  and 890 <= e["onset_s"] <= 935]
        assert len(apneus) == 1, f"veld {veld}: {len(apneus)} apneus rond 900 s"


def test_het_veld_heeft_een_eigen_cache_regel():
    cache = {}
    flow, banden, hypno = _opname()
    kw = dict(flow_data=flow, thorax_data=banden, abdomen_data=banden.copy(), spo2_data=None,
              sf_flow=SF, sf_spo2=1.0, hypno=hypno, _precomputed=cache)
    a = detect_respiratory_events(scoring_profile=dict(SCORING_PROFILES["aasm_v3_rec"]), **kw)
    b = detect_respiratory_events(scoring_profile=dict(SCORING_PROFILES["aasm_v3_rec"], FLOW_DROPOUT_MIN_S=120.0), **kw)
    assert len(_apneus_in_blok(a)) >= 3 and _apneus_in_blok(b) == [], "de tweede arm mag het masker van de eerste niet erven"


# ── het profielveld ──────────────────────────────────────────────────────────────
def test_het_veld_staat_op_elk_profiel_uit():
    assert PostProcessingRules().flow_dropout_min_s is None
    for naam, p in PROFILES.items():
        assert p.post_processing.flow_dropout_min_s is None, naam
        assert SCORING_PROFILES[naam]["FLOW_DROPOUT_MIN_S"] is None, naam


def test_een_waarde_onder_de_maximale_apneuduur_wordt_geweigerd():
    """Dan zou een echte lange apneu als uitval wegvallen."""
    with pytest.raises(ValueError):
        _score(dict(SCORING_PROFILES["aasm_v3_rec"], FLOW_DROPOUT_MIN_S=60.0))


# ── tweede versie (14-11-2026, na de MESA-meting op 150 nachten) ─────────────────
# Drie gebreken die de narekening vond: de referentie voor "vlak" liep over de hele opname (waak
# inbegrepen), het uitvalmasker bereikte de ademteugdetector niet, en de uitgesloten slaaptijd stond
# nergens in de uitvoer.
def _met_onrustige_waak():
    """Eerste 40 % van de opname waak met grote bewegingsartefacten, daarna rustige slaap."""
    x, t = _adem(3000)
    waak = t < 1200
    x[waak] *= 40.0
    return x, t, ~waak


def test_bewegingsartefacten_in_waak_maken_rustige_slaap_niet_tot_uitval():
    x, t, slaap = _met_onrustige_waak()
    _, zonder = _sensor_dropout_mask(x, SF, min_s=120.0, rhythm_min=None)
    assert zonder, "zonder slaapreferentie geldt de hele slaap als vlak: dat is het gebrek"
    masker, stukken = _sensor_dropout_mask(x, SF, min_s=120.0, ref_mask=slaap, rhythm_min=None)
    assert stukken == [] and not masker.any()


def test_echte_uitval_in_slaap_blijft_gevonden_met_de_slaapreferentie():
    x, t, slaap = _met_onrustige_waak()
    x = _vlak(x, t, 2000, 2300)
    _, stukken = _sensor_dropout_mask(x, SF, min_s=120.0, ref_mask=slaap)
    assert len(stukken) == 1 and abs(stukken[0][0] - 2000) < 6 and abs(stukken[0][1] - 300) < 8


def test_een_sensor_die_de_hele_slaap_vlak_ligt_maar_in_waak_werkte_is_uitval():
    """Dan heeft de slaap geen eigen activiteit om tegen af te zetten: de referentie valt terug op de hele opname."""
    x, t = _adem(3000)
    slaap = t >= 1200
    x = _vlak(x, t, 1200, 3000)
    _, stukken = _sensor_dropout_mask(x, SF, min_s=120.0, ref_mask=slaap)
    assert len(stukken) == 1 and stukken[0][1] > 1700


def test_de_uitvoer_draagt_de_uitgesloten_slaaptijd_en_alle_blokken():
    uit = _score(dict(SCORING_PROFILES["aasm_v3_rec"], FLOW_DROPOUT_MIN_S=120.0))
    d = uit["flow_dropout"]
    assert 300 <= d["apnea_channel"]["sleep_s"] <= 320          # het blok plus de herstelflank van 15 s
    assert d["hypopnea_channel"]["same_channel"] is True and d["hypopnea_channel"]["intervals_s"] == d["apnea_channel"]["intervals_s"]
    assert d["apnea_channel"]["reference"] == "sleep"


def test_uitval_op_het_hypopneekanaal_gaat_mee_naar_de_ademteugdetector():
    from psgscoring.pipeline import _dropout_exclude_intervals
    resp = {"flow_dropout": {"min_s": 120.0, "post_s": 15.0,
                             "apnea_channel": {"n": 1, "intervals_s": [[100.0, 200.0]]},
                             "hypopnea_channel": {"n": 2, "intervals_s": [[400.0, 150.0], [900.0, 130.0]]}}}
    assert _dropout_exclude_intervals(resp) == [(400.0, 565.0), (900.0, 1045.0)]
    assert _dropout_exclude_intervals({}) == [] and _dropout_exclude_intervals({"flow_dropout": None}) == []


def test_op_het_teugpad_komt_er_geen_hypopnee_in_de_plaats_van_een_geschrapte_apneu(monkeypatch):
    """Een zwakke canule ademt in het 'vlakke' blok nog op 2 % met dalingen en desaturaties. De ademteugdetector
    werkt schaalvrij en scoorde daar hypopneeen, ook al was het kanaal voor de apneus uitgesloten."""
    mne = pytest.importorskip("mne")
    import psgscoring
    duur = 1800; n = int(duur * SF); t = np.arange(n) / SF
    rng = np.random.default_rng(5)
    flow = np.sin(2 * np.pi * 0.25 * t) + 0.02 * rng.normal(size=n)
    spo2 = np.full(n, 96.0)
    blok = (t >= 600) & (t < 1100)
    flow[blok] = 0.02 * np.sin(2 * np.pi * 0.25 * t[blok]) + 1e-4 * rng.normal(size=int(blok.sum()))
    for t0 in range(650, 1050, 80):                          # dalingen binnen het blok, elk met een desaturatie
        a, b = int(t0 * SF), int((t0 + 20) * SF)
        flow[a:b] *= 0.3
        spo2[b:b + int(15 * SF)] -= 5.0
    info = mne.create_info(["Resp nasal", "SaO2", "Thorax", "Abdomen"], SF, ["misc"] * 4)
    band = 0.6 * np.sin(2 * np.pi * 0.25 * t)
    hypno = ["N2"] * (duur // 30)

    def run():
        raw = mne.io.RawArray(np.vstack([flow, spo2, band, band]), info, verbose="ERROR")
        ev = psgscoring.run_pneumo_analysis(raw, hypno=hypno, scoring_profile="aasm_v3_breath")["respiratory"]["events"]
        return [e for e in ev if 600 <= e["onset_s"] < 1100]

    assert len(run()) >= 1, "zonder het veld scoort de detector in het blok: anders meet deze test niets"
    monkeypatch.setitem(SCORING_PROFILES["aasm_v3_breath"], "FLOW_DROPOUT_MIN_S", 120.0)
    assert len(run()) >= 1, "met de ritmetoets doet een canule die nog ademt gewoon mee"
    # Deze test gaat over de doorgifte naar de ademteugdetector: doe alsof het blok geen ritme heeft.
    import psgscoring.respiratory as rs
    monkeypatch.setattr(rs, "_breath_rhythm", lambda seg, sf: 0.0)
    assert run() == []


# ── derde versie (15-11-2026): ritmetoets ────────────────────────────────────────
# De tweede meting toonde dat de signaalgrootte een dode canule niet onderscheidt van een verzwakte die nog
# ademt (3 van 6 bekeken opnames). Een blok is pas uitval als er ook geen ademritme in zit.
def _zwak_ademend(x, t, van, tot, amplitude=0.01, ruis=0.002, seed=3):
    m = (t >= van) & (t < tot)
    x[m] = amplitude * np.sin(2 * np.pi * 0.25 * t[m]) + ruis * np.random.default_rng(seed).normal(0, 1, int(m.sum()))
    return x


def test_het_ritme_van_gewone_ademhaling_is_hoog_en_dat_van_ruis_laag():
    from psgscoring.respiratory import _breath_rhythm
    x, t = _adem(60)
    assert _breath_rhythm(x[: int(30 * SF)], SF) > 0.6
    ruis = np.random.default_rng(2).normal(0, 1, int(30 * SF))
    assert _breath_rhythm(ruis, SF) < 0.3
    assert _breath_rhythm(np.zeros(int(30 * SF)), SF) == 0.0


@pytest.mark.parametrize("hz", [0.12, 0.2, 0.33, 0.45])
def test_het_ritme_wordt_gevonden_van_zeven_tot_zevenentwintig_teugen_per_minuut(hz):
    from psgscoring.respiratory import _breath_rhythm
    t = np.arange(int(30 * SF)) / SF
    x = np.sin(2 * np.pi * hz * t) + 0.1 * np.random.default_rng(1).normal(0, 1, len(t))
    assert _breath_rhythm(x, SF) > 0.5, hz


def test_trage_drift_en_hartslag_tellen_niet_als_ademritme():
    from psgscoring.respiratory import _breath_rhythm
    t = np.arange(int(30 * SF)) / SF
    drift = np.cumsum(np.random.default_rng(4).normal(0, 1, len(t))) / 50
    assert _breath_rhythm(drift, SF) < 0.35
    hart = np.sin(2 * np.pi * 1.2 * t) + 0.05 * np.random.default_rng(5).normal(0, 1, len(t))
    assert _breath_rhythm(hart, SF) < 0.35


def test_een_verzwakte_canule_die_nog_ademt_is_geen_uitval():
    x, t = _adem(1500)
    x = _zwak_ademend(x, t, 400, 1000)
    masker, stukken = _sensor_dropout_mask(x, SF, min_s=120.0)
    assert stukken == [] and not masker.any()
    _, zonder_toets = _sensor_dropout_mask(x, SF, min_s=120.0, rhythm_min=None)
    assert len(zonder_toets) == 1, "zonder ritmetoets geldt dit blok als uitval: dat is het gebrek"


def test_een_dood_stuk_binnen_een_zwak_blok_wordt_apart_gevonden():
    x, t = _adem(2400)
    x = _zwak_ademend(x, t, 400, 1600)
    x = _vlak(x, t, 800, 1200, ruis=0.002)                    # even veel ruis als het zwakke stuk, maar geen ademhaling
    _, stukken = _sensor_dropout_mask(x, SF, min_s=120.0)
    assert len(stukken) == 1
    begin, duur = stukken[0]
    assert 740 <= begin <= 860 and 300 <= duur <= 500


def test_de_functie_meldt_welke_referentie_en_hoeveel_blokken_het_ritme_redde():
    x, t = _adem(1500)
    x = _zwak_ademend(x, t, 400, 1000)
    _, _, info = _sensor_dropout_mask(x, SF, min_s=120.0, return_info=True)
    assert info["reference"] == "recording" and info["n_flat_blocks"] == 1 and info["n_rhythm_kept"] == 1
    slaap = np.ones(len(x), dtype=bool)
    _, _, info = _sensor_dropout_mask(x, SF, min_s=120.0, ref_mask=slaap, return_info=True)
    assert info["reference"] == "sleep"


def test_de_detector_laat_een_zwak_ademende_canule_meedoen():
    flow, banden, hypno = _opname()
    t = np.arange(len(flow)) / SF
    flow = np.sin(2 * np.pi * 0.25 * t) + 0.02 * np.random.default_rng(1).normal(0, 1, len(t))
    flow = _zwak_ademend(flow, t, 400, 700)
    uit = detect_respiratory_events(
        flow_data=flow, thorax_data=banden, abdomen_data=banden.copy(), spo2_data=None, sf_flow=SF, sf_spo2=1.0,
        hypno=hypno, scoring_profile=dict(SCORING_PROFILES["aasm_v3_rec"], FLOW_DROPOUT_MIN_S=120.0))
    d = uit["flow_dropout"]
    assert d["apnea_channel"]["n"] == 0 and d["apnea_channel"]["n_rhythm_kept"] == 1
