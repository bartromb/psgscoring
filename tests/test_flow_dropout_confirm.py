"""Sensoruitval, werkwijze `confirm_desat` (18-12-2026).

Aanleiding: op 20 klinische nachten haalde uitsluiten (`flow_dropout_min_s`) op vier nachten honderden
thermistorapneus weg bij een lage ODI, maar op een nacht met een ODI van 60 ook 98 events waarvan 91 met een
desaturatie. De tweede werkwijze laat de detectie ongemoeid en eist per event in een uitvalblok een eigen
desaturatie; een desaturatie bevestigt hoogstens een zulk event.
"""
import numpy as np
import pytest

from psgscoring.constants import SCORING_PROFILES
from psgscoring.postprocess import confirm_dropout_events
from psgscoring.profiles import PROFILES
from psgscoring.respiratory import detect_respiratory_events

SF = 32.0


def _spo2(duur_s, dalingen, diepte=5.0):
    """1 Hz; elke daling duurt 20 s."""
    x = np.full(int(duur_s), 96.0)
    for t0 in dalingen:
        x[int(t0):int(t0) + 20] -= diepte
    return x


def _ev(t0, duur=20.0, soort="obstructive", cor=None, desat=None):
    e = {"type": soort, "onset_s": float(t0), "duration_s": float(duur), "desaturation_pct": desat}
    if cor:
        e["corroboration"] = cor
    return e


HYP = ["N2"] * 60                      # 30 minuten slaap
BLOK = {"thermistor": [[300.0, 600.0]]}   # thermistor uit van 300 tot 900 s


def _run(events, iv=BLOK, dalingen=(), **kw):
    return confirm_dropout_events(events, iv, _spo2(1800, dalingen), 1.0, HYP, **kw)


# ── de regel zelf ────────────────────────────────────────────────────────────────
def test_een_thermistorapneu_in_uitval_zonder_desaturatie_vervalt():
    kept, weg, st = _run([_ev(400, cor="thermistor_only")])
    assert kept == [] and len(weg) == 1 and weg[0]["reject_reason"] == "sensor_dropout_unconfirmed"
    assert st["n_in_dropout"] == 1 and st["n_no_desaturation"] == 1


def test_met_een_eigen_desaturatie_blijft_hij_staan():
    kept, weg, st = _run([_ev(400, cor="thermistor_only", desat=5.0)], dalingen=[425])
    assert len(kept) == 1 and weg == [] and kept[0]["dropout_confirmation"] == "desaturation"
    assert st["n_confirmed"] == 1


def test_een_desaturatie_bevestigt_hoogstens_een_event():
    """Een dode sensor geeft een rij aaneengesloten apneus; ze voeren allemaal dezelfde daling op."""
    rij = [_ev(t0, cor="thermistor_only", desat=5.0) for t0 in (400, 420, 440)]
    kept, weg, st = _run(rij, dalingen=[445])
    assert len(kept) == 1 and len(weg) == 2 and st["n_desaturation_taken"] == 2
    assert kept[0]["onset_s"] == 400.0, "de vroegste wint, onafhankelijk van de volgorde van de lijst"


def test_twee_desaturaties_bevestigen_twee_events():
    rij = [_ev(400, cor="thermistor_only", desat=5.0), _ev(600, cor="thermistor_only", desat=5.0)]
    kept, weg, _ = _run(rij, dalingen=[425, 625])
    assert len(kept) == 2 and weg == []


def test_een_desaturatie_van_een_gewoon_event_is_niet_meer_vrij():
    gewoon = _ev(405, soort="hypopnea", desat=5.0)                       # hypopneekanaal werkt
    kept, weg, st = _run([gewoon, _ev(400, cor="thermistor_only", desat=5.0)], dalingen=[430])
    assert kept == [gewoon] and len(weg) == 1 and st["n_desaturation_taken"] == 1


def test_buiten_het_blok_gebeurt_er_niets():
    e = _ev(1200, cor="thermistor_only")
    kept, weg, st = _run([e])
    assert kept == [e] and weg == [] and st["n_in_dropout"] == 0 and "dropout_confirmation" not in e


def test_een_apneu_van_beide_sensoren_vraagt_uitval_op_beide():
    e = _ev(400, cor="both")
    assert _run([e])[1] == [], "de neusdruk werkte: het event staat"
    beide = {"thermistor": [[300.0, 600.0]], "pressure": [[350.0, 200.0]]}
    assert len(_run([_ev(400, cor="both")], iv=beide)[1]) == 1


def test_elke_sensor_wordt_op_zijn_eigen_blokken_beoordeeld():
    druk_uit = {"pressure": [[300.0, 600.0]]}
    assert len(_run([_ev(400, cor="pressure_only")], iv=druk_uit)[1]) == 1
    assert _run([_ev(400, cor="thermistor_only")], iv=druk_uit)[1] == []
    assert len(_run([_ev(400, soort="hypopnea")], iv={"hypopnea": [[300.0, 600.0]]})[1]) == 1
    assert len(_run([_ev(400)], iv={"apnea": [[300.0, 600.0]]})[1]) == 1, "een pas: het apneukanaal"
    assert _run([_ev(400)], iv=BLOK)[1] == [], "zonder corroboration hangt de apneu niet aan 'thermistor'"


def test_de_herstelflank_hoort_bij_het_blok():
    assert len(_run([_ev(902, duur=10, cor="thermistor_only")], post_s=15.0)[1]) == 1
    assert _run([_ev(902, duur=10, cor="thermistor_only")], post_s=0.0)[1] == []


def test_alleen_apneus_laat_de_hypopneeen_staan_en_rekent_ze_niet_mee():
    iv = {"thermistor": [[300.0, 600.0]], "hypopnea": [[300.0, 600.0]]}
    h = _ev(405, soort="hypopnea", desat=5.0)
    kept, weg, _ = _run([h, _ev(400, cor="thermistor_only", desat=5.0)], iv=iv, dalingen=[430], only="apnea")
    assert len(kept) == 2 and weg == [], "de hypopnee wacht op de tweede pas en bezet de desaturatie nog niet"
    kept2, weg2, _ = _run(kept, iv=iv, dalingen=[430])
    assert len(kept2) == 1 and kept2[0]["type"] == "obstructive" and len(weg2) == 1


def test_een_bevestigd_event_wordt_niet_opnieuw_beoordeeld():
    kept, _, _ = _run([_ev(400, cor="thermistor_only", desat=5.0)], dalingen=[425])
    kept2, weg2, st2 = _run(kept, dalingen=[425])
    assert len(kept2) == 1 and weg2 == [] and st2["n_in_dropout"] == 0


def test_zonder_spo2_telt_alleen_de_gemeten_diepte():
    kept, weg, _ = confirm_dropout_events(
        [_ev(400, cor="thermistor_only", desat=5.0), _ev(500, cor="thermistor_only")], BLOK, None, 1.0, HYP)
    assert len(kept) == 1 and len(weg) == 1


def test_zonder_blokken_komt_de_lijst_onveranderd_terug():
    e = [_ev(400, cor="thermistor_only")]
    assert confirm_dropout_events(e, {"thermistor": []}, None, 1.0, HYP)[:2] == (e, [])


# ── profiel en detector ──────────────────────────────────────────────────────────
def test_de_werkwijze_staat_op_elk_profiel_op_uitsluiten():
    for naam, p in PROFILES.items():
        assert p.post_processing.flow_dropout_mode == "exclude", naam
        assert SCORING_PROFILES[naam]["FLOW_DROPOUT_MODE"] == "exclude", naam


def _opname():
    n = int(1200 * SF); t = np.arange(n) / SF
    rng = np.random.default_rng(1)
    x = np.sin(2 * np.pi * 0.25 * t) + 0.02 * rng.normal(0, 1, n)
    m = (t >= 400) & (t < 700)
    x[m] = 1e-4 * np.random.default_rng(7).normal(0, 1, int(m.sum()))
    return x, np.sin(2 * np.pi * 0.25 * t + 0.1), ["N2"] * 40


def _score(**velden):
    flow, banden, hypno = _opname()
    return detect_respiratory_events(
        flow_data=flow, thorax_data=banden, abdomen_data=banden.copy(), spo2_data=None,
        sf_flow=SF, sf_spo2=1.0, hypno=hypno, scoring_profile=dict(SCORING_PROFILES["aasm_v3_rec"], **velden))


def _in_blok(uit):
    return [e for e in uit["events"] if 395 <= e["onset_s"] <= 705]


def test_de_detector_meldt_de_blokken_maar_sluit_ze_niet_uit():
    uit_ = _score()
    excl = _score(FLOW_DROPOUT_MIN_S=120.0)
    conf = _score(FLOW_DROPOUT_MIN_S=120.0, FLOW_DROPOUT_MODE="confirm_desat")
    assert len(_in_blok(uit_)) >= 3 and _in_blok(excl) == []
    assert [(e["onset_s"], e["duration_s"], e["type"]) for e in conf["events"]] == \
           [(e["onset_s"], e["duration_s"], e["type"]) for e in uit_["events"]]
    d = conf["flow_dropout"]
    assert d["mode"] == "confirm_desat" and d["apnea_channel"]["n"] == 1
    assert excl["flow_dropout"]["mode"] == "exclude"


def test_een_onbekende_werkwijze_wordt_geweigerd():
    with pytest.raises(ValueError, match="FLOW_DROPOUT_MODE"):
        _score(FLOW_DROPOUT_MIN_S=120.0, FLOW_DROPOUT_MODE="bevestig")


# ── de hele pijplijn ─────────────────────────────────────────────────────────────
def test_in_de_pijplijn_blijft_per_desaturatie_een_event_over(monkeypatch):
    """Een dode sensor van 600 tot 1100 s met twee desaturaties erin. Zonder het veld een rij apneus,
    met uitsluiten niets, met bevestigen hoogstens een event per desaturatie."""
    mne = pytest.importorskip("mne")
    import psgscoring
    duur = 1800; n = int(duur * SF); t = np.arange(n) / SF
    rng = np.random.default_rng(5)
    flow = np.sin(2 * np.pi * 0.25 * t) + 0.02 * rng.normal(size=n)
    blok = (t >= 600) & (t < 1100)
    flow[blok] = 1e-4 * rng.normal(size=int(blok.sum()))
    spo2 = np.full(n, 96.0)
    for t0 in (760, 960):
        spo2[int(t0 * SF):int((t0 + 20) * SF)] -= 5.0
    band = 0.6 * np.sin(2 * np.pi * 0.25 * t)
    info = mne.create_info(["Resp nasal", "SaO2", "Thorax", "Abdomen"], SF, ["misc"] * 4)
    hypno = ["N2"] * (duur // 30)

    def run():
        raw = mne.io.RawArray(np.vstack([flow, spo2, band, band]), info, verbose="ERROR")
        r = psgscoring.run_pneumo_analysis(raw, hypno=hypno, scoring_profile="aasm_v3_rec")["respiratory"]
        return r, [e for e in r["events"] if 590 <= e["onset_s"] < 1115]

    _, zonder = run()
    assert len(zonder) >= 5, "zonder het veld een rij apneus: anders meet deze test niets"
    monkeypatch.setitem(SCORING_PROFILES["aasm_v3_rec"], "FLOW_DROPOUT_MIN_S", 120.0)
    assert run()[1] == []
    monkeypatch.setitem(SCORING_PROFILES["aasm_v3_rec"], "FLOW_DROPOUT_MODE", "confirm_desat")
    r, bevestigd = run()
    assert 1 <= len(bevestigd) <= 2, [(e["onset_s"], e["desaturation_pct"]) for e in bevestigd]
    assert all(e["dropout_confirmation"] == "desaturation" for e in bevestigd)
    c = r["flow_dropout"]["confirmation"]
    assert c["apneas"]["n_dropped"] == len(zonder) - len(bevestigd) == len(r["flow_dropout"]["dropped"])
    assert r["summary"]["n_ah_total"] == len(r["events"])


# ── de uniciteitsregel versoepeld (`flow_dropout_confirm_unique`, 18-12-2026) ─────
def test_strict_is_de_standaard_en_het_gedrag_van_voor_het_veld():
    for naam, p in PROFILES.items():
        assert p.post_processing.flow_dropout_confirm_unique == "strict", naam
        assert SCORING_PROFILES[naam]["FLOW_DROPOUT_CONFIRM_UNIQUE"] == "strict", naam
    rij = [_ev(t0, cor="thermistor_only", desat=5.0) for t0 in (400, 420, 440)]
    assert len(_run(rij, dalingen=[445], unique="strict")[0]) == 1


def test_dropout_laat_een_gewoon_event_de_desaturatie_niet_bezetten():
    """Op een zware nacht draagt een hypopnee op de werkende sensor dezelfde daling; de apneu in uitval
    hoort dan niet te vervallen. Onder de uitval-events onderling blijft het een per daling."""
    gewoon = _ev(405, soort="hypopnea", desat=5.0)
    kept, weg, st = _run([gewoon, _ev(400, cor="thermistor_only", desat=5.0)], dalingen=[430], unique="dropout")
    assert len(kept) == 2 and weg == [] and st["n_desaturation_taken"] == 0
    rij = [_ev(t0, cor="thermistor_only", desat=5.0) for t0 in (400, 420, 440)]
    kept, weg, st = _run([gewoon] + rij, dalingen=[445], unique="dropout")
    assert len(kept) == 2 and len(weg) == 2 and st["n_desaturation_taken"] == 2


def test_dropout_telt_een_eerder_bevestigd_uitval_event_wel_als_drager():
    iv = {"thermistor": [[300.0, 600.0]], "hypopnea": [[300.0, 600.0]]}
    lijst = [_ev(405, soort="hypopnea", desat=5.0), _ev(400, cor="thermistor_only", desat=5.0)]
    kept, _, _ = _run(lijst, iv=iv, dalingen=[430], only="apnea", unique="dropout")
    kept2, weg2, _ = _run(kept, iv=iv, dalingen=[430], unique="dropout")
    assert len(kept2) == 1 and kept2[0]["type"] == "obstructive" and len(weg2) == 1


def test_none_vraagt_alleen_de_eigen_desaturatie():
    rij = [_ev(t0, cor="thermistor_only", desat=5.0) for t0 in (400, 420, 440)]
    kept, weg, st = _run(rij + [_ev(600, cor="thermistor_only")], dalingen=[445], unique="none")
    assert len(kept) == 3 and len(weg) == 1 and st["n_desaturation_taken"] == 0 and st["n_no_desaturation"] == 1


def test_een_onbekende_uniciteitsregel_wordt_geweigerd():
    with pytest.raises(ValueError, match="unique"):
        _run([_ev(400, cor="thermistor_only")], unique="los")
    with pytest.raises(ValueError, match="FLOW_DROPOUT_CONFIRM_UNIQUE"):
        _score(FLOW_DROPOUT_MIN_S=120.0, FLOW_DROPOUT_MODE="confirm_desat", FLOW_DROPOUT_CONFIRM_UNIQUE="los")


def test_de_pijplijn_geeft_de_uniciteitsregel_door(monkeypatch):
    """Dode sensor met twee desaturaties: 'none' houdt elk event met een eigen daling, 'strict' een per daling."""
    mne = pytest.importorskip("mne")
    import psgscoring
    duur = 1800; n = int(duur * SF); t = np.arange(n) / SF
    rng = np.random.default_rng(5)
    flow = np.sin(2 * np.pi * 0.25 * t) + 0.02 * rng.normal(size=n)
    blok = (t >= 600) & (t < 1100)
    flow[blok] = 1e-4 * rng.normal(size=int(blok.sum()))
    spo2 = np.full(n, 96.0)
    for t0 in (760, 960):
        spo2[int(t0 * SF):int((t0 + 20) * SF)] -= 5.0
    band = 0.6 * np.sin(2 * np.pi * 0.25 * t)
    info = mne.create_info(["Resp nasal", "SaO2", "Thorax", "Abdomen"], SF, ["misc"] * 4)
    hypno = ["N2"] * (duur // 30)
    monkeypatch.setitem(SCORING_PROFILES["aasm_v3_rec"], "FLOW_DROPOUT_MIN_S", 120.0)
    monkeypatch.setitem(SCORING_PROFILES["aasm_v3_rec"], "FLOW_DROPOUT_MODE", "confirm_desat")

    def run(regel):
        monkeypatch.setitem(SCORING_PROFILES["aasm_v3_rec"], "FLOW_DROPOUT_CONFIRM_UNIQUE", regel)
        raw = mne.io.RawArray(np.vstack([flow, spo2, band, band]), info, verbose="ERROR")
        r = psgscoring.run_pneumo_analysis(raw, hypno=hypno, scoring_profile="aasm_v3_rec")["respiratory"]
        return r

    strikt, los = run("strict"), run("none")
    cs, cl = strikt["flow_dropout"]["confirmation"]["apneas"], los["flow_dropout"]["confirmation"]["apneas"]
    assert cs["n_desaturation_taken"] >= 1, "anders meet deze test niets"
    assert cl["n_desaturation_taken"] == 0
    assert cl["n_confirmed"] == cs["n_confirmed"] + cs["n_desaturation_taken"]
    assert cl["unique"] == "none" and cs["unique"] == "strict"
    assert los["flow_dropout"]["confirm_unique"] == "none"


# ── de basislijn van de bevestiging (`flow_dropout_confirm_baseline`, 20-12-2026) ──
def _plateau(duur_s, niveau=93.0, dalingen=(), diepte=5.0, hoog=(0, 200)):
    """1 Hz: de nacht ligt op `niveau`, behalve een hoog stuk (96 %) dat de globale basislijn optrekt."""
    x = np.full(int(duur_s), niveau)
    x[hoog[0]:hoog[1]] = 96.0
    for t0 in dalingen:
        x[int(t0):int(t0) + 20] -= diepte
    return x


def test_event_is_de_standaard_van_de_basislijn():
    for naam, p in PROFILES.items():
        assert p.post_processing.flow_dropout_confirm_baseline == "event", naam
        assert SCORING_PROFILES[naam]["FLOW_DROPOUT_CONFIRM_BASELINE"] == "event", naam


def test_lokaal_weigert_een_daling_die_alleen_tegen_de_globale_basislijn_bestaat():
    """Klinische nacht, 20-12-2026: de patient slaapt vlak op 93 % en de globale basislijn is 96 %. Elk event
    kreeg zo een 'desaturatie' van 3,1 % zonder dat de zuurstof bewoog."""
    spo2 = _plateau(1800)
    ev = lambda: [_ev(400, cor="thermistor_only", desat=3.1)]
    kept, weg, _ = confirm_dropout_events(ev(), BLOK, spo2, 1.0, HYP, unique="none")
    assert len(kept) == 1 and weg == [], "anders meet deze test niets"
    kept, weg, st = confirm_dropout_events(ev(), BLOK, spo2, 1.0, HYP, unique="none", baseline="local")
    assert kept == [] and len(weg) == 1 and st["n_no_desaturation"] == 1 and st["baseline"] == "local"


def test_lokaal_houdt_een_echte_dip_op_het_plateau():
    spo2 = _plateau(1800, dalingen=[425])
    kept, weg, _ = confirm_dropout_events([_ev(400, cor="thermistor_only", desat=8.0)], BLOK, spo2, 1.0, HYP,
                                          unique="none", baseline="local")
    assert len(kept) == 1 and weg == [] and kept[0]["dropout_confirmation"] == "desaturation"
    assert kept[0]["desaturation_pct"] == 8.0, "het veld van het event blijft ongemoeid"


def test_lokaal_zonder_spo2_bevestigt_niets():
    kept, weg, _ = confirm_dropout_events([_ev(400, cor="thermistor_only", desat=5.0)], BLOK, None, 1.0, HYP,
                                          unique="none", baseline="local")
    assert kept == [] and len(weg) == 1


def test_een_onbekende_basislijn_wordt_geweigerd():
    with pytest.raises(ValueError, match="baseline"):
        _run([_ev(400, cor="thermistor_only")], baseline="los")
    with pytest.raises(ValueError, match="FLOW_DROPOUT_CONFIRM_BASELINE"):
        _score(FLOW_DROPOUT_MIN_S=120.0, FLOW_DROPOUT_MODE="confirm_desat", FLOW_DROPOUT_CONFIRM_BASELINE="los")


def test_de_pijplijn_geeft_de_basislijn_door(monkeypatch):
    """Dode sensor op een plateau van 93 % met een hoog begin (96 %) en een echte dip: 'event' bevestigt de
    apneus zonder dip, 'local' alleen wie de dip draagt."""
    mne = pytest.importorskip("mne")
    import psgscoring
    duur = 2400; n = int(duur * SF); t = np.arange(n) / SF
    rng = np.random.default_rng(5)
    flow = np.sin(2 * np.pi * 0.25 * t) + 0.02 * rng.normal(size=n)
    blok = (t >= 900) & (t < 1500)
    flow[blok] = 1e-4 * rng.normal(size=int(blok.sum()))
    # Lichte rimpel: op een strak vlakke lijn ligt de nadir op 0 s en weigert de vroege-nadirregel alles.
    spo2 = 92.5 + 0.2 * np.sin(2 * np.pi * t / 37.0)
    spo2[:int(600 * SF)] += 3.5
    spo2[int(1200 * SF):int(1220 * SF)] -= 5.0
    band = 0.6 * np.sin(2 * np.pi * 0.25 * t)
    info = mne.create_info(["Resp nasal", "SaO2", "Thorax", "Abdomen"], SF, ["misc"] * 4)
    hypno = ["N2"] * (duur // 30)
    for k, v in (("FLOW_DROPOUT_MIN_S", 120.0), ("FLOW_DROPOUT_MODE", "confirm_desat"),
                 ("FLOW_DROPOUT_CONFIRM_UNIQUE", "none")):
        monkeypatch.setitem(SCORING_PROFILES["aasm_v3_rec"], k, v)

    def run(basis):
        monkeypatch.setitem(SCORING_PROFILES["aasm_v3_rec"], "FLOW_DROPOUT_CONFIRM_BASELINE", basis)
        raw = mne.io.RawArray(np.vstack([flow, spo2, band, band]), info, verbose="ERROR")
        return psgscoring.run_pneumo_analysis(raw, hypno=hypno, scoring_profile="aasm_v3_rec")["respiratory"]

    ev, lok = run("event"), run("local")
    ce, cl = ev["flow_dropout"]["confirmation"]["apneas"], lok["flow_dropout"]["confirmation"]["apneas"]
    assert ce["n_in_dropout"] == cl["n_in_dropout"] >= 3
    assert ce["n_confirmed"] > cl["n_confirmed"] >= 1, (ce, cl)
    assert lok["flow_dropout"]["confirm_baseline"] == "local" and ev["flow_dropout"]["confirm_baseline"] == "event"


# ── lokale daling OF een getelde desaturatie (`local_or_episode`, 20-12-2026) ─────
def _zwaar(duur_s=1800):
    """1 Hz, zware nacht: de SpO2 ligt voor het event al op 90 %, zakt naar 88 % en herstelt daarna naar
    96 %. Lokale daling 2 %, maar de ODI-detector telt hier een desaturatie."""
    x = np.full(int(duur_s), 96.0)
    x[280:500] = 90.0
    x[425:445] = 88.0
    return x


def test_lokaal_of_episode_houdt_een_event_op_een_getelde_desaturatie():
    """74 klinische nachten, 20-12-2026: 'local' loste de valse thermistorapneus op maar kostte op twee zware,
    al onderschatte nachten events, omdat de lokale basislijn daar zelf laag ligt."""
    ev = lambda: [_ev(400, cor="thermistor_only", desat=8.0)]
    kept, weg, _ = confirm_dropout_events(ev(), BLOK, _zwaar(), 1.0, HYP, unique="none", baseline="local")
    assert kept == [] and len(weg) == 1, "anders meet deze test niets"
    kept, weg, st = confirm_dropout_events(ev(), BLOK, _zwaar(), 1.0, HYP, unique="none",
                                           baseline="local_or_episode")
    assert len(kept) == 1 and weg == [] and st["baseline"] == "local_or_episode" and st["n_desaturations"] >= 1


def test_lokaal_of_episode_weigert_het_plateau_zonder_dip():
    kept, weg, st = confirm_dropout_events([_ev(400, cor="thermistor_only", desat=3.1)], BLOK, _plateau(1800), 1.0,
                                           HYP, unique="none", baseline="local_or_episode")
    assert kept == [] and len(weg) == 1 and st["n_no_desaturation"] == 1


def test_lokaal_of_episode_houdt_een_lokale_dip_en_is_nooit_ruimer_dan_event():
    kept, _, _ = confirm_dropout_events([_ev(400, cor="thermistor_only", desat=8.0)], BLOK,
                                        _plateau(1800, dalingen=[425]), 1.0, HYP, unique="none",
                                        baseline="local_or_episode")
    assert len(kept) == 1
    # het eigen veld onder de drempel: ook een getelde desaturatie in het venster redt het event niet
    kept, weg, _ = confirm_dropout_events([_ev(400, cor="thermistor_only", desat=2.0)], BLOK, _zwaar(), 1.0, HYP,
                                          unique="none", baseline="local_or_episode")
    assert kept == [] and len(weg) == 1


def test_lokaal_of_episode_komt_door_het_profiel():
    r = _score(FLOW_DROPOUT_MIN_S=120.0, FLOW_DROPOUT_MODE="confirm_desat",
               FLOW_DROPOUT_CONFIRM_BASELINE="local_or_episode")
    assert r["success"]
