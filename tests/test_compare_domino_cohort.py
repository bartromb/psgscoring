"""``scripts/compare_domino_cohort.py``: één rij per nacht uit een reeks
DOMINO-exports, tegen synthetische exports.

Geen scoringspad wordt geraakt. De toetsen pinnen wat het cohortscript zelf
toevoegt aan ``compare_domino.py``: het vinden van de nachten, de kolommen
(gemiste events per machine-stadium, typewissels), dat één kapotte nacht de
reeks niet stopt, dat een nacht met een afwijkende klok niet in de
samenvatting telt, en dat er geen pad, datum of kloktijd in de tabel komt.
"""

from __future__ import annotations

import csv
import json
import re
import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "scripts"))
sys.path.insert(0, str(Path(__file__).resolve().parent))

import compare_domino_cohort as cohort  # noqa: E402
from test_domino_reader import _export_files  # noqa: E402

# De synthetische export (zie test_domino_reader): vier events in
# DOMINO-slaap, ten opzichte van Start op 50 s (obstructieve hypopnee, N2),
# 75 s (obstructieve apneu, N2), 105 s (centrale apneu, REM) en 120 s
# (gemengde apneu, REM). De machine hieronder vindt de eerste twee, noemt
# het epoch van de derde wake en dat van de vierde REM.
HYPNO = ["W", "N2", "N2", "W", "R", "W", "W"]
EVENTS = [
    {"onset_s": 50.0, "duration_s": 15.0, "type": "hypopnea"},
    {"onset_s": 75.0, "duration_s": 15.0, "type": "obstructive"},
]


def _results(events=EVENTS, hypno=HYPNO):
    return {"staging": {"hypnogram": hypno},
            "pneumo": {"respiratory": {"events": events, "summary": {"ahi_total": 80.0}}}}


def _night(root: Path, label: str, results=None) -> Path:
    d = root / label
    d.mkdir(parents=True)
    for name, text in _export_files().items():
        (d / name).write_bytes(text.encode("cp1252"))
    if results is not False:
        (d / "job_results.json").write_text(json.dumps(results or _results()))
    return d


def _run(nights, **kw):
    return cohort.run_cohort(nights, check_alignment=True, **kw)


def test_one_row_per_night_with_the_columns_of_the_letter(tmp_path):
    _night(tmp_path, "A")
    rows = _run(cohort.discover(tmp_path))
    assert len(rows) == 1
    r = rows[0]
    assert (r["label"], r["status"]) == ("A", "ok")
    # TST aan beide kanten: DOMINO 4 slaapepochs, machine 3
    assert (r["tst_domino_min"], r["tst_machine_min"], r["tst_verschil_min"]) == (2.0, 1.5, -0.5)
    # 2 gevonden, 2 gemist, geen extra
    assert (r["tp"], r["fn"], r["fp"]) == (2, 2, 0)
    assert r["f1_domino_slaap"] == pytest.approx(0.667, abs=1e-3)
    # in de epochs die beide slaap noemen valt de centrale apneu (machine-wake) weg
    assert (r["tp_beide"], r["fn_beide"], r["fp_beide"]) == (2, 1, 0)
    assert r["f1_beide_slaap"] == pytest.approx(0.8)
    # de gemiste events per machine-stadium
    assert r["gemist_zonder_overlap"] == 2
    assert (r["gemist_W"], r["gemist_R"], r["gemist_N2"], r["gemist_anders"]) == (1, 1, 0, 0)
    assert r["aandeel_gemist_in_machine_wake"] == 0.5
    assert r["typewissels"] == 0
    assert 0 < r["kappa"] < 1


def test_a_type_change_is_counted_and_named(tmp_path):
    events = [EVENTS[0], {"onset_s": 75.0, "duration_s": 15.0, "type": "central"}]
    _night(tmp_path, "A", _results(events))
    r = _run(cohort.discover(tmp_path))[0]
    assert r["typewissels"] == 1
    assert r["typewissels_detail"] == "obstructive -> central: 1"
    assert r["tp"] == 2            # een typewissel blijft een gekoppeld paar


def test_a_broken_night_does_not_stop_the_series(tmp_path):
    _night(tmp_path, "A")
    _night(tmp_path, "B", results=False)                       # geen resultaten
    _night(tmp_path, "C", {"pneumo": {}})                      # geen hypnogram
    (tmp_path / "D").mkdir()
    (tmp_path / "D" / "job_results.json").write_text(json.dumps(_results()))   # geen export
    rows = {r["label"]: r for r in _run(cohort.discover(tmp_path))}
    assert rows["A"]["status"] == "ok"
    assert [rows[k]["status"] for k in "BCD"] == ["fout"] * 3
    s = cohort.summarise(list(rows.values()))
    assert (s["n_nachten"], s["n_ok"], s["n_fout"]) == (4, 1, 3)
    assert s["samengeteld"]["f1_domino_slaap"] == pytest.approx(0.667, abs=1e-3)


def test_an_error_message_carries_no_path_or_file_name(tmp_path):
    d = _night(tmp_path, "geheim_etiket", {"pneumo": {}})
    r = _run([{"label": "N001", "export": d, "results": d / "job_results.json",
               "offset_s": 0.0, "t0": None, "problem": None}])[0]
    assert r["status"] == "fout" and r["melding"]
    assert "geheim_etiket" not in r["melding"]
    assert "job_results.json" not in r["melding"]
    assert str(tmp_path) not in r["melding"]


def test_two_exports_in_one_folder_is_refused_not_guessed(tmp_path):
    d = _night(tmp_path, "A")
    (d / "a.zip").write_bytes(b"")
    (d / "b.xlsx").write_bytes(b"")
    r = _run(cohort.discover(tmp_path))[0]
    assert r["status"] == "fout" and "2 exports" in r["melding"]


def test_a_night_with_a_clock_warning_stays_out_of_the_summary(tmp_path):
    _night(tmp_path, "A")
    sc = cohort.build_scorecard(tmp_path / "A", tmp_path / "A" / "job_results.json")
    sc["alignment"]["warning"] = "klok wijkt +40 s af"
    sc["alignment"]["spo2_check"] = {"lag_s": 40, "r": 0.9, "n_pairs": 500}
    bad = cohort.row_from_scorecard("A", sc, auto_align=False)
    assert bad["status"] == "klok" and bad["klok_lag_s"] == 40
    s = cohort.summarise([bad])
    assert (s["n_ok"], s["n_klok"], s["samengeteld"]) == (0, 1, None)
    # met --auto-align is de verschuiving toegepast en telt de nacht wel
    assert cohort.row_from_scorecard("A", sc, auto_align=True)["status"] == "ok"


def test_the_pooled_f1_is_on_summed_counts_not_a_mean_of_f1s(tmp_path):
    _night(tmp_path, "A")
    _night(tmp_path, "B", _results(events=[EVENTS[0]]))         # 1 gevonden, 3 gemist
    rows = _run(cohort.discover(tmp_path))
    s = cohort.summarise(rows)
    # TP 3, FN 5, FP 0 -> 6 / 11
    assert s["samengeteld"]["f1_domino_slaap"] == pytest.approx(6 / 11, abs=1e-3)
    assert s["samengeteld"]["gemist_zonder_overlap"] == 5
    assert s["mediaan"]["f1_domino_slaap"] == pytest.approx((0.667 + 0.4) / 2, abs=1e-3)


def test_manifest_takes_relative_paths_and_an_offset(tmp_path):
    _night(tmp_path / "data", "x")
    man = tmp_path / "m.csv"
    man.write_text("label,export,results,offset_s\n"
                   "N1,data/x,data/x/job_results.json,\n"
                   "N2,data/x,data/x/job_results.json,200\n")
    nights = cohort.read_manifest(man)
    assert [n["offset_s"] for n in nights] == [0.0, 200.0]
    rows = _run(nights)
    assert [r["status"] for r in rows] == ["ok", "ok"]
    # een verschoven nulpunt geeft een andere koppeling: de offset komt aan
    assert (rows[0]["tp"], rows[1]["tp"]) == (2, 0)


def test_manifest_refuses_a_missing_column_and_a_double_label(tmp_path):
    man = tmp_path / "m.csv"
    man.write_text("label,export\nA,x\n")
    with pytest.raises(SystemExit):
        cohort.read_manifest(man)
    man.write_text("label,export,results\nA,x,y\nA,x,y\n")
    with pytest.raises(SystemExit):
        cohort.read_manifest(man)


def test_cli_writes_a_table_without_path_date_or_clock_time(tmp_path, capsys):
    root = tmp_path / "exports"
    _night(root, "etiket_een")
    _night(root, "etiket_twee", results=False)
    out, kaarten = tmp_path / "o.csv", tmp_path / "kaarten"
    rc = cohort.main(["--dir", str(root), "--out", str(out), "--json-dir", str(kaarten),
                      "--number-labels", "--summary-json", str(tmp_path / "s.json")])
    assert rc == 0
    rows = list(csv.DictReader(out.open(encoding="utf-8")))
    assert list(rows[0].keys()) == cohort.COLUMNS
    assert [r["label"] for r in rows] == ["N001", "N002"]
    assert [r["status"] for r in rows] == ["ok", "fout"]
    text = out.read_text(encoding="utf-8") + capsys.readouterr().out.split("tabel:")[0]
    assert "etiket" not in text and str(tmp_path) not in text
    assert not re.search(r"\d{2}:\d{2}:\d{2}", text)            # geen kloktijd
    assert not re.search(r"\d{2}-\d{2}-\d{4}", text)            # geen datum
    assert (kaarten / "N001.json").exists() and not (kaarten / "N002.json").exists()
    assert json.loads((tmp_path / "s.json").read_text())["n_ok"] == 1


def test_cli_returns_nonzero_when_no_night_is_usable(tmp_path):
    _night(tmp_path, "A", results=False)
    assert cohort.main(["--dir", str(tmp_path)]) == 1
