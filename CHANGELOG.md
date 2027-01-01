# Nog niet uitgebracht — `scripts/compare_domino_cohort.py` (01-01-2027)

Voorwerk uit de brief "dichter bij de scoorder": `scripts/compare_domino.py` over een reeks
nachten, één rij per nacht (κ, TST beide kanten, F1 in DOMINO-slaap en in gedeelde slaap,
gemiste events per machine-stadium, typewissels) en een samenvatting (mediaan, en F1 op de
samengetelde TP/FN/FP). Nachten via `--dir` (één submap per nacht) of `--manifest`. Een nacht
die faalt of waarvan de klok afwijkt stopt de reeks niet en telt niet mee in de samenvatting.
De tabel bevat geen pad, datum of kloktijd. Geen code in de bibliotheek; 11 toetsen op
synthetische exports. Nog niet op een echte export gedraaid: de resultaten van de ene
DOMINO-nacht staan alleen op de server.

# Nog niet uitgebracht — vijf hypothesen "dichter bij de scoorder", eerste metingen (31-12-2026)

Alleen metingen, geen code in de bibliotheek. Preregistraties gecommit voor de run (91130e4);
onafhankelijk nagerekend. PSG-IPA: 5 nachten, 12 scoorders; MESA: 46 hergebruikte nachten.

| hypothese | cohort | maat | uitkomst | lezing vooraf gehaald | vervolg |
|---|---|---|---|---|---|
| H3 stadia en events | PSG-IPA | YASA-hypnogram tegen dat van de scoorder | TST −56 min, F1 0,537 → 0,494, 118 events weg; 81 % van de epochs met gemist event geflankeerd | ja, maar de controle is leeg (gedeelde slaap 49 % tegen 45 %) | aandeel meten op kliniek met DOMINO-hypnogram; herlabelveld niet bouwen |
| H2 treinen | MESA, PSG-IPA | 2×2-tabellen | afgewezen op fase 1,39×, geïsoleerd vals 1,21× | nee | afgesloten |
| H5 kans | PSG-IPA | p tegen fractie scoorders | Spearman 0,504, curve daalt, p overschat (0,93 ↔ 0,61) | nee (2 van 3) | afgesloten; kansmodel vraagt training |
| H4 schermmaat | — | — | wacht op de DOMINO-weergave-instellingen | — | — |
| H1 anker | — | — | wacht op export van de auto-analyse en de EC-vraag | — | — |

Bevindingen: `docs/h3_events_en_stadia_bevinding_20261231.md`, `docs/h2_trein_bevinding_20261231.md`,
`docs/h5_verdeling_bevinding_20261231.md`.

Belangrijkste les: de staande MESA- en PSG-IPA-harnassen scoren op het menselijke hypnogram. De
stadiëringsfout zit dus in geen enkel eerder respiratoir cijfer, terwijl de kliniek op YASA draait.

# Nog niet uitgebracht — profielveld `apnea_amplitude_veto_ratio` (27-12-2026), standaard uit

Nieuw veld (standaard `None` = het bestaande gedrag): een apneu vervalt als de eigen sensor
tijdens het event geen amplitudedaling toont.

- Maat: spreiding (P95 − P5) tijdens het event gedeeld door de spreiding in het venster van 60 tot
  5 s voor het begin. Is die verhouding ≥ de grens (bv. 0,7), dan vervalt de apneu.
- Eigen sensor: de thermistor voor een apneu die alleen de thermistor zag, anders de neusdruk.
- Niet meetbaar → de apneu blijft staan: kanaal ontbreekt, te kort of te veel gaten in het
  voorvenster, of een voorvenster vlakker dan 5 % van de spreiding over de hele opname.
- Hypopneeën worden niet aangeraakt. De toets loopt voor de uitval-bevestiging en voor stap 7b,
  zodat de teugdetector op de vrijgekomen plaats nog een hypopnee kan scoren.
- `postprocess.veto_apneas_without_amplitude_drop`; 9 toetsen in `tests/test_apnea_amplitude_veto.py`.

Meting op het productieprofiel `aasm_v3_breath_dual` (lezing vooraf vastgelegd, hoofdarm 0,7;
onafhankelijk nagerekend). De 46 MESA-nachten zijn hergebruikt en zijn de nachten waarop de toets
bedacht is: geen onafhankelijke bevestiging.

| MESA, 46 nachten | F1 | P | R | MAE | bias | apneus | hypopneeën |
|---|---|---|---|---|---|---|---|
| uit | 0,5252 | 0,566 | 0,578 | 7,71 | +0,45 | 2563 | 3121 |
| 0,5 | 0,5293 | 0,590 | 0,568 | 7,20 | −0,74 | 2158 | 3204 |
| 0,7 | 0,5295 | 0,584 | 0,573 | 7,28 | −0,33 | 2317 | 3153 |
| 0,9 | 0,5278 | 0,577 | 0,575 | 7,41 | −0,01 | 2421 | 3135 |

- 0,7 tegen uit: dF1 +0,0043 (20 nachten beter, 8 slechter, p 0,010); |AHI-fout| −0,43 (15/13,
  p 0,12, niet aangetoond). 246 apneus vervallen, waarvan 53 een menselijk event raken; 33
  hypopneeën komen erbij. Bias per tertiel +6,98 / −0,16 / −7,33 (uit +7,69 / +0,69 / −6,58);
  MAE in het hoogste tertiel 7,63 → 7,64. De lezing vooraf is op de letter gehaald (7 van 7).
- PSG-IPA: de vier armen zijn identiek. Die opnames hebben één flowkanaal en elke apneu toont een
  echte daling (hoogste verhouding 0,31); PSG-IPA zegt dus niets over het nut.
- De verkennende simulatie zonder de regel van het vlakke voorvenster schrapte 795 apneus (MAE
  5,80). De 549 apneus die de regel spaart zijn voor 85 % vals en liggen in stukken waar het signaal
  al vlak lag (sensoruitval, zie `flow_dropout_min_s`). De drempel van 5 % is niet gevarieerd.

Besluit: het veld blijft uit; geen kliniekmeting gedaan.

# Nog niet uitgebracht — profielveld `hypopnea_desat_measure` (26-12-2026), standaard ongewijzigd

Nieuw veld voor de teugdetector (`breath_graded`): hoe de desaturatie bij een hypopnee-kandidaat
gemeten wordt. Standaard `lag_window` = het bestaande gedrag, event voor event gelijk.

- `lag_window` (standaard): basislijn P90 van de 60 s voor het begin, dieptepunt rond einde +
  per nacht geschatte vertraging.
- `peak_baseline`: basislijn = hoogste secondemediaan tot begin + vertraging.
- `fixed_lag`: vaste vertraging van 20 s; basislijn hoogste secondemediaan van 30 s voor tot 20 s
  na het begin, dieptepunt van begin + 20 s tot einde + 45 s. Onafhankelijk van de geschatte
  vertraging.

Aanleiding: bij afgewezen kandidaten die een menselijke hypopnee raken mat de machine een daling
van 1,95 % tegen 3,60 % volgens de referentie (basislijn 1,1 % te laag, dieptepunt 0,8 % te hoog;
de geschatte vertraging week op 11 van 39 nachten meer dan 15 s af).

Gemeten op `aasm_v3_breath_dual`, onafhankelijk nagerekend:

| cohort | maat | F1 | MAE | bias | binnen scoordersspreiding |
|---|---|---|---|---|---|
| MESA, 46 nachten | `lag_window` | 0,525 | 7,71 | +0,45 | |
| | `peak_baseline` | 0,539 (34 beter / 8 slechter) | 7,59 | +1,47 | |
| | `fixed_lag` | 0,546 (34 / 9) | 7,71 | +1,63 | |
| PSG-IPA, 5 nachten | `lag_window` | 0,537 | | +2,2 | 3 van 5 |
| | `peak_baseline` | 0,549 | | +3,7 | 2 van 5 |
| | `fixed_lag` | 0,558 | | +3,8 | 1 van 5 |

(PSG-IPA: F1 = mediaan over 12 scoorders, gemiddeld over de nachten; plafond tussen scoorders
0,667; bias = afwijking van de scoordersmediaan.)

Lezing: de events worden beter teruggevonden (de winst is recall: 0,57 -> 0,61 op MESA, precisie
gelijk), maar de AHI wordt niet juister. De telling schuift omhoog: gunstig bij zware nachten (bias
hoogste tertiel -6,6 -> -4,8), ongunstig bij lichte (+7,7 -> +8,3) en op PSG-IPA, waar de vooraf
vastgelegde lezing niet gehaald is (meer nachten buiten de scoordersspreiding). Voorbehoud: de
MESA-nachten zijn dezelfde waarop de varianten gekozen zijn, dus geen onafhankelijke bevestiging.

**Kliniek, 58 nachten met menselijke AHI** (`fixed_lag` tegen `lag_window`, lezing vooraf,
onafhankelijk nagerekend; de standaardarm is event voor event gelijk aan de eerdere meting; alleen
AHI per nacht beschikbaar, dus geen F1):

| maat | MAE | bias | zelfde ernstklasse | mens >= 15, machine < 15 | mens < 15, machine >= 15 |
|---|---|---|---|---|---|
| `lag_window` | 4,03 | -0,95 | 48 | 7 | 3 |
| `fixed_lag` | 3,91 | -0,12 | 47 | 6 | 4 |

De vaste onderschatting verdwijnt over de hele ernstgraad (bias op het gemiddelde van mens en
machine -0,2 / -1,1 / -1,7 -> +0,3 / -0,3 / -0,3), maar de MAE-winst is niet significant (32 nachten
beter, 22 slechter, p 0,21) en de lezing vooraf is op de letter niet gehaald: een nacht minder in
de juiste ernstklasse dan geeist (drie wissels, alle op minder dan 1 /u van een grens). Drie paren
dubbele nachten; n 55 geeft hetzelfde beeld.

Samen: de maat verschuift de telling omhoog (kliniek naar nul, MESA en PSG-IPA verder boven de
referentie) zonder de AHI per nacht aantoonbaar juister te maken. Geen standaard gewijzigd.

# Nog niet uitgebracht — metingen teugdetector (`breath_graded`): geen code gewijzigd (23/24-12-2026)

Zes metingen op b54592f, onafhankelijk nagerekend (behalve de `aasm_v3_rec`-armen van punt 3, die
event voor event gelijk zijn aan een eerdere meting). Geen gewijzigde standaard, geen nieuw veld.
Ter orientatie: de kliniek draait `aasm_v3_breath_dual` (teugdetector, strengheid 0,30, dubbele
sensor); `aasm_v3_rec` (envelope-detector) is de bibliotheekstandaard zonder instelling.

**1. Teugdetector tegen envelope-detector op `aasm_v3_rec`, MESA.** Verkennend op 150 nachten: F1
0,361 -> 0,480. Bevestiging met lezing vooraf op 46 andere nachten (47 gevraagd, 1 te korte slaap):

| arm | F1 | dF1 beter / slechter | MAE | MAE bij ref >= 30 (n 9) | ref >= 15 gescoord < 15 |
|---|---|---|---|---|---|
| envelope (uit) | 0,398 | | 8,84 | 16,62 | 14 |
| `breath_graded` | 0,497 | 36 / 10, p 6e-6 | 8,36 | 14,15 | 12 |
| envelope + teug-events zonder overlap | 0,507 | 43 / 3 | 7,06 | 9,75 | 6 |

Vier van vier punten gehaald; dF1 > 0 in elk AHI-tertiel. De F1-winst is robuust (precisie 0,53 ->
0,65, recall 0,41 -> 0,48; ook bij IoU 0,5 en typebewust). De MAE-winst van de vervanging is dat
niet (22 nachten beter, 22 slechter; hangt aan een nacht). De vereniging overschat het laagste
tertiel (bias +6,2). Voorbehoud: 35 van de 46 nachten zaten in de trainingsset van het
arousal-U-Net; op de 11 andere dF1 +0,064 (9 / 2) maar MAE 6,90 -> 8,39. MESA heeft hiermee geen
respiratoir ongebruikte nachten meer.

**2. Kliniek, 58 nachten met menselijke AHI** (lezing vooraf; drie exacte duplicaten, n 55 geeft
hetzelfde beeld):

| profiel | MAE | bias | zelfde ernstklasse | mens >= 15, machine < 15 | Spearman |
|---|---|---|---|---|---|
| `aasm_v3_breath_dual` (productie) | 4,03 | -0,95 | 48 | 7 | 0,929 |
| `aasm_v3_rec` | 7,18 | -3,34 | 38 | 10 | 0,858 |
| `aasm_v3_rec` met `breath_graded` | 6,01 | -5,42 | 36 | 13 | 0,920 |
| `aasm_v3_rec` + teug-events zonder overlap | 5,88 | +2,73 | 43 | 3 | 0,906 |

De detectorwissel op `aasm_v3_rec` haalt de lezing niet (klasse 36 < 38; gepaard -1,17, 31 / 27,
p 0,49). Productie is beter dan beide (p 0,0007). Dat voordeel is deels apneus via de dubbele
sensor, deels werkpunt: de wissel op `aasm_v3_rec` rekent met strengheid 0,50 en telt op 47 van de
58 nachten te laag. Op 28 nachten met gelijke apneulijst: productie 3,25, wissel 4,61, rec 5,32.

**3. PSG-IPA (5 nachten, 12 scoorders; plafond tussen scoorders 0,667).** Gemiddelde F1 / nachten
met AHI binnen de scoordersspreiding: `aasm_v3_rec` 0,460 / 3; met `breath_graded` 0,527 / 5;
`aasm_v3_breath_dual` 0,537 / 3.

**4. Duurplafond van 60 s** (`HYPOPNEA_MAX_DUR_S`; 5 PSG-IPA- + 46 MESA-nachten, productieprofiel).
Een reeks zwakke teugen boven 60 s wordt afgekapt en de rest weggegooid: 1087 van 18245
kandidaatreeksen (6,0 %; mediaan 89 s, langste 290 s). Menselijke events boven 60 s: 0 van 539
(PSG-IPA), 0,8 % (MESA). Plafond 90 / 120 / geen: dF1 < 0,002. Bij 103 lange reeksen ligt een
menselijk event in het weggegooide deel dat door niets anders geraakt wordt (ongeveer 2 %). Knippen
in plaats van afkappen geeft 12 % meer hypopneeen; MESA F1 0,525 -> 0,532 (21 beter, 21 slechter;
zonder een nacht +0,002), bias +0,45 -> +1,88, winst alleen in het hoogste tertiel; PSG-IPA op 4
van 5 nachten slechter. Geen aanleiding tot wijziging.

**5. Werkpunt `hypopnea_strictness` op `aasm_v3_breath_dual`.**

| strengheid | MESA F1 (n 46) | MESA MAE | MESA bias | PSG-IPA F1 | PSG-IPA binnen spreiding | kliniek MAE (n 58) | kliniek klasse |
|---|---|---|---|---|---|---|---|
| 0,20 | 0,531 | 8,04 | +2,93 | 0,516 | 0 / 5 | | |
| 0,30 | 0,525 | 7,71 | +0,45 | 0,537 | 3 / 5 | 4,03 | 48 |
| 0,40 | 0,509 | 8,33 | -1,17 | 0,538 | 5 / 5 | 4,40 | 46 |
| 0,50 | 0,490 | 9,26 | -2,84 | 0,527 | 5 / 5 | | |

MESA (hergebruikte nachten, beschrijvend): 0,40 en 0,50 slechter dan 0,30 op 38 van de 46 nachten;
0,20 niet te onderscheiden (25 / 20, p 0,16). Kliniek, lezing vooraf, 0,40 tegen 0,30: geen van de
drie punten gehaald (MAE hoger, klasse 46 < 48, 8 gemiste nachten >= 15 tegen 7); 38 nachten
slechter, 18 beter, p 0,049 (bij weglating van een nacht 0,03 tot 0,07; de richting is vast: 0,40
telt op geen enkele nacht hoger). 0,30 blijft. Wat geen werkpunt oplost: overschatting bij lage en
onderschatting bij hoge AHI (MESA-bias per tertiel bij 0,30: +7,7 / +0,7 / -6,6, in mediaan ongeveer
half zo groot; een orakel per nacht haalt F1 0,543).

Meetmappen: `teug_bevestiging_mesa_20261223`, `teug_kliniek_20261223`, `psgipa_teug_20261223`,
`duurplafond_20261224`, `werkpunt_productie_20261224`, `werkpunt_kliniek_20261224`.

# Nog niet uitgebracht — hypopnee-desaturatie: `desat_global_baseline_min_local_drop_pct` (23-12-2026)

Nieuw profielveld `desat_global_baseline_min_local_drop_pct` (standaard `None` = gedrag ongewijzigd).
`get_desaturation` vervangt de lokale basislijn (P90 van de 120 s voor het event) door de globale
(P95 van de slaap-SpO2) zodra die hoger is. Op een nacht met een lang laag plateau haalt daardoor
elke flowdaling de 3 % zonder dat er een dip is. Met het veld gezet gebeurt de overname alleen als
de lokale daling (lokale basislijn min minimum) minstens die waarde haalt; het werkt samen met het
bestaande `desat_global_baseline_min_local_pct` (beide moeten toelaten) en kan alleen verlagen.
6 toetsen. **Gemeten en weerlegd; geen gewijzigde standaard.**

Aanleiding (PSG-IPA, verkennend, 12 scoorders): op SN2 scoort `aasm_v3_rec` 49 events tegen een
menselijke mediaan van 21; 28 overlappen met geen enkele scoorder, bijna alle hypopneeen met
dezelfde "desaturatie" tegen de globale basislijn. Het bestaande veld op 88 brengt de AHI op 5/5
nachten binnen de scoordersspreiding (was 3/5), maar SN4 verliest F1 (0,304 -> 0,189).

MESA, 150 verse nachten, `aasm_v3_rec`, lezing vooraf vastgelegd, onafhankelijk nagerekend:

| arm | F1 | dF1 (beter / slechter) | MAE | MAE bij ref >= 30 (n 47) | ref >= 15 gescoord < 15 |
|---|---|---|---|---|---|
| uit | 0,3606 | | 10,42 | 20,29 | 21 |
| `..._min_local_pct` = 88 | 0,3466 | -0,0140 (37 / 100) | 11,56 | 22,31 | 29 |
| `..._min_local_drop_pct` = 2,0 | 0,3596 | -0,0010 (66 / 37), p 0,15 | 10,56 | 20,41 | 23 |
| `..._min_local_drop_pct` = 2,5 | 0,3506 | -0,0100 (42 / 95) | 11,40 | 22,04 | 29 |

Geen arm haalt een van de vier punten (F1 beter, MAE niet hoger, MAE bij ref >= 30 niet hoger, niet
meer gemiste diagnoses). Het verlies zit in elk AHI-tertiel. Het profiel scoort op MESA al 7,6 /u te
laag; de overname levert daar meer terechte dan onterechte hypopneeen. De winst op PSG-IPA volgt dus
het teken van de bestaande afwijking en repliceert niet. Niet op klinische nachten gemeten.
Meetmap: `desat_basislijn_mesa_20261223`.

Bijvangst (PSG-IPA, verkennend): het stabiliteitsfilter uitzetten (`stability_filter_cv=0`),
`local_baseline_recovery_anchor` en een lossere lokale-dalingstoets verlagen alle drie de F1 op de
vijf nachten. `PostProcessingRules.stability_filter_enabled` wordt nergens gelezen.

# Nog niet uitgebracht — sensoruitval: `flow_dropout_confirm_baseline` (20-12-2026)

Nieuw profielveld `flow_dropout_confirm_baseline` (`event` standaard, `local`, `local_or_episode`), alleen gelezen onder
`flow_dropout_mode="confirm_desat"`. `event` is het gedrag tot nu toe: de bevestiging leest
`desaturation_pct` van het event, en dat veld rekent tegen de globale basislijn (P95 van de
slaap-SpO2) zodra die hoger is dan de lokale. `local` meet de bevestigende daling opnieuw tegen de
lokale basislijn alleen (P90 van de 120 s voor het event). Eventvelden en hypopneeregel blijven
ongemoeid. Geen gewijzigde standaard. 6 toetsen.

Aanleiding: een klinische nacht waar `none` niet hielp (AHI 23,1 -> 17,2; uitsluiten 8,5; ODI 5,6).
60 van de 100 apneus in thermistoruitval droegen een "desaturatie" van 3 %, maar de patient sliep
vlak op 93-94 % onder een globale basislijn van 96 %: 53 van de 60 rekenden tegen de globale
basislijn, de mediane lokale daling was 1,2 %, 54 overlapten geen ODI-episode.

MESA, 150 verse nachten, `aasm_v3_breath_dual`, onafhankelijk nagerekend:

| arm | F1 | MAE | TP / FP | MAE bij ref >= 30 (n 55) |
|---|---|---|---|---|
| uit | 0,5662 | 8,226 | 14754 / 6986 | 12,549 |
| none | 0,5738 | 7,352 | 14706 / 6018 | 12,591 |
| none + local | 0,5756 | 7,200 | 14685 / 5808 | 12,622 |

`local` haalt drie van de vier vooraf vastgelegde punten: beter dan uit (p 1,7e-6), niet slechter
dan `none` (dF1 +0,0019, p 4,3e-5; 210 FP minder tegen 21 TP), geen overscoring; maar de MAE bij
referentie-AHI >= 30 ligt 0,07 boven die van uit (bij `none` 0,04). Op de letter niet geslaagd. Het
effect komt uit 47 van de 150 nachten; mediaan dF1 is 0. Niet op klinische nachten gemeten.
Meetmap: `flow_dropout_confirm_baseline_mesa_20261220`.

Kliniekmeting van `local` (zelfde 74 nachten, 20-12; `none` identiek aan 19-12): MAE tegen de mens
uit 4,03 / uitsluiten 4,29 / strict 4,13 / none 4,05 / none + local 4,13, ernstklasse 48 in elke arm.
Het doel is op alle vijf de nachten gehaald: de vier nachten met valse thermistorapneus bij een lage
ODI dalen met 69-97 % van wat uitsluiten doet (de aanleiding: 23,1 -> 9,8; uitsluiten 8,5; none
17,2). De prijs: de veiligheidseis is op de letter niet gehaald (+0,11, p 0,41) en `local` is niet
beter dan `none` (+0,08, p 0,31), door twee zware, al onderschatte nachten (61,6 -> 54,4 bij mens
79,0; 41,0 -> 37,1 bij mens 61,1). Daar ligt de lokale basislijn zelf laag. Standaard ongewijzigd.

Derde waarde `local_or_episode` (20-12, 4 toetsen): het veld van het event haalt de drempel (zoals
`event`) EN de lokale daling haalt ze of een episode van de ODI-detector valt in het nazoekvenster.
Bedoeld om de twee zware klinische nachten te sparen die `local` events kostte. MESA, dezelfde 150
nachten als hierboven (hergebruik, geen verse steekproef; uit opnieuw gedraaid en op 150/150 gelijk
tot op eventniveau; onafhankelijk nagerekend, identiek): F1 0,5751, MAE 7,230, TP/FP 14692 / 5862,
MAE bij referentie >= 30 12,615. De vier vooraf vastgelegde punten zijn gehaald: beter dan uit
(dF1 +0,0090, p 1,9e-6, dMAE -0,996), niet slechter dan `none` (+0,0013, p 0,0003), bij referentie
>= 30 minstens de treffers van `local` (10028 tegen 10024) bij geen hogere MAE (12,615 tegen 12,622),
geen overscoring. Kanttekeningen: tegen `local` is de F1 over alle nachten iets lager (-0,0005,
5 beter / 19 slechter, p 0,004) en de winst op de zware nachten is 4 TP tegen 11 FP; bij referentie
>= 30 ligt de MAE van elke bevestigingsarm boven die van uit (hier +0,066) en de bias wordt
negatiever (-2,71 uit, -3,77 none, -3,96 hier, -4,03 local); de armen verschillen onderling op maar
24-31 nachten. AHI ligt op 149 van de 150 nachten tussen `local` en `none` (een nacht 0,2 eronder,
via stap 7b). Niet op klinische nachten gemeten; daar ligt de eigenlijke vraag.
Meetmap: `flow_dropout_confirm_combi_mesa_20261220`.

Kliniekmeting van `local_or_episode` (zelfde 74 nachten, 20/21-12; `local` identiek aan de vorige
meting; onafhankelijk nagerekend): MAE tegen de mens 4,11 (uit 4,03 / none 4,05 / local 4,13),
ernstklasse 48 in elke arm; tegen uit +0,08 (p 0,42), op de letter niet gehaald. De nachten met valse
thermistorapneus dalen even ver als bij `local` (de aanleiding: 23,1 -> 10,0; local 9,8). Het eigen
doel, de twee zware nachten sparen, is niet gehaald: de ene blijft dichter bij `local` (55,6 tussen
54,4 en 59,7, mens 79,0), de andere ligt exact halverwege (88 events tussen 84 en 92). Vooraf
vastgelegde lezing: niet geslaagd. De regel wijkt op 8 van de 74 nachten af van `local` en bevestigt
228 van de 607 events in uitval (local 204, none 364). Standaard blijft `event`.

# Nog niet uitgebracht — sensoruitval: `flow_dropout_confirm_unique` (19-12-2026)

Geen versieverhoging, geen gewijzigde standaard. Nieuw profielveld `flow_dropout_confirm_unique`,
alleen gelezen onder `flow_dropout_mode="confirm_desat"`: `"strict"` (het gedrag van 18-12, de
standaard), `"dropout"` (een gewoon event bezet de desaturatie niet; onder de events in uitval
blijft het een per desaturatie) en `"none"` (elke eigen desaturatie van minstens
`desaturation_drop_pct` volstaat). Uitvoer: `flow_dropout["confirm_unique"]` en `"unique"` in de
tellingen. 6 toetsen erbij (23 in `tests/test_flow_dropout_confirm.py`); de bevroren profielen
dragen het veld met `"strict"`.

Kliniekmeting van `confirm_desat` (strict; 74 nachten, 58 met een menselijke AHI, 18-12): MAE uit
4,03 / uitsluiten 4,29 / strict 4,13, ernstklasse 48/48/48; de vooraf vastgelegde veiligheidseis
(MAE niet hoger dan uit) op de letter niet gehaald, niet significant. Van 299 vervallen events
hadden er 55 een desaturatie die al bezet was.

MESA, 150 verse nachten, `aasm_v3_breath_dual`, vooraf vastgelegd, onafhankelijk nagerekend:

| arm | F1 | MAE | bias | TP / FP | MAE bij ref >= 30 |
|---|---|---|---|---|---|
| uit | 0,5377 | 8,25 | -1,59 | 13673 / 7787 | 10,97 |
| strict | 0,5432 | 7,64 | -2,62 | 13572 / 6992 | 11,23 |
| dropout | 0,5433 | 7,64 | -2,59 | 13582 / 7008 | 11,20 |
| none | 0,5442 | 7,56 | -2,44 | 13642 / 7082 | 10,95 |

Strict tegen uit repliceert (dF1 +0,0055, p 0,0011, ook zonder de beste drie nachten). `none` haalt
de vier vastgelegde punten (tegen strict: bij ref >= 30 +50 treffers en MAE 11,23 -> 10,95; over
alle nachten dF1 +0,0009 en MAE lager; tegen uit p 1,4e-6; overscoring gelijk). `dropout` haalt er
drie (MAE over alle nachten +0,004 boven strict) en verandert weinig. Zwakte: 17 van de 182 events
die `none` behoudt en strict schrapt dragen een "desaturatie" van 25 % of meer (SpO2-artefact); een
bovengrens is niet gebouwd. MESA is vooral neusdrukuitval. Meetmap: `flow_dropout_confirm_unique_mesa_20261218`.

Kliniekmeting van `none` (zelfde 74 nachten, 19-12; strict identiek aan 18-12): MAE tegen de mens
uit 4,03 / uitsluiten 4,29 / strict 4,13 / none 4,05, ernstklasse 48 in elke arm. De veiligheidseis
op de letter net niet gehaald (+0,02, p 0,34). Op drie van de vier nachten met valse
thermistorapneus bij een lage ODI daalt de AHI met meer dan de helft van wat uitsluiten doet; op de
vierde niet (23,1 -> 17,2; uitsluiten 8,5), omdat 60 van de 100 events in uitval daar een eigen
desaturatie dragen. De zware nacht blijft gespaard (61,6 -> 59,7; strict 56,1; mens 79,0). Zes
bevestigde events dragen een "desaturatie" van 36-49 % (SpO2-artefact). Standaard ongewijzigd.

# Nog niet uitgebracht — sensoruitval: werkwijze `confirm_desat` (18-12-2026)

Geen versieverhoging, geen gewijzigde standaard. Nieuw profielveld `flow_dropout_mode`
(`"exclude"` = het bestaande gedrag; alleen gelezen als `flow_dropout_min_s` gezet is, en dat
staat op elk profiel uit). `"confirm_desat"`: de detectie loopt ongemoeid door; een event waarvan
alle dragende sensoren in uitval liggen blijft alleen staan met een eigen desaturatie, en een
desaturatie bevestigt hoogstens een zulk event (`postprocess.confirm_dropout_events`; apneus voor
stap 7b, hypopneeen in stap 8b2). Uitvoer: `flow_dropout["mode"]`, `["confirmation"]`,
`["dropped"]`, en op het event `dropout_confirmation`. 17 toetsen
(`tests/test_flow_dropout_confirm.py`); de bevroren profielen dragen het veld met `"exclude"`.

Aanleiding: 20 klinische nachten (17-12-2026) waar uitsluiten op een nacht met een ODI van 60
98 events wegnam waarvan 91 met een desaturatie.

Gemeten op 149 MESA-nachten die niet eerder voor dit veld gebruikt zijn, `aasm_v3_breath_dual`,
vooraf vastgelegd, onafhankelijk nagerekend
(`/srv/PROJECTS/psgscoring-metingen/flow_dropout_confirm_mesa_20261218/`): tegen uit dF1 +0,0040
(p 0,016; zonder de drie beste nachten p 0,06), MAE 6,99 naar 6,51, treffers −89 tegen valse
events −569 (uitsluiten: −232 tegen −838), hoogste tertiel onveranderd (MAE 9,01 naar 8,99;
uitsluiten 9,22), onderclassificatie gelijk. De vier punten zijn gehaald, het effect is klein en
wordt door weinig nachten gedragen. De regel verlaagt alleen en de bias schuift van nul weg
(−0,66 naar −1,40); bij een referentie-AHI vanaf 30 vervallen 161 events waarvan 130 met een
desaturatie die al bezet was. MESA heeft vooral uitval op de neusdruk; het kliniekprobleem
(thermistor) is hiermee niet gemeten.

# Nog niet uitgebracht — codelezing 11-12-2026, blok 3: stille foute getallen

Geen versieverhoging. Bevindingen: deel C 1–3, 7–10, 14, 15 en deel D 1, 3, 4, 6, 8, 11 van de
codelezing. Onafhankelijk geverifieerd op 12-12-2026; die verificatie vond twee fouten in de
eerste versie van deze wijziging (beeneenheid bij `UV`/`mv`, lange NaN-gaten die apneus werden),
beide hersteld en getoetst.

**Op schone invoer verandert geen event.** 288 runparen (16 synthetische nachten, 15 profielen,
met en zonder aangeleverde arousals) geven dezelfde eventlijst en dezelfde samenvatting, buiten
de velden hieronder en buiten de nachten met een afgekeurde thermistor op een dual-profiel.
Alles is op synthetisch signaal aangetoond; hoe vaak het op echte opnames voorkomt is niet
gemeten.

## Hersteld

- **Afgekeurde thermistor in de tweede sensorpas.** De poort keurde af, maar de tweede pas van
  de dual-profielen gebruikte het ruwe kanaal toch: 90 `thermistor_only`-apneus op een thermistor
  zonder ademsignaal (AHI 60 tegen 0 op de neusdruk). De pas wordt nu overgeslagen,
  `meta.dual_sensor_fallback = {performed: False, reason: "thermistor_rejected"}`. Een nacht met
  afgekeurde thermistor scoort gelijk aan dezelfde nacht zonder thermistor. **Dit verandert de
  AHI op dual-profielen bij een afgekeurde thermistor.** Bijwerking: het opt-in-beleid
  `PSGSCORING_DUAL_SENSOR_CONFIRMATION=thermistor_or_consequence` heeft dan geen bevestigingsstap
  meer (geen profiel zet dat beleid).
- **Mislukte tweede pas** stond als `performed: True`; nu `False` met de fout als reden.
- **Niet-eindige samples in flow.** Tien NaN-samples gaven AHI 0,0 "normal" met `success=True`.
  Korte stukken worden lineair overbrugd; epochs die een stuk van 3 s of langer raken
  (`NONFINITE_GAP_MIN_S`) gaan als artefact de detectie uit, zodat een signaalgat geen apneu
  wordt; een kanaal dat voor meer dan de helft niet-eindig is geeft `success=False`. Alleen de
  kanalen die werkelijk gescoord worden tellen. Velden: `meta.input_checks` en
  `respiratory.input_checks`.
- **Niet-eindige samples in het beenkanaal.** Eén NaN gaf PLMI 0,0 "normal". Zelfde aanpak;
  één onbruikbaar been valt weg en het andere telt door (`legs_dropped_nonfinite`).
- **Hypnogram langer of korter dan het signaal.** Geen controle: 360 epochs op 90 minuten
  halveerde de AHI. Meer dan één epoch verschil wordt gemeld in `meta.hypnogram_check`; een
  overschot wordt afgekapt, samen met de artefact-epochs en aangeleverde arousals voorbij het
  signaaleinde.
- **Beeneenheid.** De pijplijn liet `analyze_plm` de eenheid raden; één elektrodesprong van
  20 mV gaf PLMI 0,0. Rekende MNE het kanaal om (factor uit `_raw_extras`, niet de tekst in
  `_orig_units`), dan gaat `"V"` mee; anders blijft het `"auto"`. `plm.summary.leg_unit` zegt
  welke.
- **Houdingskanaal in mV of µV.** De nachttabel en de split-night-positie krijgen het kanaal
  teruggeschaald naar recordercodes, ook zonder codetabel; de split-night krijgt de codetabel.
  `_map_position_signal` noemt iets niet meer "coded" als afronden gemeten niveaus samenvoegt of
  een niveau op een halve waarde ligt. **Niet hersteld, bewust:** de respiratoire detectie krijgt
  het ruwe kanaal zoals voorheen, dus op een mV-kanaal blijft de basislijnreset bij een
  houdingswissel uit. Dat rechtzetten verandert de detectie en vraagt een meting.
- **RDI zonder arousalbron.** `rera_index` en `rdi` zijn `None` met `rera_measured: False`
  wanneer er geen arousalbron was (geen aangeleverde arousals en een profiel dat de arousaltak
  niet aansluit, of een mislukte detectie). Voorheen 0,0 en RDI = AHI. Geldt ook per
  split-night-segment. **Dit raakt het leveringsoppervlak:** op `aasm_v3_rec` zonder aangeleverde
  arousals is de RDI nu leeg. YASAFlaskified zet een lege RDI nog om naar 0 (verslag en
  resultatenpagina) en moet `rera_measured` lezen vóór de pin omhoog gaat.
- **`ahi_csr_corrected`** telde de kale `uncertain` mee en kon boven `ahi_total` uitkomen; nu
  dezelfde eventset als de AHI.
- **Centrale-instabiliteitsindex** was altijd leeg (het interval werd op de verkeerde plaats
  gezocht). `postprocess.central_instability` is nu gevuld: een nieuw getal in de uitvoer.
- **Intervalsweep.** Een arm zonder AHI telde als 0,0; nu valt hij buiten het interval met reden.
- **Arousalwrapper.** `run_arousal_respiratory_analysis` meldde `success=True` bij een mislukte
  detectie; nu `False` met de fout. `detector` zei "lgbm" ook als de classifier niet gedraaid
  had; nu "rules". Mislukte afleidingen staan in `failed_derivations`.
- **README.** Twee voorbeelden gaven een `TypeError` (`arousal_detector=` is geen argument van
  `run_pneumo_analysis`); `[ml]` staat nu als vereist voor de klinische profielen.

## Nieuw

- `respiratory.summary.ahi_reliable`: False onder 30 minuten slaap. Het getal blijft staan.
- `utils.repair_nonfinite`, `utils.nonfinite_gap_epochs`.

## Blok 4 — bouwdeel: vier meetvlaggen (alle default uit) en twee kleine herstellingen

Bevindingen C 4–6 en D 5, 9. Met de vlaggen uit verandert er niets (suite, bevroren
profielsnapshots met alleen de vier nieuwe sleutels, en een hervergelijking oude tegen nieuwe
code op zes synthetische nachten × zeven profielen). **Geen van de vier is gemeten op echte
opnames; geen ervan staat op een profiel aan.**

- `spo2_dropout_margin_s` (None): samples binnen die marge van een SpO2-uitval op NaN, één keer
  vóór elke afnemer (`spo2.mask_dropout_margin`). Synthetisch maakte de rimpel van MNE's
  opbemonstering rond een uitval een desaturatie en een valse minimum-SpO2. 5 s is bij een
  uitval naar 0 niet genoeg voor de min-SpO2 (94,6 blijft staan); 15 s wel.
- `desat_lookback_window` (False): `detect_desaturations` kijkt 60 s terug in plaats van
  vooruit. Verandert de ODI.
- `single_channel_rhythm_amp_floor` (None): in de ritmetak van de eenkanaalsfallback tellen
  alleen eventteugen boven die fractie van de mediane basislijnteug. Verandert de subtypering.
- `csr_band_fixed_rate` (False): de Cheyne-Stokes-envelope wordt eerst naar ongeveer 4 Hz
  gemiddeld; de band is dan op elke samplefrequentie 0,005–0,05 Hz. Op 32 en 100 Hz neutraal in
  de proef, op 256 Hz niet.
- **Hersteld:** `detect_desaturations` gaf `ValueError: invalid origin` wanneer `int(sf*60)`
  oneven is (0,25 Hz, 1,25 Hz, 31,25 Hz). Op een even venster ongewijzigd.
- **Nieuw veld:** `snore.summary.snore_measure_informative: False` en
  `snore_threshold_method: "own_p60"`. De snurkdrempel is het 60e percentiel van de eigen
  verdeling, dus `snore_pct_tst` is per constructie 40 %. De getallen blijven staan;
  YASAFlaskified toont ze nog op het verslag.
- **Niet gebouwd:** de ECG-inspanningstoets (D2). Eerst tellen hoe vaak de "dual"-tak op echte
  ECG's vuurt.

## Blok 4 — meting van de vier vlaggen op MESA (60 nachten, 12-12-2026)

Preregistratie `docs/blok4_meetvlaggen_preregistratie_20261212.md`, resultaat
`docs/blok4_meetvlaggen_resultaat_20261212.md` (onafhankelijk nagerekend). Geen vlag aangezet.

- `spo2_dropout_margin_s` (5 en 15 s): veilig voor de events, niet beter (ΔF1 mediaan 0).
- `desat_lookback_window`: geen uitspraak; richting op ODI4 ongunstig (p = 0,056).
- `single_channel_rhythm_amp_floor`: te weinig data op MESA (2 eenkanaalsnachten).
- `csr_band_fixed_rate`: eventlijst ongewijzigd; `csr_detected` 6 → 3 nachten, geen referentie.
- ECG-inspanningstoets: 119 van 16 645 aanroepen False (0,71 %).
- **Bevinding:** op 12 van de 60 nachten is `min_spo2` 50,0–50,2 %. Op de twee nagekeken nachten
  is dat doorschot van het opsampelen naar 256 Hz rond een stap van 0 naar de meetwaarde, niet
  de sensor. De marge verbergt het maar herstelt het niet zuiver; het herstel hoort bij het
  laden. Niet gebouwd, niet gemeten op kliniekdata.

## Blok 5 — onderhoud (codelezing 11-12-2026)

Geen wijziging aan de detectie van respiratoire events. Onafhankelijk nagekeken; een
hervergelijking oude tegen nieuwe code (synthetische nachten, `aasm_v3_rec` en `mesa_shhs`) gaf
alleen de verschillen die hieronder staan.

**Wat op een bestaande nacht kan veranderen bij herrekening**

- **Arousals op een nacht zonder respiratoire events (D13).** `correlate_arousals_to_respiratory`
  gaf dan een lege samenvatting: `n_spontaneous_arousals` 0 en `spontaneous_arousal_index` 0,0,
  ook als er arousals waren, en de events kregen geen `type`. Nu telt elke arousal als spontaan.
  Gevolg: die twee getallen, `clinical_interpretation`, de PLM-arousaltelling en de
  split-night-deelindices zijn op zulke nachten niet meer nul of leeg.
- **Kin-EMG-kanaalkeuze (D12).** De tokens "kin" en "ment" tellen alleen nog aan het begin van
  een woord of na een voorvoegsel (sub, sous, onder, unter, linker, rechter, boven, supra, inter,
  l, r). "Movement", "Skin Temp", "Akin", "Statement" en "Segment" worden geen kin-EMG meer;
  "Kin", "Kinn", "Mentalis", "Submental", "Onderkin", "LKin" blijven het. Geldt voor
  `detect_channels` en voor de terugval in de pipeline. Niet opgelost: "Kinetic", "Mentor",
  "Machine" (via "chin") en elk kanaal met kaal "EMG" in de naam.
- **Cachesleutel van de voorbewerking (C12)** draagt nu ook `STAGE_BASELINE_PARTIAL_EPOCHS` en
  `LINEARISE_AFTER_DC_REMOVAL`. Een intervalarm erfde die waarde van het primaire profiel. De
  kop-AHI verandert niet; `ahi_interval` (en `ahi_dual.rule_1a` op `mesa_shhs`/`chicago_1999`)
  kan verschuiven op nachten waar het hypnogram de opname niet dekt. Niet gemeten op echte nachten.

**Nieuw (alleen toegevoegd)**

- `ahi_interval.headline_ahi` en `headline_in_interval`: de definitieve kop-AHI en of die binnen
  het interval valt (C11). Het interval zelf is niet aangepast.
- `heart_rate.summary.tachycardia_s` en `bradycardia_s`: seconden slaap boven 100 en onder
  50 bpm. `n_tachycardia`/`n_bradycardia` blijven staan; dat zijn aantallen samples en ze hangen
  van de samplefrequentie af (D20).

**Robuustheid**

- Een niet-numerieke `PSGSCORING_AROUSAL_LGBM_THRESHOLD` (bijvoorbeeld `0,6`) brak
  `import psgscoring`; nu een `RuntimeWarning` en de standaard 0,60 (D22).

**Dode code en scripts (D19, D23)**

- Weg: `arousal.RERA_FLOW_LIMIT_THR`, `arousal.ALPHA_BAND`, `ecg_effort.QRS_SEARCH_WINDOW_S`,
  `arousal_unet.SLEEP` (geen lezer in pakket, scripts, bench, toetsen of YASAFlaskified).
- Weg: `scripts/validate_ptt_sn3.py` (importeerde het niet-bestaande `psgscoring.ptt`) en
  `scripts/release_v0.4.2/`.
- `detect_reras` blijft staan, met in de docstring dat hij in de praktijk niets vindt (D10).

**Toetsen (D16)**

- Het U-Net had geen toets waarin het iets vindt (de bestaande draaide op witte ruis). Nieuw: een
  synthetische nacht met zes inbraken, in µV en in volt. Vangt "vindt niets" en tijdasfouten;
  vangt geen verwisselde kanalen.
- PLM op het productiepad (volt, `leg_unit="auto"`); de voorwaardelijke assert in
  `test_plm.py` is hard gemaakt.
- Geen script importeert een `psgscoring`-module die niet bestaat.

**Packaging en CI (D17)**

- `lightgbm>=4.0` (was 3.0; de boosters zijn v4 en alleen 4.x is getest). Nieuwe extra `xlsx`
  (`openpyxl`) voor de DOMINO-lezer. De CI installeert nu ook `plot` en `xlsx`, zodat de zes
  toetsen die stil werden overgeslagen draaien. `make install` installeert `[test,ml]`.
- Niet aangeraakt: `publish.yml` (installeert geen `plot`/`xlsx`; `workflow_dispatch` vanaf een
  willekeurige branch, D18) en `yasa` in de extra `full` (het pakket importeert yasa niet).

**Documentatie (C13, C21, D24)**: verouderde commentaar en docstrings rechtgezet.

**Niet gedaan in dit blok:** C16 (tegengestelde conventie voor ontbrekende confidence), C17–C20,
D7 (vlak kanaal onder het U-Net), D14 (numeriek hypnogram), D15 (trainingsscripts), D21
(inerte knoppen onder het U-Net), D25 (NSRR-vraag, voor de eigenaar).

## Nazorg na de eerste push (12-12-2026) — CI was rood op twee punten

- **Golden-basislijn opnieuw gezegend, alleen op `resp.rdi`.** Zeven van de negen synthetische
  gevallen hadden `rdi` als getal en geven nu `None`: dat is de wijziging van blok 3 (RDI leeg
  zonder arousalbron, `rera_measured` False). `cms_arousal` (arousals extern meegegeven) en
  `arousal_autodetect_breath` zijn ongewijzigd. Geen ander veld verschilt. De golden-toets draait
  alleen met `PSGSCORING_GOLDEN=1` en was bij blok 3 lokaal niet gedraaid; de eerdere zin "geen
  event verandert op schone invoer" klopt, maar de basislijn had toen al herijkt moeten zijn.
- **Twee scripts lazen alleen op Python 3.12** (geneste aanhalingstekens en een backslash in een
  f-string): `scripts/arousal_unet_replicatie.py` en `scripts/subtype_agreement_mesa.py`. De nieuwe
  toets die elk script ontleedt, viel daardoor op 3.9, 3.10 en 3.11. De uitvoer van beide scripts
  is ongewijzigd. Alle 332 gevolgde Python-bestanden ontleden nu als 3.9.

## Niet gedaan

- `unit`-parameter voor `detect_arousals` (raakt de LGBM-kenmerken, dus de detectie).
- Bevinding uit de verificatie, bestond al: op `mesa_shhs` telt `position.summary.n_events_per_pos`
  meer events dan de eventlijst. Niet uitgezocht.
- Geen toets op de intervalsweep-wijziging en op `failed_derivations`.

---

# v0.40.1 — 2026-11-30 — hypoxic burden: het vaste plafond van 150 is vervangen door een signaaltoets; ernstfiguur met logaritmische assen

## Gewijzigd — wanneer de hypoxic burden geen getal krijgt

Volledige meting en beperkingen: `docs/hypoxic_burden_signaaltoets_20261130.md`.

- **Het plafond van 150 %·min/u is weg** (`HYPOXIC_BURDEN_MAX_PLAUSIBLE` bestaat niet meer). Op
  306 diagnostische PSG's van de eigen kliniek hield het het getal tegen bij 34 van de 101
  nachten met een AHI van 30 of meer; bij 31 daarvan was hoogstens 10 % van de slaaptijd
  onbruikbaar, en het weglaten van de onbruikbare seconden veranderde het getal niet
  (verhouding 0,91 tot 1,04). Omgekeerd liet het negen nachten met meer dan 10 % onbruikbaar
  signaal door.
- **Nieuw: een signaaltoets.** `spo2_bad_signal_fraction(spo2, sf, hypno)` geeft het aandeel van
  de slaaptijd waarin de SpO2 (mediaan per seconde) buiten 50–100 % ligt of ontbreekt, met 5 s
  marge rond elke rand van een uitval. Boven `HYPOXIC_BURDEN_MAX_BAD_FRACTION` (0,10) is
  `hypoxic_burden` `None`, met het getal in `hypoxic_burden_raw` en de reden in
  `hypoxic_burden_unreliable`. Geldt voor `compute_hypoxic_burden` (beide basislijnmethodes) en
  `compute_hypoxic_burden_oximetry`.
- **Wat verandert in de uitvoer:** `hypoxic_burden`, `hypoxic_burden_variants[*]` en
  `spo2.summary.hypoxic_burden` krijgen een getal boven 150 waar het signaal bruikbaar is, en
  worden `None` onder 150 waar het dat niet is. Op het kliniekcohort: 12 nachten zonder getal
  in plaats van 34 (gemeten met de bibliotheekfunctie op de opnames zelf). Nieuwe velden
  `spo2_bad_fraction` (zodra een burden berekend is) en
  `spo2.summary.hypoxic_burden_spo2_bad_fraction`. De tekst van `hypoxic_burden_unreliable` is
  anders. Geen AHI, ODI of event verandert. Golden 9/9 en de bevroren profielsnapshots
  ongewijzigd.
- **Hersteld:** `compute_hypoxic_burden_oximetry` gaf 0,0 terug als er geen desaturaties
  gevonden werden, ook wanneer driekwart van de nacht geen signaal had. Dat pad loopt nu door
  dezelfde toets.
- **Beperkingen.** De toets ziet geen ruis die binnen 50–100 % blijft; de opname die het
  plafond motiveerde (26-08, burden 243 op een ruizige SAO2) is niet opnieuw getoetst en heeft
  nu geen vangnet. Een sprongtoets is gemeten en niet opgenomen: ze veranderde geen enkele
  beslissing en de sprongen zitten in de zwaarste nachten. De grens van 10 % is op hetzelfde
  cohort gekozen (één oximetertype) en niet op andere data bevestigd. Van de 12 tegengehouden
  nachten zijn er 3 waar het getal op de gebruikte wankelheidsmaat niet afwijkt.
- Tests: `tests/test_hypoxic_burden_guard.py` herschreven (19 tests; de tests op het nieuwe
  gedrag faalden op de code van 0.40.0), drie oudere tests aangepast. Onafhankelijk nagekeken;
  de bevindingen (het nulpad van de oximetrie, een falende toets die de burden meenam, de
  bewoording van de reden, ongedekte grens en marge) zijn verwerkt.

## Toegevoegd — ernstfiguur met logaritmische assen

- `plot_severity_map(..., scale="log", labels=None, decimal=",")`. Op lineaire assen ligt de
  helft van een kliniekcohort in de hoek linksonder. `scale="log"` zet beide assen logaritmisch
  (ondergrens 1, met een tik "< 1"); `labels` laat de aanroeper de vier klassenamen en
  astitels leveren (voor vertaalde verslagen). Standaard blijft `scale="linear"`: bestaande
  aanroepen geven dezelfde figuur. Een onbekende `scale` of een ander aantal klassen dan vier
  geeft een ValueError.

## Documentatie

- README: de twee F1-waarden van hetzelfde profiel op PSG-IPA komen uit verschillende runs
  (mediaan tegenover gemiddelde) en staan nu zo benoemd; de U-Net-rij op PSG-IPA meldt dat de
  set al bij de ontwikkeling gebruikt was; MESA n = 140 heet niet langer een verse steekproef;
  omvang en modulelijst bijgewerkt.

# v0.40.0 — 2026-11-29 — rapportmaten voorbij de AHI (oximetrie-burden, ΔHR, endotype-aanwijzingen, arousal burden); het rapportgetal van de hypoxic burden volgt de gepubliceerde definitie; codelezing 10-11: vier bevindingen gerepareerd; drie velden default uit (ademteugmasker 2x, sensoruitval)

Aanleiding: een volledige lezing van de bibliotheek (alle modules en tests). Elke reparatie
heeft tests die eerst faalden (nagelopen tegen de code van HEAD) en is onafhankelijk
nagekeken: op 5 synthetische opnames x 4 profielen zonder split-night is de volledige uitvoer
identiek aan 0.39.0. Golden 9/9 ongewijzigd door de codelezing (wel door de wijziging van 29-11
hieronder); de bevroren profielsnapshots kregen alleen de
nieuwe sleutel `PEAK_MASK_SAME_SCALE: false`.

## Gewijzigd 29-11-2026 — het gerapporteerde hypoxic-burden-getal (beslissing Bart)

- **Het rapportgetal volgt de gepubliceerde definitie.** Nieuw profielveld
  `hypoxic_burden_method` (`"percentile"` | `"azarbarzin"`, legacy-sleutel
  `HYPOXIC_BURDEN_METHOD`); `"azarbarzin"` op alle profielen behalve `mesa_shhs` en
  `chicago_1999`. **Wat verandert:** `hypoxic_burden`, `spo2.summary.hypoxic_burden` en
  `hypoxic_burden_method` op de klinische profielen. Op 11 MESA-nachten lag het oude getal op 9
  nachten hoger, vaak rond het dubbele (bijvoorbeeld 69 tegen 22). Het oude getal staat in
  `hypoxic_burden_variants["percentile"]`. Geen AHI, ODI of event verandert. De bevroren
  profielsnapshots kregen alleen de nieuwe sleutel met de oude waarde.
  **Golden: 6 van de 9 synthetische gevallen opnieuw gezegend, alleen op `spo2.hypoxic_burden`**
  (`apnea_clean` en `mv_scale_effort` 0,22 → 15,79; `hypopnea_clean` en `cms_arousal` 6,33 → 3,16;
  `flat_dropout` 0,17 → 12,63; `spo2_dropout` 6,5 → 3,24). Mislukt de gepubliceerde definitie,
  dan rapporteert de pipeline de eigen methode met haar eigen label en `fallback_reason`. De
  reden van een leeg getal (plafond) staat nu ook in `spo2.summary.hypoxic_burden_unreliable`.
  `docs/meet_hypoxic_burden_varianten.py` draait zonder `window_method` nu het nieuwe venster.
- **Het zoekvenster van `baseline_method="ensemble"`/`"azarbarzin"` is hersteld.** De afvlakking
  vulde de randen met nullen aan, waardoor het dal van de gemiddelde kromme altijd op een rand
  van het segment lag en het venster tot ±60 s liep of terugviel op ±30 s (gemeten: een rand op
  4 van 5 PSG-IPA-opnames en 8 van 12 MESA-nachten). Nieuwe parameter `window_method`:
  `"flanking"` (standaard: afvlakking met randopvulling, eerste relevante dal na het eventeinde,
  eerste piek links en rechts) of `"global"` (het oude venster, om eerdere metingen na te
  spelen). De uitvoer meldt `window_method` en `window_source`. **Wat verandert:** elke aanroep
  met `baseline_method="ensemble"` of `"azarbarzin"` zonder `window_method`. Een onbekende waarde
  geeft een ValueError.

## Toegevoegd 29-11-2026 — rapportmaten voorbij de AHI (geen index of event verandert)

Aanleiding: een voordracht over fenotypes en endotypes van OSA en een literatuursearch naar wat
daarvan uit een routine-PSG te berekenen is. Volledige beschrijving, keuzes van de bibliotheek
en bronnen: `docs/voorbij_de_ahi_20261129.md`. De maten in deze sectie zijn uitvoer-additief; een
toets vergelijkt de volledige uitvoer met een run waarin de nieuwe stappen uitgeschakeld zijn.
Twee keer onafhankelijk nagekeken; de bevindingen zijn verwerkt, elk met een test die eerst
faalde.
Tests: `tests/test_beyond_ahi.py` (72).

- **Hypoxic burden uit de oximetrie alleen** (`spo2.compute_hypoxic_burden_oximetry`, naar
  Esmaeili 2023): automatisch gevonden desaturaties, gesynchroniseerd op het dal, zonder
  eventlijst. In de uitvoer als `hypoxic_burden_variants["oximetry"]` (2 %) en
  `["oximetry_3pct"]`. Het niveau is niet uitwisselbaar met de eventgebonden burden.
- **Alle definities van de hypoxic burden naast elkaar** in `hypoxic_burden_variants`:
  `azarbarzin`, `percentile`, `oximetry`, `oximetry_3pct`.
- **ΔHR** (`ancillary.compute_event_delta_hr`, Azarbarzin 2021): hoogste puls na het event in
  een patiënt-eigen venster min laagste puls tijdens het event. Uitvoer `delta_hr` en
  `heart_rate.summary.event_delta_hr_bpm`. Naast, niet in plaats van, de hartslagstijging
  volgens Huang 2026. De vensterconstructie is een reconstructie.
- **Endotype-aanwijzingen** (`beyond_ahi.compute_endotype_clues`, `endotype_clue_rows`):
  de score van Edwards voor een lage arousaldrempel (gevalideerd) en beschrijvende getallen
  voor loop gain, collapsibiliteit en spierrespons (zonder score), plus eventduur per type en
  stadium. Uitvoer `endotype_clues`.
- **Arousal burden** (`beyond_ahi.compute_arousal_burden`, Shahrbabaki 2021): cumulatieve
  arousalduur als percentage van de slaaptijd. Uitvoer `arousal_burden` en
  `arousal.summary.arousal_burden_pct`.
- **Ernstfiguur** (`phenotype_plot.plot_severity_map`, vraagt matplotlib): één studie in het
  vlak AHI × hypoxic burden tegen een referentiepopulatie.
- **Ventilatory burden: bron rechtgezet.** De maat is van Parekh e.a. (AJRCCM 2023); de
  docstring schreef ze aan een andere groep toe. Onze berekening is niet het gepubliceerde
  algoritme: `ventilation.VB_METHOD`, `VB_NORMATIVE_MAX_APPLIES = False` en
  `respiratory.summary.ventilatory_burden_method` zeggen dat nu. Het getal zelf is ongewijzigd.

Nog niet geleverd: YASAFlaskified leest deze velden niet.

## Gerepareerd

- **Split-night deelde door een andere noemer dan de nacht.** `split_night.segment_summaries`
  riep `_compute_summary` aan zonder noemer en viel terug op `"artifact_free_sleep"`, terwijl de
  klinische profielen sinds 0.38.0 door de volle slaaptijd delen (`index_denominator="sleep"`).
  De segmentfuncties (`segment_summaries`, `segment_indices`, `segment_denominator_h`,
  `segment_arousals`, `segment_rdi`, `segment_plm`) nemen nu `denominator` aan en
  `segment_spo2` neemt `index_denominator` aan; de pijplijn geeft de noemer van het profiel
  door. Default van de functies = het oude gedrag. **Wat verandert:** op een klinisch profiel
  met artefact-epochs daalt de segment-AHI (en arousal-, RDI- en PLM-index per deel) naar de
  noemer van de nacht, en `tst_minutes`/`nrem_min` per segment tellen de artefact-epochs weer
  mee. Omdat `postprocess.csr_therapy_contradiction` de segment-AHI leest (drempels 15 en 5),
  kan ook die melding omslaan. `mesa_shhs` en `chicago_1999` ongewijzigd. `segment_spo2` volgt
  `spo2_index_denominator`; dat staat op elk profiel al op "sleep", dus daar verandert niets.
  Tests: `tests/test_split_night_denominator.py` (9).
- **KeyError in de RIP-paarpoort op de niet-schaalvrije tak.** De melding bij een energieratio
  boven 100 las `breath_fraction`, een sleutel die `assess_rip_channel` alleen op de schaalvrije
  tak zet. Op `mesa_shhs` en `chicago_1999` gaf dat een KeyError zodra beide banden hun eigen
  toets doorstonden; de pijplijn ving die op en liet de hele kwaliteitsstap leeg. De ademfractie
  wordt nu voor de tekst uitgerekend. **Wat verandert:** op die opnames geeft de poort weer
  `single-channel` (het gedrag van vóór 19-08-2026, toen de melding erbij kwam) in plaats van
  een foutmelding zonder poort. **Dit raakt de bevroren profielen**: op een opname met
  energieratio > 100 waar beide banden de legacy-toets halen, liep de classificatie sinds 19-08
  bilateraal door; nu weer enkelkanaals. In een proef (thorax x30 op `mesa_shhs`) bleven de
  types gelijk en zakten de confidences van 0,95/0,90 naar 0,55/0,65, wat `oahi_conf60` en de
  sweep kan verschuiven. Reproductiecijfers op `mesa_shhs` van na 19-08 kunnen op zulke
  opnames dus bewegen. Tests: `tests/test_rip_pair_legacy_gate.py` (5).
- **Eén definitie van slaap.** `utils.is_sleep` is nu: N1, N2, N3 of R (of 1-4). Tot nu toe
  telde `is_sleep` "ART", "?" en None als slaap, las `indices.tst_hours` alleen tekstlabels, en
  telde `!= "W"` in `_compute_summary`, de PLM-stap en de houdingsanalyse numeriek waak (0) als
  slaap. `hypno_to_numeric` (waar `build_sleep_mask`, de snurk- en de SpO2-maskers op
  draaien) laat een numeriek hypnogram nu ongewijzigd door in plaats van elk label -1 te maken.
  Op de vijf labels die YASA levert verandert er niets; op hypnogrammen met andere labels wel.
  Tests: `tests/test_sleep_definition.py` (24).
- **De effortband werd op ECG-indices gesneden.** `respiratory._get_ecg_assessment` rekende de
  eventgrenzen om naar de ECG-frequentie en gebruikte ze ook voor thorax en abdomen. Bij gelijke
  frequenties (de pijplijn, via MNE) klopt dat; bij ongelijke lag het venster verkeerd en werd
  de band bovendien op de verkeerde frequentie gelezen. `ecg_effort_assessment` neemt nu
  `effort_sf`, `effort_onset_idx` en `effort_end_idx` aan. Geen verandering bij gelijke
  frequenties. Tests: `tests/test_ecg_effort_sample_rates.py` (5).

## Gebouwd, default uit: `peak_mask_same_scale`

Het ademteugmasker van de hypopneedetectie deelt de teugamplitude (piek-tot-dal van het
bandgefilterde RUWE kanaal) door de basislijn van de envelope. Gemeten op een zuivere sinus:

- **één flowkanaal**: verhouding 2,0 bij rustige ademhaling, bij elke eenheid. "Onder 0,70"
  vraagt dan ongeveer 65 % daling in plaats van 30 %;
- **apart drukkanaal (de klinische montage)**: de envelope komt van het wortel-gelineariseerde
  signaal, de teugamplitude niet. De verhouding schaalt met de wortel van de eenheid: 0,05 bij
  schaal 1e-3, 1,64 bij 1, 16 bij 100. Het ademteugmasker is dan leeg, of dekt bij schaal
  0,01-0,1 vrijwel de hele opname (99,8 % op regelmatige ademhaling). Dezelfde klasse fout als
  de RIP-poort die de EDF-eenheid mat. **Dit is bestaand gedrag en hier NIET veranderd.**

Het masker staat nu in `respiratory._peak_mask`. Met `peak_mask_same_scale=True` is de
amplitude van een teug de mediaan van de envelope over die teug, uit dezelfde reeks als de
basislijn: verhouding 1,0 bij rustige ademhaling, op beide montages, bij elke eenheid.
**Default `False` op alle profielen**: aanzetten verschuift de hypopneedetectie op elke opname
en hoort eerst gemeten te worden op PSG-IPA en MESA. Open vraag vóór die meting: in welke
eenheid het drukkanaal van de kliniek-EDF's staat, want dat bepaalt of het masker vandaag
leeg is of juist alles dekt. Tests: `tests/test_peak_mask_same_scale.py` (13).

**Gemeten 13-11-2026 en weerlegd** (30 MESA-nachten en PSG-IPA, veld uit tegen aan, lezing vooraf
vastgelegd, onafhankelijk nagerekend). Op `aasm_v3_rec` daalt de mediane F1 van 0,451 naar 0,310
(26 van 30 nachten slechter), de AHI-bias gaat van -5,8 naar -11,0 /u en de hypopneeën halveren.
De aanname "verhouding 1,0 bij rustige ademhaling" klopt niet op echte opnames: de basislijn
(95e percentiel) ligt ongeveer drie keer boven de mediane envelope. Het veld blijft uit.

## Gebouwd, default uit: `peak_mask_breath_baseline`

Opvolger van `peak_mask_same_scale`. De amplitude van een teug wordt gedeeld door de mediaan van
de amplitudes van de voorgaande teugen (venster 120 s, onderste kwartiel weggelaten, minstens 5
voorgangers; anders verhouding 1,0). Teller en noemer komen uit dezelfde reeks, dus het masker
hangt niet meer van de eenheid af. Sluit `peak_mask_same_scale` uit (ValueError). **Default
`False` op alle profielen; geen enkele uitkomst verandert.** Golden 9/9 ongewijzigd; de bevroren
profielsnapshots kregen alleen de sleutel `PEAK_MASK_BREATH_BASELINE: false`. Tests:
`tests/test_peak_mask_breath_baseline.py` (17).

Gemeten 13-11-2026, veld uit tegen aan, referentie het NSRR-label met 3 % desaturatie of arousal,
lezing vooraf vastgelegd, onafhankelijk nagerekend. Eerst 30 MESA-nachten en PSG-IPA, daarna een
replicatie op de overige 120 nachten van de vaste steekproef van 150:

| `aasm_v3_rec` | 30 nachten | 120 nachten (replicatie) |
|---|---|---|
| mediane F1 uit → aan | 0,451 → 0,462 | 0,429 → 0,473 |
| gepaarde dF1, mediaan | +0,012 | +0,016 |
| beter / slechter / gelijk | 20 / 9 / 1 | 82 / 28 / 10 |
| eenzijdige Wilcoxon | p 0,002 | p 1,2e-9 |
| gemiddelde AHI-bias (/u) | -5,84 → -5,07 | -5,28 → -4,42 |

Op de 120 nachten stijgt de F1 in alle drie de AHI-tertielen, stijgen precisie en recall
allebei, en gaat het aantal nachten in de juiste ernstklasse van 68 naar 75. Op
`aasm_v3_breath_dual` blijven AHI, F1 en intervallen identiek (de teugdetector vervangt daar de
envelope-hypopneeën).

Waarom het veld toch uit blijft:

- **ongeveer de helft van de winst is "meer hypopneeën"** in een profiel dat ondertelt
  (7691 → 8339); bij gelijk aantal events blijft een mediane dF1 van +0,007 over (p 8e-5);
- **het veld vervangt de hypopneeset** in plaats van hem te verfijnen: 8410 events gelijk, 4514
  alleen zonder en 5162 alleen met het veld; hypopneeën worden korter (mediaan 22,0 → 19,6 s);
- **PSG-IPA**: geen opname wisselt van status (3 van 5 binnen de scoordersspreiding), maar de
  gemiddelde absolute afwijking van de scoordermediaan groeit van 1,51 naar 1,89 /u;
- **tegen het 4 %-label** groeit de overtelling (+4,81 → +5,67 /u) en daalt de juiste
  ernstklasse van 52 naar 48 nachten;
- op `aasm_v3_breath_dual` verschuiven de subtypelabels (49 van 120 nachten) en daalt de RDI van
  33,3 naar 30,3 /u; er bestaat geen RERA-referentie, dus dat is een verschuiving, geen oordeel;
- de herstelcorrectie van de basislijn werkt niet op dit pad, het venster kent geen slaap- of
  artefactmasker, en de steekproef van 150 is voor eerdere metingen hergebruikt.

Het venster van 120 s is niet afgesteld; een andere waarde is een nieuwe meting op andere nachten.

## Gebouwd, default uit: `flow_dropout_min_s` (sensoruitval op een flowkanaal)

Aanleiding: bij een herrekening van klinische nachten lag de thermistor op 9 nachten meer dan 20 %
van de opname vlak terwijl de thermistorpoort hem goedkeurde; de vereniging van thermistor- en
drukapneus telde op die stukken honderden apneus van 10 s.

Met `flow_dropout_min_s` (seconden; `None` = uit op elk profiel, **geen enkele uitkomst
verandert**) doet een flowkanaal dat langer dan die duur vlak ligt daar niet mee aan de
eventdetectie (`respiratory._sensor_dropout_mask`). Het onderscheid met een echte apneu is de duur:
de waarde moet boven `apnea.max_duration_s` liggen (anders ValueError); 120 s is de bedoelde stand.
"Vlak" is schaalvrij (std per blok van 4 s onder 5 % van het 90e percentiel van het kanaal in
slaap) en een blok is pas uitval als er ook geen ademritme in zit (`_breath_rhythm`:
autocorrelatiepiek bij 2-10 s). Elk kanaal wordt apart beoordeeld; uitval op het hypopneekanaal
gaat ook naar de ademteugdetector. De uitvoer `respiratory["flow_dropout"]` geeft per kanaal de
blokken, de uitgesloten slaaptijd en hoeveel vlakke blokken het ritme behield. De noemer van de
index verandert niet. Golden 9/9 ongewijzigd; de bevroren profielsnapshots kregen alleen de sleutel
`FLOW_DROPOUT_MIN_S: null`. `scripts/validate_mesa.py` geeft `flow_dropout` door. Tests:
`tests/test_flow_dropout.py` (32).

Drie versies, elk gemeten op 150 andere MESA-nachten (veld uit tegen 120 s, tegen menselijke
events, lezing telkens vooraf vastgelegd, onafhankelijk nagerekend). Alleen de gepaarde verschillen
zijn tussen de kolommen vergelijkbaar.

| `aasm_v3_breath_dual` | v1 signaalgrootte | v2 + slaapreferentie, masker naar teugdetector | v3 + ritmetoets (deze code) |
|---|---|---|---|
| gem. dF1 (eenzijdige p) | +0,023 (5,8e-8) | +0,017 (1,9e-5) | +0,004 (0,02) |
| precisie | 0,619 → 0,693 | 0,593 → 0,679 | 0,617 → 0,651 |
| recall | 0,618 → 0,606 | 0,607 → 0,585 | 0,616 → 0,602 |
| gem. absolute AHI-fout (/u) | 8,07 → 6,32 | 8,51 → 6,94 | 6,79 → 6,14 |
| referentie ≥ 15 gescoord < 15 | 11 → 13 | 15 → 21 | 11 → 12 |
| hoogste AHI-tertiel, dF1 | +0,007 | −0,007 | −0,005 (p 0,03) |
| vooraf vastgelegde regel | niet gehaald (bias) | gehaald | deels (hoge AHI niet) |

Op `aasm_v3_rec` is er in geen enkele versie een repliceerbare winst.

Waarom het veld uit blijft:

- **de winst krimpt met elke reparatie**: per verloren terechte treffer verdwijnen 9,4, 6,3 en
  4,3 valse events; in v3 is de primaire uitkomst fragiel (zonder de twee beste nachten p 0,05);
- **de ritmetoets behoudt een verzwakte thermistor die nog ademt**, en daarop telt de detector
  valse apneus (in de bekeken behouden blokken 88 % vals): mogelijk precies het klinische geval
  waarvoor het veld bestaat. Dat is op MESA op enkele nachten gezien en niet op kliniekdata gemeten;
- **bij hoge AHI gaan treffers verloren** waar de neusdruk echt dood is: de detector telde daar
  apneus die typeblind samenvielen met menselijke hypopneeën. Het hypopneekanaal heeft geen sensor
  die het overneemt;
- de uitgesloten slaaptijd (3,7 % op de neusdruk in v3) blijft in de noemer;
- het veld is niet strikt lokaal: de ademteugdetector herschat zijn globale grootheden, waardoor
  enkele events buiten elk blok verschijnen of verdwijnen.

## Documentatie

- Docstrings en commentaar die de code tegenspraken zijn gelijkgetrokken (PLM-ernstklassen
  5/15/25, bilateraal venster, effortbandpass 0,03 Hz, stadiumbasislijn, montagecontroles,
  `overall_grade`, flatness-drempel 0,80, RERA-venster, U-Net niet langer "opt-in", Rule 1A
  in plaats van 1B, SpO2-operationalisering, golden-README negen opnames, module-overzicht).
- Een casusnaam in commentaar, docstrings, een testnaam en dit bestand is vervangen door
  "index case", zonder instelling. Hij staat nog in de git-geschiedenis en in de eerder
  gepubliceerde versies.

# v0.39.0 — 2026-11-08 — DOMINO-lezer: de menselijke scoring van SOMNOmedics DOMINO naast psgscoring, per studie

## `psgscoring.compare.domino_reader` (nieuw, 04-11-2026)

Lezer voor de analyse-export van DOMINO ("File → Export analysis data"): een map of .zip met
de ASCII-bestanden (één per signaal, cp1252, decimale komma) of de .xlsx-vorm (vraagt
openpyxl; de ASCII-vorm niet). `read_domino_export(pad)` geeft een `DominoExport` met
`respiratory_events` (DOMINO-labels → de typenamen van psgscoring via `DOMINO_RESP_LABELS`:
`obstructive`/`central`/`mixed`/`hypopnea`/…; `Body event` is geen respiratoir event en valt
eruit; een label dat niet in de tabel staat wordt NIET stil geteld en NIET stil weggelaten —
`verify_label_mapping` meldt het), `events_in_sleep`, `hypnogram_epochs`/`hypnogram_1s` (het
DOMINO-profiel ligt op :00/:30 van de klok en wordt op het machine-raster herbemonsterd; buiten
het profiel `"?"`), `tst_minutes`, `desaturations`, `limb_events` (P-/I-Marker → plm/lm),
`arousals` (autonoom tegen EEG), `markers_s` (Start, Lights Off, End), `series`/`series_1hz`;
los daarvan `estimate_clock_offset` (SpO2-kruiscorrelatie; geeft de seconden die bij het
nulpunt opgeteld moeten worden), `hypnogram_kappa` en `ahi_from_domino_events` (de noemer
komt bewust van buiten). Tijdbasis: kloktijden doorlopend over middernacht; nulpunt is de
marker `Start`, die op de kliniekexport van 04-11-2026 tot op 1 s gelijk is aan de EDF-kop
(SpO2-controle: lag 0 s, r 0,996 over 37 884 paren; hypnogram-κ 0,674 bij lag 0). Niet in het
scoringspad; geen SOMNOmedics-code. Tests `tests/test_domino_reader.py` (27, faalden eerst;
synthetische export over middernacht). Een onafhankelijke verificatie op de echte export
(ASCII én Excel, zelfde events tot op 1 ms) vond vijf defecten die dezelfde dag gerepareerd
zijn, met tests die eerst faalden: één onbegrepen regel liet een heel bestand stil uit de map
of zip verdwijnen (nu `NotDominoFile` voor echt vreemde bestanden, elke andere fout komt
eruit); een gat van meer dan twaalf uur tussen twee rijen viel een dag te vroeg (alleen een
sprong terug van meer dan een uur is nu middernacht); een kopblok zonder lege regel gaf stil
nul rijen; Excel `Rate [ms]` werd als seconden gelezen en `time`-cellen gaven nul rijen.
Bronrijen worden gesorteerd (`Phase Angle.txt` is in de bron zelf 1 s niet-monotoon) en
`series_1hz` houdt een waarde standaard vast tot het volgende monster (DOMINO schrijft een rij
per verandering; SpO2 ≈ 4 300 rijen per nacht).

## `scripts/compare_domino.py`

Scorekaart per studie uit export + `<job>_results.json`: staging (κ, TST beide kanten,
verwarringsmatrix), respiratoire events (F1 met koppelregel — IoU ≥ 0,20 één-op-één via
`agreement.compare_event_sets`, ook elke-overlap, en apart voor de epochs die BEIDE als slaap
zien), AHI op beide noemers, desaturaties/ODI, PLM, EEG-arousals; controle van het nulpunt op
de SpO2-reeks met waarschuwing en `--auto-align`. Alleen getallen en kloktijden in de
uitvoer. Eerste studie (één kliniek-PSG, 0.38.0, `aasm_v3_breath_dual`):
κ 0,674 (YASA 139 wake-epochs méér), DOMINO 163 events waarvan 137 in slaap tegen 92 van ons,
AHI 18,0 tegen 14,2; F1 0,524 in DOMINO-slaap, **0,645 in de epochs die beide slaap noemen**
(ijkpunt scoorders onderling 0,667), 15 menselijke apneus bij ons hypopneu; desaturaties
223/129 (DOMINO-desaturaties mediaan 28 s tegen 11 s, definitieverschil open). Volledig in
`docs/domino_export_vergelijking_20261104.md`, inclusief waarom het DOMINO-rapport 16 zegt
(eigen hypopneucriterium over de lijst) en de lijst 18,0. README-testaantal 2 002.

## Documentatie

- Twee notities (`docs/positie_en_cpap_20261018.md`, `docs/arousal_derivatie_spo2_bevinding.md`)
  noemden een YF-pseudoniem en een job-id; die zijn gemaskeerd. De voorbeeldtijden in de
  DOMINO-notitie en -docstring zijn fictief.
- Geen wijziging aan scoring of profielen: golden-uitvoer en klinische cijfers ongewijzigd.

# v0.38.0 — 2026-11-02 — `index_denominator`: de klinische AHI deelt door de volle slaaptijd op alle niet-bevroren profielen; ODI, RERA/RDI, PLM-index en randindices mee

**Gedragsverandering op alle profielen behalve `mesa_shhs` en `chicago_1999`** (klinisch:
`aasm_v3_rec`, `aasm_v3_breath`, `aasm_v3_breath_dual` en `_v2` (erven), `aasm_v3_dual`,
`aasm_v3_pressure`, `aasm_v2_rec`, `aasm_v1_rec`, `cms_medicare`; en de exploratory varianten, zie onder): de noemer van de AHI-familie (AHI, OAHI, REM/NREM-AHI, indices per
type), van de RERA-index/RDI en van de PLM-index is voortaan de volle slaaptijd uit het hypnogram,
niet meer de slaap zonder artefact-epochs. ODI gaat mee (`spo2_index_denominator="sleep"`), net als
de externe arousal-index en de CSR-dichtheid (`ancillary_tst_excludes_artifacts=False`); de interne
arousal-index deelde al door de volle slaaptijd. Nieuw profielveld `index_denominator`
(`"artifact_free_sleep"` | `"sleep"`, legacy-sleutel `INDEX_DENOMINATOR`, lezer
`indices.index_denominator_from_profile`), default `"artifact_free_sleep"` = het oude gedrag;
`mesa_shhs` en `chicago_1999` blijven daarop (snapshots bijgewerkt met de nieuwe sleutel); de zes
rec+één-knop-meetarmen (`aasm_v3_amplitude`, `aasm_v3_pair_scalefree`, de vier `aasm_v3_env_*`)
volgen het anker mee, zodat hun as alleen de eigen knop blijft meten, en ook `aasm_v3_strict`,
`aasm_v3_sensitive`, `aasm_v3_prob` (+ `_prob_dual`) en `aasm_v3_fusion` staan op `"sleep"`: elk
profiel dat in de kliniek gekozen kan worden deelt door dezelfde slaaptijd. Alleen de twee bevroren
reproductieprofielen houden `"artifact_free_sleep"`. De
samenvatting draagt nu `index_denominator`, `sleep_minutes` en `artifact_free_sleep_minutes` naast
`tst_minutes` (= de gebruikte noemer) en `n_artifact_epochs_excluded`. De detectie zelf blijft
artefact-epochs overslaan (sleep mask) — of dat moet blijven is een open meetvraag, los van dit veld.

Aanleiding: de laatste tien eigen PSG's (`docs/laatste10_humaan_vs_machine_20261102.md`): de
artefactdetectie vlagde 234–511 epochs per nacht (tot 43 %), waardoor de klinische AHI tot een derde
boven dezelfde telling op de volle TST lag (130,5 tegen 97,1 /u; 17,8 tegen 13,5; 22,0 tegen 18,6),
terwijl een menselijke scoorder door de TST deelt. Beslissing Bart 02-11-2026: "AHI op volle TST
benadert menselijke scoring. Pas toe." Verwacht effect in de kliniek: de AHI daalt op nachten met
veel artefact-epochs, de ernstklasse kan zakken (L05 ernstig blijft ernstig; L06 matig → licht);
op nachten met weinig artefact-epochs verandert er minder dan 2 %. Golden-uitvoer ongewijzigd (de
synthetische opnames dragen geen artefact-epochs). Tests: `tests/test_index_denominator_veld.py` (12,
faalden eerst), `test_spo2_index_denominator` en `test_pipeline_wiring_review` bijgewerkt naar de
nieuwe klinische stand.

# v0.37.0 — 2026-10-26 — U-Net-arousaldetector standaard op de klinische profielen; `unet_v2` opt-in; analysevenster op signaalgeldigheid voor de polygrafieroute; agreement-rapport met elke-overlap, 1 s-κ en verschuivingen; hartslagstijging per respiratoir event; YASA < 0.8 gepind

Aanleiding is de literatuurcheck van 25-10 (`docs/literatuur_update_20261025.md`) en de daaruit
gekozen lijst (U-Net als standaard, vergelijkbare arousalmaten, HR-surge als rapportmaat,
YASA-bovengrens, hPG-simulatie, U-Net opschalen). Alles hieronder is gemeten vóór de release; de
metingen staan per onderdeel in `docs/`. Gedrag dat verandert zonder opt-in: de arousaldetector op
de klinische profielen (`lgbm` → `unet_v1`) en de polygrafieroute zodra YASAFlaskified het venster
aanlevert. Reproductieprofielen blijven byte-gelijk aan 0.36.2.

## `polygraphy`: analysevenster op signaalgeldigheid voor de polygrafieroute (waakpoort stap 1, 26-10)

- Nieuw `psgscoring/polygraphy.py`: `epoch_validity` (per 30 s-epoch `flow_dead` = IQR ≤ 2 % van de
  mediane epoch-IQR van de opname of 0, `spo2_invalid` = mediaan buiten 50–100 % of < 50 % van de
  samples in bereik, `sensor_off` = een van beide; een de hele nacht dood flowkanaal telt niet
  mee), `analysis_window` (regel B: eerste..laatste run van ≥ 4 geldige epochs, dode runs ≥ 6
  epochs binnen het venster eruit), `polygraphy_hypnogram(signals, n_epochs, manual_window_s=)` →
  "N2" binnen / "W" buiten het venster met provenance (venster in s, uitgesloten minuten per
  reden, kanalen, drempels, handmatig venster) en `polygraphy_hypnogram_from_raw(raw, channel_map)`.
  De bestaande slaappoort en TST-noemer doen de rest: geen tweede poortmechanisme. Drempels uit
  stap 0 op de n150, niet bijgesteld. Aanleiding en afstelset-cijfers: `docs/hpg_simulatie_20261026.md`
  (regel B neemt op de n150 13 605 van 23 604 waak-events weg, verliest 6 van 18 642 slaapevents,
  nachten ≥ 5 /u naast het orakel 92 → 38). Preregistratie en beslisregel op 100 verse nachten:
  `docs/waakpoort_preregistratie_20261026.md`. **Uitslag (`docs/waakpoort_20261026.md`, 100
  testnachten, 26-10): alle vier de voorwaarden JA** — tegen het orakel (zelfde kanalen mét
  NSRR-hypnogram) nachten ≥ 5 /u 65 → 30, mediane |ΔAHI| 7,35 → 2,40 /u (p = 6·10⁻¹⁰),
  orakel-events verloren 0,48 % (grens 0,5 %, krap), ernst gelijk aan het orakel 52 → 78 van
  100; events met onset in waak 14 217 → 5 734. De rest is waak met geldig signaal (inslapen,
  WASO): een slaap/waak-proxy, apart te pre-registreren. Volgens de prereg wordt het venster de
  polygrafieroute (YASAFlaskified 0.39.0 bij pin 0.37.0).
- De pipeline zelf verandert niet: een PSG met hypnogram merkt hier niets van; alleen wie dit
  hypnogram aanlevert (de polygrafieroute van YASAFlaskified) krijgt het venster. Tests:
  `tests/test_polygraphy_window.py` (10; faalden eerst op de ontbrekende module).

## `unet_v2`: tweede U-Net-gewicht, opt-in (26-10); `arousal_unet_threshold=None` = werkpunt van het gewicht

- Arm MS van de schaalmeting (`docs/arousal_unet_schaal_replicatie_20261026.md`) zit nu in de
  bibliotheek als `psgscoring/data/arousal_unet_v2.onnx` (18,3 MB, sha256 `9a084f88…`, metadata in
  `arousal_unet_v2.json`, rij in `models.json`): hetzelfde net en dezelfde keten als `unet_v1`,
  getraind op 1 262 MESA- + 1 235 SHHS1-nachten. `arousal_detector="unet_v2"` of env
  `PSGSCORING_AROUSAL_DETECTOR=unet_v2` zet het aan; **nergens profieldefault** — dat wacht op de
  klinische aan/uit-controle en de doorwerkingsmeting, zoals bij v1. Elk gewicht heeft zijn eigen
  checksumwacht (`arousal_unet.available(weight)`), sessiecache en terugval naar `lgbm` zonder
  EOG/kin-EMG met reden; de provenance draagt `detector`, `unet_threshold`, `unet_onnx_sha256`
  en `models["arousal_unet_v2"]`.
- `PostProcessingRules.arousal_unet_threshold` is nu `None` = het eigen werkpunt van het gewicht
  (`arousal_unet.default_threshold`: v1 0,35, v2 0,30 — het validatie-optimum; 0,35 ligt voor v2
  buiten het vlakke F1-stuk). Een getal geldt voor elk gewicht; de env-override wint. **Gedrag van
  v1 ongewijzigd** (0,35; golden 9/9). `pipeline._arousal_unet_threshold(profile, detector)`.
- Tests: `tests/test_arousal_unet_v2.py` (8; faalden eerst), manifesttest op vijf modellen,
  `test_unet_default` op `None`. Pakket +18 MB (beide gewichten worden meegeleverd; v1 blijft de
  reproduceerbare standaard van de paper).

## `arousal_detector` default `unet_v1` op de klinische en exploratieve profielen (gebruikersbeslissing 25-10)

- `PostProcessingRules.arousal_detector` staat op `"unet_v1"`; `"lgbm"` is GEPIND op de vijf
  profielen die een externe regelset of een gepubliceerde dataset-analyse reproduceren
  (`aasm_v2_rec`, `aasm_v1_rec`, `cms_medicare`, `mesa_shhs`, `chicago_1999` — dezelfde groep als
  `arousal_lgbm=False`), zodat die byte-gelijk blijven. Het werkpunt blijft 0,35 (PSG-IPA-
  tellingsneutraal); 0,25 (NSRR-neutraal) is een open beslissing. Env-override
  `PSGSCORING_AROUSAL_DETECTOR=lgbm` geeft de keten van vóór 25-10 (meetarmen).
- Grond: de pre-geregistreerde replicatie van 27-09 (SHHS1 150 verse nachten F1 0,543 → 0,676
  op 134/147, p = 2e-22; MESA-76 0,556 → 0,687; PSG-IPA 0,745 op 5/5) en de doorwerkingsmeting
  van 09-10 (AHI mediaan −0,2 /u op 100 MESA-nachten, RDI −0,9 /u, arousal-index −1,8 /u,
  respiratoire F1 +0,003; arousal-F1 op 4 van 5 PSG-IPA-nachten omhoog).
- Gevolg op een verslag: arousal-index en RDI bewegen (minder waar de LGBM-keten overtelde,
  meer waar ze ondertelde), de AHI nauwelijks. De autonome re-ranker (0.33.0) is onder `unet_v1`
  inert met reden in de provenance; onder `lgbm` werkt hij nog. Zonder EOG of kin-EMG valt de
  keten terug op `lgbm` met `summary["unet_fallback_reason"]`; `onnxruntime` zit in `[ml]`/`[full]`.
- Tests: `tests/test_unet_default.py` (6; faalden eerst op de oude default, incl. een
  pipeline-test die onder `aasm_v3_breath_dual` zonder env `summary["detector"] == "unet_v1"`
  eist en één die `mesa_shhs` op de LGBM-keten houdt); `test_arousal_unet.py` aangepast.
  Golden 9/9 byte-identiek (`PSGSCORING_GOLDEN=1` gedraaid): de synthetische opnames hebben
  geen EOG, dus daar valt de keten terug op `lgbm` — de verschuiving is alleen op echte
  opnames gemeten (09-10). YASAFlaskified pint 0.36.2 en krijgt de nieuwe standaard pas bij
  zijn volgende pin; de PDF toont de detector al als provenance (0.38.10).

## `agreement.compare_event_sets`: koppelregel als parameter, 1 s-κ en grensverschuiving

Gedragsidentiek op het default-pad (`matcher="iou"`, IoU ≥ 0,20; vastgelegde 0.36.2-uitkomst in
`tests/test_agreement_matcher.py`, golden 9/9). Nieuw: `matcher="any"` (elke overlap > 0 s telt,
grootste overlap eerst — de koppelregel van de arousalliteratuur, Pitkänen 2026 / Ehrlich 2024),
`duration_s`, en per vergelijking `kappa_1s` (Cohen's κ op 1 s-maskers), `onset_shift_median_s` /
`offset_shift_median_s` (b − a over gekoppelde paren) en `median_duration_a/_b`; `matcher` staat in
de uitvoer. Aanleiding en meting: `docs/arousal_unet_matcher_vergelijking_20261025.md` — de
U-Net-replicatie van 27-09 herscoord: F1 elke overlap 0,760 (PSG-IPA, gepoold) / 0,684 (SHHS1) /
0,702 (MESA) tegen IoU-0,20 0,745 / 0,676 / 0,687; scoorderplafond PSG-IPA 0,679 → 0,692, κ 0,587;
U-Net κ 0,54–0,59 (slaap 0,63–0,67). De koppelregel verplaatst detector en plafond ≤ 0,02:
scoorders verschillen over het bestaan van een arousal, niet over de grenzen (onderling 0,33 s
begin / 0,77 s einde). Tests: 12 (faalden eerst).

## Hartslagstijging per respiratoir event (heart rate surge) als rapportmaat

Huang e.a. (JACC Asia 2026, 10.1016/j.jacasi.2026.08.040): piekhartslag in het eventvenster min de
gemiddelde hartslag van de 60 s vóór het event; op 4 790 deelnemers zwak gecorreleerd met de
hypoxic burden (ρ 0,08) en C-index voor cardiovasculaire sterfte 0,77 → 0,81 bóven HB. Nieuw
`ancillary.compute_event_hr_surge` en `output["hr_surge"]` (per-event ΔHR, gemiddelde/mediaan/p90,
tellingen geldig/ongeldige basislijn/W, provenance `method: huang2026`, venster, basislijn, bron),
gespiegeld in `heart_rate.summary.event_hr_surge_bpm`/`_method`/`_n`. Bibliotheekkeuzes (volledige
tekst niet toegankelijk, alleen de abstractdefinitie): venster [onset, einde + 15 s], basislijn
≥ 50 % plausibel anders event ongeldig, alleen een pulse-kanaal telt (ruw ECG → None met reden),
events met onset in W niet. Geen index verandert; golden 9/9 byte-identiek. Tests:
`tests/test_hr_surge.py` (14; faalden eerst). YASAFlaskified toont de rij in PDF en resultatenpagina
zodra zijn pin het veld levert (tolerant voor afwezigheid).

## YASA-bovengrens

- `full = ["yasa>=0.6,<0.8", ...]` (en in YASAFlaskified `yasa>=0.7,<0.8`). YASA 0.8.0 (2-10-2026)
  eist scikit-learn ≥ 1.6.1 en numpy ≥ 2.2.2, verwijdert `predict_proba` en de 0.4.0-classifiers;
  tot nu hield alleen de sklearn-pin van YASAFlaskified de productie-image op 0.7.0. De overstap
  naar 0.8 is een staging-wissel en gaat als meting (0.7 tegen 0.8 op de PSG-IPA-stagingset en
  eigen nachten), niet als bijvangst van een build.

## hPG-simulatie op MESA (meting nacht 25/26-10): zonder EEG mét hypnogram −2,55 /u op 150/150; de polygrafieroute zonder waakpoort is per nacht onbetrouwbaar

- `scripts/hpg_simulatie_mesa.py` + `docs/hpg_simulatie_preregistratie_20261025.md`: per nacht
  drie armen (`psg`; `hpg_hypno` zonder EEG/EOG/EMG met NSRR-hypnogram; `hpg` zonder EEG/EOG/EMG
  met registratietijd als noemer, de polygrafieroute van YASAFlaskified), referentie en matcher
  van `validate_mesa.py`. Beschrijvend: ΔAHI, ΔF1, ernstwissels, per tertiel. Vraag 1 van
  roadmap-kandidaat C (hPG-profiel onder de conventie 2027).
- **Uitslag** (`docs/hpg_simulatie_20261026.md`; 150 nachten, 0 fouten, psgscoring 0.36.2-werkboom,
  `aasm_v3_breath_dual`, psg-arm op `unet_v1`): `hpg_hypno` verliest precies de arousal-gedragen
  hypopneeën (2 709 van 10 213; apneus identiek), AHI mediaan −2,55 /u op 150/150, 27
  ernstwissels alle omlaag, 24 ervan in het lage en middelste tertiel. `hpg` (de polygrafieroute
  van YASAFlaskified: hypnogram alles N2, registratietijd als noemer) geeft ΔAHI mediaan +2,40
  maar bereik −29 … +33 /u, 85/150 nachten ≥ 5 /u af, 66 ernstwissels in beide richtingen, F1
  0,56 → 0,31, apneus 11 288 → 30 628. Decompositie: 56 % van de hpg-events begint in een
  W-epoch, twee derde daarvan ná het laatste slaapepoch (vrijwel alle apneus, mediaan 40 s);
  ΔAHI = noemereffect (−10,7 /u) + waak-events (+14,7 /u). In slaap scoort de hPG-keten gelijk aan
  `hpg_hypno` (−1 event per nacht). De lezing vooraf in de prereg (daling door de noemer) was
  verkeerd van teken: de waak-events waren niet voorzien.
- **Gevolg**: niets gebouwd. Twee kandidaten voor een eigen prereg: een analysevenster/waakpoort
  voor de polygrafieroute (signaalgeldigheid + beweging/houding, later WASO via hartslag/RIP) en
  de arousalpoot op RIP/Pleth (roadmap-kandidaat C stap 2) voor de −2,55 /u.
- **Nameting 26-10, arousalpoot via hartslagstijging** (prereg
  `docs/hpg_arousalpoot_hr_surge_preregistratie_20261026.md`, vóór de berekening): ΔHR
  (Huang-definitie, MESA-oximeter-HR 1 Hz) van arousal-gedragen hypopneeën 3,7 bpm mediaan tegen
  2,1 voor controlevensters, AUC **0,648** (< 0,70 → volgens de regel niet bouwen); dezelfde
  respons als desaturatie-hypopneeën (AUC 0,506). Niets gebouwd.
- **Waakpoort stap 0** (`docs/hpg_simulatie_20261025/waakpoort_stap0.py`, post hoc op de n150):
  59 % van de waak-events ligt op los signaal (SpO2 buiten bereik 13 769, flow vlak 5 695), 41 %
  op geldig signaal. Een analysevenster op signaalgeldigheid (regel B: eerste..laatste run van
  ≥ 2 min geldig, dode runs ≥ 3 min eruit) neemt 13 605 van 23 604 waak-events weg, verliest 6
  van 18 642 slaapevents, en brengt het aantal nachten ≥ 5 /u naast het orakel van 92 naar 38
  (ernst gelijk aan het orakel 79 → 114 van 150). Preregistratie voor de bouw en een verse
  meting: `docs/waakpoort_preregistratie_20261026.md`.

## Arousal-U-Net opgeschaald (bench, meting nacht 25/26-10): arm MS haalt de prereg-regel, het flowkanaal niet

- Preregistratie `docs/arousal_unet_schaal_preregistratie_20261025.md`, uitslag
  `docs/arousal_unet_schaal_replicatie_20261026.md`, keten en evaluatie in `bench/eeg/unet_scale/`
  (`run_chain.sh`, `train_scale.py`, `evaluate_scale.py`, `export_onnx.py`); ruwe uitvoer buiten
  git in `/srv/CODE/docs/arousal_unet_schaal_20261025/`. Drie armen tegen het bevroren `unet_v1`
  (317 MESA-nachten): M = 1 262 MESA; MS = M + 1 235 SHHS1; MSF = MS + flowkanaal. Elk model op
  zijn eigen val-τ (bevroren 0,25, M 0,25, MS 0,30, MSF 0,30), projectmatcher IoU 0,20 na de
  10 s-samenvoeging, gepaard per nacht.
- **SHHS1-150b (148 verse nachten, beslissend):** mediane F1 bevroren 0,670 → M 0,693 → **MS
  0,739** → MSF 0,733; MS − bevroren +0,057 (134/13/1, p = 4·10⁻²⁴), count-ratio 0,97 → 0,92,
  REM-F1 0,615 → 0,761 (REM-PPV 0,52 → 0,71). **MESA-76:** +0,011 (50/26, p = 0,005).
  **PSG-IPA n = 5:** gepoold 0,749 → 0,763, niet lager op 4/5 (SN1 −0,086). **Flow (MSF − MS):**
  0,000 op SHHS1 (73/73, p = 0,73), +0,003 op MESA, 1/4 op PSG-IPA → **niet gerechtvaardigd**.
  Beslisregel: MS geslaagd; M en MSF falen alleen op de PSG-IPA-poort (3/5, 2/5).
- Lezing: schaal alleen (M) brengt +0,025 op SHHS1 en +0,010 op MESA; het tweede cohort brengt
  nog +0,032 op SHHS1 (domeinaanpassing) en niets op MESA. MS en MSF liepen tot de epochgrens
  (60; beste 56/54) en waren nog niet uitgeleerd. Tegen het bibliotheekwerkpunt τ 0,35 is de
  MS-winst groter (+0,056 SHHS1, +0,017 MESA); 0,35 ligt voor MS buiten het vlakke F1-stuk.
- **Niets in de bibliotheek veranderd.** MS is volgens de prereg kandidaat voor een
  `unet_v2`-gewicht; de ONNX-export staat klaar buiten git (`MS/arousal_unet_MS_kandidaat.onnx`,
  sha256 `9a084f88…`, opset 17, afwijking tegen torch < 2·10⁻⁷). Inbouw naast `unet_v1`,
  default en werkpunt (0,25 of 0,30) zijn een aparte beslissing met klinische aan/uit-controle
  en doorwerkingsmeting; `unet_v1` blijft tot dan het gewicht. SHHS1-150b en MESA-76 zijn nu
  twee keer als testset gebruikt en gelden voor een τ-keuze van `unet_v2` als afstelset.

# v0.36.2 — 2026-10-18 — houding: niveaus overleven de herbemonstering, codetabel van de recorder; dode thermistor ook additief geweerd; CPAP-druk gemeld

Twee defecten uit de laatste tien productie-uploads (`docs/positie_en_cpap_20261018.md`).

- **Houding.** Het Somnomedics-kanaal `Pos.` is een code 1–6 op 4 Hz. Na de volledige
  EDF-lading brengt MNE het met een FFT naar 256 Hz; de ringing op elke overgang maakte van
  zes niveaus één brug, `_position_levels` zag één breed plateau en de analyse viel op
  **alle tien nachten** terug op de duurafhankelijke percentielmethode
  (`position_mapping_method: percentile`). De niveaudetectie werkt nu op histogrampieken en
  eist dat de samples zelf dicht bij een piek liggen (een continuüm blijft `percentile`).
  Nieuw: `analyze_position(..., position_code_map=, position_unit_scale=)` en
  `run_pneumo_analysis(..., position_code_map=)` — de codetabel van de recorder in de eenheid
  van de EDF (de pipeline schaalt mV/µV terug); past de tabel op de gemeten codes, dan is de
  methode `coded` en dragen de houdingen de naam van de fabrikant. Zonder tabel blijft het een
  rangorde-gok en zegt de methode dat. Welke Somnomedics-code welke houding is, is een vraag
  aan de kliniek; de bibliotheek raadt niet.
- **Dode thermistor onder de additieve vereniging.** "Additief wijst niets af" gold voor een
  lage overeenstemming, niet voor afwezigheid van signaal. Onder een CPAP-masker bleef een
  vlakke thermistor (bandvermogen 0,00) de primaire apneusensor: 165 van 166 apneus
  `thermistor_only`, OAHI 21,5 tegen < 4 manueel; met de thermistor afgewezen 1,0. Nieuw:
  `THERMISTOR_BAND_POWER_DEAD = 0,20` — onder die vloer (vlak 0,00, witte ruis 0,10, drift
  0,17) wordt de thermistor ook in additieve modus uitgesloten, voor elke poort, met
  `thermistor_check.dead = true` en de reden. Boven de vloer verandert niets (de 07-10-keuze
  blijft). Op de 210 productiemontages van 12-10 ligt 9 % onder 0,20.
- **CPAP-druk.** `meta.cpap_pressure`: een kanaal met naam `cpap`/`pressur`/`mask` of eenheid
  mbar/cmH2O/hPa dat ≥ 30 min aaneengesloten boven 4 staat, met begin, aandeel en maximum.
  Informatief: geen index verandert; het verslag kan zeggen dat (een deel van) de nacht onder
  therapie stond. De split-night-detector gebruikt het nog niet.

Tests: `tests/test_positie_en_dode_thermistor.py` (11; faalden eerst op de oude code).
Golden 9/9 ongewijzigd (geen houdingskanaal, geen thermistor in de synthetiek).

# v0.36.1 — 2026-10-12 — pakketreparatie: de testtelling hangt niet meer van een optionele extra af

Inhoudelijk identiek aan 0.36.0. **0.36.0 is nooit op PyPI verschenen**: de publicatiepoort
wees de sdist af op `tests/test_readme_test_count.py` — de README zegt 1 899 tests, maar in de
sdist-omgeving (`[full,ml,test]`, zonder `denoise`) verzamelde pytest er 1 884, omdat
`tests/test_wavelet_denoise.py` met een `importorskip` op moduleniveau zonder PyWavelets
helemaal niet werd verzameld. Dezelfde les als 0.35.0, één laag dieper: de lokale
sdist-controle uit handboek §4 was groen omdat de lokale venv PyWavelets wél had.

Twee reparaties: de wavelet-tests worden altijd verzameld en slaan per test over
(`skipif`), zodat de telling omgevingsonafhankelijk is; en de publicatiepoort installeert
ook `[denoise]`, zodat die tests daar echt draaien. Lokaal gecontroleerd met een geblokkeerde
`pywt`: telling 1 899 in beide omgevingen.

# v0.36.0 — 2026-10-12 — codereview verwerkt: 15 nieuwe profielvelden, provenance zegt wat er liep, modelidentiteit als data; gemeten vóór de release

**Voor de klinische lezer** (YASAFlaskified pint tot zijn volgende release 0.35.1): de scoring van
apneus en hypopneeën verandert op hele nachten niet meetbaar (MESA n = 30, beide profielen,
`docs/reviewvelden_hermeting_20261012.md`); wat wél zichtbaar verandert op een verslag staat
onderaan deze ingang onder "Wat verandert er op het verslag".

Een leesreview van de hele bibliotheek (`docs/code_review_20261011.md`) is in één dag
verwerkt: vijf parallelle werkpakketten (pipeline, respiratoire detectie, arousal/SpO2/
PLM/CSR, signaal/kwaliteit/tests, profielen) elk met tests die eerst faalden op de oude
code. **Geen versiebump en geen release**: dat is een aparte beslissing. De regel van het
huis geldt overal: een reparatie die een gescoord of gerapporteerd getal verschuift, staat
achter een profielveld met de reparatie als default op de klinische profielen en het oude
gedrag gepind op `mesa_shhs` en `chicago_1999` (zelfde idioom als `plm_time_base`); twee
reparaties die eerst gemeten moeten worden staan default **uit** op elk profiel
(`hypopnea_mask_excludes_apnea_band=True`, `linearise_after_dc_removal=False`).

## Wat een getal verschuift (klinische profielen; bevroren profielen gepind op oud)

- **Thermistorpoort `respiratory_band` zonder aliasing** (`thermistor_band_power_antialias`).
  `x[::q]` decimeerde zonder anti-aliasfilter, zodat netbrom of ECG-doorslag in de
  0,02–4 Hz-noemer terugvouwde: ademhaling 0,20 Hz + 50 Hz-toon op 0,7× amplitude gaf 0,671
  (< drempel 0,70) in plaats van 1,000, en een gezonde thermistor werd op
  `aasm_v3_breath_dual` afgekeurd. Nu `scipy.signal.decimate` (FIR, zero-phase). De drempel
  0,70 is ongewijzigd maar **met aliasing geijkt** (9 Somnomedics-montages); hij moet op de
  server opnieuw worden afgeleid — `scripts/calibrate_thermistor_band_power.py` drukt per
  montage de fractie onder beide decimatiemodi.
- **SpO2-nadir op de tijdas** (`spo2_nadir_time_axis`). `get_desaturation` filterde het
  segment op 50–100 % vóór `argmin`, zodat 10 s sensoruitval aan de onset een echte
  4 %-desaturatie met nadir op +11 s als "nadir op 1 s" las en afwees (None naast een
  correcte min_spo2). Rekenfout, geen scoringskeuze.
- **CSR-periode zonder gelijkrichting** (`csr_period_rectified`, default False = reparatie).
  `np.abs` op een al nulgemiddelde 0,005–0,05 Hz-band verdubbelde de grondfrequentie:
  `periodicity_s` was T/2 of 3T/2 (88 s → 44, 60 s → 90), en `_flag_csr_events` vlagde op
  het verkeerde interval. `csr_detected` zelf bleef meestal staan.
- **PLM-uitsluiting per AASM** (`plm_resp_exclusion="aasm"`, bevroren `"end"`): een
  beenbeweging die overlapt met 0,5 s vóór de onset tot 0,5 s na het einde van een
  apneu/hypopneu is respiratoir; voorheen alleen einde ± 0,5 s, zodat een beweging midden
  in een apneu van 30 s in de PLM-index telde. Bilaterale samenvoeging eindigt bij het
  laatste einde.
- **ODI/T90 op de AHI-noemer** (`spo2_index_denominator="artifact_free_sleep"`, bevroren
  `"sleep"`): `analyze_spo2(artifact_epochs=…)` sluit artefact-epochs uit en rekent de
  percentages over geldige samples; de pipeline geeft de lijst nu door.
- **Spectrale effortresolutie** (`spectral_effort_resolution="event"`, bevroren `"4s"`):
  4 s-Welch gaf bins van 0,25 Hz, de ademband 0,1–0,5 Hz was twee bins tegen zeven
  cardiale; nu het hele event met dichtheidsintegratie (0,15 Hz effort + 1,2 Hz hart:
  `indeterminate` → `effort_present`).
- **Continue herstelbasislijn** (`recovery_baseline_mode="interpolated"`, bevroren
  `"block"`): Fix 1 (basislijn na apneu) plakte vlakke 10 s-blokken van een ruwe P95 in een
  geïnterpoleerde, stagegemengde basislijn, met hardgecodeerde 300 s/P95 waar `mesa_shhs`
  120 s/P85 gebruikt; de claim "~4 % van de ankers" gold alleen op nachten zonder apneus.
- **Gemengde-apneudecompositie op de effort-envelope** (`mixed_decomposition_on_envelope`,
  bevroren False): op |ruwe RIP| werd een band met DC-offset nooit gedecomponeerd en een
  nulgemiddelde band brak bij de eerste nuldoorgang af; de confidence-vloer 0,85/0,80 is
  van het nieuwe pad af (hetzelfde patroon dat bij CSR op 14-08 is verwijderd).
- **Fasesplitsing op de nuldoorgang** (`breath_phase_split="zero_crossing"`, bevroren
  `"midpoint"`): `detect_breaths` splitste elke cyclus op het tijdsmidden, zodat
  `insp_segment` bij I:E 1:2 een derde expiratie bevatte en de afvlakkingsindex verdunde.
  Golden: `rdi` 50,6 → 44,2 (`cms_arousal`) en 37,8 → 31,5 (`arousal_autodetect_breath`)
  via de RERA-telling; geen AHI-blad beweegt.
- **Stadium-basislijn draait ook op een floor-lengte-hypnogram**
  (`stage_baseline_partial_epochs`, bevroren False): `np.repeat(stage_ep, spe)[:n]` was
  korter dan de envelope zodra `len(hypno)·spe < n` — het normale geval met YASA/NSRR —
  gooide `IndexError`, en de aanroeper slikte dat op DEBUG. De "stage-specifieke basislijn"
  uit README en paper draaide dus op de meeste echte opnames niet.
- **Indices op de definitieve eventlijst** (`indices_on_final_event_list`, bevroren
  False): positie-AHI en PLM-uitsluiting werden op de lijst van stap 1 berekend terwijl
  7b, Rule 1B, LightGBM, lange-eventsplitsing en de desaturatiebegrenzing die lijst nog
  veranderden; nu één keer, na de laatste mutatie (stap 8c). De arousalstap krijgt een
  expliciete momentopname.
- **Eén slaaptijd** (`ancillary_tst_excludes_artifacts`, bevroren False):
  `indices.tst_hours(hypno, artifact_epochs)` is de noemer van de externe arousal-index en
  de CSR-dichtheid, zoals van de AHI; de LightGBM-feature `tst_h` blijft bewust zonder
  artefactcorrectie.
- **Eén REM-AHI** (`rem_ahi_alias_excludes_uncertain`, bevroren False): `rem_ahi`/`nrem_ahi`
  zijn aliassen van `ahi_rem`/`ahi_nrem` (dezelfde events als `ahi_total`); de eigen
  herberekening in `_compute_rera_rdi` telde kale `uncertain`-apneus mee en het
  REM-predominante fenotype las dat paar — de tegenspraak van v0.27.7 stond één sleutelnaam
  verderop nog.
- **Apneudesaturatie leest `POST_EVENT_WINDOW_S`** (byte-identiek op 45 s;
  `aasm_v3_strict` met 30 s verschuift, geen veld: de bevroren profielen staan op 45 s).
- **Samenvatting stratificeert alleen apneus op confidence.** `oahi_conf60`,
  `oahi_thresholds`, `oahi_sweep`/`robustness_grade` en `ahi_excl_noise` tellen hypopneeën
  altijd mee; `p_scored` blijft op het event. De premisse "envelope-hypopneeën dragen
  altijd 0,70" klopte niet eens: ze droegen de subtypeerzekerheid van `classify_apnea_type`
  (0,3 zonder effortkanalen). Golden: `oahi_conf60` 6,3 → 25,3 (= `ahi_total`) op drie
  cases. Geen veld: op elk profiel een boekhoudfout.

## Twee reparaties die eerst gemeten moeten worden (default uit op elk profiel)

- `hypopnea_mask_excludes_apnea_band=True` (oud gedrag): het hypopneemasker snijdt samples
  onder de apneudrempel weg en knipt een hypopneu met een korte bijna-stilstand in twee te
  korte stukken (7/4/7 s: geen event; met `False` één kandidaat van 18 s). Eenzijdig effect,
  preregistreren en meten.
- `linearise_after_dc_removal=False` (oud gedrag): de wortel-linearisatie van de neusdruk
  staat vóór elke DC-verwijdering; met een offset van 0,5× de amplitude meet een echte
  50 %-daling als 80 %. Raakt elk dual-montage; eerst meten op de 20 eigen PSG's en MESA.

## Provenance: de uitvoer beschrijft de run, niet het verzoek

- Een onbekende profielnaam gooit `KeyError` in plaats van stil op `aasm_v3_rec` te scoren
  met de verkeerde naam in `meta` (dezelfde klasse als de stille no-ops van 23-08 en 29-08).
- Faalt de ademteug-gegradeerde detector, dan staat dat in `respiratory.breath_detector`
  (`status: exception`, `fallback: envelope`) en `meta.detector_fallback`.
- `ahi_rule` en `meta.hypopnea_criterion` zeggen wat er liep: een gefaalde arousalstap,
  een ontbrekend EEG-kanaal of de detectorterugval geeft `desat_only` met reden (`as_run`);
  het normale geval is byte-identiek.
- `meta.channel_rates` / `channel_rates_source`: natieve frequentie per kanaal uit de
  EDF-kop; de SpO2-toets (< 0,33 Hz) kan nu vuren (`spo2.spo2_native_samplerate`). De
  CSR-detector krijgt de frequentie van het referentiekanaal; `meta.channels_used` toont de
  kanaalmap ná de thermistorpoort; de hardgecodeerde 256 Hz-terugval is weg.
- **Modelidentiteit** (`psgscoring/data/models.json`): beide LightGBM-laders weigeren een
  afwijkende sha256 en toetsen de featuregeometrie (`num_feature()==50`,
  `feature_name()==FEATURE_COLUMNS`); `summary["models"]` (arousal, re-ranker, U-Net) en
  `meta["models"]` (ml_classifier); bij `PSGSCORING_UNET_SKIP_SHA=1` de echte checksum van
  het geladen bestand plus `unet_skip_sha`, niet langer de metadata-waarde.
- Een gecrashte arm van de AHI-intervalsweep valt buiten het interval (`failed_arms`,
  `robustness_grade C`) in plaats van als AHI 0,0 mee te tellen; `error_type` op een
  mislukte detectie; `PSGSCORING_STRICT=1` werpt TypeError/IndexError/ValueError opnieuw
  (voor tests).
- `rejected_apneas` + `n_mmsd_rejected_apneas`: MMSD-afgewezen apneukandidaten met
  `reject_reason mmsd_<val>`, los van `rejected_hypopneas`. Effortbanden met afwijkende
  lengte vallen weg met reden (`effort_dropped`) in plaats van `success=False`.
- `profiles.FIELD_DETECTOR_PATH` en `profile_inert_fields()`: knoppen die de gekozen
  hypopneedetector niet leest; de pipeline waarschuwt bij de start. Geen geregistreerd
  profiel draagt inerte niet-default knoppen. Bevinding: de Rule 1A-herstelpas heeft geen
  detectorpoort en draait ook onder `breath_graded`.
- Patiëntnaam, geslacht en geboortedatum uit de EDF-kop staan niet meer in het log; alleen
  aanwezigheid en apparaat.

## Arousal

- `finalize_arousal_events`: re-ranker-events dragen stadium/epoch/einde/band — de
  NREM/REM-arousalindices en bandtellingen waren 0,0 naast een correcte totaalindex op
  `aasm_v3_rec` met Pleth + HR. Elke detectorweg levert dezelfde sleutelset (test).
- LGBM-terugval bindt alle vlaggen (alpha-band, wake, drempels, …); de 10 s-env geldt ook
  op het U-Net-pad; `sf_eog`/`sf_emg` met expliciete herbemonstering; `prepare_input`
  weigert een lengteverschil; `gate_sleep` leest numerieke hypnogrammen; het artefactbeleid
  van `unet_v1` staat in de summary; multi honoreert sf per afleiding; re-ranker herkent
  REM als 4.
- `utils.epoch_bounds` in alle maskerbouwers (geen drift op 255,74 of 0,25 Hz — het
  PLM-tijdbasispatroon); `_hr_series_1hz` zonder `reshape`; `utils.to_microvolts`
  (V/mV/µV na detrend) voor PLM en arousal; `timeseries` NaN → None.

## Respiratoir, klein

- SpO2-kruiscontaminatie vergelijkt met het event dat in de tijd voorafgaat, niet het laatst
  toegevoegde. Hypopnee-subtypering (§6.1) krijgt de ruwe banden (`thorax_raw`/
  `abdomen_raw`); op de envelopes was het paradoxcriterium blind. `flow_reduction` is
  overal een verhouding en `flow_reduction_pct` het percentage (**YASAFlaskified-lezers op
  herstelde/ademteug-events zien nu 0,475 i.p.v. 47,5**). De voorbewerkingscache sleutelt
  op elk veld dat de voorbewerking raakt. Snappen naar ademteuggrenzen trekt een event niet
  onder zijn minimumduur. Dode effortpoort in regel 5b weg; docstrings gecorrigeerd.

## Profielen en API

- De poort op dode profielvelden sleutelt op (dataclass, veld): `ApneaRules.
  flow_reduction_threshold` en `SpO2Rules.baseline_window_s` worden door niets gelezen; de
  misleidende pins op `aasm_v3_sensitive`/`aasm_v3_strict` zijn weg (byte-identiek), de
  velden staan als schuld met hun beoogde consument.
- Snapshots van de gerenderde dicts van `mesa_shhs` en `chicago_1999`
  (`tests/golden/profile_*.json`): elke afwijking faalt, ook een nieuwe sleutel.
- `arousal_derivation_mode` als echt veld; `mesa_shhs` pint `"single"`, `chicago_1999`
  `"multi"` — wat het al rendert (familie `legacy`), vastgelegd in plaats van stil opgelost.
- Elke envelope-arm een eigen `HypopneaRules`; `_types.py` beschrijft de werkelijke uitvoer
  (test tegen de golden-case); `psgscoring.__all__` draagt de profiel-API; deprecatie
  zonder verwijderversie; `list_profiles()`-voorbeeld op 22.

## Harnas en pakket

- **Golden-harnas**: tolerantie per bladtype (1e-3 voor indices, onsets en duren; 1e-2 voor
  confidences; exact voor gehele getallen en tekst) in plaats van 0,25, dat de 3-decimale
  digest tenietdeed. De gezegende baseline haalde die tolerantie ongewijzigd (9/9) — de
  verschuivingen hieronder zijn dus echt.
- **Kanaalkwaliteit meet de sensor, niet het bestand** (`signal_quality_channels`):
  vlakheid als fractie van de robuuste schaal (0,3 %), clipping als histogrampiek op de
  rail, SpO2 en positie als discrete rollen, uitkomst per rol gesleuteld. SpO2 en positie
  waren in elke golden-case "poor", µV-gedeclareerde RIP "100 % vlak", en twee rollen op
  één kanaal overschreven elkaar. Informatief (log + `output["channel_quality"]`;
  YASAFlaskified rendert het niet). Eerste directe unit-tests voor deze module.
- **`expected_scorer_agreement`**: envelop van onderaf in plaats van cumulatief maximum —
  70 events kreeg 0,83 (boven het SN5-anker 0,56) en 33 → 34 sprong met 0,28; band en F1
  zijn nu consistent.
- **CAISR-lezer**: `read_caisr_resp_csv(path, original_fs=…)` berekent de rijbreedte als
  `step / original_fs`; zonder blijft de 1 Hz-aanname, nu expliciet in plaats van
  afgeleid-en-genegeerd.
- **`channel_map_from_user`** meldt een override naar een onbestaand kanaal (WARNING) en
  registreert hem op `ChannelMap.ignored`; de pipeline schrijft
  `meta.channel_overrides_ignored`.
- **Tests**: split-night- en pre_lgbm-fixtures leveren nu PLM's en arousals en falen in
  plaats van te skippen; `test_no_unexpected_hard_dependencies` blokkeert yasa/lightgbm/
  onnxruntime in een subproces; `slow`-marker geregistreerd (nergens gedeselecteerd);
  `test_assess_weak_channel` aangescherpt met schaalvrije tegenhangers;
  `test_profile_fields_have_a_consumer` sleutelt op (dataclass, veld). Collectie 1 510 →
  1 883.
- **Packaging/CI**: de sdist draagt `tests/__init__.py`, `tests/golden/`, `docs/*.md`,
  `scripts/*.py` en `psgscoring/*.md` (327 bestanden, alle door git gevolgde testbronnen);
  `hypothesis` uit de `test`-extra; `mne<2` toegelicht; `tests.yml` SHA-gepind, `[denoise]`
  in de CI-installatie, nieuwe job `sdist-manifest` die de sdist tegen `git ls-files`
  legt — de les van 0.35.0 als poort in plaats van als herinnering.
- **Nieuw script** `scripts/calibrate_thermistor_band_power.py` voor de herijking van
  `THERMISTOR_BAND_POWER_MIN` op de server (beide decimatiemodi, `--csv`, `--selftest`).

## Golden

Herzegend na lezing van het verschil: elk verschoven blad is toegeschreven door per
case de nieuwe sleutels één voor één op hun oude waarde terug te zetten
(`scratchpad/attribute_golden.py`, uitkomst per case):

| case | blad | oud → nieuw | oorzaak |
|---|---|---|---|
| hypopnea_clean, spo2_dropout, cms_arousal | `resp.oahi_conf60` | 6,3 → 25,3 (= `ahi_total`) | summary stratificeert alleen apneus (geen veld) |
| hypopnea_clean, spo2_dropout, cms_arousal | `events[2].conf` | 0,40 → 0,43 | `breath_phase_split` (afvlakkingsindex → subtypeerzekerheid) |
| cms_arousal | `resp.rdi` | 50,6 → 44,2 | `breath_phase_split` (RERA/FRI-telling) |
| arousal_autodetect_breath | `resp.rdi` | 37,8 → 31,5 | `breath_phase_split` |
| alle 9 | `quality.channels.*` | sleutel kanaalnaam → rol; SpO2 clip/flat 90–100 % → 0; `mv_scale_effort` RIP 100 % vlak → 0 | schaalvrije kanaalkwaliteit (informatief) |
| 8 van 9 | `quality.overall_grade` | acceptable/poor → good (`poor_quality` blijft poor) | idem |

Geen enkel AHI-, apneu- of hypopneeblad beweegt; `plm`/`position` zitten niet in de digest.
De 600 s-synthetiek kan de meeste nieuwe velden niet raken (geen artefact-epochs, geen
CSR, hypnogram dekt de opname precies): hun effect is alleen op echte opnames te zien en
staat als meetpunt open (§Open).

## Gemeten vóór een release (12-10-2026, `docs/reviewvelden_hermeting_20261012.md`)

- **`THERMISTOR_BAND_POWER_MIN` herijkt op 210 unieke productiemontages** (in situ, beide
  decimatiemodi): het anti-aliasfilter verandert op de 32 Hz-thermistor niets (max |Δ| 0,036,
  één montage wisselt op de drempel); de verdeling van de ademband-fractie is **continu**, 0,70
  ligt op de mediaan (51 % van de thermistors eronder) en er is geen leeg gat — anders dan de
  negen augustus-montages (gat 0,53). Volgens de vooraf vastgelegde regel geen nieuwe drempel
  afleidbaar: 0,70 blijft als **ongeijkte** waarde; alleen een referentie met beide sensoren
  (EC-studie) kan hem ijken.
- **De tien default-aan-velden tegen hun oude waarde, MESA n = 30 held-out + PSG-IPA n = 5,
  beide profielen** (preregistratie 12-10, twee runs, onafhankelijk nagerekend): neutraal.
  Grootste mediane ΔF1 0,0014, geen p < 0,05, biasverschuiving ≤ 0,16 /u, ernstconcordantie
  hooguit één nacht. Op `aasm_v3_breath_dual` zijn negen velden byte-identiek (de
  ademteugdetector leest het ruwe signaal en heeft een eigen desaturatieroute); alleen
  `breath_phase_split` beweegt (mediaan −0,0014, 13/16/1, p = 0,80). De ene systematische
  verschuiving is de **subtypering** door `mixed_decomposition_on_envelope`: 13 gemengde apneus
  worden centraal op `breath_dual` (222 ← 209 centraal, 34 ← 47 gemengd), 4 op `rec`.
- **De twee default-uit-velden blijven uit** (regel 2): `hypopnea_mask_excludes_apnea_band=False`
  wint op MESA `rec` fors (ΔF1 +0,075 mediaan, 27/30, p = 6e-6, bias −5,84 → −0,37) maar jaagt
  PSG-IPA van +1,51 naar +8,95 /u (binnen bereik 3/5 → 1/5) — het volgt het teken van de
  bestaande bias, een compensatieknop zoals de duurtolerantie; `linearise_after_dc_removal=True`
  verslechtert bias (−5,84 → −6,88) en ernst (16 → 13) op MESA `rec`.
- Nog open: `ApneaRules.flow_reduction_threshold` en `SpO2Rules.baseline_window_s` bedraden
  (schuld); `chicago_1999` multi/single-beslissing; YASAFlaskified-lezers van `flow_reduction`
  (nu verhouding) en `rem_ahi` (alias); de decompositie rekent de effort-enveloppen opnieuw
  (+17 % looptijd op `breath_dual`, profilering 12-10) — enveloppen uit `_precomp` doorgeven.

## Wat verandert er op het verslag (t.o.v. 0.35.1)

- **OAHI (conf > 0,60), de betrouwbaarheidsbanden en `ahi_excl_noise`** tellen hypopneeën
  nu altijd mee (zoals gedocumenteerd); op een nacht met veel hypopneeën lag "OAHI conf > 0,60"
  voorheen ver onder de AHI zonder dat er iets aan de hand was. Dit is de grootste zichtbare
  verandering: dat getal springt omhoog naar ongeveer de AHI.
- **PLM-index** kan op OSA-nachten dalen: een beenbeweging binnen een apneu/hypopneu telt nu
  niet meer mee (AASM-venster van 0,5 s vóór onset tot 0,5 s na einde; voorheen alleen rond het
  einde). Ook de bilaterale samenvoeging eindigt bij het laatste einde.
- **ODI en T90/T80/T70** delen door de artefactvrije slaaptijd (dezelfde noemer als de AHI) en
  rekenen percentages over geldige samples: op nachten met veel artefact-epochs of uitval iets
  hoger.
- **Apneu-subtypes**: een klein aantal gemengde apneus wordt centraal (MESA: 13 op 2 370 onder
  `breath_dual`), doordat de decompositie het effort nu op de envelope meet.
- **NREM- en REM-arousalindex** op `aasm_v3_rec` met Pleth + HR waren 0,0 naast een correcte
  totaalindex; nu gevuld. **CSR-periodiciteit** in het verslag is de echte cyclusduur (was de
  helft of anderhalf keer).
- **Kanaalkwaliteit** ("overall grade") is niet langer "poor" op elke opname met SpO2 of
  houding; het veld meet de sensor, niet de eenheid. Nieuwe `meta`-velden: `channel_rates`,
  `channel_overrides_ignored`, `detector_fallback`, `models`; `ahi_rule` zegt wat er liep.
- **AHI, apneu- en hypopneetelling**: geen meetbaar verschil op hele nachten (`rdi` beweegt
  minimaal via de fasesplitsing). **Niet veranderd**: de twee uit-velden blijven uit.
- **Voor integrators**: `flow_reduction` is overal een verhouding (was op herstelde/ademteug-
  events een percentage; `flow_reduction_pct` bestaat), `rem_ahi`/`nrem_ahi` blijven als alias
  van `ahi_rem`/`ahi_nrem`, een onbekende profielnaam gooit `KeyError`, patiëntgegevens staan
  niet meer in het log.

# v0.35.2 — 2026-10-10 — documentatierelease: de README van 0.35.x op de PyPI-landingspagina

Geen enkele regel code verandert; YASAFlaskified blijft op 0.35.1 gepind (byte-gelijke
bibliotheek). PyPI toont de README alleen bij een nieuwe release (zoals 0.34.1), vandaar.
Wat de README nu zegt en vóór deze release niet: het register telt 22 profielen in vier
families; `aasm_v3_breath` en `aasm_v3_breath_dual` zijn `clinical` en `breath_dual` is
sinds 07-10-2026 het standaardprofiel van de referentie-uitrol; de strictness-default is
0,30 met de MESA-n=140-meting erbij (`docs/breath_dual_mesa_20261007.md`); de duale
vereniging heeft een eigen sectie met de meting op 20 eigen PSG's en de weerlegde
voorwaardelijke variant; `unet_v1` heeft een sectie met de replicatie (SHHS1/MESA/PSG-IPA)
en de doorwerking; de validatiesectie draagt de menselijke plafonds 0,667 (respiratoir) en
0,679 (arousal) en de n=140-tabel; de versie-pin in de releasepolitiek is 0.35.1;
architectuur: 24 submodules incl. `arousal_unet`. `MANIFEST.in` scheept de zes nieuwe
README-doelen mee zodat de sdist-suite (`tests/test_readme_links.py`) blijft slagen — de
les van 0.35.0.

# v0.35.1 — 2026-10-10 — pakketreparatie: de sdist draagt nu alles wat zijn eigen suite nodig heeft

Inhoudelijk identiek aan 0.35.0. **0.35.0 is nooit op PyPI verschenen**: de
GitHub-release bestond, maar de publicatiepoort (`publish.yml`, sinds 16-09-2026
met een sdist-suite) wees het artifact af — 8 van 1.510 tests faalden
*vanuit de sdist* terwijl de broncheckout groen was. Zes tests importeren
`scripts/validate_mesa.py` (het MESA-harnas), dat nooit in de sdist zat, en
`tests/test_readme_links.py` eist dat elk repo-relatief README-doel bestaat:
`DISCLAIMER.md` en drie docs ontbraken. `MANIFEST.in` scheept die vijf bestanden nu
mee; verder niets veranderd. Lokaal gereproduceerd vóór de reparatie (8 failed
uit de sdist) en groen erna. YASAFlaskified 0.38.10 pint daarom op 0.35.1.

# 0.35.0 — 2026-10-10

Vier opt-in-uitbreidingen die al in `main` stonden (hieronder, elk met zijn meting) plus
**twee gedragsveranderingen voor de klinische profielen, beide gebruikersbeslissing van
09-10-2026 op grond van MESA n=140 (`docs/breath_dual_mesa_20261007.md`):**

- **`hypopnea_strictness` 0,50 → 0,30 op `aasm_v3_breath`** (en via `replace()` op
  `aasm_v3_breath_dual` en `_v2`; `aasm_v3_prob` blijft 0,50). Herijking 24-08 (kalibratie
  n=15, validatie n=30: ΔF1 +0,035 op 26/30, bias −3,28 → −0,05) en replicatie 08-10 op 140
  nachten: `breath` ΔF1 +0,030 (115/22, p = 2,7e-17), bias −5,66 → −2,21; `breath_dual`
  ΔF1 +0,029 (113/25, p = 1,2e-16), bias −2,74 → +0,52, MAE 9,18 → 8,00, ernstklasse 78 → 83
  van 140. **De AHI stijgt, vooral op lichte nachten** (bias laag tertiel +5,7 → +7,7 /u);
  PSG-IPA repliceert zwak (+0,009, 3/5). De synthetische golden-case
  `arousal_autodetect_breath` verandert er niet door (geen kandidaten tussen 0,30 en 0,50
  op die data): golden 9/9 byte-identiek, de verschuiving is alleen op echte opnames
  gemeten.
- **`aasm_v3_breath_dual` naar de klinische familie** (was exploratory; weergavenaam zonder
  "(experimental)"): productiestandaard sinds 07-10, op MESA n=140 F1 gelijk aan `breath`
  (p = 0,84) met gehalveerde bias, dezelfde richting als op 0.17.0. Op de eigen PSG's
  (07-10) verschilt de AHI alleen op nachten waar de thermistorpoort de thermistor
  goedkeurt (R18 +37 /u); zonder menselijke referentie daar.

Registry 22 profielen. Gedragsidentiek voor `aasm_v3_rec`, `mesa_shhs`, `chicago_1999` en
alle overige profielen (golden 9/9 byte-identiek).

## `aasm_v3_breath_dual_v2`: de zuivere vereniging (exploratory, default uit)

Nieuw profiel, afgeleid van `aasm_v3_breath` met ALLEEN `dual_sensor_apnea=True` en
`dual_sensor_corroboration=False`; poort (`envelope_agreement`, blokkerend) en
referentiekanaal (`flow_reference="apnea"`) blijven die van de ouder. Aanleiding: de
verschilmeting op 20 eigen PSG's (`docs/breath_vs_breath_dual_eigen_psg_20261007.md`)
liet zien dat `aasm_v3_breath_dual` via zijn twee extra schakelaars ook RDI/RERA/FRI
(18/20) en de ventilatoire last (5/20) verplaatst. `_with_dual_apneas(..., pure=True)`;
registry 21 → 22; `aasm_v3_breath_dual` zelf is ongewijzigd (test
`test_v1_still_carries_its_four_switches`). **Gemeten 08/09-10 op 12 MESA-nachten
(`docs/breath_dual_v2_20261008.md`): v2 is op AHI, RDI, F1 en apneutelling 12/12 identiek
aan `breath_dual` — de RDI-verschuiving komt van de vereniging zelf, niet van de twee
neven-schakelaars. Doel niet gehaald; profiel blijft exploratory, default uit.**

## Bevroren U-Net-arousaldetector `unet_v1` (opt-in, default lgbm)

**Gedragsidentiek zolang `arousal_detector` "lgbm" blijft** (default op alle 21
profielen, golden 9/9). Bouwt de replicatie van 27-09-2026 in
(`docs/arousal_unet_replicatie_20260927.md`, preregistratie 7fcc4f4: SHHS1 150
verse nachten arousal-F1 0,543 → 0,676 op 134/147, p = 2e-22; MESA-76
0,556 → 0,687; PSG-IPA 0,555 → 0,745 op 5/5).

- `psgscoring/arousal_unet.py`: de inferentieketen — `mne.filter.resample` naar
  50 Hz (dezelfde resampler als `Raw.resample`), per kanaal lopend gemiddelde en
  RMS over 18 min verwijderd, clip ±20 en float16-rondgang (zoals de bench),
  U-Net via **ONNX Runtime** (geen torch in de bibliotheek), 1 s-gemiddelde,
  drempel τ, gaten ≤ 1 s, ≥ 3 s, slaappoort, daarna de 10 s-samenvoeging van de
  keten. Gewicht `psgscoring/data/arousal_unet_v1.onnx` (18 MB, opset 17,
  dynamische tijdas, max |Δ| 2,8e-7 tegen torch) met checksums in
  `arousal_unet_v1.json` (bron `bench/eeg/unet50/model_best.pt`, sha256
  cc91bb86…); `available()` weigert een ander gewicht.
- Nieuw op `PostProcessingRules`: `arousal_detector` ("lgbm" | "unet_v1") en
  `arousal_unet_threshold` (0,35); env `PSGSCORING_AROUSAL_DETECTOR`,
  `PSGSCORING_AROUSAL_UNET_THRESHOLD`, `PSGSCORING_UNET_THREADS`.
- Terugval, nooit stil: zonder EOG of kin-EMG, zonder `onnxruntime` of bij een
  foute checksum draait de LGBM-keten met de reden in
  `summary["unet_fallback_reason"]`; de autonome re-ranker staat onder `unet_v1`
  uit met reden (hij werkt op LGBM-kandidaten). `summary["detector"]` staat op
  "unet_v1" als het net draaide en op "lgbm" bij terugval (afwezig = gewone
  LGBM-keten, ongewijzigd). De pipeline haalt het EOG-kanaal ook buiten de
  multi-afleidingsmodus.
- Pipeline-smoke op PSG-IPA SN1 (`aasm_v3_breath_dual`, env-override): lgbm 41
  arousals / index 7,1 / AHI 5,4 / RDI 9,5 in 224 s; unet_v1 37 / 6,4 / 5,2 / 9,2 in
  72 s (het net kost 5,9 s; de LGBM-kandidaatgeneratie op meerdere afleidingen
  vervalt). Dit is een rookproef, geen meting.
- Getrouwheid (`/srv/CODE/docs/arousal_unet_20261007/getrouwheid_*.json`): op
  PSG-IPA SN1–5 geeft de bibliotheek dezelfde events als het bevroren model in
  fp32 op CPU; de replicatie van 27-09 draaide op CUDA in bf16 en verschilt
  daardoor één event op SN2 (88 → 87) en SN5 (127 → 126), grenzen ≤ 0,22 s.
  CPU-kost 4 threads: 3–4 s voorwaarts, 4,5–6 s totaal per nacht.
- `onnxruntime>=1.16` onder `[ml]` en `[full]`; het gewicht in package-data en
  MANIFEST. Default aanzetten (profiel, werkpunt 0,35 of 0,25) blijft een
  gebruikersbeslissing met klinische aan/uit-controle; doorwerking op
  breath/breath_dual-hypopneeën, RERA/RDI en `coupled_arousal` is nog niet
  gemeten (de replicatie voedde de externe ingang, die RERA overslaat).

## Voorwaardelijke vereniging van enkelsensor-apneus (opt-in, default uit)

**Gedragsidentiek zolang `dual_sensor_confirmation` None blijft** (golden 9/9,
alle 21 profielen op None). Aanleiding: `aasm_v3_breath_dual` is op 07-10-2026
de productiestandaard geworden na de verschilmeting op 20 eigen PSG's
(`docs/breath_vs_breath_dual_eigen_psg_20261007.md`): de tweede sensor is
zuiver additief en voegde op één nacht 426 druk-apneus toe die de goedgekeurde
thermistor niet zag, het merendeel zonder desaturatie of arousal. De
vereniging kan "thermistor te ongevoelig" niet onderscheiden van "patiënt
ademt door de mond en de canule ziet niets".

Nieuw op `PostProcessingRules`: `dual_sensor_confirmation`
(`"thermistor_or_consequence"`), `dual_sensor_confirm_thermistor_drop`
(0,72 — de gekalibreerde thermistordrempel van 22-08, hier als
bevestigingsdrempel), `dual_sensor_confirm_desat_pct` (3,0) en
`dual_sensor_confirm_arousal_window_s` (15,0); env
`PSGSCORING_DUAL_SENSOR_CONFIRMATION` en `PSGSCORING_DUAL_SENSOR_CONFIRM_DROP`.
Een alleen-druk-apneu blijft staan als de thermistor minstens 0,72 zakt
(Hilbert-omhullende, 0,10–0,70 Hz, mediaan tijdens het event tegen de 60 s
ervoor — `postprocess.flow_envelope` / `envelope_drop`), óf een desaturatie
≥ 3 % draagt, óf — na de arousalstap — een arousal begint in [t0, t1 + 15 s];
anders vervalt hij en valt het venster terug op de hypopneeroute. Een apneu
die alleen een afgekeurde thermistor zag heeft een gevolg nodig; `both`
blijft ongemoeid. Fase 1 in de samenvoeging
(`confirm_single_sensor_apneas`), fase 2 na `_normalise_arousal_block`
(`resolve_pending_apneas`); boekhouding in
`respiratory["dual_sensor_apnea"]["confirmation"]` incl. de vervallen events.
Bekende grens: de arousalstap (RERA/koppeling) ziet de "pending" apneus nog
staan; een door een later vervallen apneu onderdrukte RERA komt niet terug.

Harnas `scripts/validate_mesa.py`: `--profiles` × `--strictness` geeft nu
alle combinaties (strictness per profiel gezet, ook op de duale kinderen),
`--dual-confirmation` voegt per duaal profiel een arm `+conf` toe,
`--exclude-recordings-file` sluit kalibratienachten uit, en per opname
worden `flow_channels` (poortlog), `dual_sensor_apnea` en per apneu
sensorherkomst/bevestiging/thermistordaling/desaturatie weggeschreven.
Preregistratie en meting: `docs/breath_dual_mesa_preregistratie_20261007.md`.

**Gemeten 07/08-10-2026 op MESA n=140 (`docs/breath_dual_mesa_20261007.md`) en NIET
gepromoveerd:** `breath_dual+conf@0,50` tegen `breath_dual@0,50` gepaarde ΔF1 mediaan 0,000
(gemiddeld +0,007; beter 62, slechter 19, gelijk 59; p = 1,1e-6), AHI-bias −4,30 tegen
−2,74 /u (bewaker ≤ 1,0 /u gefaald), MAE 8,34 tegen 9,18, ernstklasse 82 tegen 78 van 140.
Per event: thermistor-bevestigde druk-apneus (678) zijn in 68 % een NSRR-apneu; de
vervallen events (793 alleen-druk + 408 alleen-thermistor) in 1–8 %. De vlag blijft
opt-in, default None. Zelfde run: `breath_dual` = `breath` op F1 (p = 0,84) met bias −2,74
tegen −5,66; `hypopnea_strictness` 0,30 onder `breath_dual` ΔF1 +0,029 (113/25,
p = 1e-16), bias +0,52.

## Kandidaatpoort voor de Rule-1A-arousaltak (default uit, gemeten, niet gepromoveerd)

**Gedragsidentiek zolang de velden None blijven** (golden 9/9). Nieuw op
`PostProcessingRules`: `rule1a_arousal_min_flow_reduction_pct`,
`rule1a_arousal_max_duration_s`, `rule1a_arousal_min_local_reduction_pct`
(env `PSGSCORING_RULE1A_GATE_{MIN_RED,MAX_DUR,MIN_LOCAL_RED}`); de poort
zit in `reinstate_rule1a_arousal_hypopneas` vóór de koppeling en telt in
`stats["gate_rejected_by_reason"]`. `no_desaturation`-kandidaten en
herstelde events dragen nu `flow_reduction_pct`/`local_reduction_pct`.

Aanleiding: de orakel-decompositie van 17-09 (`docs/orakel_rule1a_20260917.md`)
— met referentie-arousals matcht 44 % van de herstellingen een
referentie-hypopneu terwijl elke koppeling een echte arousal heeft.
Meting (`docs/orakel_rule1a_poort_20260917.md`): afleiding op 40 verse
nachten gaf 55 %/45 s/30 % (R1 0,60); de replicatie op n150 haalde
R1 0,504 — het plafondcriterium (≥ 0,60) niet; met eigen arousals
F1-neutraal (p = 0,22) en T1-bias +1,3/u. Blijft uit. Kanttekening: 0,50
is pariteit met de gewone precisie van de detector op per-nacht-medianen
(0,500 vs 0,520; gepoold 0,504 vs 0,568).

**Meting, geen bibliotheekwijziging (27-09):** de bevroren U-Net-arousaldetector uit de
dsp-scout-bench (`bench/eeg/`) is gerepliceerd volgens
`docs/arousal_unet_preregistratie_20260927.md` — harnas
`scripts/arousal_unet_replicatie.py`, rapport `docs/arousal_unet_replicatie_20260927.md`.
SHHS1 150 verse nachten: arousal-F1 0,543 → 0,676 (beter op 134/147, p = 2·10⁻²²,
mediane count-ratio 0,85); MESA 76 verse nachten 0,556 → 0,687 (72/76); PSG-IPA
0,555 → 0,745 (5/5). Alle vooraf vastgelegde criteria gehaald; CPU-inferentie 5 s/nacht;
alleen-EEG is slechter dan de huidige detector (verplichte terugval). Niets in de
bibliotheek verandert; inbouw als profielveld `arousal_detector = "unet_v1"` is een
aparte stap en een aparte beslissing.

# v0.34.2 — 2026-09-16 — ultra-reviewcorrecties: claims, paden, publicatiepoort

**Gedragsidentiek aan 0.34.0/0.34.1 — geen wijziging aan de scoringscode.**
Vijftien bevindingen uit een max-effort review van de vier commits sinds
0.34.0, alle verholpen behalve de attributiekwestie (aparte beslissing):

- **README-claims rechtgezet (PyPI is per release onwijzigbaar, vandaar
  deze release):** de FDA-valutaband staat nu correct als 2,5–97,5-
  percentielband over C(12,3)=220 *afhankelijke* drie-scoorderpanels uit
  dezelfde 12 scoorders op vijf PSG-IPA-opnames (gemeten op 0.32.0), met
  de breedte-beperking t.o.v. 510(k)-studies (n=30–100) expliciet; de
  caveats zijn nu klikbare GitHub-links; de vergelijkingstabel meldt niet
  langer dat de re-ranker "default uit" staat (AAN sinds 0.34.0).
- **Testaantal gepind i.p.v. met de hand geteld:** nieuwe test
  `test_readme_test_count.py` vergelijkt de README-claim met de echte
  collectie (0.34.1 claimde 1474 waar de commit 1464 meldde).
- **Padmigratie afgemaakt:** ~25 meetscripts wezen nog naar /home/bart-
  dataroots (sinds de herconfiguratie Permission denied; data staat op
  /srv/DATA) of naar ~/CODE/.venv-dl; twee hypoxic-burden-scripts hadden
  een sys.path naar het onbestaande psgscoring-dev — een stille no-op
  die de geïnstalleerde release mat onder de vlag van de dev-boom; nu
  zelf-lokaliserend via Path(__file__).
- **Publicatiepoort valideert nu de artifacts zelf:** twine check,
  wheel-installatie + smoke-import, en de volledige suite vanuit de
  uitgepakte sdist. De sdist van 0.34.1 scheepte een suite die bij
  collectie crashte (CHANGELOG.md en drie harnasscripts ontbraken —
  nu in MANIFEST.in).
- **Workflow-hardening:** top-level `permissions: contents: read`;
  alle actions SHA-gepind (de publish-stap draagt de OIDC-identiteit);
  `skip-existing` voor het her-uploadpad; versieverificatie canoniek
  (PEP 440) vanuit pyproject i.p.v. een sed op de wheelnaam, en de
  tag-vergelijking alleen op het release-event (workflow_dispatch vanaf
  een branch faalde gegarandeerd op TAG_VER="main").
- **thermal_guard faalt luid:** een onleesbare temperatuur is niet
  langer 0 °C (= nooit ingrijpen) maar SENSOR-FAIL + unit-stop, met
  /sys/class/thermal-fallback nu lm-sensors op de verse OS ontbreekt.
- **developer_handbook/copilot-instructions bij de tijd:** versies
  verwijzen naar pyproject i.p.v. hardcoded v0.7.2, 23 submodules,
  dataroots /srv/DATA, geheugenlocatie -srv-CODE, en de .venv is
  herbouwd op een gedeelde interpreter onder /srv/CODE (de oude
  symlinkte in het ontoegankelijke /home/bart).
- **CHANGELOG 0.34.2rc1 gecorrigeerd:** die noemde zich de eerste
  trusted-publishing-release; v0.32.0 en v0.34.1 gingen al door de
  workflow.

# v0.34.2rc1 — 2026-09-15 — testrelease van de publicatiepijplijn (trusted publishing)

**Gedragsidentiek aan 0.34.1 — alleen het versienummer.** Bewuste
oefenrelease van de trusted-publishing-pijplijn (OIDC, environment
"pypi"); een rc zodat `pip install psgscoring` hem niet oppikt terwijl
de keten wordt beproefd. Correctie 16-09: de oorspronkelijke entry
noemde dit "de eerste release die via trusted publishing gaat" — dat is
onjuist; v0.32.0 (03-09) en v0.34.1 (43 minuten eerder) publiceerden al
via dezelfde workflow, alle jobs groen. Dit was de eerste *bewust als
pijplijntest opgezette* release, niet de eerste door de pijplijn.

# v0.34.1 — 2026-09-15 — documentatierelease: demovideo's + actuele cijfers op de PyPI-landingspagina

**Gedragsidentiek aan 0.34.0 — geen enkele codewijziging.** PyPI rendert de
README alleen bij een nieuwe release; deze release brengt de landingspagina
bij met wat er sinds de 0.34.0-upload op GitHub bijkwam:

- Demo-sectie: vier ~90 s walkthrough-video's (en/nl/fr/de, Full-HD,
  synthetische opname — geen patiëntdata) als release-assets aan
  YASAFlaskified v0.38.6, met de Herkomst-tabel en de autonome
  re-ranking-rij in beeld.
- De zes onderscheidende punten uit de GitHub-README van 08-09 (o.a. de
  FDA-valuta-meting: mediane PPA 78,8 % over 220 drie-scoorderpanelen, en
  de autonome arousal-getuige die sinds 0.34.0 default AAN staat op
  aasm_v3_rec) bereiken nu ook PyPI.
- Architectuurcijfers bijgewerkt (23 submodules, ~21k regels, 1474
  unittests) en het versie-pin-voorbeeld wijst naar deze release.
- Padverwijzingen in docs/scripts volgen de werkstation-herconfiguratie
  (/home/bart/CODE -> /srv/CODE).

# v0.34.0 — 2026-09-08 — de autonome re-ranker staat AAN op aasm_v3_rec

**Dit verandert een klinisch getal op montages met Pleth + hartslagreeks:
de arousalselectie.** De AHI verandert nooit (de re-ranker raakt alleen
de arousalstap; reinstatement staat default uit), en op montages zonder
Pleth of bruikbare hartslag verandert er níets — de provenance in
`summary["autonomic_rerank"]` zegt dan waarom.

Gebruikersbeslissing 2026-09-08, op het bewijs van 0.33.0: replicatie met
bevroren model op 40 disjuncte verse MESA-nachten (ΔF1 +0,0097 mediaan,
30/40 beter, p=0,0001; telling niet slechter, p=0,20) en een klinische
aan/uit-controle op een SOMNO-achtige split-night (respiratoir
byte-gelijk, arousals 209→212, jaccard 0,78 — zachte herordening binnen
dezelfde K). Alleen `aasm_v3_rec`; alle andere profielen, inclusief de
bevroren (mesa_shhs, chicago_1999), blijven uit.

# v0.33.0 — 2026-09-08 — autonome arousal-re-ranker (opt-in) + gegradeerde Rule 1B en poorten, alles default uit

**Gedragsidentiek aan 0.32.0 zolang geen vlag wordt aangezet.** Golden 9/9
byte-identiek; mesa_shhs en de bevroren profielen zijn extra gepind.

## Nieuw: `arousal_autonomic_rerank` (default uit)

De eerste externe getuige voor arousals: een logistische re-ranker op de
LGBM-kandidaten met [kans, PWA-min-ratio, PWA-vlag, HR-stijging, duur,
REM], top-K met K = de drempelkeuze, daarna de bestaande
10s-samenvoeging. Gevalideerd volgens de huisregel: afleiding op 39 verse
MESA-nachten (kruisgevalideerd ΔF1 +0,006, p=0,0018), replicatie met
BEVROREN model op 40 disjuncte verse nachten: **ΔF1 +0,0097 mediaan,
beter op 30/40, Wilcoxon p=0,0001; telling niet slechter (p=0,20)**. De
hartslagversnelling draagt de winst. Model bevroren in
`data/autonomic_rerank_v1.json` met coëfficiëntenwacht in de tests.
Vergt Pleth + hartslagreeks (nieuwe kanaalrol "pleth"); niet toepasbaar
= ongewijzigd pad met reden in `summary["autonomic_rerank"]`.
Dossier: docs/overnames_commercieel_metingen_20260907.md.

## Nieuw, allemaal default uit (gebouwd en gemeten, niet gepromoveerd)

- `rule1b_graded` + `lgbm_candidates`-export: een arousalkans mag een
  hypopneu bevestigen, nooit meetellen (dossier verliesrekening 04-09).
- `shape_evidence_two_pass` + `shape_evidence_csr_gate`: de
  tweepassagepoort en de conditionele CSR-poort op de gegradeerde
  subtypering (dossier basiskans 02/05-09; s=0,25 blijft de uitrol).
- `local_baseline_recovery_anchor`: het herstel-anker tegen de
  basislijncollaps bij hoge AHI (replicatie: uniforme +8,6/u-ruil,
  beslissing open).
- `plm`/overige: geen wijzigingen.

## Meetverslagen in docs/

Consensus-PPA tegen 2/3-panels (FDA-valuta), pleth fase 0+1,
canule-uitvalprevalentie, CAISR/ABED-benchmark, hoge-AHI-verliesrekening,
commerciële-systemenoverzicht.

# v0.32.0 — 2026-09-03 — MESA-achtige montages krijgen alle drie de EEG-afleidingen

**Dit verandert een klinisch getal op montages met generieke EEG-namen.** De
arousal-index en de event-F1 veranderen daar; op montages met regionale namen
(F4-M1, C4-M1, O2-M1 …) verandert er niets — daar koos de picker al drie
afleidingen en blijft het werkpunt het besluit van 30-08.

## Wat er mis was

`arousal_derivation_channels` loopt na de eerste keuze een regiovolgorde af
met sleutels als `C4-M1`, `O2` en `F4`. Een opname die zijn kanalen
`EEG1/EEG2/EEG3` noemt draagt geen enkele sleutel, dus bleef het bij één
afleiding waar er drie lagen. Het hele MESA-cohort is zo jarenlang op één
kanaal gescoord — inclusief elk arousalgetal dat wij eruit rapporteerden.

## Wat er nu gebeurt

Twee gekoppelde wijzigingen, beide default aan:

* `arousal_generic_derivations = True` — vindt de regiovolgorde niets, dan
  vullen generiek benoemde EEG-kanalen de afleidingsset aan tot drie.
  `_Off`-kanalen (1 Hz gelijkstroomlijnen in MESA) blijven erbuiten.
* `arousal_lgbm_threshold_generic = 0.80` — het werkpunt hoort bij het pad:
  de ruimere kandidaatpool van drie afleidingen vraagt een hogere drempel.
  Drie afleidingen op de klinische 0,70 overtellen (index 25,2 tegen
  menselijk 20,9); een globale 0,80 zou de kliniek 19 % te laag laten tellen
  (PSG-IPA, 30-08, 10 s-regel aan). Alleen waar de terugval vuurt geldt 0,80.

## De cijfers

End-to-end op twee disjuncte MESA-sets, huidige stand tegen drie afleidingen
op 0,80, beslisregel vooraf vastgelegd:

| set | n | ΔF1 | beter op | \|bias\| |
|---|---:|---:|---:|---|
| 3 | 87 | +0,0943 | 85/87 (p=6,1e-16) | 3,57 → 3,11 (p=0,042) |
| 5 | 89 | +0,1079 | **89/89** (p=2,6e-16) | 5,75 → 4,37 (p<1e-4) |

Event-F1 van 0,44 naar 0,56 — van 65 % naar **82 % van het menselijke
plafond** (0,679; 330 scoorderparen, PSG-IPA). De index komt op 20,8 tegen
een menselijke 20,9. Anders dan bij eerdere arousalknoppen verbetert de
telling mee met de localisatie in plaats van ertegenin.

## Wat expliciet NIET verandert

* `mesa_shhs` en `chicago_1999` blijven gepind op het oude gedrag
  (byte-identiteit voor paper v31/v37), net als `aasm_v1_rec`, `aasm_v2_rec`
  en `cms_medicare`.
* Het klinische werkpunt blijft 0,70 — de meting die 0,80 ook daar aanwees
  bleek zonder de 10 s-regel te hebben gedraaid en is ongeldig verklaard.
* `arousal_alpha_band_wide` blijft uit: in de eindconfiguratie is het effect
  niet van nul te onderscheiden (ΔF1 +0,0027, p=0,14; dossier gesloten).

## Verder in deze release

* `_snore_during` weigert een kanaal waarvan de Nyquist onder de snurkband
  ligt (`SNORE_MIN_SF_HZ = 60`): het MESA-kanaal dat `Snore` heet staat op
  32 Hz en kan het verschijnsel niet dragen. `None` betekent "niet gemeten",
  geen berekende onwaarde die als "niet gesnurkt" zou doorwerken.
* Snurkcriterium 1 (§6.1) meet nu tegen de 120 s vóór het event in plaats van
  tegen een nachtpercentiel — dezelfde contrastvorm als de andere twee
  criteria. Ongevalideerd: er bestaat geen cohort met snurkkanaal én
  menselijke hypopnee-subtypes (zie
  docs/hypopnee_subtypering_geen_referentie.md).

# v0.31.6 — 2026-09-02 — de subtypering van apneus is gerepareerd

**Dit verandert een klinisch getal.** De verdeling obstructief/centraal
verschuift; de AHI niet. Bij een heranalyse van een oudere opname kan een
patiënt die eerder als overwegend obstructief werd getypeerd nu overwegend
centraal lezen. Dat onderscheid bepaalt de therapiekeuze — CPAP tegen ASV.

## Wat er mis was

Op PSG-IPA noemden wij 60 van de 75 menselijk-centrale apneus obstructief. De
omgekeerde richting klopte bijna perfect (153 van 154): geen classificatiefout
dus, maar een eenzijdige bias. Per beslisregel uitgesplitst was het 33× de
fasehoek en 27× de restcategorie.

Fasehoek, paradoxcorrelatie en ruwe variabiliteit zijn **vormmaten**. Ze
beschrijven de structuur van een signaal en zeggen niets over of er signaal
*is*. Onder de effortdrempel meten ze ruis — en ruis heeft vorm. Bij een
centrale apneu bewegen thorax en abdomen per definitie nauwelijks, dus daar
beslisten drie regels op ruis.

## Wat er nu gebeurt

`shape_evidence_weight()` schaalt de zeggingskracht van elke vormmaat met
`effort_ratio / EFFORT_PRESENT_RATIO`. Vol gewicht bij volle inspanning, nul
bij afwezige, geleidelijk daartussen — dezelfde behandeling die AASM Rule 1A in
dit pakket al kreeg.

Een harde poort werkte niet: die ruilde de ene bias voor de andere (centrale
recall 98,7 %, obstructieve 44,8 %). `EFFORT_ABSENT_RATIO` is geen natuurlijke
grens; een obstructief event met een slecht zittende band heeft een lage
effortverhouding en toch echte paradox.

## De meting

| cohort | arm | recall centraal | recall obstructief | κ |
|---|---|---:|---:|---:|
| PSG-IPA | huidig | 20,0 % | 99,4 % | 0,139 |
| PSG-IPA | **s=0,25** | **66,7 %** | **98,7 %** | **0,434** |
| MESA | huidig | 30,6 % | 88,9 % | 0,195 |
| MESA | **s=0,25** | **61,4 %** | **71,9 %** | **0,260** |

MESA op 2108 gekoppelde apneus waarvan 519 menselijk-centraal, PSG-IPA op 286.
Het criterium lag vooraf vast: hogere κ **én** beide recalls boven 60 %. Van de
vijf gemeten werkpunten haalden er twee dat; 0,25 is het hoogste dat op
**beide** cohorten slaagt.

Op PSG-IPA is 0,30 de top (κ 0,463), maar daar zakt de obstructieve recall op
MESA naar 66,5 %. Vandaar 0,25: geijkt op twee cohorten, niet gekozen op één.

## De prijs, expliciet

Op MESA daalt de obstructieve recall van 88,9 naar 71,9 %. Dat is een echte
afruil en geen gratis winst. Ze is aanvaard omdat de andere kant zwaarder weegt:
wij noemden vier op de vijf centrale apneus obstructief, en dat stuurt een
patiënt naar de verkeerde therapie.

`mesa_shhs` en `chicago_1999` blijven op het oude gedrag — die reproduceren
gepubliceerde resultaten.

## Ook in deze release

* `expected_scorer_agreement()` — elke AHI draagt nu de gemeten
  mens-tegen-mens overeenstemming bij die ziektelast. Op PSG-IPA halen twaalf
  scoorders onderling F1 0,948 op de zwaarste opname en 0,553 op de lichtste,
  waar de ene expert één event scoorde en de andere achtendertig. Een AHI van 8
  en een AHI van 40 dragen niet dezelfde zekerheid.
* `classify_hypopnea_type()` — de eigen subtyperingsregel van de manual
  (§6.1), default uit. Onbruikbaar zonder snurkkanaal: het bandfilter haalt
  snurktrillingen weg, en uit de neusdruk is snurken niet af te leiden
  (AUC 0,48 tegen flow-gematchte ademhaling). Abstineert met `uncertain` in
  plaats van te gokken.
* `plm_bilateral_window_s` — de manual zegt 5 s onset-tot-onset, de code stond
  op 0,5 s. Vlag, default op het oude gedrag; op PSG-IPA scheelt het −15 tot
  −22 % in de LM-telling.
* `ahi_rule_conformity()` — welke AASM-regel deze AHI draagt, naast het getal.
* `pre_lgbm_events` — de arousalkandidaten, niet alleen hun aantal.

1394 tests, golden 9/9, mypy schoon.

# v0.31.5 — 2026-08-31 — ook de houding en het snurken per deel van de nacht

Sluit aan op 0.31.4, dat de arousalindex, de RDI en de PLM-index splitste. Daar
bleven twee families over de hele nacht staan; ze staan er nu naast.

* **`split_night["position"]`** — de positie-AHI per helft. Dit is geen bijzaak
  bij een split-night: ligt de patiënt in het diagnostische deel vooral op de
  rug en onder therapie vooral op de zij, dan verklaart de **houding** een deel
  van de daling die anders volledig aan de CPAP wordt toegeschreven. Eén
  positie-AHI over de hele nacht maakt dat onzichtbaar.
* **`split_night["snore"]`** — de snurkindex per helft. De drempel is het 60e
  percentiel van de RMS-verdeling over het HELE signaal en hangt niet van het
  hypnogram af, dus beide helften liggen aan dezelfde meetlat. Was die drempel
  per segment bepaald, dan trok een stille tweede helft zijn eigen lat omlaag
  en rapporteerde alsnog snurken — dat staat nu als test vast.

Beide zijn dunne lagen op `analyze_position` en `analyze_snore`, in dezelfde
vorm als `segment_spo2`: het hypnogram buiten het venster op wake, de analyse
opnieuw. Geen tweede telling van slaaptijd per houding.

Daarmee draagt `split_night` acht families: `segments`, `summaries`, `spo2`,
`arousal`, `rdi`, `plm`, `position` en `snore`.

## REPARATIE: `split_night["plm"]` uit 0.31.4 telde de verkeerde beweging

**Wie 0.31.4 gebruikt en de PLM-index per segment leest, moet naar 0.31.5.**

`analyze_plm()` publiceert in `events` alle IN AANMERKING KOMENDE
beenbewegingen, maar de PLM-index rekent alleen de bewegingen die deel
uitmaken van een gekwalificeerde reeks — vier of meer, interval 5 tot 90 s.
Elke beweging draagt daarvoor `is_plm`. `segment_plm()` telde de lijst zelf.

Op MESA-opname 0001 met een kunstmatig breekpunt halverwege gaf dat:

| | deel 1 | deel 2 | hele nacht |
|---|---:|---:|---:|
| PLMI, 0.31.4 | 91,3 | 29,2 | 12,9 |
| PLMI, 0.31.5 | 22,5 | 3,3 | 12,9 |

Twee helften die allebei ver boven hun eigen gemiddelde liggen kan niet: een
index per uur is een gewogen gemiddelde van zijn delen. De synthetische test
kon het niet zien, omdat een met de hand gemaakte lijst per constructie alleen
reeksdeelnemers bevat. **Een echte opname legde het binnen een minuut bloot** —
en dat is het argument om er altijd één doorheen te halen voordat een index
naar buiten gaat.

Er staan nu twee invarianten op: de segmenttellingen moeten optellen tot de
nachttelling, en de nachtindex moet tussen die van de twee helften liggen. Geen
enkele toets op de segmenten onderling ving dit; alleen de vergelijking met het
nachtgetal doet dat.

`n_lm_eligible` staat er per segment bij, zodat het verschil tussen "beweging"
en "reeksdeelnemer" zichtbaar is in plaats van verborgen.

## Wat NIET gesplitst is, en waarom

Vijf grootheden staan nog over de hele nacht. Geen van vijf staat in een
klinische kernsectie van het rapport, en elk vraagt meer dan een venster:

* **FRI-index** — vraagt de onsets van de FRI-events, zoals `rera_onsets_s` die
  nu voor de RERA's draagt. Cheap, maar niet gedaan zonder een lezer die erom
  vraagt.
* **LM-index** — de teller is `sleep_lms`, een SUPERSET van de gepubliceerde
  `events` (die zijn al ontdaan van respiratoir-geassocieerde bewegingen). Uit
  de uitvoer alleen is hij dus niet exact te herleiden; een schatting zou
  dezelfde klasse fout zijn als die hierboven.
* **PLM-arousalindex** — hangt aan `_compute_arousal_etiology`, dat NA het
  split-blok draait.
* **Hypoxische en ventilatoire last** — `compute_hypoxic_burden()` neemt vier
  profielafhankelijke argumenten; die door het split-blok heen halen koppelt
  twee stappen die nu los staan.
* **Centrale-instabiliteitsindex** — post-processing, na het split-blok.

1323 tests, golden 9/9, mypy schoon. Geverifieerd op MESA-opname 0001 (12 u,
723 beenbewegingen, 155 reeksdeelnemers).

# v0.31.4 — 2026-08-31 — bij een split-night gaat nu ELKE index over het juiste stuk nacht

0.29.0 splitste de AHI en de saturatie. De **arousalindex, de RDI en de
PLM-index bleven over de hele nacht staan** — inclusief de uren onder CPAP — en
stonden in het rapport naast een diagnostische AHI alsof ze over dezelfde
meting gingen.

De fout heeft een richting. Een geslaagde titratie drukt elk van die indices
omlaag, dus het nachtgemiddelde laat de meting waarop de diagnose rust
stelselmatig milder lijken. Op een synthetische split-night van dit type:

| | diagnostisch | onder therapie | hele nacht |
|---|---:|---:|---:|
| AHI | 36,0/u | 4,6/u | 20,3/u |
| **arousalindex** | **36,0/u** | **0,0/u** | **18,0/u** |
| RDI | 36,0/u | 4,6/u | 20,3/u |
| ODI3 | 36,0/u | 4,6/u | 20,3/u |

De arousalindex halveert in het nachtgemiddelde.

## Wat erbij komt

`split_night` draagt drie nieuwe families naast `segments`, `summaries` en
`spo2`:

* **`arousal`** — `arousal_index` per helft, met `respiratory_arousal_index` en
  `spontaneous_arousal_index` erbij. Die twee worden hier DIRECT geteld op het
  `type` dat de correlatiestap op elk event zet, niet — zoals bij de nachtindex
  — door de totaalindex naar rato van de etiologiefractie te verdelen. Dat kan
  omdat de events beschikbaar zijn, en het is de eerlijker vorm: juist de
  verhouding respiratoir/spontaan verschilt tussen de twee helften. Een lijst
  zonder `type` (extern aangeleverde arousals) houdt de deelindices op `None`,
  niet op nul.
* **`rdi`** — `rera_index` en `rdi` per helft. Hiervoor publiceert de
  respiratoire uitvoer nu `rera_onsets_s`: de onsets van de RERA's die de
  autoritatieve telling meetelde. Zonder die lijst is een telling een getal, en
  een getal is niet over een breekpunt te verdelen. `detect_reras()` heeft een
  eigen, ruimere definitie en blijft niet-autoritatief.
* **`plm`** — `plm_index` per helft, geteld op de bewegingen die de PLM-stap al
  had goedgekeurd. Een reeks die over het breekpunt loopt valt in beide helften,
  elk met de bewegingen die er tijdens vielen.

Alles deelt door **dezelfde noemer als de segment-AHI**, opgehaald uit
`_compute_summary` in plaats van opnieuw uitgerekend. Een tweede definitie van
slaaptijd is hier eerder misgegaan: één rapport toonde 44,3/u en 43,2/u voor
dezelfde teller.

## Volgordebewaking

`_cap_plm_event_list()` kort de PLM-lijst in tot de payloadgrens. Draaide die
stap vóór het split-blok, dan telde de segment-PLM-index alleen het begin van
de nacht — stil, want een afgekapte lijst ziet er niet afgekapt uit. Precies dat
overkwam `plm_arousal_index` vóór 22-08-2026. Er staat nu een test op die de
volgorde uit de bron leest.

## Nog niet gesplitst

De positie-AHI en de snurkindex staan nog over de hele nacht. Ze vragen de
positie- respectievelijk geluidsdata per segment, wat een grotere ingreep is dan
deze; het staat genoteerd, niet stilgezwegen.

1317 tests (24 nieuw), golden 9/9, mypy schoon.

# v0.31.3 — 2026-08-31 — de CSR-herclassificatie staat default uit

**Gedragswijziging op een gerapporteerd getal.** De AHI blijft gelijk; de
**OAHI stijgt** op opnames met Cheyne-Stokes, en de subtypeverdeling verschuift
van centraal naar obstructief. `mesa_shhs` en `chicago_1999` zijn gepind en
reproduceren ongewijzigd. Golden op één case opnieuw gezet, 1278 tests.

## Wat er gemeten is

De regel maakte van elke CSR-gevlagde obstructieve of gemengde apneu een
centrale. Ze is nooit tegen een referentie gehouden vóór invoering. Nu twee
keer gemeten met hetzelfde antwoord — MESA, 52 bruikbare opnames, 841 gematchte
paren op de 38 CSR-nachten, beide armen op dezelfde opnames en hetzelfde zaad:

| | aan | uit |
|---|---:|---:|
| Cohen κ | 0,090 | **0,185** |
| accuraatheid | 0,650 | **0,815** |
| recall obstructief | 0,680 | **0,901** |
| recall centraal | **0,466** | 0,276 |

De dominante fout — obstructief dat centraal genoemd wordt — zakt van 232 naar
72 van de 725.

**De prijs staat erbij:** de centrale recall daalt van 0,466 naar 0,276. De
regel vindt dus werkelijk centrale events; ze koopt die alleen met een veelvoud
aan valse. 160 obstructieve events teruggewonnen tegen 22 centrale verloren is
een slechte ruil, en κ zegt dat ook.

De DETECTIE is in elk stratum tot op drie decimalen gelijk. Dat is de controle
die zegt dat dit alleen de typering meet: de stap verplaatst geen events, hij
hernoemt ze. Zonder Cheyne-Stokes zijn beide armen identiek (κ 0,311), want
daar vuurt de regel niet.

## Waarom dit de OAHI raakt

`_oahi_at()` selecteert op `type == "obstructive"`. Een event dat centraal
genoemd wordt, valt dus uit de obstructieve index. De golden laat het zien op
de case `poor_quality`: **`oahi_all` 0,0 → 6,3**, omdat het enige obstructieve
event van die opname was weggeherclassificeerd. `ahi_total` verandert niet — die
telt alle apneutypes.

Voor een lezer van een rapport: een patiënt die eerder als overwegend centraal
getypeerd werd, kan nu overwegend obstructief lezen. Bij een heranalyse van een
oude opname is dat zichtbaar.

## Wat hier NIET uit volgt

Dat de classifier gelijk heeft. De NSRR-referentie is één scoorder zonder
spreidingsmaat, en obstructief-versus-centraal op een CSR-nacht is ook voor
mensen moeilijk. κ 0,185 blijft zwak: uitzetten repareert de subtypering niet,
het maakt haar minder verkeerd. De centrale recall die is ingeleverd, is precies
wat een betere arbiter zou moeten terugwinnen — de ECG-tak, die op een MESA-
opname in 40 van de 40 vensters zweeg, of een PTT-surrogaat uit de pleth.

# v0.31.2 — 2026-08-31 — de CSR-herclassificatie claimt niet meer wat ze niet kan waarmaken

Eén zichtbare wijziging, en die raakt geen enkele index: de **confidence van
CSR-herclassificeerde events** wordt niet langer kunstmatig opgetrokken. De AHI,
de OAHI en alle afgeleide indices blijven gelijk. Golden 9/9, 1277 tests.

## Een rapport dat zichzelf tegensprak

Een uitgeleverd rapport toonde "centraal 29 (40 %)" op twee sterren bij een
patiënt met een split-night van 83,5/u zonder CPAP en 1,1/u ermee. Die 29
centrale events waren niet als centraal gedétecteerd: ze kwamen alle 29 uit de
CSR-herclassificatie, die obstructieve en gemengde apneus in een
Cheyne-Stokes-dal centraal noemt. Een respons die zo volledig is op druk wijst
juist op obstructieve events.

Die stap is op 14-08 gemeten en zwak bevonden op precies de nachten waar hij
vuurt: `docs/subtypering_mesa_20260814.md`, MESA n=52, **κ = 0,091** op
CSR-nachten tegen 0,311 zonder, met 230 van de 235 fouten in de richting
obstructief → centraal. Er veranderde toen niets. Nu wel.

**De confidence wordt niet meer opgetrokken.** De regel zette
`max(conf, 0.80)` met als toelichting dat de CSR-context goed bewijs levert —
en verhoogde daarmee het vertrouwen in juist de beslissing die daar het zwakst
is. De sterrenkolom in het rapport leest dat veld, en 0,80 valt in de band
0,60–0,84; dat is waarom 26 van die 29 events twee sterren droegen. Events
houden nu hun eigen confidence uit `classify_apnea_type`.
`csr_confidence_floor` herstelt het oude getal voor een reproductie.

**De therapiehelft wordt nu gebruikt.** Bij een split-night is die een
onafhankelijk signaal over de subtypering dat de scoring nooit raadpleegde.
`csr_therapy_contradiction()` meldt de tegenspraak wanneer een ernstige
diagnostische AHI onder therapie onder 5/u zakt terwijl de meerderheid van de
centrale events uit herclassificatie komt. Conventionele drempels, geen
zelfbedachte: 5/u voor behandelsucces, 15/u zodat een vrijwel-volledige respons
iets betekent. Het is een OBSERVATIE — geen event gaat terug, geen index
beweegt.

**De stap is meetbaar geworden.** `csr_reclassification` bestond al sinds
v0.4.x, twee profielen zetten hem expliciet, en `pipeline.py` gaf hem nooit
door: uitzetten deed niets.

## Twaalf profielvelden zonder consument

`profiles.py` heet in de code "the single source of truth" voor het
scoringsgedrag. Twaalf van de 101 velden waren dat niet — gedeclareerd, gezet
door profielen, gelezen door niets.

Ze waren niet onopgemerkt: **vier tests hielden ze in leven** door de declaratie
te pinnen in plaats van het gedrag. `assert p.hypopnea.sensor ==
"nasal_pressure"` bewijst dat een veld een waarde heeft, niet dat iets het
leest, en zo'n assert kan niet falen door de bedrading weg te halen.

Twee ervan sliepen niet maar logen, en zijn verwijderd in plaats van bedraad:

* `HypopneaRules.sensor` dupliceerde `flow_fallback_strategy` en sprak het bij
  `chicago_1999` tegen — het veld zei `nasal_pressure_or_flow`, dus mét
  terugval, terwijl de bedrade strategie `none` was.
* `unsure_as_hypopnea` beschreef hoe de NSRR-annotatie gelezen moet worden, niet
  hoe wij scoren; dat hoort in het harnas, waar het ook al staat.

`tests/test_profile_fields_have_a_consumer.py` bewaakt de rest: een nieuw veld
zonder consument dwingt nu een beslissing af in plaats van een ontdekking
tijdens een meting.

## De MESA-bias stond op de verkeerde referentie

De README meldde −5,30/u op MESA en dat las als onderdetectie. Grotendeels is
het dat niet. `aasm15` crediteert hypopneeën die alleen via een arousal
kwalificeren, en `aasm_v3_rec` kan die per constructie niet produceren.

De nieuwe referentiearm `desat3_all` — dezelfde reconstructie, alle apneutypes,
hypopneeën op alleen desaturatie — geeft:

| profiel | vs `aasm15` | vs `desat3_all` |
|---|---|---|
| `aasm_v3_rec` | −5,26 | **−1,43** |
| `aasm_v3_breath` | −5,13 | **−1,31** |

Beide verschuiven met dezelfde ≈3,8/u. Dat twee profielen met verschillende
hypopneedetectoren dezelfde correctie krijgen, is wat dit tot een eigenschap
van de referentie maakt. Beide README's zijn bijgewerkt.

# v0.31.1 — 2026-08-30 — eerlijke rapportage, twee dode knoppen bedraad, CI groen

**Geen gedragswijziging.** Geen enkel profiel scoort anders; golden 9/9,
1253 tests. Wat verandert is wat de software OVER ZICHZELF rapporteert, plus
drie vlaggen die klaarstaan maar uit staan.

## Het rapport noemde een criterium dat niet werd toegepast

`_hypopnea_criterion_str` drukte "≥30% flow reduction ≥10 s + (≥3%
desaturation **OR arousal**)" af zodra `desat_or_arousal` gezet was. Op
`aasm_v3_rec` draait die arousal-tak helemaal niet — `rule1a_arousal_enabled`
en `arousal_limb_wired` staan er allebei uit. Een clinicus las dus een regel
die de software niet volgt.

`arousal_limb_is_effective()` beslist nu op grond van wat er werkelijk
gebeurt. De ademteug-gegradeerde detector leest de arousals rechtstreeks in
stap 7b en past de tak dus altijd toe; de envelope-detector heeft beide
vlaggen nodig. Een profiel dat de tak wél toestaat maar hem uit heeft staan,
zegt dat nu:

    aasm_v3_rec     ... + ≥3% desaturation (arousal limb permitted by the
                        rule but not enabled in this profile)
    aasm_v3_breath  ... + (≥3% desaturation OR arousal)

Dat verschil tussen die twee profielen was tot nu toe nergens af te lezen.

## De afwijzingsreden noemde een drempel die niet gold

`_validate_local_reduction` verhoogt zijn eigen vloer bij stabiele ademhaling,
en de aanroeper wist dat niet: die schreef een hardgecodeerde 20 in de reden.
Er bestaan dus afwijzingen `local_reduction_28.6pct<20pct`, die er onzinnig
uitzien en het niet zijn — de vloer stond op 30.

Niet cosmetisch: `event_review._rejection_nearness` in YASAFlaskified deelt die
twee getallen op elkaar om te bepalen welke events een beoordelaar te zien
krijgt. Met de verkeerde noemer werd 28,6/20 een "grensgeval" in plaats van
28,6/30 = 0,95.

## Twee knoppen die niets deden

`global_baseline_min_local_pct` bestond in `get_desaturation` en werd door geen
enkele aanroeper doorgegeven. Zonder hem neemt de globale SpO₂-basislijn altijd
de lokale over — goed bij ernstige OSAS, averechts bij een chronische
desatureerder: een COPD- of OHS-patiënt met een echte basislijn van 88 % wordt
tegen 92 % gemeten en elke dip leest vier punten te diep. Nu een profielveld
met env-override, default `None` = ongewijzigd. Op een fixture met basislijn
88 %, globaal 92 % en dips van 2,5 % gaat de telling van 4/4 naar 1/4 — events
die er nooit waren.

`rera_arousal_window_s` vervangt drie losse getallen voor één vraag: het
profielveld voor hypopnee-herstel (15 s, `mesa_shhs` 5 s), een hardgecodeerde
15,0 in `_compute_rera_rdi` en een hardgecodeerde 10,0 in `detect_reras`. Beide
RERA-paden staan nu op één waarde. Bewust een eigen veld — het hypopneevenster
hergebruiken zou `mesa_shhs` stil naar 5 s trekken.

## Tellingen die niet klopten of ontbraken

* `n_interval_merged` telde alleen de samenvoegingen ná de union, terwijl de
  10-secondenregel twee keer draait. Op PSG-IPA SN3 stond er 4 waar de telling
  van 173 naar 159 ging. Nu de som, met beide helften apart.
* Arousalregio's langer dan `AROUSAL_MAX_DUR_S` verdwenen zonder spoor, zodat
  een lage arousal-index niet te onderscheiden was van veel weggooien. Nu
  geteld — inclusief de seconden en de grens zelf — en doorgetrokken door het
  classifierfilter, de intervalregel en de multi-wrapper.

## Twee RERA-definities, één gerapporteerd

`detect_reras` (flow-limitatie) en `_compute_rera_rdi` (FRI + flattening) staan
naast elkaar onder bijna dezelfde naam, `n_reras` tegen `n_rera`, en alleen de
tweede voedt de RDI en het rapport. De diagnostische zegt dat nu in zijn eigen
uitvoer en wijst naar degene die wél telt.

## Een gemeten asymmetrie, achter een vlag

In REM toetst fase 1 op `alpha_pow` terwijl de rollende basislijn op
alpha+theta+beta stond. Theta ís de REM-achtergrond, dus de noemer wordt
gedomineerd door precies wat geen arousal is en de drempel ligt er te hoog.
`arousal_rem_baseline_alpha` repareert de basislijn én de abruptheidstoets —
half repareren zou een derde asymmetrie maken. **Default uit**: aanzetten
verandert de REM-arousalindex, een getoond getal, en vraagt eerst een meting op
beide cohorten.

## CI

De `tests`-workflow stond sinds ten minste 26-08 op elke push rood: vijf tests
hebben de LightGBM-classifier nodig en die zit in de `[ml]`-extra, terwijl CI
alleen `[test]` installeerde. De bedoeling stond er al — de stap ervoor
installeert `libgomp1` juist voor LightGBM.

En publiceren had geen poort: 0.31.0 ging naar PyPI terwijl de suite rood
stond. `publish.yml` draait nu eerst de volledige `tests`-workflow op de
getagde commit.

# v0.31.0 — 2026-08-30 — de AASM-regel van 10 s tussen arousals aan, werkpunt 0,70

Gedragswijziging op één punt, en het raakt een gerapporteerd klinisch getal: de
**arousal-index daalt**, en RERA en RDI bewegen mee omdat ze dezelfde
arousallijst lezen. `mesa_shhs` en `chicago_1999` zijn expliciet gepind en
blijven byte-identiek; paper v31/v37 reproduceert ongewijzigd. Golden 9/9,
1226 tests.

De overige zes wijzigingen in deze release zijn gedragsneutraal: twee weerlegde
vlaggen die default uit staan, een reparatie in een tak die nergens aanstond,
twee documentatiecorrecties en een testpoort.

## De 10-secondenregel tussen arousals staat aan, en de drempel op 0,70

De AASM eist dat een arousal wordt voorafgegaan door ten minste 10 s stabiele
slaap. `detect_arousals` toetste daarvan alleen de hypnogramkant — of de
voorgaande 10 s als slaap gescoord staat — en een epoch waarin net een arousal
zat heet nog steeds N2. Die check zag een voorgaande arousal dus nooit. Op een
synthetisch EEG met twee bursts van 4 s uit elkaar scoorde de detector er twee
waar er één hoort te staan. In multi-derivatie, de default op de klinische
profielen, telt het dubbel: `_union_arousals` fuseert alleen bij temporele
OVERLAP, dus twee afleidingen die 2 s na elkaar vuren leveren twee events.

De twee vlaggen bewegen SAMEN en zijn los van elkaar niet verdedigbaar. De
regel haalt ~15 % van de events weg, dus het optimum schuift mee omlaag; de
regel op 0,80 laten staan geeft een count-ratio van 0,81 op PSG-IPA en dan telt
de index te laag.

Gemeten event-F1 tegen de scoorders (`--multi`), PSG-IPA n=5 / MESA n=30:

| | PSG-IPA | MESA |
|---|---|---|
| 0,80 + regel uit *(0.30.0)* | 0,5144 (ratio 1,014) | 0,4101 (ratio 0,760) |
| 0,80 + regel aan | 0,5371 (ratio 0,810) | **0,4251** (ratio 0,669) |
| 0,70 + regel aan *(nu)* | **0,5559** (ratio **1,000**) | 0,4171 (ratio 0,841) |

Op PSG-IPA — twaalf scoorders — wint de regel op **15 van de 15** paren over
drie drempels, en op gematchte count-ratio levert 0,70 + regel **+0,042 F1**.
Dat sluit boekhouding uit: dezelfde telling, betere localisatie. Tegen het
gemeten menselijke plafond van 0,679 is dat ongeveer een kwart van het gat.

**Lees de MESA-kolom er eerlijk bij.** De regel repliceert daar bij gelijke
drempel (p = 0,024 op 0,80 en p = 0,008 op 0,70), maar 0,80 + regel is er béter
dan 0,70 + regel, en het vooraf vastgelegde primaire criterium voor juist deze
combinatie is NIET gehaald: 20 van 30 beter waar er 21 nodig waren, p = 0,099.
De cohorten zijn het eens dat de regel wint en oneens over de drempel. De keuze
voor 0,70 is gemaakt op de multi-scoordercohort en is een klinisch besluit, geen
statistische conclusie. Geen tussenliggende drempel geprobeerd — dat zou
drempelvissen zijn ná het zien van de data.

Verslag: `docs/arousal_10s_regel_20260830.md`.

## De arousal-tak van Rule 1A herstelde kandidaten die een verplicht criterium misten

`reinstate_rule1a_arousal_hypopneas` liep over de hele lijst afgewezen
kandidaten zonder ooit naar `reject_reason` te kijken. Die lijst bevat ook
kandidaten die op de FLOWREDUCTIE sneuvelden (`local_reduction_*`,
`pre_event_reduction_*`) en events die het stabiele-ademhalingsfilter had
geveto'd. Een arousal kon dus een event promoveren dat de amplitudedrempel nooit
haalde.

De AASM eist de ≥30 %-reductie en de ≥10 s-duur in BEIDE takken; alleen de
bevestiging is een disjunctie. De afwijzing wegens ontbrekende desaturatie
noemt zichzelf nu (`reject_reason="no_desaturation"`) en de herstelpas werkt met
een ALLOW-list, zodat een grond die later bijkomt geweigerd wordt in plaats van
stilzwijgend te kwalificeren.

Uitvoerneutraal: geen profiel zet `rule1a_arousal_enabled`. Het telt omdat de
kalibratie van die tak dit pad gebruikt, en zonder de reparatie zou dat
experiment een vervuilde tak meten.

## Duurtolerantie op de amplitudemaskers — gebouwd, gemeten, WEERLEGD

`event_gap_tolerance_breaths` (default `0.0`) laat een korte onderbreking een
event niet vernietigen; de AASM staat dat uitdrukkelijk toe. Twee werkpunten op
twee cohorten: PSG-IPA verliest op allebei (ΔF1 −0,022 en −0,017), MESA wint op
1 ademteug (+0,017, p = 0,017) maar niet op 0,25 (p = 0,10). Vierendelen
behoudt 53 % van de winst en 76 % van de schade.

De oorzaak is meetbaar: het hypopneemasker op SN1 heeft **4631 runs in één
nacht** — spikkel van de 30 %-drempel op een ruizige neusdruk-envelope, geen
doorgeknipte events. De brug overbrugde er 678 en verdubbelde de hypopneus.
Het effect volgt het teken van de bestaande bias, dus dit is een
compensatieknop, geen reparatie. Default uit; de code blijft staan zodat een
volgende ronde hem niet opnieuw hoeft af te leiden.
Verslag: `docs/duurtolerantie_20260829.md`.

## Een biascijfer in de registry was nooit gemeten

`rule1a_arousal_enabled` droeg "op PSG-IPA gaat de bias van +1.77 naar
+7.75/u". Dat tweede getal komt in geen enkel verslag voor; de commit die het
invoerde draagt een meettabel over drie opnames zonder biascijfer, waaruit
+1,13 → +3,39 volgt. Werkelijk gemeten met beide benodigde vlaggen aan:
**+1,69 → +2,05** op PSG-IPA (11 gekwalificeerde events over vijf nachten), en
op MESA n=150 F1 0,438 → 0,382 met bias −5,26 → +8,01. MESA draagt het besluit
om de tak uit te laten, PSG-IPA nauwelijks.
Verslag: `docs/rule1a_arousal_20260829.md`.

## Env-overrides die hun consument niet bereikten

Op één dag sprong dezelfde val vier keer: een vlag die alleen in `pipeline.py`
gelezen wordt is onzichtbaar voor elk meetharnas dat de detectoren rechtstreeks
aanroept, en zo'n run ziet er geslaagd uit terwijl hij niets meet.
`detect_arousals` leest `PSGSCORING_AROUSAL_MIN_INTERVAL_S` nu zelf, en een
nieuwe test bewaakt twee dingen: elke `PSGSCORING_*` die genoemd wordt, wordt
ergens echt uitgelezen, en de zestien vlaggen die alleen via de pipeline
leesbaar zijn staan in een expliciete lijst — zodat de volgende dat beslist in
plaats van ontdekt tijdens een meting.

# v0.30.0 — 2026-08-26 — poortmaten geaudit, segmentindices samengevoegd, golden scherper

Gedragswijziging op één punt: de split-nightsegmenten tellen nu de DEFINITIEVE
eventlijst. Golden 9/9 (nu ook werkelijk gedraaid), 1185 tests.

## De split-nightsegmenten telden de verkeerde events

In 0.29.0 stond het split-nightblok vlak na de eventdetectie — dus vóór Rule
1A-herstel, CSR-herklassificatie en de post-processing. Op de aanleidende
opname zag het **71** events in het diagnostische venster waar er uiteindelijk
**108** gerapporteerd werden: een segment-AHI van 83,5/u naast een eventlijst
die 127,1/u draagt.

Dat is precies de fout die de stadium-AHI-reparatie van 0.28.0 moest wegnemen —
een index op een andere eventset dan er getoond wordt — en hij is twee bestanden
verderop opnieuw gemaakt. Het blok staat nu bij Step 12, waar al stond dat het
"last, after every summary recompute" hoort te draaien. Een test leest die
volgorde in de bron.

## `segment_indices` is een dunne laag geworden

Er stonden twee implementaties van dezelfde grootheid naast elkaar. Ze kwamen
numeriek overeen toen ik het naliep, maar dat is een momentopname en geen
eigenschap. `segment_indices()` roept nu `segment_summaries()` aan en herschikt
alleen de velden.

## Alle poortmaten geaudit op bestandsafhankelijkheid

Twee keer heeft een schaalvrij bedoelde maat een eigenschap van het bestand
gemeten: de MAD-drempel de eenhedendeclaratie (0.19), `flat_fraction` de
bemonsteringsfrequentie (0.29.0). Twee keer is een patroon.

Alle zeven poortmaten zijn nu gevoed met dezelfde fysiologie bij 32, 64, 128,
250 en 512 Hz, met drie kwantisatiestappen en amplitudes die 1000× verschillen:

| maat | spreiding |
|---|---:|
| `breath_fraction` | 0,0003 |
| `flat_fraction` (gerepareerd) | 0,054 |
| `respiratory_band_power` | 0,0000 |
| `thermistor_band_power` | 0,0000 |
| `flow_sensor_agreement` | 0,0010 |
| `breath_coherence` | 0,0000 |
| RIP `energy_ratio` | 0,0014 |

Allemaal stabiel. `tests/test_gate_metrics_are_file_invariant.py` houdt dat zo,
en valt om zodra iemand de oude `flat_fraction` terugzet.

## De golden-digest zag te weinig

`GOLDEN_DECIMALS` van 1 naar 3. Op één decimaal was de digest blind voor precies
de wijzigingen die hier routine zijn — de onsetverschuiving bewoog de AHI met
0,01/u — terwijl "golden 9/9" wél als geruststelling werd opgeschreven. Acht
velden dragen nu meer informatie, waaronder hypoxic burden (0,2 → 0,17 en 0,08).

En in `tests/golden/README.md` staat nu dat de test **niet meedraait** zonder
`PSGSCORING_GOLDEN=1`. Op 26-08 stond "Golden 9/9" in twee changelogs zonder dat
de test die dag gedraaid had; ze bleken te kloppen, maar dat is geluk en geen
verificatie.

---

# v0.29.0 — 2026-08-26 — de RIP-poort keurde goede banden af

**Scored values change** op opnames met hoog bemonsterde effort-banden: apneus
die als `uncertain` in de lijst stonden, kunnen weer getypeerd worden als
obstructief, centraal of gemengd. Golden 9/9, 1167 tests.

## Wat er misging

`flat_fraction` telde opeenvolgende **identieke monsters**. Dat meet in feite de
verhouding tussen de kwantisatiestap en de helling per monster — en die hangt af
van de bemonsteringsfrequentie, dus van het **bestand** en niet van de sensor.

Op een BDF van 250 Hz gemeten:

| kanaal | flat (oud) | vermogen in de ademband | piek | oordeel |
|---|---:|---:|---:|---|
| Chest | **0,686** | 87,9 % | 11,6/min | **failed** |
| Abd | **0,565** | 87,0 % | 11,6/min | **failed** |

Twee banden die onmiskenbaar ademen, allebei afgekeurd omdat ze boven de
faaldrempel van 0,50 uitkwamen. Gevolg op die opname: geen effort-gebaseerde
typering, **72 apneus die `uncertain` bleven**, en een AHI die een ernstige
patiënt als "mild" rapporteerde.

Dit is dezelfde faalwijze als de MAD-drempel die deze functie in 0.19 moest
vervangen: een maat die schaalvrij bedoeld was maar een eigenschap van het
opnamebestand mat.

## De reparatie

`flat_fraction` bemonstert nu met een **vaste stap van 0,25 s** in plaats van
monster voor monster. Lang genoeg dat een ademsignaal altijd meer dan één
kwantisatiestap beweegt, kort genoeg om een dode lijn te zien.

| | flat (oud) | flat (nieuw) |
|---|---:|---:|
| BDF Chest | 0,686 | **0,031** |
| BDF Abd | 0,565 | **0,019** |
| MESA Thor/Abdo (n=8) | 0,022–0,062 | 0,001–0,033 |
| werkelijk losgeraakte band | 1,000 | **1,000** |

De BDF-banden komen in het bereik van gezonde MESA-banden; een dode lijn wordt
nog steeds gepakt; MESA verandert niet (8/8 kanalen slagen, 7/8 bilateraal —
de achtste is single-channel op de energieratio, niet op vlakheid).

`tests/test_rip_flatness_rate_invariance.py` pint de eigenschap die ontbrak:
**dezelfde ademhaling geeft dezelfde vlakheid bij 32, 64, 128 en 250 Hz.**

## Split-night: de volledige indexfamilie per deel

`segment_summaries()` draait `_compute_summary` op elk segment, dus AHI, OAHI,
stadium-AHI's en de uncertain-boekhouding volgen daar dezelfde regels als over
de hele nacht — één implementatie, geen tweede die kan afwijken.
`segment_spo2()` doet hetzelfde voor ODI en T90, op hetzelfde venster; anders
staat er een diagnostische AHI naast een ODI over de hele nacht.

Het hypnogram wordt daarbij niet ingekort maar buiten het venster op wake gezet,
zodat epoch-indices — en daarmee de artefactlijst — blijven kloppen.

Op de aanleidende opname: diagnostisch **44,7/u** (127,1 met de ongetypeerde
apneus erbij) tegen 3,8/u onder therapie, waar de nacht-AHI 10,1 meldde.

---

# v0.28.1 — 2026-08-26 — split-nightsegmenten gekwalificeerd

`segment_indices()` geeft per segment twee velden erbij:

- **`reliable`** — `False` onder een half uur slaap in dat segment. Eén event is
  daar al 2/u; hetzelfde onderscheid als `ahi_rem_reliable`, dus de index wordt
  gekwalificeerd en niet weggelaten.
- **`uncertain_fraction`** — welk deel van de events in dat segment niet
  getypeerd kon worden. Op de casus die dit aanleiding gaf was dat **99 %** in
  het diagnostische deel: `ahi` 1,2/u tegen `ahi_incl_uncertain` **83,5/u**,
  omdat beide effort-banden waren afgekeurd. Zonder dat aandeel leest die 1,2
  als een meting.

Gedragsneutraal: bestaande velden ongewijzigd, 1162 tests.

---

# v0.28.0 — 2026-08-26 — arousal-onsets +2 s, split-night, en drie reparaties uit de Thaise casus

**Scored values change** op de negentien profielen die de arousal-classifier
draaien: elke arousal-onset schuift 2,0 s op. **Ongewijzigd** op de vijf
profielen die een historische conventie of een dataset reproduceren
(`mesa_shhs`, `chicago_1999`, `aasm_v1_rec`, `aasm_v2_rec`, `cms_medicare`) —
daar blijft de vlag op 0,0. Een test pint die invariant: de profielen met de
verschuiving uit zijn exact de profielen met de classifier uit.

## De beslisregel, en wat er gemeten is

Vooraf vastgelegd in `docs/arousal_onsetverschuiving_preregistratie.md` en
`_mesa_preregistratie.md`, en op **twee cohorten** gehaald:

| | PSG-IPA | MESA |
|---|---|---|
| scoorders per opname | 12 | 1 |
| afleidingen | 3 (F+C+O) | 1 |
| duur menselijke arousals | 8,6 s | 11,0 s |
| n | 5 | 30 |
| **gemiddelde gepaarde ΔF1** | **+0,0123** | **+0,0140** |
| beter op | 5/5 | 22/30, tekentoets p = 0,00053 |
| maximum van de reeks | +2 s | +2 s |

Beide reeksen glad en eentoppig; −2 s kost 0,06–0,07 F1, +6 s kost 0,08–0,09.

## Klinische prijs: nul

MESA n=30 gepaard, `aasm_v3_breath` (draagt hypopneu-arousal én RERA):

| | 0 s | +2 s | gepaarde Δ | ernstklasse |
|---|---:|---:|---:|---:|
| AHI | 14,40 | 14,40 | +0,01 (p = 1) | **0/30** |
| RDI | 21,75 | 21,95 | +0,09 (p = 0,56) | **0/30** |
| resp. event-F1 | 0,4918 | 0,4920 | −0,0011 (p = 0,75) | |

De arousaltelling is identiek op 30/30 — een verschuiving verplaatst events en
maakt er geen. Ter maat: de classifier-uitrol van 0.27.0 kostte een
RDI-ernstklasseverschuiving op 11/30 = 37 %.

**Let op bij het lezen van golden 9/9:** de golden-digest rondt op één decimaal
af, dus die zegt hier weinig. De gepaarde MESA-meting hierboven is het bewijs,
niet de digest.

## Waarom nu aan

Zes andere richtingen zijn vooraf vastgelegd, gemeten en verworpen: drempels
(orakel per opname +0,005), v4 (features erbij), v5 (features herschaald), v6
(weging geforceerd), v7 (hertraind op PSG-IPA: mediaan 0,432 tegen 0,514) en v8
(ensemble v3+v7: 0,466). Deze verschuiving is de enige ingreep die zijn
voorregistratie haalde, op beide cohorten, zonder klinische prijs.

## Zichtbaarheid

Het provenanceblok toont "Arousal-onsets verschoven: +2.0 s" zodra er geschoven
is (YASAFlaskified ≥ 0.34.7). De index verandert niet, de tijdstippen in het
rapport wel — daarom staat het er.

## Ook in deze release

**Split-night** (`split_night.py`). Bij een split-night verdunt één AHI over
diagnostiek én titratie de diagnose: op de casus die dit aanleiding gaf las het
rapport "Mild SAS, AHI 10,1/u" bij een patiënt die de verwijzer als ernstig
kende. `detect_split_night()` zoekt het breekpunt op een **flowamplitudestap én
een saturatiebasislijnstap** — beide vereist. Dat "beide" is gemeten: op acht
gewone MESA-nachten liep de flowverhouding van 2,0 tot **202** zonder klinische
betekenis, dus flow alleen had 8 van de 8 nachten ten onrechte gesplitst.
Gevalideerd: Thaise opname positief op 2:15 (flow 5,4×, SpO2 89 → 96 %), MESA
**0 vals-positief op 8**. De nacht-AHI blijft ongewijzigd; de segmentindices
komen ernaast, met `uncertain` apart geteld. Uit tenzij aangevraagd.

**Stadium-AHI's tellen dezelfde events als `ahi_total`.** Tot nu toe telden
`ahi_rem` en `ahi_nrem` over de VOLLEDIGE eventlijst, inclusief de kale
`uncertain`-apneus die `ahi_total` uitsluit. Dat gaf een tegenspraak die niemand
kan rijmen: "AHI 10,1/u" in de kop en "NREM-AHI 30,9/u" verderop (56 van 128
events tegen 5,533 u slaap). Nieuw: `ahi_rem_incl_uncertain`,
`ahi_nrem_incl_uncertain` en `uncertain_fraction`.

**Hypoxic burden krijgt een plausibiliteitsplafond** (150 %·min/u). Een
gelijkspanning-gekoppelde, ruizige oximeter gaf **243** — een getal dat als
meting leest terwijl het een artefact is. Boven het plafond rapporteert
`hypoxic_burden` `None` met de reden erbij; de ruwe waarde blijft in
`hypoxic_burden_raw`.


---

# v0.27.7 — 2026-08-26 — `arousal_onset_offset_s` (default 0,0, gedragsneutraal)

**Gedragsneutraal:** de vlag staat op elk profiel op `0.0`, de default. Golden 9/9,
1141 tests. Deze release verandert geen enkele gescoorde waarde; ze maakt de
verschuiving alleen instelbaar.

Een vaste verschuiving (in seconden) van elke arousal-onset, die aangrijpt
**vóór** de koppeling aan de respiratoire events en vóór de RERA-detectie. Erná
schuiven zou alleen veranderen wat er GERAPPORTEERD wordt en niet wat de AHI en
de RDI voedt; `tests/test_arousal_onset_offset.py` valt om op zo'n
implementatie.

## Waarom +2 s

De kandidaatdekking op PSG-IPA piekt op vier van de vijf opnames bij +2 s in
plaats van 0. Dat getal is daarop vastgelegd en daarna op event-F1 gemeten, met
vooraf vastgelegde criteria, op twee cohorten die op vrijwel alles verschillen:

| | PSG-IPA | MESA |
|---|---|---|
| scoorders per opname | 12 | 1 |
| afleidingen | 3 (F+C+O) | 1 |
| duur menselijke arousals | 8,6 s | 11,0 s |
| n | 5 | 30 |
| **gemiddelde gepaarde ΔF1 bij +2 s** | **+0,0123** | **+0,0140** |
| beter op | 5/5 | 22/30, tekentoets p = 0,00053 |
| maximum van de reeks | +2 s | +2 s |

Beide reeksen zijn glad en eentoppig; −2 s kost 0,06–0,07 F1, +6 s kost
0,08–0,09.

## Klinische prijs: nul

MESA n=30 gepaard, `aasm_v3_breath` (draagt hypopneu-arousal én RERA):

| | 0 s | +2 s | gepaarde Δ | ernstklasse |
|---|---:|---:|---:|---:|
| AHI | 14,40 | 14,40 | +0,01 (p = 1) | **0/30** |
| RDI | 21,75 | 21,95 | +0,09 (p = 0,56) | **0/30** |
| resp. event-F1 | 0,4918 | 0,4920 | −0,0011 (p = 0,75) | |

De arousaltelling is identiek op 30/30 — een verschuiving verplaatst events en
maakt er geen. Controleprofiel `aasm_v3_rec`: 0/30 afwijkingen op alles. Ter
maat: de classifier-uitrol van 0.27.0 kostte een RDI-ernstklasseverschuiving op
11/30 = 37 %.

## Wat er niet vaststaat

Het mechanisme is half verklaard. Het vermogensvenster is **gecentreerd**
(`_bandpower_instant` zet de waarde op `s + win // 2`), niet links uitgelijnd;
een gecentreerd 2 s-Hanningvenster laat het vermogen op *t* het interval
[*t*−1, *t*+1] weerspiegelen, zodat de drempelpassage waar `onset_s` uit komt
~1 s te vroeg ligt. Waar de tweede seconde vandaan komt is niet gemeten.

En +1 s ligt dicht bij +2 s op beide cohorten (MESA +0,0136 tegen +0,0140); op
MESA piekt de MEDIANE F1 zelfs op +1. De vooraf vastgelegde maat is de
gepaarde, en die kiest +2.

## Zichtbaarheid

De gerapporteerde arousal-onsets schuiven mee in het klinische rapport, ook al
blijft de index onveranderd. `summary["onset_offset_s"]` draagt de provenance,
en **YASAFlaskified 0.34.7 toont die** als regel "Arousal-onsets verschoven" in
het provenanceblok — alleen wanneer er daadwerkelijk geschoven is. Een vlag die
de onsets verplaatst zonder dat het rapport het meldt, maakt twee rapporten van
dezelfde nacht onvergelijkbaar; dat is dezelfde fout als de drie waarvoor dat
blok gebouwd is.

Een default-flip blijft niettemin een aparte beslissing.

Zie `docs/arousal_onsetverschuiving_preregistratie.md`,
`_bevinding.md`, `_mesa_preregistratie.md`, `_mesa_bevinding.md`,
`_ahi_impact.md`.

---

# v0.27.6 — 2026-08-25 — drie hersenregio's, niet twee kanalen uit dezelfde

**Scored values change** op montages die meer EEG-afleidingen dragen dan er tot
nu toe werden ingelezen: de arousal-union krijgt nu een frontale en occipitale
afleiding naast de centrale. Golden 9/9, 1134 tests.

## Wat er misging

De pneumo-raw wordt gebouwd uit `detect_channels`, dat ÉÉN kanaal per rol
teruggeeft. Op de klinische montage stonden daar `C3` en `C4` in — twee kanalen
uit DEZELFDE regio — terwijl hetzelfde EDF ook `O1`/`O2` en `F3`/`F4` droeg. De
arousalstap kiest uit wat er is, dus frontaal en occipitaal bereikten hem
nooit. AASM V.A Note 1 schrijft alle drie voor.

## De meting (PSG-IPA, n=5, 12 scoorders, arousal-F1 bij IoU 0,20)

| combinatie | regio's | F1 |
|---|---:|---:|
| **F+C+O** | 3 | **0,514** |
| F+C | 2 | 0,501 |
| F+O | 2 | 0,485 |
| C+O | 2 | 0,460 |
| F | 1 | 0,442 |
| C | 1 | 0,439 |
| O | 1 | 0,316 |

Eén → twee regio's: **+0,06**; de derde nog **+0,013**. Menselijk plafond
0,679.

Het argument staat in de spreiding, niet in de mediaan: op SN4 wint occipitaal
(0,59) waar hij gemiddeld de zwakste is, op SN5 centraal, op SN2 frontaal.
**Geen regio wint overal**, en occipitaal voegt in élke combinatie waarde toe.

## Wat er verandert

`arousal_derivation_channels(ch_names, channel_map)` is nieuw en **publiek**,
en werkt op NAMEN in plaats van op een geladen `raw`: een aanroeper moet kunnen
bepalen welke kanalen hij moet inlezen vóórdat hij ze inleest. `_pick_eeg_multi`
gebruikt diezelfde functie, zodat de opgevraagde set per constructie gelijk is
aan wat de detector gebruikt — met een test die faalt zodra ze uiteenlopen.

## Weerlegd onderweg

Scoorders koppelen 78 % van hun arousals aan `Cz-O2` en `Fpz-Cz`, twee lange
bipolaire ketens die niet in de EDF zitten. Gereconstrueerd door aftrekken
detecteren ze **niet** beter: `C4-O2` komt exact uit op `C4-M1` (0,400),
`F4-C4` is slechter (0,369) met twee keer zoveel events. Waar een scoorder
markeert zegt niets over waar het signaal het beste te zien is.

Zie `docs/arousal_afleidingsregios_bevinding.md`.

---

# v0.27.5 — 2026-08-25 — event-locked werkpunt: gebouwd, gemeten, niet aangezet

**Geen enkele gescoorde waarde verandert.** Nieuwe profielvlag
`arousal_event_locked_threshold`, **default `None` op alle profielen**; golden
9/9, 1126 tests.

## Wat de vlag doet

Een LAGERE LGBM-cutoff binnen het koppelvenster rond een respiratoir
event-einde (event-onset tot 15 s na het einde — exact de geometrie van
`correlate_arousals_to_respiratory`). Het model levert een kans, geen
beslissing; de drempel waarop je die afkapt hoort van de prior af te hangen, en
die is vlak na een event-einde aantoonbaar anders.

Niet bij de KANDIDAATgeneratie, waar `docs/arousal-recall-diagnose.md` hem
zocht. Gemeten op PSG-IPA SN3 (327 menselijke events): bij 283 ligt al een
kandidaat, 89 overleven de filter. Events zonder énige kandidaat: 44. Events
met kandidaat die weggefilterd wordt: **194**. Het filterverlies is ruim vier
keer zo groot.

## De meting, en waarom hij uit blijft

Beslisregel vooraf: de koppelingsfractie moet stijgen ÉN de telling mag niet
boven ratio 1,10 uitkomen.

| vensterdrempel | koppeling `ons x mens` | telling / referentie |
|---|---:|---:|
| **uit** | **36,4 %** | **0,99** |
| 0,60 | 44,4 % | 1,11 |
| 0,50 | 47,4 % | 1,15 |
| 0,40 | 51,6 % | 1,20 |
| 0,30 | 54,2 % | 1,25 |
| *mens x mens* | *60,4 %* | *1,00* |

Het mechanisme werkt — de koppeling dicht driekwart van het gat naar de mens.
De bewaking faalt: zelfs de mildste stand komt op 1,11. **Geen enkele stand
haalt beide regels.** De afruil (8 procentpunt koppeling voor 11 % meer
arousals) is een gebruikersbeslissing, geen meetuitkomst; gaat die ooit door,
dan hoort er een MESA-replicatie vóór de default-flip.

## Volgordebeperking, expliciet vastgelegd

Op de `breath_graded`-profielen vervangt stap 7b de hypopneeën ná de
arousalstap, dus het venster ziet daar alleen de apneus — op de motiverende
opname 235 van de 377 events. Een tweede pas ná stap 7b zou dat oplossen, maar
de breath-detector gebruikt de arousals zelf: een echte cyclische
afhankelijkheid. Een test faalt zodra die volgorde verandert.

## Correctie op de 0.27.4-changelog

Daar stond "mediaan over 60 scoorder-nachten" bij de menselijke
koppelingsfractie. Onjuist: de arousals in de `Resp_events`-subtree zijn een
GEDEELDE referentie-annotatie — 12 bestanden, **3 unieke arousalsets**
(241/242/242…). In `EEG_arousals` zijn het er 12 van 12. Het gaat dus om 12
verschillende EVENTsets tegen in feite één arousalset.

De vergelijking mens-tegen-ons blijft geldig (zelfde arousalbron, zelfde
eventsets), maar de spreiding die erbij genoemd werd was die van de events.
Tweede val, ook nieuw: de subtrees zijn andere exports met andere duur (SN3:
6,57 u tegen 8,13 u), dus tellingen uit het ene naast spreidingen uit het
andere leggen is betekenisloos.

Zie `docs/arousal_event_locked_bevinding.md`.

---

# v0.27.4 — 2026-08-25 — de tweede EEG-afleiding was de saturatiecurve

**Scored values change** op de v3-profielen in multi-modus (de klinische
default) wanneer de montage een SpO2-kanaal draagt en een tweede centrale
afleiding: de arousal-union draait nu op EEG in plaats van op saturatie.
Golden 9/9.

`_pick_eeg_multi` zocht de occipitale afleiding met onder meer een kaal
`"O2"`, en `"SPO2"` bevat `"O2"`. Op een klinische opname leverde dat:

```
derivations: ['C3', 'SpO2']   n_per_derivation: {'C3': 142, 'SpO2': 0}
```

Dat het daar nul events gaf is geluk, geen ontwerp — een saturatiecurve met
dalingen levert "arousals" die als onzin niet herkenbaar zijn. Dezelfde val die
`_ROLE_MAY_NOT_TAKE["eeg"]` in `detect_channels` al afvangt; deze functie had
haar eigen zoektocht zonder guard.

Erger dan de bogus afleiding: **`C4` stond in dezelfde raw en werd nooit
overwogen.** De picker zocht alleen occipitaal en frontaal, nooit een tweede
CENTRALE afleiding — de gangbaarste klinische montage (C3 + C4) kreeg dus geen
union, terwijl de provenance `n_derivations: 2` meldde alsof multi werkte.

**Twee wijzigingen:** een expliciete niet-EEG-lijst (SPO2/SAO2/SAT/PLETH/OXIM/
OXY) en C3/C4/Cz vooraan in de zoekvolgorde, vóór occipitaal en frontaal.

Gemeten op de opname die dit blootlegde (AHI 64, exact de productiekanalen):

| | afleidingen | AI | koppelingsfractie |
|---|---|---:|---:|
| vóór | C3 + SpO2 | 19,5 | 0,204 |
| ná | **C3 + C4** | **24,5** | **0,257** |

Kandidatenpool 1020 → 2020, beide afleidingen dragen bij.

## Het werkpunt is opnieuw gemeten en blijft 0,80

Een gerepareerde derivatiekeuze verandert de tellingen, dus de drempel is
opnieuw geijkt op de PRODUCTIECONFIGURATIE (multi, gerepareerde picker) op
twee cohorten. Beslisregel vooraf: op MESA mag de mediane count-ratio niet
boven 1,10 uitkomen (grens uit `docs/arousal-recall-diagnose.md`, gezet om niet
terug te vallen in de 1,47x-overtelling van vóór v0.26); op PSG-IPA telt op
hoeveel van de vijf opnames de telling binnen het bereik van de twaalf
scoorders valt.

| werkpunt | PSG-IPA ratio (12 scoorders) | binnen spreiding | MESA ratio (n=20) |
|---|---:|---:|---:|
| regelgebaseerd | 1,60 | 1/5 | 1,11 |
| 0,50 | 1,61 | 1/5 | 1,41 |
| 0,60 | 1,47 | 3/5 | 1,20 |
| 0,70 | 1,21 | 4/5 | **1,01** |
| **0,80 (huidig)** | **1,01** | **4/5** | 0,78 |
| 0,90 | 0,60 | 3/5 | 0,45 |

De cohorten wijzen elk hun eigen optimum aan en de afwijking is symmetrisch:
0,70 telt 21 % te veel tegen twaalf scoorders, 0,80 telt 22 % te weinig tegen
één. Beide halen de vooraf vastgelegde grens. **0,80 blijft**, op grond van de
referentiekwaliteit -- twaalf scoorders boven één -- en omdat een klinische
default verzetten een duidelijke winst vraagt, niet een gelijkspel.

Let op wat dit weerlegt: een sweep op ÉÉN afleiding zette datzelfde 0,80 op
ratio 0,68 en wees 0,50 aan met 5/5. Op de gerepareerde configuratie is 0,50
juist de slechtste optie (1/5, ratio 1,61). De drempel stond goed; hij kreeg de
verkeerde invoer.

## Wat hiermee NIET opgelost is

Het aantal klopt, de plaats niet. Op PSG-IPA koppelen dezelfde twaalf
scoorders 49,2 % van hun respiratoire events aan een eigen arousal (mediaan
over 60 scoorder-nachten), en op de opname met de zwaarste eventlast -- SN3,
327 events -- 68,2 % [66-80 %]. Op de klinische opname halen wij ná deze
reparatie 25,7 %.

Wij vinden dus het juiste AANTAL arousals (ratio 1,01) maar niet op dezelfde
momenten. Dat is een localisatieprobleem, en een drempel verplaatst geen
events -- die maakt er alleen meer of minder. Onze eigen koppelingsfractie op
PSG-IPA is nog niet gemeten; zonder dat getal is niet te zeggen of die 25,7 %
opnamespecifiek is of systematisch.

**Niet opgelost:** het regelgebaseerde pad haalt op dezelfde opname 0,893. De
filter verwijdert nog steeds het merendeel. Zie
`docs/arousal_derivatie_spo2_bevinding.md`, en let op de consequentie voor het
werkpunt: de PSG-IPA-sweep die 0,80 op 3/5 zette draaide op één afleiding en
moet over op de multi-configuratie voordat er een drempel gekozen wordt.

---

# v0.27.3 — 2026-08-24 — één ongezijderd beenkanaal is nog steeds een beenkanaal

**Output changes** op montages met precies één beenkanaal zonder zijde-aanduiding:
de PLM-stap draait daar nu, terwijl ze stil werd overgeslagen. Montages met een
linker- én rechterkanaal zijn onveranderd; golden 9/9.

## Wat er misging

MESA-EDF's dragen één kaal kanaal `Leg`. Alle patronen in `leg_l` en `leg_r`
noemen een zijde ("leg l", "lleg", "emg tib l", ...), dus `detect_channels`
leverde niets, `_pick` gaf `None`, en de pijplijn nam de tak
`"No leg-EMG channels"` — **geen fout, geen waarschuwing, lege samenvatting**.

De PLM-stap draaide daardoor op MESA **helemaal niet**. Dat is geen
cosmetisch verlies: het maakte elke PLM-wijziging op dat cohort onmeetbaar.
`plm_offset_aasm` moest op een handgeschreven `channel_map` gemeten worden, en
de gecombineerde-impactvraag kon niet beantwoord worden. Klinisch valt hetzelfde
gat waar een montage één tibialiskanaal exporteert.

## Waarom een DERDE rol en niet een kaal "leg" in `leg_l`

Dat zou van een ongezijderd kanaal het linkerbeen maken, en dat is niet waar.
Het verschil is klinisch: `_merge_bilateral` ontdubbelt bewegingen die beide
benen zien, en die regel kan op één kanaal niet draaien. Een LM-telling uit één
kanaal is dus niet zonder meer vergelijkbaar met een telling uit twee.

- `CHANNEL_PATTERNS["leg"]`, geplaatst ná `leg_l`/`leg_r` en geblokkeerd via
  `_ROLE_MAY_NOT_TAKE["leg"] = ("leg_l", "leg_r")`, zodat "Leg L" het
  linkerbeen blijft en niet alsnog als ongezijderd gelezen wordt.
- De pijplijn gebruikt de rol **alleen** als `leg_l` én `leg_r` ontbreken —
  waar links en rechts apart bestaan is de bilaterale ontdubbeling de betere
  informatie.
- `meta["plm_channels"]` noemt de gebruikte kanalen en zegt met
  `bilateral: true/false` of de ontdubbeling gedraaid heeft. Dat is precies wat
  een telling uit één kanaal onvergelijkbaar maakt met een telling uit twee, en
  het hoort in de provenance in plaats van verzwegen.

---

# v0.27.2 — 2026-08-24 — een index met twee noemers, en een houding van een halve minuut

**Scored values change** op twee plekken, allebei omdat er een getal stond waar
er geen hoorde. Golden 9/9.

## De positie-AHI had geen ondergrens

`analyze_position` deelde het aantal events door de uren in die houding, zonder
minimum. Eén klinisch rapport toonde **"AHI Supine 120,0/u"**: één event in
0,5 min ruglig. Dat getal staat in dezelfde tabel als de echte indices en leest
als een meting. Bij nul minuten gaf dezelfde regel **0** terug — wat leest als
"geen events op de rug" terwijl de patiënt er niet gelegen heeft. Twee
verschillende onwaarheden uit één regel.

`POSITION_MIN_MINUTES = 15.0` (nieuw in `constants.py`). Onder die grens is
`ahi_per_pos[naam]` nu `None`. Bewust níét de 30 min die `_compute_phenotypes`
voor POSA hanteert: dat is de drempel om een fenotype te durven stellen, een
zwaardere uitspraak dan een index tonen.

**De valkuil van die reparatie zelf**, en waarom er een test op staat:
`_compute_phenotypes` telde de niet-rugligevents op als `index × uren`. Zodra
een korte houding géén index meer heeft, valt haar bijdrage weg terwijl haar
MINUTEN in de noemer blijven — de niet-ruglig-AHI wordt te laag, de verhouding
te hoog, en het POSA-fenotype kan omslaan van afwezig naar aanwezig. Een
reparatie die een klinische uitspraak verzint. De samenvatting publiceert
daarom `n_events_per_pos` en de fenotypering telt.

## Het positielabel hing af van hoe lang de patiënt ergens lag

`_map_position_signal` quantiseerde een ruw ADC-signaal op **percentielen van
de nachtverdeling**. De bingrenzen schoven dus mee met de duurverdeling.
Gemeten op vijf vaste plateauwaarden:

| duurverdeling | 120 | 400 | 680 | 950 |
|---|---|---|---|---|
| gelijk verdeeld | Left | Supine | Right | Upright |
| veel op de rug | Prone | **Prone** | Upright | **Upright** |
| veel op links | Prone | Upright | **Upright** | **Upright** |

Twee nachten van dezelfde recorder met hetzelfde sensorsignaal kregen andere
labels, en twee onderscheiden houdingen vielen samen op één code — waarna hun
events en minuten op één hoop kwamen. De positie-AHI, het POSA-fenotype en de
therapieaanbeveling hangen daaraan.

Nu: detectie van de discrete NIVEAUS in het signaal (clustering op waarde met
een tolerantie die met het bereik meeschaalt), rangorde op waarde, grenzen
halverwege twee niveaus. Een nacht met drie houdingen krijgt er drie, geen
vijf. Percentielen blijven als laatste redmiddel voor een werkelijk continu
signaal (bv. een accelerometerhoek).

**Wat dit niet oplost:** wélke houding een niveau is. Zowel de oude als de
nieuwe tak nemen aan dat oplopende ruwe waarden overeenkomen met de volgorde
van `POSITION_MAP`. Dat is een aanname over de recorder, geen meting. Alleen
een fabrikantspecifieke codetabel kan dat beslissen. Zolang die er niet is
meldt `summary["position_mapping_method"]` eerlijk of het de codering van het
apparaat was (`"coded"`) of een rangorde-gok (`"levels"` / `"percentile"`).

## De FRI-index had twee noemers

Eén rapport toonde **FRI 44,3/u** in de RERA-sectie en **43,2/u** in sectie 8d,
over dezelfde nacht en dezelfde teller. De ene sectie leidde de uren af uit
`n_rera / rera_index`, de andere deelde door de TST uit de
YASA-slaapstatistiek — twee definities van slaaptijd onder één label.

De index hoort in de bibliotheek, naast de andere indices en met dezelfde
noemer: `summary["fri_index"]`, plus `summary["index_denominator_h"]` zodat een
consument die tóch zelf iets per uur wil uitrekenen geen derde definitie hoeft
te verzinnen.

## Niet gedaan, en waarom

De roadmap vroeg dezelfde ondergrens voor de stadium-AHI (REM-AHI bij < 15 min
REM). Die **bestaat al**, op 30 min, met een andere en bewuste keuze:
`ahi_rem_reliable` / `ahi_rem_caveat` kwalificeren de index in plaats van hem
weg te laten, omdat hij wél bestaat en alleen niet te vertrouwen is. Er is geen
tweede mechanisme met een afwijkende drempel bijgezet.

---

# v0.27.1 — 2026-08-24 — de kin-EMG bereikte de classifier nooit

**Scored values change** op de zestien v3-profielen die de arousalclassifier
gebruiken, en alleen op opnames **zonder bruikbaar kin-EMG**: daar valt de
arousaldetectie terug op het regelgebaseerde pad in plaats van door een model
te gaan dat op een constant-nul feature draait. De vijf reproductieprofielen
hebben `arousal_lgbm=False` en zijn onaangeroerd; golden 9/9.

## Wat er misging

Het werkpunt 0,80 uit v0.27.0 is gekozen op MESA-runs die het EDF **volledig**
inlezen — met chin-EMG. De klinische keten van YASAFlaskified leverde dat
kanaal **nooit** aan, langs drie onafhankelijke wegen: de kin-EMG stond niet in
de kanalenlijst van de pneumo-raw, de sleutel `"emg"` zat niet in de
channel_map, en `CHANNEL_PATTERNS` kende geen `"emg"`-rol zodat autodetectie
het gat niet kon vullen. In `_pick_emg` blokkeerde bovendien een
geconfigureerde-maar-afwezige naam de patroonzoektocht volledig.

Twee klinische AZORG-opnames gingen van v0.22.0 naar v0.27.0 van AI 23,0 naar
4,9 en van 11,0 naar 3,5 /u — die laatste bij AHI 42 met 217 respiratoire
events. Een arousal-index van 3,5/u bij ernstig OSAS kan fysiologisch niet.

## Waarom het model hier zo gevoelig voor is (geïnspecteerd, niet aangenomen)

`arousal_classifier_v3.txt`, 500 bomen:

| | |
|---|---|
| splits op `emg_var_ratio` | **486**, in 279 van de 500 bomen |
| drempels | min 0,0157 · mediaan 1,86 · max 884 — **alle > 0** |
| gain-rangorde | **4** van 50 |
| splits op `emg_confirmed` | **0** |

Zonder EMG staat `emg_var_ratio` constant op 0,0 en gaat elke kandidaat in alle
486 splits dezelfde kant op. De combinatie die dan ontstaat — `emg_confirmed`
gezet, `emg_var_ratio` nul — komt in de trainingsdata niet voor. Dezelfde
faalwijze als de lage-samplefrequentie-degeneratie die `AROUSAL_LGBM_MIN_SF`
afvangt; op de EMG-as ontbrak de guard.

## Wat het werkelijk kost — gemeten

MESA n=10, dezelfde kandidatenlijst tweemaal door het model op werkpunt 0,80,
met en zonder chin-EMG:

| | mediane AI |
|---|---:|
| met kin-EMG | 16,65 /u |
| zonder kin-EMG | 14,30 /u |

Ongeveer **−14 %**, lager op 7 van de 10 opnames, hoger op 3. De richting
klopt, de grootte niet: dit verklaart de klinische −80 % **niet**. Dat verschil
blijft open en hoort bij de twee AZORG-opnames zelf te worden uitgezocht, niet
bij dit mechanisme. Zie `docs/arousal_emg_transport_bevinding.md` voor de
volledige tabel.

De guard komt er niet vanwege de grootte maar vanwege de aard: het werkpunt is
gekalibreerd op runs mét EMG, dus zonder EMG is de uitkomst ongekalibreerd.
Terugvallen op het regelgebaseerde pad herstelt een gemeten gedrag (v0.22) in
plaats van een ongemeten gedrag te laten staan.

## Wat er verandert

- **Guard** (`arousal.py`): is de hybride gevraagd maar ontbreekt een bruikbaar
  kin-EMG — geen kanaal, korter dan het EEG, of zonder variantie — dan wordt
  het hybride pad uitgeschakeld **vóór** de permissieve kandidaatdrempels
  actief worden. `summary["lgbm_available"]=False` en
  `summary["lgbm_skipped_reason"]` beginnend met `no_emg_channel`.
- **`emg_confirmed`** (`arousal.py`) is niet langer `True` als default. Het veld
  betekent nu wat het zegt: de door de AASM geëiste EMG-stijging in REM heeft
  daadwerkelijk plaatsgevonden. `n_emg_confirmed` in de samenvatting telde
  voorheen élke arousal mee als bevestigd, ook op NREM-events en op montages
  zonder EMG. **De acceptatie verandert niet** en het model splitst nergens op
  dit feature, dus geen enkele voorspelling beweegt.
- **`_pick_emg` / `_pick_eog`** (`pipeline.py`) vallen door naar de
  patroonzoektocht wanneer de geconfigureerde naam niet in de raw zit, met een
  waarschuwing in het log. `_pick_emg` sluit been-labels nu expliciet uit
  (TIB/LEG/PLM/GASTRO/BEEN/JAMBE/LAT): een tibialissignaal als kin-EMG lezen is
  erger dan geen EMG, want het is als fout niet herkenbaar.
- **`"emg"`-rol in `CHANNEL_PATTERNS`** (`constants.py`), geplaatst ná
  `leg_l`/`leg_r` en met `_ROLE_MAY_NOT_TAKE["emg"] = ("leg_l", "leg_r")` zodat
  een reeds geclaimd beenkanaal nooit als kin wordt ingepikt.
- **Provenance:** `meta["arousal_emg_channel"]` noemt het kanaal dat de
  arousalstap werkelijk gebruikt heeft, of `None`.
- **`detect_arousals_multi`** bouwde de samenvatting van nul op en liet
  `lgbm_available`, `lgbm_skipped_reason` en de voor/na-tellingen vallen — en
  multi is de **default** op de klinische profielen. Op precies het pad waar de
  classifier draait was dus niet af te lezen óf hij gedraaid had. Die sleutels
  worden nu doorgegeven, ook naar de platte `arousal["summary"]` die de
  rapportlaag leest.

## Golden

9/9. De twee `arousal_autodetect`-cases kregen één additieve regel: door de
nieuwe `"emg"`-rol verschijnt `quality.channels["EMG chin"]` in de
kanaalkwaliteitstabel. **Geen enkel gescoord getal beweegt** — die fixtures
hadden hun kin-EMG al via de substringfallback. Baseline opnieuw gezegend met
alleen die twee toevoegingen (10 regels, puur additief).

## Nog open

- **T5** — drempelsweep op een EMG-loze simulatie, om een apart werkpunt af te
  leiden in plaats van de classifier over te slaan.
- **T7** — v4-model met EMG-dropout-augmentatie en een `emg_present`-feature.
- De klinische −80 %, die dit mechanisme niet verklaart.

---

# v0.27.0 — 2026-08-23 — the classifier now runs where the RDI lives

**Scored values change** on the four `arousal_limb_wired` profiles
(`aasm_v3_breath`, `aasm_v3_prob`, and their `_dual` variants): the arousal
classifier runs there too, at operating point 0.80. The arousal index and the
RDI move; the AHI barely does. The other twelve v3 profiles are unchanged, and
the five reproduction profiles remain byte-identical (golden 9/9).

## What was measured before deciding

The classifier was switched off on these four on 22-08 because its RDI impact
was unmeasured. It is measured now — paired, MESA n=30, threshold 0.80, with
artefact epochs supplied as production supplies them:

| | classifier off | on | delta |
|---|---:|---:|---:|
| AHI median | 19.45 | 19.05 | −0.40 |
| **RDI median** | **34.25** | **28.70** | **−5.55** |
| arousals median | 212 | 107 | −105 |
| arousal index median | 35.60 | 19.50 | −16.10 |
| **event-F1 median** | **0.44** | **0.48** | **+0.04** |

Paired ΔRDI −9.25/h, down on 26 of 30. Paired ΔF1 +0.0090, better on 23 of 30,
p = 5.5e-04. The RDI severity class moves on **11 of 30 (37 %)**, the AHI class
on 4 of 30.

## The number that decided it

Unlike the RDI, the arousal count **has** a reference. Against the MESA
annotations on the same thirty recordings:

| | median | ratio to reference |
|---|---:|---:|
| MESA reference (human) | 128 | 1.00 |
| classifier off | 212 | **1.47** |
| classifier on | 107 | **0.83** |

Deviation from a clean count falls 0.58 → 0.26, closer to the reference on 22
of 30. The previous setting over-counted arousals by nearly half; the
classifier under-counts by 17 %. Both are skewed, the classifier less than half
as much.

So two measurable things improve — the arousal count and the respiratory
event-F1 — against one unmeasurable thing that shifts. At the previous decision
only the last of those existed.

## What is explicitly not claimed

That the resulting RDI is more correct. There is no RERA reference, so a RDI
9.25/h lower is a shift, not a correction. The AHI bias worsens slightly
(−2.09 → −3.28), because arousals also confirm hypopnoeas on these profiles.

## Also in this release

`output["meta"]["psgscoring_version"]` now carries the version that produced
the result. A report can be rendered later than the analysis ran, and
YASAFlaskified captured this only inside a `comparison` block — which a normal
clinical run with one profile never creates — so reports showed a permanent
uncertainty marker instead of a version.

## Repaired along the way

`AROUSAL_LGBM` was the only arousal flag the pipeline read without an
environment override, so the two arms of this very measurement could not be
separated. A first attempt returned 30 of 30 identical, which looked like a
result. The override now exists, with a test that fails when the arms come out
equal.

# v0.26.0 — 2026-08-23 — the arousal step stops discarding a fifth of the night

**Scored values change** on the sixteen v3 profiles: the arousal step no longer
uses the artefact list, and the classifier runs at 0.80 instead of 0.60. The
arousal index moves on all sixteen; the RDI moves on the four
`arousal_limb_wired` profiles. AHI is untouched. The five profiles reproducing
an external rule set or a published dataset analysis are byte-identical
(golden 9/9).

## Two things were wrong, and neither was the algorithm

**The artefact list was removing the arousals.** YASAFlaskified flags an epoch
at a peak above 500 µV — an absolute threshold — and the arousal step skipped
those epochs entirely. On MESA that discards a median **19.9 %** of the night,
up to 53.6 % on one recording. Ignoring the list gives:

| | F1 | precision | recall |
|---|---:|---:|---:|
| ignore the list | **0.421** | 0.364 | 0.597 |
| use it (previous) | 0.338 | 0.305 | 0.370 |

Better on **30 of 30** recordings, p = 1.7e-06, and the sign replicates on
PSG-IPA. It also beats `yasa.art_detect`, which discards 2.1 % instead of 19.9
and still does not do better — so the problem is suppression itself, not which
detector picks the epochs. A variance-based artefact detector selects the
highest-variance epochs, and that is exactly where arousals are.

**The operating point had never been validated.** 0.60 was confirmed by a
sweep over the same five PSG-IPA recordings the result was reported on, in the
single-derivation configuration we no longer ship. Re-derived with separated
samples (calibration MESA n=15, validation MESA n=30, overlap 0):

| threshold | validation F1 | detected/reference |
|---:|---:|---:|
| 0.60 | 0.421 | 1.52 |
| **0.80** | — | **1.07** |
| 0.90 | 0.543 | 0.64 |

Paired +0.091 on 24 of 30 at 0.90, p = 1.5e-05. **0.80 was chosen over 0.90**:
it beats 0.60 on both cohorts and keeps the event count unbiased, where 0.90
wins on event-F1 but puts the arousal index — the number that reaches the
report — a third too low.

Combined, arousal F1 on MESA goes **0.338 → 0.543**. That is more than the
classifier itself gained.

## Also in this release

- `plm_arousal_index` counted only the start of the night: the 200-event cap
  was applied before the coupling, so on a recording with 660 movements the
  index came from the first 200. The cap is now a profile flag applied after
  the derived indices.
- A dead flow channel is reported as dead rather than as disagreeing with the
  nasal pressure; the guard now runs on the raw channels and is scale-free.
- `flow_gap_scale_free` (default off): the flow dropout detector thresholds at
  an absolute 1e-5, which fires on 0.00 % of `Pres` samples and 6.44 % of
  `Therm` samples in the same recording. A detached cannula noises around zero
  and is missed, scoring as back-to-back apnoeas.
- `apnea.flow_reduction_threshold_thermistor` (default off): nasal pressure
  drops a median 89.6 % during human-scored apnoeas against 80.3 % on the
  thermistor, so one threshold cannot read both sensors.
- The MESA harness counted zero apnoeas on every recording — it searched for
  the substring "apnea" and the library writes `obstructive`, `central`,
  `mixed`, `uncertain`. Bookkeeping only; F1 and bias figures were unaffected.

## Refuted this cycle, and recorded as such

The sensor-dependent apnoea threshold (paired ΔF1 −0.0010), replacing the
artefact detector with `yasa.art_detect` (−0.0045, p = 0.61), and excluding
artefact epochs from the respiratory step (+0.0084, under the pre-registered
bar). Each had a rule fixed before the numbers, and each rule was followed.

## Known gap

The RDI consequence on the four `arousal_limb_wired` profiles is not measured.
The run intended to measure it was void — `aasm_v3_breath` has the classifier
off, and the harness passed no artefact epochs — and the corrected measurement
has not been done. RDI = AHI on the other twelve, so only those four move.

# v0.25.0 — 2026-08-22 — the classifier steps back from the RDI

**Scored values change back** on four profiles: `aasm_v3_breath`,
`aasm_v3_prob` and their `_dual` variants get `arousal_lgbm=False`. Their RDI
returns to the v0.23.0 value. The other twelve v3 profiles are untouched and
keep the classifier.

## Why

v0.24.0 turned the arousal classifier on everywhere. On the four profiles
where `arousal_limb_wired=True` the arousals feed the RERA detector, and a
paired measurement on MESA n=50 (seed 20260801) showed what that costs:

| | classifier off | on | delta |
|---|---:|---:|---:|
| AHI median | 16.4 | 15.9 | −0.4 |
| **RDI median** | **37.2** | **30.0** | **−7.2** |
| arousals median | 225.5 | 179.0 | −46.5 |
| RERA index median | 17.0 | 11.1 | −5.9 |

Paired ΔRDI: median −5.8/h, 10th −17.0, 90th +5.3; down on 34 of 50. The
**RDI severity class moves on 14 of 50 recordings (28 %)**, against 5 of 50
for AHI.

The mechanism is not in doubt. The classifier rejects about a fifth of the
arousals, every RERA requires an arousal within 15 s, and RERAs made up ~46 %
of the RDI on these profiles.

## Why this is not booked as an improvement

There is no RERA reference to test against. MESA annotates none. PSG-IPA does
allow the label — `^RERA$` is in the scoring filter, so the scorers were free
to use it — and the entire manual set contains **3 RERAs, from 2 of 60
scorer-recordings**. Neither dataset can say which RDI is closer to truth.

Without a reference, a shift that reclassifies a quarter of patients is not a
correction but an unproven recalibration, and the existing clinical output
wins. This is an index decision, not a detection decision: the classifier
remains on the twelve profiles where arousals do not reach the RDI, and there
the gain is established (PSG-IPA event-F1 0.326 → 0.505, precision 0.248 →
0.425).

## Guarded

Two tests pin it, and the first fails on the v0.24.0 configuration naming all
four profiles: no profile may have `arousal_limb_wired` and `arousal_lgbm`
both set, and the classifier must stay on where arousals do not reach the RDI.
The second exists so that turning it off everywhere cannot make the first
pass.

## Still open

A RERA reference. Until one exists, every RDI statement here is a statement
about shift, not about correctness.

# v0.24.0 — 2026-08-22 — the arousal classifier becomes the default

**Scored values change** on the sixteen v3 profiles: arousal detection moves
from the rule-based path to the MESA-trained LightGBM hybrid. The arousal
index moves, and so does the RDI. AHI moves only where a profile uses arousals
for hypopnoea confirmation.

## What changed and why

The rule-based detector reaches event-F1 **0.182** against twelve scorers on
PSG-IPA, where the scorers reach **0.692** among themselves. The failure is not
an offset but a localisation problem: on one MESA recording a detected event
sits a median 184 s from the nearest scored one, and the phase-1 mask produces
1897 raw regions of which 65 survive the 3 s duration filter.

Three interventions were pre-registered and measured against that, and all
three were refuted:

| intervention | median F1 | verdict |
|---|---|---|
| scale-free spectral criterion | 0.146 | refuted |
| hysteresis, rule path | 0.111 | refuted |
| hysteresis on the hybrid | 0.404 | refuted |
| *rule-based baseline* | *0.182* | |
| **LGBM hybrid** | **0.463** | adopted |

The third is the informative one. At `exit_ratio` 1.00 the morphology is
right — duration 7.5 s against a human 8.3 s, index within 0.69–1.35 of the
scorer median, spread better than the hybrid's own — and F1 still falls.
Morphology and localisation are independent problems and only the second
drives agreement. Thresholds and event shape in the rule path have now been
measured three times and refuted three times.

## Evidence for the hybrid

The model is trained on MESA (653 subjects, 562k candidates), so PSG-IPA is an
external cohort. Only the arousal *index* had ever been validated (Pearson
r 0.84); event level, never.

- **PSG-IPA, single derivation:** F1 0.182 → 0.463, duration 4.0 → 6.2 s
  (human 8.3 s), and the index/scorer ratio narrows from 0.43–4.36 to
  0.61–1.29.
- **PSG-IPA, multi derivation** (what the profiles actually run): 0.334 →
  0.505, better on 5 of 5 recordings.
- **MESA n=150, paired, reference aasm15:** `aasm_v3_rec` identical on all 150
  (it does not use arousals for scoring); `aasm_v3_breath` bias −5.13 → −5.28
  (+0.14, limit 1.00) and F1 0.510 → 0.514, 101 of 150 better, Wilcoxon
  p = 1.8e-10. Severity class shifts on 13 of 150.
- **Runtime** 1.03×.

## A guard the cohort measurement could not have found

Enabling the flag turned two golden cases to zero across the board — arousal
index 25.3 → 0.0, AHI 18.9 → 0.0, RDI 37.8 → 0.0 — because those fixtures
carry EEG at 32 Hz. Nyquist then sits at 16 Hz, the beta band (16–30 Hz) does
not exist in the signal, and a model trained at 256 Hz receives a degenerate
feature vector: 23 candidates scored 0.012–0.066 against a threshold of 0.60,
so all were rejected. On a profile where hypopnoeas qualify on arousal alone
that is AHI 0, silently.

`AROUSAL_LGBM_MIN_SF = 64.0` now gates the hybrid, with the reason in
`summary["lgbm_skipped_reason"]`.

## The EOG reject goes off

It was on whenever an EOG channel existed. Measured with the hybrid enabled:
never better, identical twice, worse three times (SN3 0.390 → 0.371, SN4
0.568 → 0.557, SN5 0.678 → 0.665), recall on SN3 from 0.383 to 0.350. Now
`arousal_eog_reject`, default False.

## Scope and pins

On for the sixteen v3 profiles. Off for `aasm_v2_rec`, `aasm_v1_rec` and
`cms_medicare` — an ML classifier is no part of AASM v1/v2 or the CMS rules —
and off for `mesa_shhs` and `chicago_1999`, which reproduce paper v31/v37.

## What is NOT established

**The RDI impact is unmeasured, and narrower than first stated.**

*Corrected 22-08-2026, same day.* The release first claimed that
`_compute_rera_rdi()` reads the arousal list directly and that RDI therefore
moves on every profile where the classifier is on. That is wrong. It receives
the same `arousals` variable that `arousal_limb_wired` gates, so on the
seventeen profiles where that flag is off — `aasm_v3_rec` among them — the
list is empty, no RERA is ever formed and **RDI equals AHI**. Verified on
three MESA recordings: `aasm_v3_rec` gives RDI = AHI at 10.5, 5.3 and 18.5
even with 9, 59 and 320 arousals detected.

Where the flag IS on — `aasm_v3_breath`, `aasm_v3_prob` and the two dual
variants — the RDI is heavily arousal-dependent: on the same three recordings
`aasm_v3_breath` gives 13.6 → 14.5, 6.5 → 9.2 and 22.2 → **48.4**, so RERAs
can more than double the index. The classifier change moves the RDI
substantially there, and that remains unmeasured.

**The multi-derivation behaviour is measured on n = 5.** On MESA
`_pick_eeg_multi` finds one derivation (channels named `EEG1/2/3` match
neither the occipital nor the frontal patterns), so multi degrades to single
and the n=150 figures are single-derivation. The multi evidence is PSG-IPA
only.

**Golden no longer exercises the hybrid.** The sampling-rate guard routes its
32 Hz fixtures to the rule path, and their EEG cannot be higher.

## Also in this release

- `PSGSCORING_AROUSAL_LIMB_WIRED` as an env override, so the Rule 1A 2×2 can
  be measured without mutating the profile registry.
- The Rule 1A arousal limb was measured and **refuted**: enabling it moves the
  MESA bias from −5.26 to +8.01 h⁻¹, lowers F1 0.438 → 0.382 and shifts the
  severity class on 94 of 150 recordings. It does not fall short, it
  overshoots — it multiplies the error in its input once per rejected
  candidate. Both flags stay off.

> **Language policy.** Entries before 2026-08-14 are partly in Dutch; from
> here on, English. The v0.17.0 entry carries an English translation below the
> original because it underpins the MESA figures in the paper; earlier entries
> are deliberately left as they are rather than retranslated.

# v0.23.0 — 2026-08-21 — the limb-movement detector was reporting the wrong time

**Scored values change** for PLM on every recording sampled at a rate where
`sf * 0.1` is not an integer — 256 Hz and 128 Hz among them. Event times move,
and the count moves with them because the duration filter now works on the
real duration. AHI, ODI and every respiratory index are untouched: PLM does
not feed respiratory scoring. Golden 9/9 (the digest excludes PLM by design),
963 tests green.

## What was wrong

`_detect_lm_channel` computes RMS over windows of `int(sf * 0.1)` SAMPLES and
then converts the window index back to seconds with `idx * 0.1`:

```python
win = max(1, int(sf * 0.1))          # 25 samples at 256 Hz
rms = [... for i in range(len(filt) // win)]
dur_s = len(idx) * 0.1               # assumes 0.1 s
"onset_s": idx[0] * 0.1,             # same
```

At 256 Hz a window is 25 samples = **0.09766 s**. The conversion still used
0.1, so every reported time ran 2.3% fast — and because it is a position, not
a duration, the error **accumulates**:

| recording | sf | window | drift at the end |
|---|---:|---:|---:|
| PSG-IPA SN1 (7.4 h) | 256 Hz | 0.09766 s | **+620 s** (10.3 min) |
| PSG-IPA SN3 (7.8 h) | 256 Hz | 0.09766 s | +657 s |
| MESA (12 h) | 256 Hz | 0.09766 s | +1013 s (16.9 min) |

Always late, never early. It only bites where `sf * 0.1` is not an integer:
256 Hz (2.3%) and 128 Hz (6.3%) yes, 100/200/500 Hz no. That is why it never
surfaced.

## What it cost

Event-F1 against twelve scorers on PSG-IPA, per leg, greedy IoU matching at
0.20:

| | current | time base repaired | scorer vs scorer |
|---|---:|---:|---:|
| SN1 | 0.038 | **0.592** | 0.745 |
| SN2 | 0.014 | **0.699** | 0.820 |
| SN3 | 0.045 | **0.692** | 0.909 |
| SN4 | 0.062 | **0.779** | 0.906 |
| SN5 | 0.031 | **0.402** | 0.741 |
| median | 0.038 | **0.692** | 0.820 |

The detector was not bad at what it finds. It put it at the wrong time.

## Why nobody noticed

The COUNT was already right, and an index per hour is insensitive to a shift.
Only an event-by-event comparison exposes it, and the PLM module had never
been held against human scorers before 20 August 2026.

That the reference is sound was checked before anything was repaired: inside
the human-annotated intervals the EMG RMS sits 6.3x (SN1) and 10.2x (SN2)
above the level outside them, against 1.44 and 1.03 for the same events
shifted by 60 s.

## What else rode on those timestamps

- `pipeline.py` couples a PLM onset to an arousal onset within −0.5..+3 s for
  `plm_arousal_index`, which the clinical PDF prints. With onsets drifting by
  up to ten minutes that coupling was chance.
- `_exclude_resp_associated` drops movements falling within seconds of a
  respiratory event — on shifted times.
- YASAFlaskified writes the onsets straight into the EDF+ export
  (`generate_edfplus.py:155`), so a viewer drew the marker up to ten minutes
  away from the movement.

## Scope

`plm_time_base`, **on by default** on every profile except `mesa_shhs` and
`chicago_1999`, which reproduce paper v31/v37 and stay on the old time base;
a test fails if either changes. The function defaults of `analyze_plm` and
`_detect_lm_channel` flip too, so a direct library caller gets the right time.

The flag deliberately follows `rip_quality_scale_free` — on everywhere,
including the historical and regulatory profiles — and not
`single_channel_rhythm`, which stops at the historical ones. `aasm_v2_rec`,
`aasm_v1_rec` and `cms_medicare` reproduce older criteria, not older
arithmetic; no ruleset prescribes a 2.3% timing error.

## Also in this release

**The 200-event cap is no longer silent.** `result["events"]` is still
`plm_eligible[:200]` — a payload bound, not a scoring rule — but
`summary["n_events_truncated"]` now reports what was dropped and a WARNING
says so. On PSG-IPA SN1 that is 200 of 660 movements, so everything
downstream only ever saw the first part of the night.

**Two arousal flags, both default off, both refuted on their own
pre-registered criterion.** `arousal_spectral_shift` decides on the fast-band
FRACTION rather than power (the AASM defines a shift of frequency, and
`delta_pow` was computed and never used in a decision); `arousal_hysteresis`
lets an event run while activity stays elevated. Neither cleared its
criterion — details in `docs/arousal_spectral_shift_preregistratie.md` and
`docs/arousal_duration_preregistratie.md`. They stay because
`test_pure_amplitude_step_*` pins something worth pinning: the current
criterion scores a pure amplitude step of 1.8x with an unchanged spectrum as
an AASM arousal.

**A missing arousal model no longer turns the hybrid into a tenfold
over-count.** With `PSGSCORING_AROUSAL_LGBM=1`, `detect_arousals` sets the
permissive candidate thresholds (ratio 1.2, abrupt 1.0) and lets the
classifier filter what survives. If the classifier could not run — model file
absent, lightgbm not installed — the code logged "falling back to rule-based
output" while `result["events"]` still held the CANDIDATE list. Measured on
PSG-IPA: SN2 777 events (142.1/h) against 203 rule-based (37.1) and 60 with a
working model (11.0); SN4 979 (133.8) against 94 (12.8) and 99 (13.5), with
scorer medians of 8.5 and 14.3/h. The model is now loaded BEFORE the
thresholds are widened, and `summary["lgbm_available"]` reports whether the
classifier ran — present only when the hybrid was actually requested. The
lesson generalises: a fallback reached only after a behaviour change cannot
undo it.

**MESA does not serve as a PLM replication cohort as it stands.** Its EDFs
carry one bare `Leg` channel, which matches no entry in `CHANNEL_PATTERNS`,
so the PLM step does not run there at all — empty summary, no error. Arousals
are unaffected.

# v0.22.0 — 2026-08-19 — the single-channel fallback counts breaths instead of amplitude

**Scored values change** on the v3 clinical profiles, wherever the effort
classification falls back to one band. OAHI and CAHI move, and `ahi_total`
rises because apnoeas that were `uncertain` now carry a subtype. A report from
before and after this release is not directly comparable. Golden 9/9 (those
cases do not exercise the fallback), 932 tests green.

## What was wrong

When only one effort band is usable, the classifier had ONE axis: median event
envelope against the baseline P75. Below 0.20 central, above 0.50 obstructive,
in between `uncertain` — and bare `uncertain` falls outside `ahi_total`.

That axis conflates two different things. A band that gets **smaller**: under
obstruction thorax and abdomen move in antiphase, so volume shifts between
compartments and a single band drops in excursion while effort continues. And a
band that is **absent**: under a central apnoea it lies still. A scorer
separates those effortlessly, by looking at whether the band still moves at
breathing frequency.

The error is systematic. Obstructive gives reduced-but-present effort and lands
in the dead zone; central gives a flat band and is labelled confidently. So the
rule is sharp where it should say central and vague where it should say
obstructive — and in a population where obstructive dominates, the most common
diagnosis is discarded most often.

## Two cohorts, two references, same sign

**PSG-IPA**, twelve human scorers per recording, single-channel mode forced
(the pair gate never fires there, so otherwise nothing is measured):

    arm            SN1     SN3     SN5    mean   uncertain
    bilateral    0.573   0.628   0.626   0.609       0.0 %
    abd_rhythm   0.573   0.593   0.611   0.592       1.3 %
    chest_rhythm 0.573   0.575   0.611   0.586       3.5 %
    chest_amp    0.068   0.185   0.344   0.199      63.1 %
    abd_amp      0.000   0.160   0.260   0.140      52.1 %

**MESA** against NSRR scoring, n=12 paired recordings, criterion registered
blind beforehand: median Δ **+0.236** (chest) and **+0.336** (abdomen), both
**p = 0.002**, with `uncertain` falling from 15–19 % to 2–5 %.

On SN3 — 273 matched events per scorer — the scorers see 249 obstructive
against 33 central. The amplitude rule produces ONE obstructive, 102 central
and 179 undecided. That is inversion, not degradation, and it reproduces what a
clinical recording showed independently.

## The scale it should be read against

Human-versus-human subtype agreement on PSG-IPA, same matcher, 181 scorer
pairs: **median 0.883**. So the rhythm axis closes almost the whole gap between
one band and two, while a substantial gap between the algorithm and a human
remains. Note the asymmetry: those same scorers agree poorly on *which* events
exist (Jaccard median 0.385) and almost fully on *what type* a shared event is.

## Where it is on, and where deliberately not

`single_channel_rhythm` defaults to **True**, as a dataclass default rather
than per profile — set per profile, every pre-existing exploratory arm would
suddenly differ from its reference in two fields instead of one, and five
"differs in exactly one field" tests caught precisely that.

Explicitly **off**: `aasm_v2_rec` and `aasm_v1_rec` (historical rule sets, a
user decision), `cms_medicare` (a payer definition, not an AASM rule), and
`mesa_shhs` / `chicago_1999` (frozen for paper v31/v37).

`aasm_v3_rhythm` from the development branch is renamed **`aasm_v3_amplitude`**
and now carries the flag `False`. It had become a duplicate of `aasm_v3_rec`,
and three profiles producing one scoring is the exact problem found in the
profile matrix earlier the same day. As the arm that preserves the *old*
behaviour it earns its place: it reproduces a pre-0.22.0 report.

# v0.21.0 — 2026-08-19 — the RIP pair gate compares gain, not signal

**No scored value changes.** The repair ships behind a flag that is off on
every profile; what ships on is a warning. Golden 9/9, 924 tests green.

## What went wrong

A clinical recording returned 23 apnoeas labelled bare `uncertain` — a label
that falls **outside `ahi_total`** entirely. All 23 traced to one decision:

    rip_pair_gate=single-channel working=abdomen
    "RIP energy ratio 1186× — thorax likely disconnected."

The thorax was not disconnected. The gate's own per-channel test gave that
same thorax `status=ok` and `breath_fraction` 0.740 ("normaal"), and the belt
was visibly moving. What produces 1186× is a ~23× amplitude difference between
the two belts: `breath_energy` is the summed PSD in the breathing band, so it
scales with the *square* of amplitude.

This is the defect v0.17.0 found in the **per-channel** threshold — "the gate
measured the EDF unit" — and fixed behind `rip_quality_scale_free`. The
**pair** rule stayed absolute. Worse, its branch sits *above* the branch that
consults per-channel status, so an absolute heuristic overrides a scale-free
assessment that says both channels are fine.

## What it costs, measured

Same recording scored twice with only that decision different:

| | gate active | gate forced bilateral |
|---|---:|---:|
| obstructive | 9 | **74** |
| central | 89 | **47** |
| uncertain | 23 | **0** |
| `ahi_total` | 20.0 | **23.9** |

142 events in both runs, **Jaccard 1.000** — the gate changes no detection at
all. But 73 of 142 changed label: 49 central→obstructive, 16
uncertain→obstructive, 7 uncertain→central. On that recording it inverts the
CSAS-versus-OSAS question.

## The repair, and why it stays off

`rip_pair_scale_free` (default `False`) lets no channel be called
"disconnected" if it passes its own scale-free quality test. A disconnected
belt carries no breathing and fails that test on its own; a belt with a
different gain does not. Profile `aasm_v3_pair_scalefree` is the measurement
arm — exploratory, differing from `aasm_v3_rec` in exactly one field, with a
test that fails if a second difference ever appears.

**It stays off, and the pre-registered criterion says why.** A scan of 150
MESA recordings: the gate fires on 6 (4.0 %) and the flag changes exactly 1
(0.7 %). MESA energy ratios run at median 2.1×, p99 33.5× — the clinical
recording's 1186× is past the p99 of an entire cohort, because MESA's belts
are gain-matched and this montage's are not. Five of the six firings had a
channel carrying no breathing (`breath_fraction` 0.03–0.38): the gate was
right there, and the flag leaves those alone.

With n=1 affected recording the criterion cannot be met, so the flag does not
go on. That rule was written before the numbers existed, and it holds when the
numbers disappoint. Validating it would need clinical recordings from a
montage where the belts are not gain-matched — a consent question, not a
technical one.

## What does ship: the warning

When the gate rejects a channel that passes its own quality test, it now says
so, with both breath fractions and the instruction to check the subtyping, and
sets `pair_gate_suspect` so a reporting layer can show it prominently instead
of losing it in a warning list. Behaviour is identical.

Guards on the guards: a genuinely dead channel is **not** flagged suspect, and
the field is present even when the gate does not fire — a field that is
sometimes absent forces every reader into `.get()` with a default, and that is
where a silent `False` comes from.

# v0.20.0 — 2026-08-19 — pairwise event agreement, and a wavelet option that fails its own gate

Two additions, both off the scoring path: nothing a profile produces changes.
Golden 9/9, 906 tests green.

## `psgscoring.agreement` — the question an index table cannot answer

A profile comparison that shows only indices raises a question it cannot
answer. On `mesa-sleep-0001`, `aasm_v3_rec`, `aasm_v3_pressure` and
`aasm_v2_rec` each produced AHI 19.6 from 126 events. Are those the same 126
events, or three different sets that happen to be the same size? That is the
difference between "these rules do the same thing" and "these rules do
different things and land on the same number", and no index column carries it.

`compare_event_sets(a, b)` pairs two event lists with the same IoU logic the
validation harness uses (`_iou`, threshold 0.20) and reports shared / only-a /
only-b, Jaccard, median and minimum IoU of matched pairs, per-category counts,
and the events that matched but carry a different label.

### Two choices that differ from `corroborate_apnea_events`

**Symmetric matching.** That function walks the thermistor list greedily
because one sensor defines the AASM boundaries there; the asymmetry is
deliberate. Here there is no privileged list, so A-against-B must equal
B-against-A — otherwise a reported figure depends on column order. All
candidate pairs above threshold are sorted by IoU and assigned best-first, ties
broken on index so the same input always gives the same output.

The test that pins this fails against the naive form: on the pinned case,
greedy over A finds 1 pair where best-first finds 2, and gives A→B 1 against
B→A 2.

**Both uncertain classes reported.** Bare `uncertain` falls outside `ahi_total`
while `hypopnea_uncertain` counts through substring matching, so the event list
contains events the index does not count. A tally that ignores that shows
phantom disagreement between profiles differing only in their uncertain
bookkeeping. Of 810 measured events across seven profiles, 176 were bare
`uncertain` and 182 `hypopnea_uncertain`; on `aasm_v3_dual` the two variants
give Jaccard 0.733 against 0.672, so the distinction is not theoretical.

### What it says about the seven clinical profiles

Against the measured event sets, primary `aasm_v3_rec` (126 events):

| profile | n | shared | Jaccard | relabelled |
|---|---:|---:|---:|---:|
| `aasm_v3_pressure` | 126 | 126 | **1.000** | 0 |
| `aasm_v2_rec` | 126 | 126 | **1.000** | 0 |
| `aasm_v1_rec` | 100 | 100 | 0.794 | 0 |
| `cms_medicare` | 100 | 100 | 0.794 | 0 |
| `aasm_v3_dual` | 134 | 110 | 0.733 | **8** |
| `aasm_v3_breath` | 98 | 76 | **0.513** | 0 |

Three profiles are the same scoring under three names. Two are `rec` minus 26
events rather than a different detection — their AHI of 14.5 against 19.6 is a
subset, not a disagreement. One is genuinely different. None of that is visible
in an AHI column. Matching cost: 124 ms for six pairs.

## `flow_wavelet_denoise` — implemented as specified, and failing its own synthetic gate

`flow_wavelet_denoise: bool = False`, off on every profile. Soft wavelet
thresholding of the flow waveform to remove impulsive artefacts — motion
spikes, electrode pops, sensor shifts — before anything reads it. Golden 9/9,
887 tests green, mypy at its unchanged baseline. PyWavelets is an optional
extra (`pip install psgscoring[denoise]`), not a hard dependency.

## Where it sits, and why that is the whole design

The switch lives inside `bandpass_flow`, not at its callers. **Four** separate
consumers read the bandpassed flow — the amplitude envelope, the MMSD apnea
validation, the breath detector, and the boundary snapping — and the
specification requires all of them to see the same waveform, or the envelope
events and the per-breath evidence stop describing one recording. Nothing would
raise if one were missed. Putting the switch in the shared function makes that
structural, and `test_every_bandpass_flow_consumer_passes_the_flag` reads the
source so a *fifth* consumer added later fails the test instead of shipping
(verified by removing the flag from one call site).

The specification named two consumers. There are four. MMSD is the one that
matters most: it amplifies rapid oscillations through the second derivative,
which is exactly the shape of an impulsive artefact, so leaving it undenoised
would not have been the conservative choice but the inconsistent one.

Scope is the flow signal. RIP belts keep an undenoised waveform — the artefacts
this targets are airflow-sensor artefacts, and extending it to effort would be
an unmeasured change riding along on a measured one.

## Decision rule, fixed before any cohort measurement

The primary endpoint is **not** event-F1. An apnea onset is also an abrupt
amplitude change, so the risk this option carries is that it smooths the flanks
the detection runs on:

* **PSG-IPA**, field on vs off, both profiles: bias, MAE, event-F1, percentile
  within the inter-scorer distribution, and the 1B boundary-offset measurement
  before and after. Acceptance: **|Δ median boundary offset| < 0.5 s AND
  event-F1 not worse**. Boundary shift decides; F1 cannot buy it back.
* **MESA subset** where `artefact_flank_exclusion` fires most often — that is
  where the benefit must be if it exists. No benefit on that subset means the
  option is dropped regardless of the theory.
* **Synthetic gate, first**: breathing plus injected spikes (0.5–2 s, 5–20×
  amplitude) must show **>90 % spike suppression with flank displacement
  < 0.25 s**.
* Fix 5 is not removed. Thresholding damps the spike, fix 5 excludes the flank;
  the counter is reported so a measurement can show whether they duplicate.
* Not combined with the envelope axis in one round, and only after the 1B
  boundary measurement has a clean baseline — which it now has (2026-08-14).

## The synthetic gate fails, and the reason is structural

**σ collapses.** `σ = MAD(d₁)/0.6745` assumes the finest detail scale carries
noise. That scale spans sf/4 to sf/2 — 16 to 32 Hz at 64 Hz sampling — and the
upstream bandpass has already removed everything above 3 Hz. So d₁ measures an
empty band rather than a noise floor:

| quantity | measured |
|---|---|
| σ | 5.5 · 10⁻⁷ |
| signal scale (MAD/0.6745) | 9.7 · 10⁻¹ |
| σ / signal scale | 5.7 · 10⁻⁷ |
| T | 2.5 · 10⁻⁶ |
| largest detail coefficient | 55.8 |
| spike energy removed | **0 %** (RMS 0.5227 → 0.5227) |

Two separate problems, and the second survives fixing the first:

1. **σ is not estimable at this point in the chain.** It would have to come
   from before the bandpass, or the denoising would have to move ahead of it.
   Either is a change to the specification and has to be measured as one, not
   slipped in to make the gate pass.
2. **The universal threshold targets the noise floor, not outliers.** Soft
   thresholding shrinks every coefficient by T. A spike whose coefficient is
   55.8 against a T of order 0.05 — the value a valid σ would give — loses
   0.1 % of its amplitude. Removing impulsive artefacts needs a per-scale
   outlier criterion, which is a different rule and a different argument.

So per the working agreement — *no benefit on the target subset means the option
is dropped regardless of the theory* — this does **not** proceed to PSG-IPA or
MESA. It ships implemented, off, and with the failure recorded, so the negative
result stays reproducible and a corrected σ can be measured against it later.

The degenerate case is reported rather than silent: `applied: False` with the
reason, and the signal returned untouched. A profile that requests denoising and
quietly does nothing would be worse than one that refuses — the flag would be
set and the provenance would look populated. The detection is a **ratio**
(σ against the signal's own robust scale), not an absolute floor, because an
absolute threshold would measure the recording's unit declaration. That mistake
has already been made once here, in the RIP quality gate (v0.17.0).

## Cost, measured

On 12 h at 256 Hz, `bandpass_flow` goes from 0.21 s and 177 MB of peak
allocation to 0.79 s and 266 MB. Worth recording because this option is the
first one on this axis that *adds* cost rather than saving it — which is fine
for an artefact remover, and is not fine for one that removes nothing.

---

# v0.19.1 — 2026-08-17 — docs only: the README's last two relative links

**No code changes. Byte-identical scoring.** Nothing in `psgscoring/` is
touched, so no profile, no threshold and no output moves; the version exists
only because PyPI cannot re-render an already-published description.

`README.md` still carried two relative markdown links, `[LICENSE](LICENSE)` and
the interim-conclusion document. PyPI renders the README at
`https://pypi.org/project/psgscoring/`, so a relative target resolves against
that page rather than against the repository and lands nowhere. Both are now
absolute `github.com/.../blob/main/` URLs.

This is the second release spent on this defect — 0.12.2 fixed one set of
links, and these two survived it. The reason it recurs is that it is invisible
from where the README is written: every relative link works perfectly on
GitHub, and the failure only exists on the page nobody reviews. So this time it
is pinned rather than fixed: `tests/test_readme_links.py` rejects any link that
is not absolute, an anchor, or a mailto, checks that an absolute link into this
repository points at a path that actually exists, and fails loudly if the link
regex ever stops matching — because a link test that silently matches nothing
reports success for having checked nothing.

Verified against the sabotage: reverting one link to its relative form fails
`test_no_relative_links`.

# v0.19.0 — 2026-08-17 — the envelope becomes a profile axis, and option 1 turns out not to be free

**No profile changes its output.** The nineteen profiles that existed before
this change all keep `envelope_method="hilbert"` and `envelope_fs=None`, which
is the full-array analytic signal every published result rests on. Golden is
9/9 unchanged and the full suite is 868 green. Four new exploratory profiles
are added, none of them selectable as a clinical profile.

## Why an axis at all

`scipy.signal.hilbert` FFTs the whole night at once and returns complex128. On
a 12 h MESA recording at 256 Hz (11.06 M samples) one `preprocess_flow` call
costs **592 MB of peak RSS above the load-only floor, and 34 s of wall clock**
— the largest per-worker allocation in the library, and the reason a parallel
sweep drives the workstation into swap.

Measured on `mesa-sleep-0001.edf`, `/usr/bin/time -v`, one flow channel,
attributable peak = total minus a 701 MB load-only floor:

| method | profile | peak above floor | transform time |
|---|---|---|---|
| `hilbert` (default) | — | 592 MB | 33.7 s |
| `hilbert_chunked` | `aasm_v3_env_chunked` | 116 MB | 0.8 s |
| `rectify_lowpass` | `aasm_v3_env_rectify` | 255 MB | 0.9 s |
| `breath_amplitude` | `aasm_v3_env_breath` | 92 MB | 1.1 s |
| `hilbert` + `envelope_fs=10` | `aasm_v3_env_decimated` | 152 MB | 1.1 s |

The speed column was not the point and is the larger result: one 11 M-point FFT
costs 42× what the blockwise equivalent does.

## Option 1 was specified as free. It is not.

The plan for this work called blockwise Hilbert an
implementation detail needing no profile field, on the reasoning that the
transform is a linear convolution and a generous pad therefore reproduces the
full-array result up to numerical noise. Measured on 8 h of synthetic breathing
at 256 Hz, against the full transform:

* The interior residual is ~1e-4 of the p95 envelope and **does not converge
  with the pad**: 60 s → 2.8e-4, 120 s → 1.1e-3, 300 s → 2.6e-4, 600 s →
  5.5e-5, 1200 s → 9.8e-5. That is a floor, not a decay curve — the 1/(πt)
  kernel has no compact support, so a finite pad always truncates a tail.
  Widening the pad spends the memory saving without buying accuracy.
* At the first and last samples the two differ by **~30 % of the p95
  envelope**. `hilbert` is an FFT, so the full-array version wraps the end of
  the night onto the beginning and a block wraps inside its own window.
  Neither is more correct; they are not the same number.
* High-passing at 0.5 Hz leaves the residual unchanged, so it is kernel
  truncation and not near-DC leakage.

1e-4 is far below any clinical threshold, but the envelope is compared against
a baseline sample by sample. On a 2 h synthetic recording it moves one event
boundary of nineteen by 0.1 s. That is a behaviour change, so option 1 goes on
the axis with the rest and the default stays untouched.

**The golden harness cannot referee this.** Its cases are 600 s at 32 Hz,
shorter than a single 30-minute chunk, so chunking never engages and every case
passes whether the implementation is right, subtly wrong, or off by a whole
block. `tests/test_envelope_methods.py` uses 8 h signals for that reason, and
`tests/test_envelope_profiles_e2e.py` pins the short-recording collapse
explicitly so nobody validates the arm on a clip and concludes it is free.

## Decision rule, fixed before any clinical measurement

None of the four arms is a candidate for a default until it is measured against
human scoring on PSG-IPA, reporting bias, MAE, event-F1 and the 1B boundary
offsets. Written down now so it cannot be adjusted to fit the result:

* **`hilbert_chunked` may become the default** if, and only if, PSG-IPA bias
  and event-F1 are unchanged to the reported precision and the boundary-offset
  distribution does not shift. It is a memory and speed optimisation; if it
  costs accuracy it is not worth having, and it stays an opt-in sweep arm.
* **`rectify_lowpass`, `breath_amplitude` and `envelope_fs`** are method
  changes. They stay off regardless of how they measure, unless a change is
  argued on physiological grounds and reported as a deviation — a better F1 on
  one cohort is not sufficient.
* An arm that is not measured within the year is deleted rather than left in
  the registry looking endorsed.

Ordering, unchanged from the plan: the 1B boundary measurement runs on the
current envelope **before** any arm is compared against it, or the two effects
are confounded. That measurement exists (2026-08-14), so the comparison below
is against a reference that was fixed first.

## Measured on PSG-IPA — n = 5, twelve scorers each

`scripts/sweep_envelope_psgipa.py`, hypnogram of scorer 1 for every arm so
numerator and denominator are identical, precision/recall/F1 per recording =
median over the twelve scorers, matcher in legacy mode (IoU 0.20, type-blind,
greedy), `PSGSCORING_AROUSAL_DERIVATION=single`. `aasm_v3_rec` ran in the same
job as the anchor — PSG-IPA AHIs are harness-sensitive, so a number from
another run is not a comparison. The anchor reproduces the published figures
exactly (bias +1.69/h, MAE 1.76/h), which is what makes the rest readable.

| arm | prec | recall | F1 | bias | MAE | in range | severity | events |
|---|---|---|---|---|---|---|---|---|
| `aasm_v3_rec` (anchor) | 0.430 | 0.524 | 0.462 | +1.69 | 1.76 | 3/5 | 4/5 | 521 |
| `aasm_v3_env_chunked` | 0.430 | 0.524 | 0.462 | +1.69 | 1.76 | 3/5 | 4/5 | 521 |
| `aasm_v3_env_rectify` | 0.488 | 0.509 | **0.487** | **+0.01** | 1.72 | 4/5 | 4/5 | 470 |
| `aasm_v3_env_breath` | 0.372 | 0.506 | 0.414 | +3.19 | 4.11 | 3/5 | 3/5 | 567 |
| `aasm_v3_env_decimated` | 0.432 | 0.527 | 0.463 | +1.71 | 1.78 | 3/5 | 4/5 | 522 |

Boundary offsets from `scripts/measure_boundary_offsets.py` on the same five
recordings, against the same human-versus-human reference (median onset −0.01 s,
mean |onset| 2.42 s, mean |offset| 2.96 s):

| arm | apnea \|onset\| | hypopnea \|onset\| | pct vs humans | lost to IoU |
|---|---|---|---|---|
| `aasm_v3_rec` | 1.54 | 5.75 | 66.2 | 63 |
| `aasm_v3_env_chunked` | 1.54 | 5.75 | 66.2 | 63 |
| `aasm_v3_env_rectify` | 1.42 | 5.10 | 58.7 | 56 |
| `aasm_v3_env_breath` | 2.68 | 8.05 | 83.1 | 205 |
| `aasm_v3_env_decimated` | 1.54 | 5.74 | 66.0 | 63 |

**`hilbert_chunked` meets its promotion criterion on this cohort.** Identical
AHI on all five recordings, identical event count, F1 equal to four decimals
per recording, and every boundary statistic equal to two decimals. The residual
is visible only at the pair level: **116 of 8350 matched boundaries move, and
every one of them by exactly one 0.1 s reporting step** — 71 on SN3, which
carries 326 of the 521 events. That is the ~1e-4 envelope difference arriving
where it was expected to, and it is smaller than the annotation resolution.

The criterion is met on PSG-IPA, not met anywhere else yet: n = 5, and the
paper's severity figures rest on MESA. **Not promoted.** MESA n = 150 is the
cohort that would settle it.

**`rectify_lowpass` scores better on nearly every axis and stays off.** Bias
+1.69 → +0.01, precision +0.058, F1 +0.025, one more recording inside the
scorer range, tighter hypopnea onsets, 51 fewer events. This is exactly the
result the decision rule was written in advance to survive: it is a method
change, n is 5, and a bias that lands on zero across five recordings is a
finding to test on a large cohort, not a reason to switch. Worth measuring on
MESA n = 150; not worth switching on.

**`breath_amplitude` fails, in the way its docstring predicted.** Bias +3.19,
MAE 4.11, F1 −0.048, and on SN1 an AHI of 18.00 against a scorer median of 5.96
(range 4.66–6.56). The mechanism shows in the boundary table: events lost to the
IoU threshold go 63 → 205, so a third of the extra events overlap a human event
but are delimited differently, and the absolute onset error moves from the 66th
to the 83rd percentile of the human-versus-human distribution. Missed breaths at
low amplitude — during events — are where this comes from.

**`envelope_fs=10` is within noise but not free**: one extra event on SN5,
ΔF1 +0.001, Δbias +0.02.

Raw output: `docs/enveloppe_psgipa_20260816.json`,
`docs/boundary_offsets_envelope_20260816_summary.json`.

## Measured on MESA — n = 150, held out, paired per recording

`scripts/validate_mesa.py`, seed 20260801 — the same cohort as the 2026-08-14
remeasurement — with `aasm_v3_rec` running as the paired anchor in the same
job. The anchor reproduces that remeasurement to the digit (F1 0.438, bias
−5.30, MAE 10.11 against `aasm15`), which is what makes the arms readable.
Reference `aasm15` is the primary: it is literally Rule 1A, the rule all five
arms implement.

| arm | F1 med | prec | rec | bias | MAE | severity | paired ΔF1 | p |
|---|---|---|---|---|---|---|---|---|
| `aasm_v3_rec` (anchor) | 0.438 | 0.517 | 0.408 | −5.30 | 10.11 | 87/150 | — | — |
| `aasm_v3_env_chunked` | 0.436 | 0.515 | 0.408 | −5.29 | 10.12 | 87/150 | +0.0000 | 0.70 |
| `aasm_v3_env_rectify` | 0.416 | 0.527 | 0.417 | −5.67 | 10.30 | 84/150 | −0.0015 | 0.10 |
| `aasm_v3_env_breath` | 0.413 | 0.487 | 0.392 | −5.78 | 10.51 | 79/150 | −0.0206 | **2.4·10⁻⁶** |
| `aasm_v3_env_decimated` | 0.438 | 0.519 | 0.408 | −5.30 | 10.11 | 88/150 | +0.0000 | 0.91 |

The `oahi3` and `oahi4` references tell the same story and are in the log.

**`hilbert_chunked` meets its promotion criterion on the second cohort too.**
Bias −5.29 against −5.30, mean F1 identical to three decimals, and the severity
confusion matrix identical line for line — all ten transition counts. Paired,
it is **exactly equal on 129 of 150 recordings**; of the 21 that move, 8 improve
and 13 worsen, p = 0.70. On PSG-IPA the residual was 116 of 8350 boundaries
moving by one 0.1 s step; here it is 21 of 150 recordings moving in the third
decimal. Same size of effect, arriving in the same place.

That is the criterion satisfied on both cohorts, so the arm is now a legitimate
candidate — but it is still **not promoted here**, because promotion is a
decision about the published numbers rather than about the code: the MESA F1
median would move 0.438 → 0.436. The cost side is the reason to consider it
anyway: 592 MB → 116 MB of peak transform memory, and 33.7 s → 0.8 s.

**`rectify_lowpass` did not replicate, and that is the whole point of the
pre-registered rule.** On PSG-IPA it looked like the best arm on nearly every
axis: bias +1.69 → +0.01, F1 +0.025, precision +0.058. On MESA the sign flips —
bias −5.30 → −5.67, F1 median −0.0015, 61 recordings better against 79 worse,
p = 0.10. Precision does rise (0.517 → 0.527) and so does recall (0.408 →
0.417), so this is a wash rather than a loss; what it is not is the improvement
five recordings suggested. Had the rule been written after seeing PSG-IPA, this
would have shipped.

**`breath_amplitude` is rejected on two independent cohorts.** MESA paired
ΔF1 −0.0206, worse on 96 of 150 recordings, p = 2.4·10⁻⁶, with severity
agreement dropping 87 → 79. PSG-IPA showed the mechanism: events lost to the
IoU threshold went 63 → 205, i.e. the extra events overlap a human event but
are delimited differently. Missed breaths at low amplitude — during events.

**`envelope_fs=10` is free on MESA**: identical bias, MAE and mean F1, equal on
111 of 150 recordings, p = 0.91, and one recording better on severity. Its one
extra event on PSG-IPA SN5 was noise, not a trend.

Raw output: `docs/enveloppe_mesa_n150_20260816.json` (per recording, including
the event lists, so a reference change can be rematched offline without
rerunning the pipeline).

### Provenance, and one thing that had to change to get the run to finish

Both output files record `psgscoring 0.18.0`, because that is what
`__version__` still said while this release was being measured — the code under
test is the tree that became 0.19.0, not the published 0.18.0. Read those two
JSON files as "the 0.19.0 candidate"; the 0.18.0 on PyPI has no envelope axis
and cannot produce those profile names at all, which is what makes the
distinction harmless.

Arousal derivation ran at the profile default (`multi`), which is the convention
of the MESA runs; the PSG-IPA run above used `single`, which is the convention
there. Both are recorded in their own output.

This run was pinned to one BLAS/OpenMP thread per worker and capped at six
cores, which the previous MESA runs were not. The machine hard-froze twice
while this was being measured, at 12 and at 10 workers, both times 20–30
minutes in. It was not memory — 57.8 GiB in use with 62.1 GiB free at the
second freeze — but heat: `sensors` reports `high = 74 °C, crit = 84 °C` for
this CPU and the cores were at 83 °C. Sustained all-core FFT work saturates the
cooling on this chassis after tens of minutes, which is why short runs never
showed it. Capped, the same run held a 63.3 °C average with a single 78 °C
sample out of 2670. `scripts/thermal_guard.sh` records this and stops the job
before the machine does.

The cap does not affect the comparison: every arm and the anchor ran inside the
same job under the same conditions.

`breath_amplitude` implements an approach described for CAISR's respiratory
module; see the row in `docs/third_party_comparison.md` and the docstring for
the clean-room provenance.

---

# v0.18.0 — 2026-08-15 — overview

**No profile changes its output.** All fifteen profiles score identically to
0.17.0; golden is 9/9 unchanged and the PSG-IPA figures reproduce to the
decimal (bias +1.69/h, MAE 1.76/h, r 0.997, weighted κ 0.839). This release
adds capability behind switches that are off, and records six measurements —
four of which argued *against* the change they were testing.

| what | field | default | measured outcome |
|---|---|---|---|
| Coherence-based thermistor gate | `thermistor_gate="breath_coherence"` | off (`envelope_agreement`) | a real repair of a real defect, but **costs 2.95/h of AHI bias on MESA**; default reverted |
| Long-event splitting | `split_events_longer_than_s` | `None` | no hypopnoea candidates; overlaps an existing splitter |
| Low-baseline desaturation relaxation | `desat_low_baseline_relaxation` | `False` | fires on 1.8% of events; a deviation from Rule 1A, not a repair |
| Breath-granular event boundaries | `event_boundaries="breath"` | off (`envelope`) | nearest-edge snapping does not remove the 2–5 s onset offset |
| Desaturation re-use limit | `max_events_per_desaturation` | `None` | removes 8 events of 4303 |
| Central/obstructive subtyping, remeasured | — | — | κ = 0.114; 230 of 235 obstructive-called-central errors sit on Cheyne-Stokes nights |

Four ideas evaluated from an external system were measured and **none
adopted**; `docs/third_party_comparison.md` carries one row each, including
the rejections. That document is the audit trail for what was borrowed and
what was not.

The switches ship rather than being deleted so the negative results stay
reproducible and a future cohort can overturn them. A reader who wants the
reasoning rather than the summary should read the six sections below, which
are the original measurement notes.

---

# v0.18.0 — 2026-08-15 — the thermistor gate asks an amplitude question about a timing problem

**The defect.** `assess_flow_sensor_agreement` correlates the amplitude
ENVELOPES of nasal pressure and thermistor at 1 Hz and admits the thermistor as
an apnoea sensor above 0.40. Envelope correlation is the wrong quantity. A
thermistor is a thermal sensor whose response saturates and does not track
ventilation linearly; nasal pressure before linearisation scales roughly as the
square of flow. The two therefore have legitimately different amplitude
dynamics even when both track the same breaths faithfully, and a thermistor
with correct timing but compressed dynamic range fails a criterion it should
pass.

The question the gate needs to answer is whether the two sensors observe the
SAME BREATHS — a timing question, not an amplitude one.

**The replacement.** Magnitude-squared coherence between the two channels
across the breathing band (0.10–0.50 Hz), power-weighted. Coherence is
invariant to a constant amplitude ratio between the channels — exactly the
nuisance the envelope criterion is confounded by — while remaining sensitive to
whether the two share a consistent phase relationship at the breathing
frequency. It is scale-free for the same reason the repaired effort gate is.

**DECISION RULE, declared before calibration.** The threshold is placed at the
midpoint of the gap between channel pairs that demonstrably do NOT share
breathing and pairs that demonstrably do. The negative end is constructed, not
selected: the same recording's thermistor time-reversed, and phase-randomised
surrogates preserving the power spectrum. Both retain the amplitude statistics
and destroy the timing correspondence, so they isolate the quantity being
measured.

The threshold is NOT tuned on any outcome — not AHI, not event F1, not
agreement with a reference, not the pass rate. If the two distributions
overlap so that no gap exists, that is reported and no threshold is chosen; the
existing gate then stays and the finding is that coherence does not separate
them either.

## Calibrated

Three kinds of negative, from easy to strict:

| negative | max coherence |
|---|---|
| thermistor time-reversed | 0.003 |
| phase-randomised surrogate | 0.004 |
| **thermistor from another recording** (n = 132 pairs) | **0.008** |
| — gap — | |
| real pairs, n = 25 | 0.026 – 0.771 (median 0.482) |

The first two turned out to be too easy: constructed from the same signal,
they destroy coherence completely. The cross-recording pair is the realistic
case — two sensors that do not belong to the same patient — and that is the
boundary that counts. Midpoint of that gap: $(0.008 + 0.026)/2 = 0.017$.

**The margin is narrow, and we say so.** One of the 25 recordings has a
thermistor that genuinely tracks poorly (0.026), so between "real but weak"
and "unrelated" there is a factor of three. Enough to place a threshold, not
enough to be comfortable.

## What it changes

On the same 25 MESA recordings the envelope criterion admits the thermistor on
11 (44 %); coherence admits 24 (96 %). The envelope criterion was rejecting
sensors that demonstrably track the same breathing — which is what it was
supposed to be testing for.

That the coherence threshold rejects almost nothing is the finding, not a
defect in the calibration. The decision rule forbade tuning on the pass rate,
and following it produced a number that says: on this cohort, the thermistor
nearly always sees the breathing.

## Default ON for the clinical profiles

User decision, 2026-08-14. Eleven profiles move to `breath_coherence`.
`mesa_shhs` and `chicago_1999` stay on `envelope_agreement` — this gate decides
whether apnoeas are scored on the thermistor or on nasal pressure, so it moves
the AHI, and those two reproduce published figures. The two band-power dual
profiles keep their own gate: that criterion asks the single-channel question,
and moving it too would conflate two changes.

## A bug the existing suite caught

The first implementation admitted PURE WHITE NOISE as a thermistor. The
regression came from `test_flow_reference.py`, whose fixture carries a
deliberately dead thermistor: under the new gate `aasm_v3_rec` began scoring
apnoeas on it and the ventilatory burden fell from 58.4 to 0.0.

The cause is a property of the statistic, not of the signal. Magnitude-squared
coherence is biased upward when few averaging windows are available: for K
independent segments the null expectation is about 1/K rather than zero. The
ten-minute fixture yields fifteen segments and a noise floor near 0.04, while
an eight-hour night yields hundreds and lands near 0.006. **The threshold
therefore depended on recording duration** — the same class of defect as the
two gates repaired earlier in this release, where a threshold tracked something
other than what it claimed to measure.

The estimate is now bias-corrected, `(C − 1/K)/(1 − 1/K)`, which makes it
comparable across durations. Noise on the ten-minute fixture drops from 0.037
to 0.012 and is rejected. A regression test pins that.

Two margins are stated rather than smoothed. One of the 25 recordings has a
thermistor that genuinely tracks poorly (0.024), so real-but-weak and unrelated
are separated by a factor of four. And the correction does not remove duration
dependence entirely: at ten minutes, noise still reaches 0.012 against a
threshold of 0.015. On clinical recordings of several hours the margin is
comfortable; on short fragments this number should be read with suspicion.

## Scope

New value `thermistor_gate="breath_coherence"`, now the default for the
clinical profiles.

## AHI impact on MESA: the flip makes agreement WORSE

Measured after the fact, n = 40, paired, reference `aasm15`, two runs differing
only in `--thermistor-gate`.

| profile | gate | F1 | precision | recall | bias | MAE | events |
|---|---|---|---|---|---|---|---|
| `aasm_v3_rec` | envelope | 0.441 | 0.557 | 0.396 | **−5.18** | 8.37 | 4277 |
| | coherence | 0.366 | 0.480 | 0.324 | **−8.13** | 9.24 | 3577 |
| `aasm_v3_breath` | envelope | 0.482 | 0.645 | 0.458 | **−5.33** | 9.04 | 4303 |
| | coherence | 0.470 | 0.630 | 0.420 | **−6.63** | 9.49 | 3978 |

Everything moves the wrong way: 700 fewer events on the cascade, bias from
−5.18 to −8.13, F1 −0.075, MAE up. **18 of 40 recordings changed AHI** (median
|Δ| 4.65/h, max 23.40), so this is not noise from a handful of cases.

The control holds: forcing the old gate reproduces the existing figures exactly
(`breath` bias −5.33, MAE 9.04), so the comparison isolates the gate.

The mechanism is legible. The gate blocks under mono profiles, so where it was
closed the apnoeas were scored on NASAL PRESSURE. Opening it moves them to the
THERMISTOR, which is slower and finds fewer apnoeas. The NSRR reference was
scored by human scorers on the flow channels as they used them.

**What this does not show** is that the envelope criterion was right. It
demonstrably measures the wrong quantity — a thermistor with correct timing but
compressed dynamic range fails it — and that finding stands. The correct
reading is that the old gate did the right thing for the wrong reason: on this
cohort nasal pressure is the better apnoea sensor, and rejecting the thermistor
often happened to be right.

**Recommendation: revert the default** to `envelope_agreement` and keep the
field, the repaired criterion and this measurement. The coherence gate answers
the sensor question correctly; it should be enabled only on a cohort where the
thermistor is demonstrably the better apnoea sensor, which MESA is not.

Measurement: `docs/mesa_gate_{envelope_agreement,breath_coherence}.{json,log}`. This decides on every recording whether apnoeas are
scored on the thermistor or on nasal pressure, so it moves the AHI; `mesa_shhs`
and `chicago_1999` stay pinned regardless.

# v0.18.0 — 2026-08-15 — block 2B measured against the reference: the limit stays None

MESA n=40, paired, `aasm_v3_breath`, reference `aasm15`. Three runs differing
only in `max_events_per_desaturation`.

| limit | F1 | precision | recall | bias | MAE | events |
|---|---|---|---|---|---|---|
| **None** | 0.482 | 0.645 | 0.458 | **−5.33** | 9.04 | 4303 |
| 2 | 0.479 | 0.645 | 0.455 | −5.37 | 9.08 | 4295 |
| 3 | 0.482 | 0.645 | 0.458 | −5.33 | 9.04 | 4303 |

**Limit 3 removes nothing at all** — every measure identical to three decimals.
**Limit 2 removes 8 of 4303 events (0.19 %)** and makes everything marginally
worse: F1 −0.004, bias 0.04 further from zero.

The decision rests on the argument fixed before the measurement, not on these
numbers: the limiter can only REMOVE events, while MESA already under-counts at
a bias of −5.33/h and PSG-IPA falls inside the scorer range on 5 of 5
recordings. There is no shortage of strictness for this knob to fix. The
measurement only confirms it — CAISR's hard limit of 2 costs eight events here
and returns nothing for them.

Consistent with what was already on record: on PSG-IPA limit 2 is a complete
no-op (largest group = 2), and on MESA 6 of 30 recordings had a group of 3 or
more. That translates into eight events out of 4303.

**Default stays `None`.** The field remains available and is proposed for no
profile.

Measurement: `docs/mesa_2b_{none,nonelim2,nonelim3}.{json,log}`.

## Block 2 closed: four borrowed ideas, none adopted

| idea | outcome |
|---|---|
| 2A arousal coupling window 15 → 25 s | not adopted; every widening costs precision while recall stands still |
| 2B desaturation re-use limit | not adopted; limit 2 costs 8 events, limit 3 does nothing |
| 2D split long events | built; turns out to be a different ANCHOR for an existing splitter, and 0 of 9880 hypopnoeas are even candidates |
| 2E 2 % under a low baseline | built; the specified condition was vacuous (466/466), repaired to fire on 1.8 % |

That none of them was switched on is itself the result. CAISR's parameter
values are random-search fits on their own pre-processing; ours are the AASM
thresholds themselves. That they do not transfer to these cohorts strengthens
the traceability argument of §7.4 rather than weakening it.

# v0.18.0 — 2026-08-15 — block 2D measured on the duration distribution: it overlaps an existing splitter

Before any sweep, two things that change what 2D can be.

**psgscoring already splits long events.** `_split_long_region` (v0.8.22) cuts
a region longer than the profile maximum at its point of highest flow
amplitude — the best partial recovery — recursively. The maxima are 90 s for
apnoeas and 60 s for hypopnoeas. So 2D is not a missing capability; it is a
DIFFERENT ANCHOR for a mechanism that exists. Existing: ventilation recovery.
2D: the physiological consequence, a desaturation or an arousal.

**The duration distribution has no natural gap.** MESA n=150, 16 839 events on
`aasm_v3_breath`: median 21.4 s, p99 81.1 s, a smooth decay and then a hard
ceiling at 90 s — the ceiling is the existing splitter, not physiology. The
specification allows moving the threshold to a natural gap if the measurement
shows one. It does not show one, so the threshold stays at CAISR's 60 s and is
documented as inherited rather than derived.

**What is left to split, by family:**

| family | events | above 60 s |
|---|---|---|
| hypopnoea | 9 880 | **0 (0.00 %)** |
| apnoea | 6 959 | 593 (8.52 %) |

Hypopnoeas are already capped at 60 s by the existing splitter, so at threshold
60 s block 2D can only touch apnoeas in the 60–90 s band.

**Expectation, recorded before the sweep** (as the specification requires):
event count rises on CSR nights, AHI rises on that subgroup, and almost nothing
changes elsewhere. Given the family split above, the effect is bounded from the
start: at most 593 of 16 839 events (3.5 %) are even candidates, all of them
apnoeas.


# v0.18.0 — 2026-08-15 — block 3.1 remeasured with the gate open: subtyping is weak, and it is CSR

No code change. MESA n=60 (52 usable), `aasm_v3_rec`, seed 20260801, single
arousal derivation.

On 2026-08-12 this could not be measured: the RIP gate failed 52 of 52
recordings and all 973 matched apnoeas came out `uncertain`. With the repaired
gate: **52 of 52 usable** (50 bilateral, 2 single-channel), 4 still `uncertain`
(0.4 %).

**Detection is unchanged to three decimals** — F1 median 0.222, precision
0.153, recall 0.549, identical to the earlier run. That is the control, not a
coincidence: the gate touches typing, not detection.

## Classification, 973 matched events

| ref \ algo | obstructive | central | mixed | uncertain |
|---|---|---|---|---|
| obstructive | **609** | 235 | 1 | 4 |
| central | 67 | **57** | 0 | 0 |

Accuracy 0.687, **Cohen kappa 0.114**, recall obstructive 0.721, central 0.460.

The accuracy misleads: 849 of 973 events are obstructive, so calling everything
obstructive already scores 0.87. Kappa says what accuracy hides — agreement
barely above chance, and central apnoeas are wrong more often than right.

## Stratified, the error is concentrated

| subset | n | accuracy | kappa | recall obstr. |
|---|---|---|---|---|
| all usable | 52 | 0.687 | 0.114 | 0.721 |
| with Cheyne-Stokes | 38 | 0.652 | 0.091 | 0.681 |
| without Cheyne-Stokes | 14 | **0.916** | **0.311** | **0.951** |

Of the 235 obstructive-called-central errors, **230 fall on CSR nights** and 5
outside them. That is physiologically legible: under Cheyne-Stokes the effort
amplitude itself waxes and wanes, so an obstructive event in the trough of the
cycle looks effort-poor.

This does NOT show the algorithm is wrong. Obstructive-versus-central is hard
for human scorers on CSR nights too, and the NSRR annotation is a single
scoring without a spread. The measurement locates the divergence; it does not
adjudicate it.

## The ECG-effort branch never fired

The specification asks for a stratum of recordings where it fires. Measured: 0
of 52 recordings, 0 events reclassified. The axis does not exist on this cohort
— itself a finding, since a branch that never engages on 52 MESA recordings
contributes nothing there and its effect cannot be measured.

Report: `docs/subtypering_mesa_20260814.md`.

# v0.18.0 — 2026-08-15 — block 1B step 2 measured: nearest-edge snapping does NOT fix the offset

`event_boundaries="breath"` is implemented and stays default off. Measured on
PSG-IPA against the same twelve scorers, `aasm_v3_rec`, single arousal
derivation:

| recording | hypopnoea onset | hypopnoea offset | median F1 | AHI |
|---|---|---|---|---|
| SN1 | −3.30 → **−3.51** | −5.00 → −4.99 | 0.470 → 0.470 | 8.1 → 8.1 |
| SN2 | −5.30 → **−5.75** | +9.60 → +8.50 | 0.317 → 0.333 | 9.3 → 9.3 |
| SN3 | −5.15 → −4.24 | −1.10 → −0.70 | 0.886 → 0.886 | 53.8 → 53.8 |
| SN4 | −3.15 → **−3.66** | +1.65 → +1.85 | 0.286 → 0.286 | 4.3 → 4.3 |
| SN5 | −2.10 → −2.04 | −0.30 → −1.05 | 0.349 → **0.338** | 11.0 → 11.0 |

**The onset offset does not shrink.** It improves on two recordings, worsens on
three, the median F1 moves by at most 0.016 in either direction, and the AHI is
unchanged everywhere.

**Why, and it should have been foreseen.** Nearest-edge snapping is
direction-agnostic: it moves a boundary to whichever breath edge is closest, at
most half a breath (~2 s). The measured lag is 2-5 s and systematic, so the
nearest edge to an early envelope crossing is usually the same early one. To
correct a one-directional lag you have to snap to the first *reduced* breath at
onset and the first *recovered* breath at offset -- the semantic rule, not the
geometric one. That needs a per-breath reduction verdict, which the cascade
detector does not compute. The graded detector does, which is precisely why it
already lands at half the offset.

**Consequence.** The field stays, default `"envelope"`, because the
implementation is correct for what it does and the audit trail
(`classify_detail.envelope_onset_s`) is useful on its own. It is proposed for
no profile. The envelope-lag diagnosis from the 1B measurement stands; this
geometric correction is simply not the fix, and adding a shift constant to
force it would be fitting on five recordings -- explicitly ruled out by the
block 1B specification.

Measurement: `docs/event_boundaries_psgipa_20260814.{json,log}`.

# v0.18.0 — 2026-08-15 — block 1B measurement: event boundaries

No behavioural change. `scripts/measure_boundary_offsets.py` (6 tests) measures
the SIGNED onset and offset difference of every matched algorithm-to-scorer
pair on PSG-IPA, against the human-to-human distribution of the same quantity.
Without that reference "the algorithm is 1.8 s off" cannot be interpreted,
because scorers differ among themselves too.

Convention: d = algorithm - scorer, so negative means the algorithm starts or
ends EARLIER. Run with `PSGSCORING_AROUSAL_DERIVATION=single`, matcher
IoU >= 0.20, type-agnostic.

**Sanity check first.** Human medians are +0.10, -0.05, +0.10, -0.10, -0.11 s
across 26 000 scorer pairs — no systematic offset between humans, as it should
be. The human interquartile range is the noise floor everything below is judged
against.

## Result

| recording | human IQR (onset) | `rec` hypopnoea onset | `breath` hypopnoea onset | apnoea onset |
|---|---|---|---|---|
| SN1 | −0.9 .. +1.0 | **−3.30** | −1.55 | +0.80 |
| SN2 | −1.6 .. +1.3 | **−5.30** | −2.30 | −0.10 |
| SN3 | −1.3 .. +1.8 | **−5.15** | −1.27 | −0.40 |
| SN4 | −2.6 .. +1.8 | **−3.15** | −2.38 | — |
| SN5 | −2.3 .. +1.2 | −2.10 | −2.66 | +0.55 |

**Apnoeas are fine.** Onset medians +0.80, −0.10, −0.40, +0.55 all sit inside
the human IQR; offsets sit inside on three of four. Identical between the two
profiles, as expected — apnoeas come from the same detector.

**Cascade hypopnoeas carry a systematic offset.** `aasm_v3_rec` starts
hypopnoeas 2–5 s earlier than the human scorers, in the same direction on all
five recordings, four of them outside the human IQR. This is the
"systematic offset, fixed direction" case: envelope lag. The envelope crosses
its threshold on the declining flank, while a scorer marks the first clearly
reduced breath.

**The graded detector already lands close.** `aasm_v3_breath` halves the onset
offset and puts its hypopnoea OFFSETS inside the human IQR on all five
recordings (+0.21, +0.55, −0.31, +1.00, +0.52). That is corroboration rather
than a separate finding: a breath-granular detector is exactly the correction
the envelope-lag diagnosis predicts, and it demonstrably helps.

**Reclassifying part of the recall gap.** `n_lost_to_iou` — reference events
that DO have an overlapping algorithm event but fall below the match threshold
— totals 63 for `rec` against 8 for `breath`. Eight times fewer "missed"
events on the graded detector are in fact only differently delimited.

## What follows, and what does not

Step 2 (`event_boundaries="breath"`) is NOT implemented. It moves durations,
therefore counts, therefore the AHI and every coupling window, and the golden
baseline would break by design. It needs a decision first, and on
`aasm_v3_breath` the case is weak because that detector's boundaries are
already near-human.

Bearing on block 2A: the arousal coupling window anchors on the event END.
For `aasm_v3_breath` — the profile the 2A sweep ran on — the hypopnoea offsets
sit inside the human IQR on all five recordings, so that anchor is sound and
the 2A conclusion (keep 15 s) is unaffected.

Measurement: `docs/boundary_offsets_20260814_{summary.json,pairs.csv}`.


# v0.17.0 — 2026-08-13 — de RIP-kwaliteitspoort mat de eenhedendeclaratie

## Het defect

`assess_rip_channel` keurde een effortkanaal af op twee ABSOLUTE drempels:

```python
MAD_FAILED_BELOW    = 0.005
ENERGY_FAILED_BELOW = 0.001
```

EDF-eenheden zijn per kanaal vrij. Wie RIP in mV declareert komt na de
omrekening naar V ~150x onder die drempel binnen met een volstrekt normaal
signaal; wie `n/a` declareert komt er duizenden malen boven uit. De drempel
selecteerde dus op hoe het opnamesysteem zijn eenheid opschrijft.

Gemeten, drie cohorten, drie conventies:

| cohort | eenheid | MAD | ademfractie | poort |
|---|---|---|---|---|
| MESA (n=52) | mV | 0,00003 – 0,00005 | 0,37 – 0,58 | **unreliable**, 0/52 door |
| kliniek `89e63920` | mV | 0,0016 / 0,051 | 0,64 / 0,75 | **single-channel** |
| PSG-IPA `SN1` | n/a | 164 / 233 | 0,83 / 0,91 | bilateral |

MAD spant zeven ordes van grootte; de ademfractie — de werkelijke
signaalkwaliteit — een factor 2,5. De volgorde komt niet eens overeen.

Gevolg op MESA: 52 van 52 opnames `unreliable`, dus 100 % van de apneus komt
uit als `uncertain` en de apneu-subtypering was op dat cohort niet te meten.
Klinisch valt op `89e63920` het thoraxkanaal af met de béste signaalvorm van
alles wat gemeten is, waarna de opname stil naar `single-channel` degradeert —
zonder paradoxale fasedetectie, precies de grootheid voor obstructief/centraal.

Dat dit op PSG-IPA nooit opviel, is geen toeval: dat cohort declareert `n/a`.
Het validatiecohort van de paper is juist het cohort waar de poort niet bijt.

## De reparatie

`rip_shape_metrics()` levert twee schaalvrije grootheden:

- **ademfractie** = vermogen in 0,10–0,50 Hz gedeeld door 0,02–4,0 Hz. Een
  verhouding van twee vermogens uit hetzelfde signaal, dus onafhankelijk van de
  eenheid. Witte ruis geeft ongeveer de bandbreedteverhouding (~0,10).
- **vlakke fractie** = aandeel identieke opeenvolgende monsters. Een
  losgeraakte band geeft een vlakke lijn, en dat is te zien zonder te weten hoe
  groot een normale uitslag is.

Achter `rip_quality_scale_free`, default `False` = bestaand gedrag.

## BESLISREGEL — vooraf vastgelegd, vóór de kalibratie

De faaldrempel op de ademfractie wordt gelegd **midden in het gat** tussen een
aantoonbaar dood kanaal (vlakke lijn en witte ruis, waarvan de verwachte
ademfractie analytisch ~0,10 is) en de waargenomen echte kanalen.

De drempel wordt NIET afgesteld op een uitkomstmaat — niet op AHI-bias, niet op
event-F1, niet op overeenstemming met NSRR. Dat zou de poort op de uitkomst
fitten die hij hoort te bewaken.

Is er geen gat, dan wordt dat gerapporteerd en wordt er geen getal gekozen.

## Gekalibreerd — het gat is breed

| soort | ademfractie |
|---|---|
| vlakke lijn | 0,000 |
| kwantisatieruis | 0,102 |
| witte ruis | 0,103 |
| 50 Hz-net + ruis | 0,102 |
| drift zonder ademhaling | 0,174 |
| — **gat** — | |
| echte kanalen, n=20 over drie cohorten | **0,371 – 0,912** |

Midden in het gat: (0,174 + 0,371) / 2 = 0,2725 → **`BREATH_FRACTION_FAILED_BELOW = 0.27`**.

Het dode uiteinde is niet gefit maar analytisch bekend: witte ruis verdeelt zijn
vermogen gelijkmatig, dus de ademfractie landt op de bandbreedteverhouding
(0,50 − 0,10) / (4,0 − 0,02) = 0,101. Gemeten 0,103. Daar staat een aparte test
op, want juist dat maakt de drempel verdedigbaar zonder naar een uitkomstmaat
te kijken.

`BREATH_FRACTION_WEAK_BELOW = 0.35` ligt net onder het zwakste werkelijk
waargenomen kanaal. `weak` is alleen een waarschuwing — de modus blijft
bilateraal — dus die grens heeft geen gedragsgevolg.

## Wat het doet

`mesa-sleep-1691`, `aasm_v3_rec`:

| | poort uit | poort aan |
|---|---|---|
| `recommended_mode` | `unreliable` | `bilateral` |
| uncertain | 42 | 0 |
| obstructief | 0 | 42 |
| `ahi_total` | 32,2 | **35,9** |
| `ahi_incl_uncertain` | 39,6 | 35,9 |

De twee indices vallen aan de aan-kant samen, zoals hoort wanneer er niets meer
onbepaald is. Cohortbreed (n=20): alle 20 opnames van `unreliable` naar
`bilateral` (1x single-channel), 713 `uncertain`-apneus worden 458 obstructief
/ 247 centraal / 8 gemengd — exact hetzelfde aantal — en `ahi_total` stijgt
gemiddeld +4,75/u. Zie `docs/rip_gate_effect_mesa_20260812.{json,log}`
(`scripts/effect_rip_gate_mesa.py`).

## Tegen de NSRR-referentie

`validate_mesa.py --n 40 --seed 20260801`, referentie `aasm15`, twee runs die
alleen in `--rip-scale-free` verschillen:

| profiel | poort | F1 | precisie | recall | bias | MAE | r | severity |
|---|---|---|---|---|---|---|---|---|
| `aasm_v3_rec` | uit | 0,447 | 0,508 | 0,447 | −9,48 | 10,00 | 0,763 | 20/40 |
| `aasm_v3_rec` | **aan** | 0,442 | 0,557 | 0,396 | **−5,14** | **8,37** | **0,806** | **24/40** |
| `aasm_v3_breath` | uit | 0,482 | 0,645 | 0,458 | −11,93 | 12,98 | 0,723 | 12/40 |
| `aasm_v3_breath` | **aan** | 0,482 | 0,645 | 0,458 | **−5,33** | **9,04** | **0,801** | **18/40** |

Op `aasm_v3_breath` zijn F1, precisie en recall tot op drie decimalen identiek
terwijl de bias halveert. Dat is het mechanisme, niet een toevalligheid: die
detector labelt hypopneus altijd kaal `"hypopnea"`, dus daar verandert de
detectie niet en wordt er alleen opgehouden apneus als `uncertain` uit
`ahi_total` te laten vallen. Zelfde events, andere boekhouding.

Op `aasm_v3_rec` gaat bovendien het stabiele-ademhalingsfilter draaien (zie
`stability_filter_all_hypopnea_subtypes`): precisie omhoog, recall omlaag, F1
vlak. Op beide profielen verbetert élke index-maat.

**Ruim de helft van de gerapporteerde MESA-onderdetectie was dus geen
detectieprobleem.** De drempel 0,27 is niet op deze uitkomst gekozen — hij lag
vast op de signaalvorm voordat deze meting draaide, dus dit is een
onafhankelijke bevestiging en geen fit. n = 40, één seed.

## Beide vlaggen staan default AAN op 13 van de 15 profielen

Gebruikersbesluit 13-08-2026. `rip_quality_scale_free` en
`stability_filter_all_hypopnea_subtypes` hebben nu dataclass-default `True`,
zodat een nieuw profiel de reparatie erft. Expliciet gepind op `False`:

- **`mesa_shhs`** — draagt de reproductie van paper v31/v37.
- **`chicago_1999`** — reproduceert de historische criteria van 1999.

Alle overige profielen gaan mee, inclusief `aasm_v2_rec`, `aasm_v1_rec` en
`cms_medicare`: de RIP-poort is infrastructuur, geen scoringsregel. AASM v1/v2
en de CMS-definitie zeggen niets over hoe je een dode RIP-band herkent.

### De golden was blind voor deze hele klasse fouten

Het omzetten van beide vlaggen op 13 profielen liet **alle zeven bestaande
golden-cases bit-identiek** (89 toevoegingen, 0 verwijderingen in de baseline).
Dat is geen geruststelling maar een gat: elke bestaande case heeft
effortkanalen met MAD ~0,6 en zit dus toevallig in het bereik waar een absolute
amplitudedrempel werkt — precies zoals PSG-IPA, het cohort waarop dit defect
nooit opviel.

Nieuwe case `mv_scale_effort` (`effort_scale=1e-5`, dezelfde signaalvorm in
mV-schaal) sluit dat gat, en laat de bug in zijn zuiverste vorm zien:

| poort | events | `ahi_total` |
|---|---|---|
| uit | 5 | **0,0** |
| aan | 5 | **31,6** |

Vijf apneus gedetecteerd, AHI gerapporteerd als nul — enkel omdat de
effortkanalen in mV gedeclareerd staan.

## Waarom dit een vlag is en geen stille reparatie

Kale `uncertain` valt BUITEN `ahi_total` (wel in `ahi_incl_uncertain`). Een
werkende poort zet op MESA `uncertain`-apneus om in getypeerde apneus, en dus
stijgt `ahi_total`. Daarmee is dit geen typeringswijziging maar een
INDEXwijziging, en breekt `mesa_shhs` byte-identiteit — de reproductie van
paper v31/v37.

`mesa_shhs` en `chicago_1999` blijven daarom gepind op het absolute gedrag.

Bijwerking die apart gemeten hoort: op MESA is de AHI-bias −11 tot −15/u
(onderdetectie). Als een deel van die onderdetectie apneus zijn die in
`uncertain` belandden en daar uit `ahi_total` vielen, dan verbetert de poort de
bias. Dat is een hypothese, geen claim — en ze wordt gemeten NA de kalibratie,
niet ervoor, zodat ze de drempel niet kan sturen.

---

## English translation (v0.17.0)

**The defect.** `assess_rip_channel` rejected an effort channel on two
ABSOLUTE thresholds, `MAD < 0.005` and `breath_energy < 0.001`. EDF units are
per-channel free. A recording that declares RIP in mV arrives ~150x below
those thresholds after conversion to volts, carrying a perfectly normal
signal; one that declares `n/a` arrives thousands of times above them. The
threshold therefore selected on how the acquisition system writes its unit,
not on the sensor.

Measured across three cohorts, three conventions:

| cohort | unit | MAD | breath fraction | gate |
|---|---|---|---|---|
| MESA (n=52) | mV | 0.00003 – 0.00005 | 0.37 – 0.58 | **unreliable**, 0/52 pass |
| clinical `89e63920` | mV | 0.0016 / 0.051 | 0.64 / 0.75 | **single-channel** |
| PSG-IPA `SN1` | n/a | 164 / 233 | 0.83 / 0.91 | bilateral |

MAD spans seven orders of magnitude; the breath fraction — the actual signal
quality — spans a factor of 2.5, and the two do not even rank the channels the
same way. On MESA this made 52 of 52 recordings `unreliable`, so every apnoea
came out as `uncertain` and apnoea subtyping could not be measured at all. On
the clinical recording the thorax channel is rejected despite having the best
waveform of anything measured here, after which the recording degrades
silently to `single-channel` — without paradoxical phase detection, the very
quantity obstructive/central typing rests on.

That this never showed on PSG-IPA is no coincidence: that cohort declares
`n/a`. The paper's validation cohort is precisely the cohort where the gate
does not bite.

**The repair.** `rip_shape_metrics()` returns two scale-free quantities: the
breath fraction (power in 0.10–0.50 Hz over 0.02–4.0 Hz) and the flat
fraction (share of identical consecutive samples). Both are ratios within the
same signal and therefore independent of the declared unit.

**Decision rule, declared before calibration.** The failure threshold is
placed in the middle of the gap between a demonstrably dead channel (flat line
and white noise, whose expected breath fraction is analytically ~0.10) and the
observed real channels. It is NOT tuned on any outcome measure — not AHI bias,
not event F1, not agreement with NSRR. Had there been no gap, that would have
been reported and no number chosen.

Calibration: flat line 0.000; quantisation noise 0.102; white noise 0.103;
50 Hz mains 0.102; drift without breathing 0.174; **gap**; real channels,
n=20 across three cohorts, 0.371 – 0.912. Midpoint (0.174 + 0.371)/2 = 0.2725
→ `BREATH_FRACTION_FAILED_BELOW = 0.27`. That noise lands on the bandwidth
ratio (0.50−0.10)/(4.0−0.02) = 0.101 is separately tested: the dead end of the
scale is known analytically rather than fitted.

**Why this is a flag and not a silent fix.** Bare `uncertain` falls OUTSIDE
`ahi_total` (it is counted in `ahi_incl_uncertain`). A working gate turns
`uncertain` apnoeas into typed apnoeas on MESA and therefore raises the AHI.
This is an INDEX change, not merely a typing change, and it breaks byte
identity for `mesa_shhs` — the reproduction of paper v31/v37. `mesa_shhs` and
`chicago_1999` are pinned to the absolute behaviour.

**Against the NSRR reference** (`validate_mesa.py`, n=40, reference `aasm15`,
two runs differing only in `--rip-scale-free`): `aasm_v3_rec` bias
−9.48 → −5.14, MAE 10.00 → 8.37, r 0.763 → 0.806, severity 20/40 → 24/40;
`aasm_v3_breath` bias −11.93 → −5.33, MAE 12.98 → 9.04, r 0.723 → 0.801,
severity 12/40 → 18/40. On `breath`, F1, precision and recall are identical to
three decimals while the bias halves — the same events, different accounting.
Confirmed at n=150 on 2026-08-14: bias −11.20 → −5.30 (`rec`),
−13.25 → −5.18 (`breath`), −15.02 → −2.34 (`breath_dual`).

**Both flags default ON for 13 of 15 profiles** (user decision, 2026-08-13).
`mesa_shhs` and `chicago_1999` stay pinned. The golden harness was blind to
this entire class of defect: flipping both flags left all seven existing cases
bit-identical, because every fixture has effort channels with MAD ~0.6 and
therefore sits in the range where an absolute threshold happens to work. The
new case `mv_scale_effort` (`effort_scale=1e-5`) closes that gap and shows the
bug in its purest form: five apnoeas detected, `ahi_total` 0.0 with the gate
off against 31.6 with it on.

# v0.16.0 — 2026-08-12 — the square-root linearisation depended on the montage, not on the profile

## The asymmetry

`_setup_hypop_channel` applies the AASM Rule 3 square-root linearisation only
when the hypopnoea channel is a *different* channel from the apnoea channel:

| cohort | channels | shared channel | linearised |
|---|---|---|---|
| PSG-IPA | one flow channel | yes | **no** |
| MESA | `Pres` + `Therm` | no | **yes** |

Without linearisation a true 50 % flow reduction measures as a 75 % amplitude
reduction. Reductions are systematically overstated, more candidates clear the
30 % criterion, and `hypopnea_strictness = 0.50` is calibrated on exactly that
convention. Applied to a linearised cohort the same operating point is
therefore too strict. This is the leading candidate for the opposite bias
directions observed across the two cohorts: **+1.77/h on PSG-IPA against
−11 to −15/h on MESA**.

## Added — `hypopnea_force_linearisation` (default `False`)

Makes the choice a profile decision instead of a montage property. Default is
current behaviour: every shipped profile is byte-identical, golden harness
8/8 unchanged, 686 tests green.

When enabled on a shared channel, the envelope is recomputed with
`is_nasal_pressure=True` **and the precomputed baseline is discarded**. That
second half matters: the precomputed baseline lives on the non-linearised
scale, so reusing it would divide a linearised numerator by a non-linearised
denominator, and the ratio would no longer measure a flow reduction. The run
records which branch executed in `hypopnea_linearised`,
`hypopnea_channel_shared` and `hypopnea_linearisation_forced`.

## Decision rule, declared BEFORE the sweep

Enabling linearisation and re-deriving `hypopnea_strictness` are **one
experiment, not two**. The v0.14.0 entry did only the first half — linearisation
on, operating point unchanged — observed bias +1.77 → −3.15 and MAE 1.84 → 3.15,
and concluded that the twelve corrections are calibrated against non-linearised
behaviour. That is precisely what a smaller measured reduction produces at
unchanged strictness; the conclusion does not follow from the measurement.

Therefore, stated here in advance and not after seeing the results:

> **`hypopnea_strictness` will be re-derived as the point where the AHI bias
> against the PSG-IPA scorer median crosses zero.** Not the F1 maximum — that
> would be fitting on the outcome measure. The sweep runs 0.30–0.60 in steps of
> 0.025. If two points bracket zero, the one with the smaller |bias| is taken;
> if they tie, the lower strictness (more inclusive) is taken, because the
> measured failure mode on MESA is under-detection.

Measurement plan, in this order: (1) PSG-IPA with the field on at unchanged
strictness 0.50, as a control that the field does what it claims; (2) the
PSG-IPA sweep; (3) the MESA hold-out at the new point, against the `aasm15`
reconstruction only — the `oahi` variants encode a different rule and their
error directions are not interpretable here.

## Measured — and the plan does not survive first contact

The asymmetry is real and large, but it does **not** act on the profiles the
paper's headline rests on. PSG-IPA, five recordings, scorer-1 hypnogram,
`PSGSCORING_AROUSAL_DERIVATION=single`, all four cells measured:

| profile | detector | linearisation off → on | strictness 0.30 → 0.60 |
|---|---|---|---|
| `aasm_v3_rec` | rule cascade | **bias +1.77 → −1.43**, MAE 1.84 → 1.43, in-range 3/5 → 5/5, severity 4/5 → 5/5, hypopnoeas 208 → 116 | **no effect at all** (+1.77 both) |
| `aasm_v3_breath` | breath-graded | **no effect at all** (bias −0.29 both) | (effective by construction) |

Apnoea counts are unchanged throughout (316), as expected: linearisation
touches only the hypopnoea channel.

**Why the two knobs are disjoint.** `hypopnea_strictness` is read only inside
`score_hypopneas_breathwise`, i.e. on the graded branch. And that branch never
sees the envelope: `_run_breath_analysis` receives `hypop_flow` — the *raw*
signal — and runs its own `bandpass_flow`, computing breath amplitudes
directly. The linearisation lives in `_setup_hypop_channel`, which builds
`hypop_env` for the envelope cascade.

So the graded detector is non-linearised on **both** cohorts and therefore
internally consistent, while the rule cascade is non-linearised on one and
linearised on the other. The instruction to "enable linearisation and re-derive
strictness as one experiment" cannot be executed as written: on the profile
that owns strictness, linearisation has no effect; on the profile where
linearisation has a large effect, there is no strictness to re-derive.

**Consequence for the cohort asymmetry.** The linearisation asymmetry is *not*
the explanation for the opposite bias directions of `aasm_v3_breath` /
`aasm_v3_prob` (+0.17 on PSG-IPA against −13 to −14 on MESA), because those
profiles never linearise on either cohort. It remains a plausible contributor
for `aasm_v3_rec` and the other cascade profiles, and it is a genuine defect in
its own right: the same profile name preprocesses differently depending on the
montage.

**No default is changed.** Every shipped profile keeps
`hypopnea_force_linearisation = False`, golden 8/8 unchanged, 686 tests green.
Table 1 and Figure 1 of the paper therefore stand as published.

## A second confound, found while measuring

`aasm_v3_breath` gives bias **+0.17** under the default multi-derivation arousal
path and **−0.29** under `PSGSCORING_AROUSAL_DERIVATION=single` — a shift of
0.46/h from the arousal derivation alone, with nothing else changed. Any
reported bias must state which derivation produced it. The paper's Table 1 was
produced under the default (multi); the measurements in this entry under
`single`, as the work instruction requires for reproduction runs.

# v0.15.2 — 2026-08-08 — a rounding regression that a report showed and the tests could not

**Fix — published indices are back to one decimal.**

A clinical report printed `Arousal index (AI) 57.906 /u` next to
`Respiratoire arousal-index 16.8 /u`, and `ODI 3% 24.05 /u` where the same
recording read `24.0 /u` in early August.

Cause: v0.14.7 replaced twelve copies of `max(hours, 0.001)` with the shared
`per_hour()` helper. The helpers it replaced — `_safe()` in `arousal.py` and
`safe_r()` in `utils.py` — both defaulted to **one** decimal. Nine of the new
call sites in `arousal.py` were given an explicit `3`, and two in `spo2.py` a
`2`. The denominator fix was correct; the rounding rode along with it.

An arousal index is not knowable to 0.001/h. Where the boundary of an arousal
lies is a scorer's judgement with a spread of seconds, so three decimals assert
a precision the measurement does not have — in a clinical document that is
misleading, not merely untidy.

Affected: `arousal_index`, `nrem_arousal_index`, `rem_arousal_index` (both the
detection path and the post-LGBM recompute), the `severity` classification
input, `rera_index`, `rdi` in the arousal summary, and `odi_3pct` / `odi_4pct`.
Values change only in the digits after the first decimal.

**Not affected: the AHI family and the paper.** `respiratory.py` and the
golden-covered indices always used the default. Re-running the golden harness
after this change reports **0 changed values, 0 removed, 16 added**.

## Why the existing tests did not catch it

The golden digest rounds to one decimal itself (`_r(x, nd=1)` in
`test_golden_output.py`) before comparing. A change *from* one decimal *to* two
or three is invisible by construction: the digest discards exactly the
difference. And the arousal indices were not in the digest at all — only
`n_flat` and `n_nested` were.

Two guards, because the two failures are different:

- `arousal_index` and `rera_index` added to the golden digest — 16 new fields,
  no existing value touched. This guards the **value**.
- `tests/test_index_precision.py` — asserts the published indices carry one
  decimal, and that no `per_hour()` call site overrides the rounding at all. A
  deviation is a presentation decision and belongs in review, not as a third
  argument in a line about denominators. This guards the **presentation**.

# v0.15.1 — 2026-08-08 — a stage index needs enough of that stage, and an override should say so

## Added — the REM-AHI now says how much REM it rests on

At 22.5 minutes of REM a single event is already 2.7/h. That number is
mathematically correct and clinically unusable: it reads as a measurement while
being the rounding of a handful of events.

This is **not** the same as the denominator bugs fixed earlier this week. There
the index did not exist and was shown anyway; here it exists but cannot be
trusted. That difference decides the response: qualify rather than omit, so the
reader sees the number *and* what it rests on.

New in the respiratory summary: `rem_min`, `nrem_min`, `ahi_rem_reliable` and
`ahi_rem_caveat`. Purely additive — every existing number is unchanged and
golden is byte-identical.

The 30-minute threshold is not newly invented: `_compute_phenotypes` already
required it before the REM-predominant phenotype may be stated. One threshold
for one question, with a test that fails if the two drift apart.

## Added — active environment overrides are reported

`PSGSCORING_BREATH_CAND_MIN_DUR`, `PSGSCORING_BREATH_AROUSAL_LATENCY` and
`PSGSCORING_BREATH_TEMPLATE_DUR` override profile values. They exist to measure
without mutating profiles, but they mean the same profile name can behave
differently on two machines — and the provenance block, which exists to show
the *execution* rather than the choice, said nothing about it.

`meta.env_overrides` now carries whatever is active (empty in the normal case),
and the report prints a provenance row when it is not empty.

621 tests green, golden unchanged.

---

# v0.15.0 — 2026-08-07 — two names and one measure, each promising more than it delivered

## Changed — `aasm_v3_prob` no longer calls itself "fully probabilistic"

It was not. Only the **hypopnea** axis is graded. Apneas come from the same rule
cascade as every other profile, and measurement shows their confidence saturates
at the cap of whichever rule assigned it — on the golden cases, **0.95 for every
obstructive event and 0.90 for every central one**. Within a class the score
discriminates nothing.

Renamed to "graded arousal axis", with the limitation spelled out in the
description. The profile key is unchanged, so no configuration breaks. Grading
the apnea axis is detector work that has not been done; a test fails if an
apnea-detector choice ever appears without the names being revisited.

## Added — `hypoxic_burden_local_baseline` (default off)

The report was that hypoxic burden is *underestimated* on sustained hypoxemia.
Measured, that direction is wrong: a flat baseline of 85 % gives **exactly the
same** burden as 96 % at equal desaturation depth (21.57 both), which is correct
— Azarbarzin's measure is by definition the area under the patient's *own*
baseline.

The real defect is drift. `baseline = max(local, global)` puts the night-wide
95th percentile under every event, so events late in the night are measured
against a baseline from early in the night:

| recording | burden |
|---|---:|
| flat 96 % | 21.57 |
| flat 85 % | 21.57 |
| **drifting 94 % → 82 %** | **41.19** |

Nearly double, with identical events — the COPD and obesity-hypoventilation
picture. With the flag: **21.76**, back in line with the flat cases, while those
themselves do not move.

Default off, because this shifts a published quantity on every recording with
drift. The code had warned about exactly this in a v0.4.4 review, proposing to
gate the override below ~88 %; this flag is that gate, made explicit rather than
hidden in a threshold.

Golden unchanged, 524 tests green.

---

# v0.14.9 — 2026-08-07 — RERA de-duplication on interval overlap

## Fixed — the dedup test compared onsets, not intervals

RERA candidates were excluded as duplicates when their onset lay within 5 s of
an already-scored event. That test misses a candidate starting six seconds later
but falling entirely inside the event, and conversely calls two things the same
when they happen to start close together without touching at all.

Replaced by interval overlap — but not by *any* overlap, which measurement
showed to be too blunt:

| candidate type | overlap with a scored event |
|---|---|
| rejected hypopnea candidates | **0.83 – 1.00** |
| flattening sequences | **0.06 – 0.22** |

The first group are unmistakably the same episode, counted twice. The second are
long flow-limitation sequences clipping the edge of a hypopnea — flow limitation
*beside* that event, not a duplicate of it.

The rule is therefore **"more than half the candidate lies inside a scored
event"**. That threshold sits in the measured gap rather than in a hunch, and a
test asserts it stays between 0.22 and 0.83.

One golden line moves: `rdi: 56.8 → 37.8` on `arousal_autodetect_breath`, from
three rejected candidates at 0.83–1.00 overlap that the old exact-onset test let
through as separate RERAs. Every AHI, every event count and `mesa_shhs` are
unchanged — the published figures do not move.

510 tests green.

---

# v0.14.8 — 2026-08-07 — two indices that described a different recording than the report

## Fixed — positional AHI was computed before the events were final

`analyze_position` runs at step 6 on the event list as it stands there. Step 7b
— the breath-graded detector — then replaces **every hypopnea**. Without a
recompute the AHI-per-position still described the envelope detector while the
rest of the report showed the graded events.

This affects every profile with `hypopnea_detector="breath_graded"`:
`aasm_v3_breath`, `aasm_v3_prob`, `aasm_v3_breath_dual`, `aasm_v3_prob_dual`.
And through `ahi_per_pos` it reached the positional phenotype, so the verdict
*"candidate for positional therapy"* rested on the wrong event set.

The position analysis is now recomputed after the merge. Recomputed rather than
patched: the position distribution itself does not change, only the events
inside it, and `analyze_position` is the one place that couples the two.

## Fixed — "AHI excluding noise" could exceed the AHI

`ahi_excl_noise` counted over **all** events; `ahi_total` counts apneas +
hypopneas and deliberately excludes `uncertain` — an apnea the effort
classifier could not subtype. On a recording with such events the *filtered*
index came out higher than the unfiltered one: "AHI excl. noise 14.2 beside AHI
12.8", which looks impossible and makes a reader doubt both.

The denominator was never the problem — both use the same `total_sleep_h`. It
was the numerator, which now covers the same population, so the difference is
the noise filter and nothing else.

Golden unchanged, 510 tests green.

---

# v0.14.7 — 2026-08-07 — the same floor was in twelve places

## Fixed — `max(hours, 0.001)` survived in eleven more modules

v0.14.6 removed the denominator floor that turned an uncomputable index into
the event count × 1000. It removed it from **one** module. The same line was in
eleven others:

```
arousal.py   7×   pipeline.py  3×   plm.py  1×   spo2.py  1×
```

So on the recording that exposed this, the AHI was fixed while the **arousal
index, PLM index, ODI, RERA index and RDI were all still count × 1000**. The
report looked repaired because the headline number was.

All twelve now go through `psgscoring/indices.py`:

```python
def per_hour(n, hours, ndigits=1):
    if n is None or hours is None: return None
    if float(hours) <= 0:          return None
    return round(float(n) / float(hours), ndigits)
```

The RDI follows: with no RERA index there is no RDI, because AHI + nothing is
not a number.

A test walks every module in the package and fails on any
`max(… / 3600, 0.001)` that reappears. One rule in one place beats twelve
copies that were meant to stay in step and did not.

Golden unchanged, 499 tests green.

---

# v0.14.6 — 2026-08-07 — an index that could not be computed was reported as a number

## Fixed — a floor on the denominator turned "unknown" into count × 1000

A real report carried the headline **REI 81000.0/h → Severe SAS → CPAP therapy**
for 81 hypopneas. Every link in the chain was individually defensible:

1. the recording was a **polygraphy** — no EEG — but the analysis form
   *required* an EEG channel;
2. so the nasal pressure was entered to get past it;
3. YASA staged on that flow signal and produced a hypnogram;
4. the artefact detector looked at the same non-EEG channel and rejected
   **1078 of 1078 epochs** — entirely correctly;
5. no sleep time was left as a denominator;
6. `max(total_sleep_s / 3600, 0.001)` floored it at **3.6 seconds**, so every
   index became the event count × 1000 — and passed through the severity
   classifier untouched.

The floor is gone. `idx()` now returns `None` when the denominator is zero, and
the summary carries `indices_computable`, `index_denominator_h` and
`index_unavailable_reason`, which names which of the three causes it was: no
hypnogram, wake only, or everything masked as artefact.

**Returning 0 would not have been better.** "AHI 0.0" alongside 81 scored events
reads as *no events* — reassuringly wrong, which is clinically worse than
visibly wrong. An index that cannot be computed must be absent, not zero.

The same reasoning reaches the robustness grade: with no indices there is no
sweep width, so the grade is `None` rather than a width of 0 — which would have
produced **grade A ("robust, diagnosis stable")** on a recording where nothing
could be computed at all.

`ahi_rem` follows: no REM sleep now yields `None`, not 0. There is no REM to
express events per hour of.

Correct value for that recording, over recording time: **9.0/h — mild.**

Golden unchanged, 499 tests green. The floor was never exercised by any golden
case, which is exactly why it survived this long.

---

# v0.14.5 — 2026-08-06 — a gate that measured the wrong property

Every existing clinical, dataset and legacy profile is byte-identical: golden
unchanged, 488 tests green, and tests assert that no such profile moves on any
new axis.

## Added — a per-channel thermistor gate

`assess_flow_sensor_agreement` decides, on every recording, whether apneas are
scored on the thermistor or on the nasal pressure. It correlates the two
sensors' **envelopes**. That is not the same question as "does this thermistor
follow respiration", and the difference is not academic.

Six synthetic signals, all breathing at exactly 0.25 Hz — perfect respiratory
agreement by construction — differing only in their slow amplitude modulation:

| difference between the channels | agreement |
|---|---:|
| identical modulation *(what the existing unit test builds)* | 1.000 pass |
| thermistor delayed 1 s (thermal lag) | 1.000 pass |
| modulation shifted 90° | 0.002 **reject** |
| modulation at a different slow frequency | −0.038 **reject** |
| no modulation on the thermistor | 0.094 **reject** |
| modulation in antiphase | −0.985 **reject** |

The measure is decided entirely by amplitude-modulation covariation and is
blind to whether both sensors see the same breathing. Two physically different
transducers do not modulate their amplitude alike. The existing test could not
catch this: it builds both channels from the same `1 + 0.5·sin(2π·0.01·t)`
term, and that term *is* the envelope, so they correlate 1.000 by construction.

Measured on **9 distinct Somnomedics montages**: the gate rejects 8. Three of
those have a thermistor carrying **98 % of its power in the respiratory band**
and sharing its breathing frequency with the nasal pressure to within 0.002 Hz.

`assess_thermistor_band_power` asks the single-channel question instead: what
fraction of this channel's power falls in the respiratory band, as a median
over ten windows spread across the night. On the same 9 montages:

```
0.982  0.981  0.977  0.970   |   0.441  0.396  0.318  0.036  0.000
```

A gap of 0.53 with nothing in it. `THERMISTOR_BAND_POWER_MIN = 0.70` sits at
its midpoint — maximum margin to both classes — and reads as "at least 70 % of
this channel's power is respiration". Contrast the existing threshold, whose
own comment records that it separates nothing: *"bekend-slecht liep tot +0,225,
bekend-goed begon op +0,226 … bewust conservatief gekozen, niet afgeleid"*, and
that on 25 MESA recordings agreement correlates with dual confirmation at
r = +0.07.

Selected by `PostProcessingRules.thermistor_gate`, **default unchanged**
(`"envelope_agreement"`). Enabled only on `aasm_v3_breath_dual` and
`aasm_v3_prob_dual` — both new, both exploratory, so no existing outcome moves.
Without it those two are identical to their single-sensor parent on 8 of 9
montages: expensive no-ops.

⚠️ Still unmeasured: whether either gate produces AHIs closer to human scoring.
n = 9 is small and the threshold should be re-derived on more recordings.

## Fixed — a flat channel was given a fabricated agreement score

The guard tests `float(np.std(a)) == 0` exactly, but `filtfilt` on a constant
yields numerical noise of order 1e-15, so the standard deviation is not
precisely zero and the guard lets it through. A correlation is then computed
over that noise. On a real recording with an all-constant thermistor this
produced `agreement = 0.026` with the reason *"the thermistor does not follow
respiration like the nasal pressure"* — a fabricated number and a misleading
explanation, both reaching `thermistor_check` and the report.

The old path is left untouched (any change there moves the AHI on every
recording); the new measure uses a relative test and returns a true `0.000`.

---

## Also in this release — the empty square in the profile grid

The profiles varied along two independent axes and the crossing was empty:

| profile | hypopnea detector | apnea sensors |
|---|---|---|
| `aasm_v3_rec` | threshold | one |
| `aasm_v3_breath` | breath-graded | one |
| `aasm_v3_prob` | breath-graded + arousal weight 0.70 | one |
| `aasm_v3_dual` | threshold | two, additive |
| `aasm_v3_fusion` | threshold | two, agreement-weighted |
| **`aasm_v3_breath_dual`** | **breath-graded** | **two, additive** |
| **`aasm_v3_prob_dual`** | **breath-graded + 0.70** | **two, additive** |

Both **`exploratory`**, both **off unless selected**, and both derived from
their parent with `dataclasses.replace()` rather than copied — so a future
change to `aasm_v3_breath` reaches its dual variant automatically. Every
existing profile is byte-identical: golden unchanged, 471 tests green.

## The two axes really are independent — but not for the reason expected

The design note warned that `flow_reference` had to be `"hypopnea"` because
otherwise the breath segmentation would run on the thermistor: a slow, rounded
signal, measuring something other than what `aasm_v3_breath` was validated on.

**That premise is wrong.** `respiratory.py` calls `_run_breath_analysis(hypop_flow
if hypop_flow is not None else flow_data, …)` — breath segmentation always runs
on the hypopnea channel, whatever `flow_reference` says. The field cannot move it.

`flow_reference="hypopnea"` is still correct on both profiles, for a different
reason: **the arousal analysis reads `ref_flow`** (`pipeline.py:703`), and its
arousals are one half of the noisy-OR confirmation inside the graded detector.
Under an additive thermistor the apnea channel points at the thermistor even
when it fails the quality gate — the second detection pass makes that harmless
before the apnea count, but the arousal coupling knows nothing of that pass.
So the path exists; it just runs through the arousals rather than the breaths.

Three further checks, all reading the code rather than reasoning about it:

- **The graded detector never touches apneas.** Step 7b keeps every non-hypopnea
  event from the envelope detector and merges them back untouched
  (`pipeline.py:731`). The second sensor operates on exactly the list the graded
  detector leaves alone.
- **De-duplication is on timestamps, not indices.** `corroborate_apnea_events`
  matches on IoU ≥ 0.20 over `onset_s`/`duration_s`, so the breath time raster
  cannot disturb it.
- **`sensor_agreement` is set before step 7b** and only on apneas, so it behaves
  identically under either hypopnea detector — a future `breath_fusion` is
  therefore mechanically possible.

One genuine coupling does exist and is intentional: the dual-merged apnea list
becomes `exclude_intervals` for the graded detector, so an added apnea can
suppress a hypopnea in the same window. That is the correct direction — one
window is one event — but it means the *hypopnea* count is not monotone in the
sensor axis. The *apnea* count is, and that is what the invariant test asserts.

## What is and is not measured

Measured, in `tests/test_dual_combinations.py`: on a single-flow montage each
child is **event-for-event identical** to its parent, exactly as `rec`, `dual`
and `pressure` coincide on PSG-IPA. All PSG-IPA numbers published for
`aasm_v3_breath` and `aasm_v3_prob` therefore carry over unchanged. On a
two-sensor montage the second sensor adds apneas and removes none.

⚠️ **Not measured: whether the sensor axis improves agreement with human
scoring.** PSG-IPA has one flow channel and no thermistor, so this axis is not
observable there — the same limitation `aasm_v3_fusion` already carries. That
needs MESA or a cohort with two working flow sensors. Until then these are
research instruments, and `aasm_v3_prob_dual` stacks two unvalidated axes at
once, putting it furthest from any measured operating point.

The prior decision gate — does dual-sensor detection differ enough from
single-sensor on our own montages to be worth having — is **still open**. The
existing evidence is indirect: on MESA only 19 % of 1785 apnea detections appear
on both sensors, and on four consecutive AZORG SOMNO recordings the thermistor
contributed **zero** apneas while `Flow Th.` was in the montage.

---

# v0.14.4 — 2026-08-05 — two thresholds hiding inside graded models

Two new profiles, both **`exploratory`** and both **off unless selected**. Every
existing profile is byte-identical: golden unchanged, 451 tests green, and tests
assert that no existing profile moves on any of the new axes.

## Added — `aasm_v3_prob`: the arousal criterion was still a threshold

The breath-graded detector evaluates every AASM criterion on a sliding scale —
except one. Confirmation is a noisy-OR,

```
p_confirm = 1 − (1 − p_desat)(1 − p_arousal)
```

and `p_arousal` **jumped** to `arousal_weight = 0.90` the moment an arousal fell
in the coupling window. So `p_confirm ≥ 0.90` however small the desaturation: a
threshold sitting in the middle of an otherwise continuous model, and a free
pass for any candidate with an arousal nearby.

This was found by measurement, not by inspection. On PSG-IPA SN1
`aasm_v3_breath` marks ten events that **not one of the twelve scorers** marked;
five have a desaturation below 1.2 % while the lowest consensus event sits at
2.16 %. Desaturation separates those two groups with **AUC 0.818**, the event
confidence with only 0.684 — the axis making the error is the one that does not
count, and the probability the whole design rests on separates weakly.

`aasm_v3_prob` is `aasm_v3_breath` with `hypopnea_arousal_weight = 0.70` and
`hypopnea_arousal_latency_grading = True`. An arousal becomes an argument rather
than a proof: without desaturation a candidate now needs `p_flow · p_dur > 0.71`
instead of 0.56, while an arousal *with* partial desaturation still clears the
operating point through the noisy-OR.

Measured on PSG-IPA (n = 5, manual hypnogram, so no staging effect):

| configuration | \|bias\| | F1 med | consensus recall | precision | invented |
|---|---|---|---|---|---|
| `aasm_v3_rec` | 1.84 | 0.343 | 0.588 | 0.577 | 97 |
| `aasm_v3_breath` | **0.29** | 0.434 | 0.500 | 0.722 | 69 |
| w=0.90 + latency | 0.42 | 0.441 | 0.500 | 0.765 | 60 |
| **w=0.70 + latency** | 0.89 | **0.453** | 0.500 | 0.788 | 47 |
| w=0.55 + latency | 1.47 | 0.450 | 0.470 | 0.862 | 37 |
| w=0.40 + latency | 2.01 | 0.441 | 0.439 | 0.885 | 29 |

*"Invented" = events overlapping no human event from any of the twelve scorers.*

Events nobody marked fall monotonically 69 → 26 as the weight drops, which
confirms they came in through this branch. Below 0.70 it starts costing
consensus events, so 0.70 is the lowest weight that is still free. Latency
grading alone is a gain at no cost, independently confirming the v0.13.0
measurement.

Note that AHI bias and event agreement do not peak together: `aasm_v3_breath`
keeps the best bias because its operating point was chosen as the zero-bias
point. Re-deriving `hypopnea_strictness` at weight 0.70 is the open next step.

## Added — `aasm_v3_fusion`: sensor agreement as a weight, not a gate

`assess_flow_sensor_agreement` computes a continuous envelope correlation
between thermistor and nasal pressure — 0.32 to 0.71 on real recordings — and
that number was reduced to `usable` yes/no. Above the line the sensor counts
fully, below it not at all. The same shape of mistake as the arousal axis, one
level up.

`aasm_v3_fusion` is `aasm_v3_dual` with `thermistor_agreement_weighting = True`.
Every apnea carries `sensor_agreement`, and an apnea whose only support is the
thermistor has its confidence scaled by that value — so a detection from a
sensor agreeing at 0.32 enters at a third of its confidence instead of either
fully or not at all. Nothing is rejected; the thermistor stays additive,
because falsifying with a sensor you do not trust is how one real recording lost
83 central apneas.

⚠️ **Unvalidated, and not measurable on PSG-IPA.** That montage has a single
flow channel and no thermistor — which is exactly why `aasm_v3_rec`,
`aasm_v3_dual` and `aasm_v3_pressure` are identical there to the decimal.
Testing this axis needs MESA or a cohort with two flow sensors.

## Added — `hypopnea_desat_width`, and the measurement that says not to touch it

Exposed as a profile field for completeness, default 0.80 = unchanged. Widening
it was the obvious response to the missed events, and it does not work — for a
reason worth recording.

All five missed consensus events on SN1 **were candidates**; none was invisible.
They were rejected on probability: p = 0.245–0.464 against a bar of 0.50, with
desaturations of 2.15–3.15 %. From p = 0.245 at p_desat = 0.257 it follows that
reduction × duration × template ≈ 0.95 — the detector found the flow reduction
and duration entirely convincing and dropped the event on a 2.2 % desaturation,
one that twelve of twelve scorers marked.

But `graded()` is a sigmoid **centred on the threshold**, so a value below 3 %
can never exceed p_desat 0.5 at any width. The ceiling for those five is
p = 0.42–0.48. Measured over the cohort, widening loses more than it gains:

| desat width | F1 med | consensus recall | precision |
|---|---|---|---|
| 0.4 | **0.456** | 0.500 | **0.818** |
| 0.8 (default) | 0.453 | 0.500 | 0.788 |
| 1.2 | 0.438 | 0.455 | 0.803 |
| 2.4 | 0.392 | 0.394 | 0.800 |

Narrowing beats widening: making that axis *more* decisive improves both F1 and
precision. The knob the SN1 analysis actually points at is the sigmoid's centre
— the 3 % threshold itself — and that is a rule change, not a calibration.

# v0.14.3 — 2026-08-04 — the saturation channel was being read as EEG

Golden byte-identical; no scored event moves.

## Fixed — `SpO2` could be assigned to the `eeg` role

`"o2"` is one of the `eeg` patterns and a substring of `"SpO2"` and `"SaO2"`.
On a montage without an EEG channel the role therefore claimed the saturation
trace, and `_pick_eeg()` reads that role directly — the arousal analysis would
have run on the SpO2 curve.

Same class of trap as `"pr"` → `"Pres"` in v0.14.2, and fixed the same way: the
`eeg` role no longer accepts a channel already claimed by another role. Blocked,
`_pick_eeg()` falls back to its own stricter list (EEG/C3/C4/F3/F4/CZ, without
O1/O2) or to nothing — both better than a saturation curve read as EEG.

The exclusions are declared in one place (`_ROLE_MAY_NOT_TAKE` in `utils.py`)
rather than special-cased per role. Deliberately not a general "one channel, one
role" rule: on a single-flow-channel montage, `flow` and `flow_thermistor`
correctly point at the same channel.

# v0.14.2 — 2026-08-04 — the summary now describes the events the report shows

One intended output change, in `oahi` and the apnea-type counts of the
**selectable** profiles (issue #18, below). Everything else stays
**byte-identical**, and no scored event moves anywhere: `ahi_total` and the
event count are unchanged in every case.

Golden re-blessed, and the whole diff is two lines in one case:

```
poor_quality  .resp.oahi_all    6.3 -> 0.0
              .resp.oahi_conf60 6.3 -> 0.0
```

Both obstructive apneas in that case are CSR-reclassified to central, so the
obstructive index is genuinely zero once you count the events the report
displays. The other seven cases are unchanged, `mesa_shhs` and `chicago_1999`
are pinned, and the PSG-IPA reproducibility suite asserts on AHI, which this
cannot move — it was not re-run here because the dataset is not configured on
this machine.

## Changed — `summary_after_reclassification` is ON for selectable profiles (issue #18)

The last `_compute_summary()` runs at step 9; step 11 then reclassifies events
(CSR-driven obstructive→central, mixed decomposition) and replaces the event
list. `n_obstructive`, `n_central`, `n_mixed`, the type indices and `oahi`
therefore describe the state *before* that reclassification, while the event
list, the confidence table and every per-event figure describe the state after.

In the report this shows up as a gap between the `n` column and the confidence
breakdown, exactly equal to `n_csr_reclassified`. It is not cosmetic: `oahi`
moved 32.2 → 28.6 on one real recording, across the severe/moderate boundary.
`ahi_total` is unaffected — the reclassification relabels events, it neither
adds nor drops any.

The new flag recomputes the summary after step 11. It is **on for every profile
a clinician can select** — the clinical family plus the two v3 arms in the
exploratory family, which sit in the same dropdown — and **off for the
reproduction profiles** `mesa_shhs` and `chicago_1999`, which must stay
byte-identical to the published numbers.

The dataclass default stays `False` on purpose: forgetting to switch it on for a
new clinical profile leaves the old behaviour, which is visible and harmless,
whereas forgetting to pin a new dataset profile would silently break NSRR
reproduction. The safe failure mode is the default.

The recompute *merges* rather than replaces, so the RERA/RDI/REM-NREM keys that
steps 9b/9c add survive — the same trap that was fixed in v0.7.4.

Note that the robustness sweep calls `detect_respiratory_events` directly rather
than the pipeline, so the strict/sensitive arms of `profile_comparison` never
read this flag; only a run where such a profile is the primary one is affected.

## Fixed — `PLMl`/`PLMr` were never auto-detected

`leg_l`/`leg_r` carried `"plm l"` and `"plm-l"`, with a separator. Matching is
substring-based, so `"plml"` matched neither and SOMNOmedics leg channels went
undetected; the PLM analysis silently depended on a manual channel choice in the
UI. Added `"plml"`/`"plmr"` — deliberately *not* a bare `"plm"`, which would
match both channels and, since each role takes the first match in EDF order,
assign one channel to both legs. `detect_channels()` now also refuses to return
the same channel for both legs.

## Fixed — the nasal pressure could be used as the heart-rate channel

The `pulse` role's shortest pattern is `"pr"`, a substring of `"Pres"` and
`"Pressure Flow"`. On a montage without its own pulse channel the role claimed
the nasal pressure, after which `analyze_heart_rate` treated a flow waveform as
bpm. `pulse` no longer accepts a channel already taken by a flow role.

## Added — heart-rate plausibility is now explicit

Three recordings reported a minimum heart rate of 20.2 · 32.6 · 20.0 bpm. Two of
those sit exactly on the lower bound of the `[20, 250]` plausibility filter —
the signature of an oximeter briefly letting go, not of bradycardia. The
absolute extremes are as trustworthy as the single worst sample.

`analyze_heart_rate` keeps every existing key and adds `hr_p1`, `hr_p99`,
`hr_implausible_pct`, `hr_source`, `hr_reliable` and `hr_unreliable_reason`. No
silent correction: the numbers stay, the verdict is stated, and the report can
choose what to show. Without a pulse channel the pipeline still falls back to
the raw ECG — a waveform, not bpm, with no R-peak detection on the way — and
that path is now marked unreliable rather than reported as a heart rate.
`hr_data` itself is unchanged, so the arousal analysis reads exactly what it
read before.

## Fixed — a failed thermistor check dropped the channel without a trace

When `assess_flow_sensor_agreement` raised, the exception path removed the
thermistor without setting `flow_thermistor_rejected`, so the report said
"thermistor not in montage" for a channel that was in the EDF and had merely
failed to be assessed. The rejection and its reason are now recorded, exactly as
in the normal rejection path. Metadata only.

# v0.14.1 — 2026-08-03 — two report figures that were reading the wrong thing

Both found by comparing two reports on one real recording — `aasm_v3_rec` on
v0.13.1 against `aasm_v3_dual` on v0.14.0. The headline was stable across both
runs (severe CSAS, mild OSA, same automated conclusion); these are the numbers
underneath it. Every existing profile stays **byte-identical**; the golden
harness confirms it.

## Fixed — "Rule 1B / CMS (≥4% desat)" was not a 4% figure

`_compute_dual_ahi` read the **`strict` arm of the robustness sweep**. But
`aasm_v3_strict` is a *conservative variant of Rule 1A*: it keeps
`desat_or_arousal` with `desat_threshold = 0.03` and differs in the stability
filter (CV 0.45 → 0.30), breath-level detection and nadir window. No ≥4%
criterion was ever applied to the number printed under a "≥4% desat" heading —
in **any** release since the field was added in v0.11.0.

Rule 1B now comes from the final event list: every apnea, plus the hypopneas
whose linked desaturation reaches 4%. Filtering the Rule 1A list is *exact*
rather than approximate — the two rules share the flow-reduction and duration
criteria, and a 4% desaturation is by definition also a 3% one, so every Rule
1B hypopnea is already in the Rule 1A list. What drops out is precisely the
hypopneas that qualified on arousal alone or on a 3–4% desaturation.

Consequences:

- The apnea set matches `ahi_total` (`uncertain` excluded on both sides), so
  **Rule 1B can no longer fall below the apnea index** — it did, reading
  10.3/h on a night with 78 apneas, beside Rule 1A at 33.9/h.
- With no successful SpO₂ analysis the row is **omitted** rather than
  degrading to "apneas only", which looks like a result.
- For a profile that already requires ≥4% (`cms_medicare`, `aasm_v1_rec`) its
  own headline *is* Rule 1B; Rule 1A still comes from the sweep's `standard`
  arm.

## Fixed — five analyses read the apnea channel when they wanted flow

Apnea detection is not the only consumer of a flow signal. The AHI-interval
sweep, baseline anchoring, the arousal/RERA coupling, Cheyne-Stokes detection
and the ventilatory burden all took one — and all took the **apnea** channel.

Under a substitutive profile that is harmless: the apnea channel *is* the
recording's flow. Under `aasm_v3_dual` it is not. That profile deliberately
keeps the thermistor as the nominal apnea channel even when it fails the
quality check, because the second detection pass makes a bad channel unable to
*remove* events. These five got no second pass, so they inherited exactly the
substitutive failure the additive design exists to avoid.

New profile field **`flow_reference`**:

- `"apnea"` — the apnea channel. **Default; current behaviour.**
- `"hypopnea"` — the hypopnea channel: nasal pressure where the montage has
  one, the single available channel otherwise. Set on `aasm_v3_dual`.

`"hypopnea"` is also the AASM-correct answer on its own terms — the manual
assigns quantitative flow assessment to nasal pressure and treats the oronasal
thermistor as qualitative, able to show the absence of flow but not to grade
it. `meta["flow_channels"]["reference_sensor"]` reports which channel was used.

Also fixed alongside it: the shared preprocessing cache (envelope, dynamic
baseline) is built by the primary pass on the apnea channel and was handed to
the sweep unconditionally. Once the sweep reads a different channel that cache
is stale — the sweep gets a fresh one, and only then.

On a synthetic montage whose thermistor carries noise, the ventilatory burden
reads **0.0% before and 59.9% after**, and the sweep's three arms stop
diverging between the two profiles.

## New — profile `aasm_v3_pressure`

The reference correction as a selectable algorithm of its own, so it can be
compared against the others on a real recording instead of only existing inside
`aasm_v3_dual`.

`aasm_v3_rec` in every respect — apneas single-sensor, on the thermistor where
the montage has a usable one — except that the five derived analyses read the
nasal pressure. One variable moved, nothing else.

| profile | apneas | derived analyses |
|---|---|---|
| `aasm_v3_rec` | thermistor¹ | thermistor¹ |
| `aasm_v3_pressure` | thermistor¹ | **nasal pressure** |
| `aasm_v3_dual` | **both, merged** | nasal pressure |

¹ where it passes the quality check; nasal pressure otherwise.

It is therefore **identical to `aasm_v3_rec` on any montage without a usable
thermistor** — which is most clinical montages, and all of the Somnomedics
recordings this was found on. It differs where a thermistor does pass, MESA/NSRR
among them.

# v0.14.0 — 2026-08-03 — dual-sensor apneas as a profile, after v0.13.2 was rolled back

v0.13.2 made the thermistor the apnea sensor wherever one was detected. On a
real recording with human scoring that took apneas from **93 to 0**, AHI from
26.2 to 8.6, and the conclusion from *moderate CSAS* — confirmed by the human
scorer — to *mild SAS*. 100 MESA recordings and 5 PSG-IPA recordings did not
show it; one recording with a human reference did. v0.13.2 was rolled back in
production the same day.

The lesson is narrow and worth stating plainly: **the AASM-specified sensor is
only the right sensor if it carries a usable signal.** On that montage the
thermistor's breathing envelope correlated with nasal pressure at ≈ 0.

## New — profile `aasm_v3_dual`

Apneas are detected on **both** flow sensors and merged, instead of choosing
one. The nasal pressure misses mouth breathing; the thermistor is too slow for
short events. Neither channel can veto the other.

**Every existing profile is byte-identical to v0.13.2** — the golden harness
confirms it — and `aasm_v3_rec` remains the default. This is opt-in.

- `postprocess.corroborate_apnea_events()` merges the two detections into
  `both` / `thermistor_only` / `pressure_only`; on overlap the thermistor
  defines the boundaries. Its default is **keep everything**: a detection
  seen by one sensor only is still an event. Corroboration can be *licensed*
  to discard single-sensor events, but nothing in this release licenses it.
- Measured before choosing that default: across 1785 apnea detections on
  MESA, only **19%** are seen by both sensors. Discarding the rest would
  remove four out of five events.

## New — `signal_quality.assess_flow_sensor_agreement()`

Envelope correlation between the two flow channels, reported as
`meta["flow_channels"]["thermistor_check"]`. It answers "does this thermistor
follow the breathing at all".

It gates the **substitutive** use only — where the thermistor *replaces*
nasal pressure for apneas, a bad channel deletes events, which is what
v0.13.2 did. Under `aasm_v3_dual` the second sensor is *additive* and can only
ever contribute events, so the gate does not block there; it still reports.

Honest limit: `THERMISTOR_AGREEMENT_MIN = 0.40` is **chosen, not derived**.
On MESA the metric does not predict corroboration (r = +0.07; the both-sensor
fraction is 0.13 above and below the threshold alike). It separates
"breathing" from "noise", not "good" from "better".

## Fixed — the apnea channel's baseline leaked into hypopnea scoring

When both roles resolved to the same channel, `respiratory.py` reused the
precomputed baseline for the hypopnea channel by comparing length and sample
rate. Any two channels in one EDF match on both, so the apnea channel's
baseline was reused for a *different* signal. The caller now passes channel
identity explicitly.

## Also

- `meta["dual_sensor_fallback"]` records that dual scoring was requested but
  not performed, so a silently single-sensor run is visible downstream.
- Auto-detected arousals now feed the respiratory rules only where the profile
  opts in (`arousal_limb_wired`); externally supplied arousals are always
  honoured, as before.

## Not fixed

Nasal pressure still is not √-linearised. Applying it makes agreement worse
(bias +1.77 → −3.15, MAE 1.84 → 3.15) because twelve bias corrections are
calibrated against the un-linearised behaviour. Re-tuning them was attempted
and failed. This is a known, documented gap, not an oversight.

# v0.13.2 — 2026-08-02 — the AASM two-sensor rule now actually fires

The dual-sensor machinery has been in place since v0.8: `_resolve_flow_channels()`
assigns **apnea to the oronasal thermistor and hypopnea to nasal pressure**, and
`_setup_hypop_channel()` builds a separate envelope and baseline for the second
channel. It was simply never fed on some montages.

## Fixed — the Somnomedics thermistor was invisible

Somnomedics/SOMNO names the thermistor `Flow Th.`. None of the
`flow_thermistor` patterns matched it — `"th."` is too short for `"therm"` —
so `flow_thermistor` stayed empty and the pipeline silently fell back to
scoring **apneas on nasal pressure**, with the thermistor sitting unused in
the EDF. Patterns `"flow th"` and `"thermal"` added.

Nasal pressure is the more sensitive sensor: it drops readily on partial
obstruction and on mouth breathing. The AASM specifies the thermistor for
apneas precisely to avoid that over-detection, so the silent fallback biases
apnea counts upward.

Detection is per-role and independent, so this affects nothing else:

| montage | nasal pressure | thermistor |
|---|---|---|
| Somnomedics | `Pressure Flow` | **`Flow Th.`** (was none) |
| MESA / NSRR | `Pres` | `Therm` (unchanged) |
| PSG-IPA | — | — (unchanged) |

PSG-IPA has no thermistor, so golden output and paper reproduction are
byte-identical. A test asserts `"flow th"` cannot claim `Pressure Flow` —
that would swap the roles.

## Fixed — `dual_sensor` meant "a hypopnea channel exists", not "two sensors"

`respiratory.py` set the flag to `True` as soon as any hypopnea channel was
present, without comparing it to the apnea channel. Since
`_resolve_flow_channels()` falls back to the *same* channel when the
thermistor is missing, the flag was on almost always. Its only consumer is
YASAFlaskified's report line *"apnea on thermistor, hypopnea on nasal
pressure (AASM)"* — which therefore asserted a methodology that had not been
applied, including on single-channel recordings.

`meta["flow_channels"]["dual_sensor"]` was already computed correctly (both
channels present); the pipeline now makes that the source of truth.

## Note on the fallback

The fallback itself stays: many montages carry a single flow channel, and
scoring on the available sensor beats refusing to score. What changes is that
it is no longer silent — consumers can read
`meta["flow_channels"]` to see which sensor was used for what, and
`dual_sensor` now answers the question it appears to answer.

# v0.13.1 — 2026-08-02 — audit of the breath detector: corrections, no scoring change

Every existing profile is **byte-identical** to v0.13.0, `aasm_v3_breath`
included; the golden harness confirms it. What changes is what the code
*claims*, what each event *carries*, and which knobs are *visible*.

## Fixed — `p_scored` was documented as something it is not

v0.13.0 described `p_scored` as "what fraction of scorers would mark this".
That claim was never tested. It is wrong.

PSG-IPA makes the target directly measurable — 12 scorers per recording, so
the fraction marking any given event is a countable number. Over the 163
events the detector scores:

| | |
|---|---|
| `p_scored` median | 0.693 |
| actual scorer fraction | **0.167** |
| correlation | **r = 0.194** |
| systematic offset | **+0.333** |

The *ordering* holds weakly — band 0.50–0.60 corresponds to an actual
fraction of 0.32, band 0.90+ to 0.58 — but the *level* is over 30 points too
high. An event presented as "★★★ ≥0.85" is marked by 44% of scorers, not 85%.

`p_scored` keeps its name (renaming would break consumers) and is now
documented as what it is: a ranking by rule conformity, not a probability.
Calibration to a real probability is achievable — PSG-IPA supplies the target
per event — but needs a fitted mapping on more than five recordings.

## Fixed — two silent omissions in the event record

- **`min_spo2` was hard-coded to `None`** while `_desat_at()` had already
  computed the nadir. It is now reported.
- **`hypopnea_central` / `hypopnea_mixed` disappeared**, because the breath
  detector does no effort-based subtyping. Step 7b now inherits the label
  from the overlapping envelope event, which `classify_apnea_type()` had
  already classified on the same window using effort, ECG and flattening.
  Recomputing it would require envelopes that exist only inside
  `respiratory.py`. Coverage is visible as `n_subtyped` /
  `n_envelope_subtyped`; where nothing overlaps the event stays `hypopnea`.

## Fixed — one real design fault

`candidate_floor` and `min_duration_s` were used in **both** passes: they
decide which breaths stay out of the baseline *and* which become candidates.
Raising the floor lowers the baseline (less excluded) and raises the gate —
two opposing effects in one knob, which showed up as non-monotonic behaviour
(0.10 gave SN1 +10% but SN4 −14%). Pass A now has its own `exclusion_floor` /
`exclusion_min_duration_s`, defaulting to the candidate values.

## Changed — "strictness is one calibrated axis" was not true

A sensitivity analysis on PSG-IPA SN1 and SN4 refutes the assumption under
which the hand-picked constants were left unexamined. **None is inert:**

| parameter | SN1 | SN4 |
|---|---|---|
| `flow_width` | +6% … −39% | +27% … **−68%** |
| `recovery_margin` | −6% … **+42%** | −27% … **+68%** |
| `dur_width` | +10% … −39% | +14% … −50% |
| `stability_cv` | +3% … −35% | +23% … −36% |
| `use_template=False` | +10% | **+36%** |

There are six axes of comparable influence, of which one — `strictness` — is
calibrated. The module docstring now carries this table instead of the
promise. Eight values that were hard-coded inside the function are now
parameters at exactly their previous values: `sure_depth`, `default_lag_s`,
`arousal_weight`, `template_floor`, `template_center_frac`,
`template_width`, `n_largest`, `min_baseline_breaths`.

## Added — three scoring changes, all off by default

Each alters which events are scored and therefore leaves the calibrated
operating point, so each ships disabled. Measured on PSG-IPA:

| configuration | F1 med | F1 mean | pct | bias | MAE | severity |
|---|---|---|---|---|---|---|
| default | 0.434 | 0.512 | p17 | +0.17 | **0.29** | 4/5 |
| `candidate_min_duration_s=8` | 0.434 | 0.512 | p17 | +0.17 | 0.29 | 4/5 |
| `arousal_latency_grading` | **0.440** | **0.521** | p17 | −0.19 | 0.42 | **5/5** |
| `template_use_duration` | 0.416 | 0.505 | p15 | +0.25 | 0.37 | 4/5 |
| all three | 0.419 | 0.515 | p15 | −0.15 | 0.50 | 4/5 |

- `candidate_min_duration_s` changes **nothing** — identical on every measure
  and every recording. The asymmetry it addresses is real (the flow floor sits
  below the AASM threshold so marginal reductions reach grading; duration had
  a hard 10 s gate *and* a graded penalty around 10 s) but breaths last ~4 s,
  so runs quantise to 8/12/16 s and an 8 s run gets `p_dur ≈ 0.27` and never
  survives `strictness` 0.50.
- `template_use_duration` makes it **worse**. The template did use only
  `depth` of the three things it stored; filling that gap does not help.
- `arousal_latency_grading` is the only gain: four of five recordings
  improve, none worsens, severity 4/5 → 5/5. But MAE moves the wrong way and
  n = 5, so it stays off pending held-out confirmation.

The template now also computes the cluster periodicity the design called for
(`template["cycle_s"]`), as diagnostics only — letting it steer the score
would add a seventh unvalidated axis.

`_breath_env_overrides()` allows measuring these without mutating profiles,
following the `PSGSCORING_BASELINE_MODE` convention:
`PSGSCORING_BREATH_CAND_MIN_DUR`, `_AROUSAL_LATENCY`, `_TEMPLATE_DUR`.

---

# v0.13.0 — 2026-08-01 — breath-graded hypopnea detector (opt-in)

## Read this first if you reproduce published numbers

**`mesa_shhs` output changes in this release, and it is the channel-detection
fix that does it — not the new detector.**

| mesa-sleep-2408 | v0.12.2 | v0.13.0 |
|---|---|---|
| AHI | 30.4 | **22.0** |
| events | 291 | 234 |

Cause: `Pres`, the NSRR/MESA nasal-pressure channel, was claimed by the
`pulse` role, leaving `flow_pressure` empty so hypopneas were scored from the
thermistor. v0.13.0 assigns the sensors correctly (see v0.12.3 below). This
was verified by attribution: running v0.13.0 code with the *old* channel
patterns reproduces v0.12.2 exactly — AHI 30.4, RDI 30.4, 291 events.

Everything else in this release is byte-identical for existing profiles.
**To reproduce previously published MESA/NSRR numbers, pin
`psgscoring==0.12.2`.**

## Added — `aasm_v3_breath`, a breath-graded hypopnea detector

Registered as a **selectable, non-default** profile. `run_pneumo_analysis()`
still defaults to `aasm_v3_rec`, the legacy aliases still resolve to the
historical profiles, and YASAFlaskified — which passes
`scoring_profile="standard"` explicitly — is unaffected until its pin is
changed deliberately. It appears in that application's profile menu
automatically, because the menu enumerates this registry.

Why it is not the default despite winning on every aggregate measure:
PSG-IPA and MESA disagree on the *absolute* AHI level by ~16 points, and
until that is explained the existing clinical output stays in place. See
`docs/interim_conclusie_klinisch_gebruik.md`.

## Fixed — the AASM Rule 1A arousal limb reaches its consumers again

Issue #16: `run_arousal_respiratory_analysis()` returns its events nested,
while every scoring step read a flat key the auto-detection path never
populated. Repairing it restores arousals to YASAFlaskified's EDF+ export and
event API.

**Which profiles *act* on the repaired list is a profile choice with existing
behaviour as the default** (`PostProcessingRules.arousal_limb_wired`, default
False; only `aasm_v3_breath` opts in). Letting the existing profiles react
would change Rule 1B reinstatement, FRI-RERA and the LightGBM features at
once, none of which has been re-validated. Caller-supplied arousals
(`arousal_events=`) were never affected by issue #16 and are always honoured.

`PostProcessingRules.ml_arousal_features` (default False) covers the related
train/serve mismatch: the booster's top features are arousal-based but were
always zero at inference, so it keeps receiving zeros until retrained.

### Held-out confirmation on MESA/NSRR

50 records, seed 20260801, drawn from the 2055 with both an EDF and an NSRR
annotation. **Nothing was re-tuned**: `hypopnea_strictness` stayed at the
0.50 chosen on PSG-IPA. Both profiles ran on the same record with the NSRR
hypnogram, so only respiratory scoring differs. `scripts/validate_mesa.py`.

The reference is reconstructed, not counted — see that script's docstring.
NSRR's `Hypopnea`/`Unsure` labels carry no desaturation requirement; it is
applied afterwards by linking to the separate `SpO2 desaturation` events.
Reconstruction validated against published `oahi35`/`oahi45`: bias +0.11 /
+0.19 AHI, MAE 0.84 / 0.66, **r = 0.998** over 60 records.

| ref | profile | F1 med | F1 mean | prec | recall | bias | r | LoA | severity |
|---|---|---|---|---|---|---|---|---|---|
| oahi4 | `aasm_v3_rec` | 0.379 | 0.361 | 0.332 | 0.484 | −2.24 | 0.731 | −17.3…+12.8 | 29/50 |
| oahi4 | `aasm_v3_breath` | **0.442** | **0.411** | **0.365** | **0.571** | **−0.36** | **0.754** | **−14.8…+14.1** | 25/50 |
| oahi3 | `aasm_v3_rec` | 0.414 | 0.399 | 0.471 | 0.404 | −7.95 | 0.751 | −27.9…+12.0 | 23/50 |
| oahi3 | `aasm_v3_breath` | **0.464** | **0.432** | **0.507** | **0.494** | **−6.07** | **0.784** | **−24.8…+12.7** | 22/50 |

Paired per record: **31 better / 17 worse** on oahi4 (Wilcoxon
**p = 0.0069**) and **31 better / 18 worse** on oahi3 (**p = 0.039**). The
PSG-IPA finding replicates on data that had no hand in choosing the
operating point.

**Superseded in part — read the second round below before using this
table.** The two references above (`oahi35`/`oahi45`) credit no hypopnea that
qualifies on arousal alone, while Rule 1A does. That made every arousal-only
event a false positive and depressed both precision and recall. A third
reference reconstructed from `nsrr_ahi_hp3r_aasm15` — literally the rule
these profiles implement — changes the conclusion about severity.

**The apparent trade-off.** Event-level agreement improves and so do
correlation and limits of agreement, but severity concordance against
MESA's 4% definition falls from 29/50 to 25/50, and the loss is almost
entirely one cell:

| error | `aasm_v3_rec` | `aasm_v3_breath` |
|---|---|---|
| **Normal → Mild** | 7 | **10** |
| Moderate → Mild | 3 | 5 |
| Severe → Moderate | 2 | 5 |
| Mild → Moderate | 5 | 3 |

Higher recall (0.484 → 0.571) tips three more normal recordings over
AHI 5 — clinically the least comfortable direction, a false-positive OSA
call. And the gain is distributed as the mirror image of that risk:

| reference severity | median ΔF1 (oahi4) | better |
|---|---|---|
| Normal (n=16) | −0.002 | 6/16 |
| Mild (n=19) | +0.033 | 12/19 |
| Moderate (n=10) | **+0.096** | **9/10** |
| Severe (n=5) | **+0.153** | 4/5 |

The detector wins where there is disease and is neutral-to-harmful in
normals. MESA is a community cohort with many normal recordings; a sleep-lab
population is enriched for disease, which shifts the balance — but that is an
argument to weigh, not a reason to discount the finding.

### Second MESA round — the severity trade-off was a reference artefact

A second sample of 50 records, seed 20260802, drawn from the 2005 that the
first round did not use (**overlap 0**, asserted by the harness). Three
configurations run on the *same* records so every comparison is paired:
`aasm_v3_rec`, breath at 0.50, breath at 0.55.

The reason for the round was a mistake worth recording. On the strength of
the `Normal → Mild` drift above, strictness was raised to 0.55 — a change
made *after* seeing the round-1 result, and therefore no longer held-out.
This round was meant to confirm it on unseen records. It refuted it.

Against **`aasm15`** (reconstructed from `nsrr_ahi_hp3r_aasm15`: all apneas
plus hypopneas with ≥30% reduction and (≥3% desaturation **or arousal**) —
AASM v3 Rule 1A, r = 0.999 against the published column):

| config | F1 med | F1 mean | prec | recall | bias | MAE | r | severity |
|---|---|---|---|---|---|---|---|---|
| `aasm_v3_rec` | 0.417 | 0.390 | 0.547 | 0.356 | −16.52 | 16.79 | 0.686 | 15/50 |
| **breath @ 0.50** | **0.471** | **0.450** | 0.567 | **0.407** | **−15.78** | **15.96** | 0.838 | **24/50** |
| breath @ 0.55 | 0.441 | 0.431 | **0.574** | 0.378 | −16.93 | 17.03 | **0.841** | 20/50 |

Paired against the previous default: **0.50 improves 36/50 records
(p = 0.0016)**; 0.55 improves 31/50 (p = 0.026).

**0.50 beats 0.55 on F1, recall, bias, MAE and severity — on all three
references.** Severity concordance, the very thing 0.55 was supposed to
protect: 24/50 vs 20/50 (`aasm15`), 28/50 vs 25/50 (`oahi4`), 24/50 vs 21/50
(`oahi3`). Strictness has therefore been returned to **0.50**.

Why the round-1 reading was wrong is visible in the direction of the errors:

```
aasm_v3_rec   Severe→Moderate:10, Mild→Normal:9, Severe→Mild:6, Moderate→Normal:4
breath @0.50  Moderate→Mild:7, Severe→Moderate:7, Severe→Mild:6, Mild→Normal:3
```

Against the rule these profiles actually implement, the problem was never
over-calling — it is substantial **under**-detection (bias −16.5;
`aasm_v3_rec` gets only 15/50 severities right). The breath detector reduces
it: `Mild → Normal` falls from 9 to 3, and severity concordance rises from
15/50 to 24/50. The `Normal → Mild` drift that motivated 0.55 was an artefact
of scoring a Rule 1A profile against a 4% reference.

The general lesson, which cost a wrong parameter change: **when a validation
reference encodes a different rule than the thing being validated, its
error-direction statistics are not interpretable — only the paired
difference is.** The paired result held throughout; the severity reading did
not.

**What is still not established.** Both rounds are MESA. Cross-cohort
transfer is untested — SHHS was considered and set aside on data-quality
grounds — so nothing here shows the result holds on different equipment,
a different scoring era, or a different population. And the absolute level
remains poor: a bias of −16.5 AHI against Rule 1A means both profiles miss a
large share of qualifying events. This work improves the gap; it does not
close it.

## Known issue — blocks enabling the arousal-limb work by default

**The arousal plumbing repair changes `mesa_shhs`, which is a hard
requirement violation, and the cause is the ML re-classifier.**

`mesa_shhs` is the only profile that runs the LightGBM candidate
re-classifier, and `apply_ml_reclassification()` takes the arousal list.
Its highest-gain features are arousal-based (`n_arousals_per_h`,
`n_arousals_within_30s`, `has_arousal_within_5s`). Because of issue #16
those features were **always zero at inference**. Feeding them real values
makes the model reclassify large numbers of rejected candidates:

| mesa-sleep-2408 | main | this branch |
|---|---|---|
| AHI | 30.4 | **54.9** |
| RDI | 30.4 | 84.4 |
| events | 291 | 465 |
| RERAs | 0 | 204 |
| arousals visible | 0 | 372 |

This happens with the arousal limb **disabled** — it is the classifier, not
the limb. It also means the model has a train/serve mismatch that predates
this work: whatever it learned about arousal features, it has never seen a
non-zero one in production. Re-validating or retraining the classifier is a
prerequisite for shipping the plumbing fix, and that is out of scope here.

## Fixed

- **The AASM Rule 1A arousal limb was dead, and so was FRI-based RERA
  detection.** `run_arousal_respiratory_analysis()` returns its events nested
  at `["arousals"]["events"]`, while step 8 read the flat
  `output["arousal"]["events"]` — a key the auto-detection path never
  populated (issue #16). On PSG-IPA SN3: 232 arousals detected, 0 seen.
  `_normalise_arousal_block()` now guarantees the flat key from either
  producer.

  This also repairs two consumers outside scoring: YASAFlaskified's EDF+
  export and event API read the same flat key, so exported EDF+ files
  contained no arousals and the score editor showed none.

  Repairing the plumbing alone already changes **RDI**, because
  `_compute_rera_rdi()` uses the same list — FRI-based RERAs could never
  couple. The golden case shows it: `rdi 0.0 -> 37.9`.

- **`rule1a_arousal_stats`** in the respiratory output: arousals available,
  candidates tested, coupled, qualified, and an explicit `skipped_reason`.
  A limb sitting silently at zero is what let this survive; zero now always
  comes with a reason.

## Added

- **`breath_scoring.py` — a hypopnea detector with the breath as the atom,
  behind the new profile `aasm_v3_breath`** (family `exploratory`, used by
  nothing automatically).

  The existing detector is a signal-processing model: envelope → sliding
  threshold → candidate → validate → classify, with a dozen corrections on
  top. Nearly every correction repairs the same gap with what a scorer
  actually does. This replaces that mismatch rather than patching it
  further, along five shifts:

  1. **The breath is the atom, not the sample.** The AASM speaks of *peak
     signal excursions*. Event boundaries land on breath transitions, and a
     recovery breath breaks the run by itself — so smoothing is gone, and
     with it the merge/split problem that depresses event-F1.
  2. **Two-pass patient calibration.** Pass 1 detects only the
     incontestable events and derives a template — typical depth, typical
     duration, and the patient's **own SpO₂ lag** via cross-correlation
     instead of one fixed 30–45 s window for everybody. Pass 2 judges the
     marginal candidates against that template.
  3. **Graded AASM predicates.** The rule structure stays literally the
     Rule 1A conjunction; what changes is that each threshold gets a
     tolerance instead of being infinitely sharp. A 29% reduction with a 6%
     desaturation should score; 31% with a doubtful 3.0% should not.
  4. **Each event carries `p_scored`** — how well it satisfies the
     conjunction — plus a `criteria` dict with each predicate's
     contribution. The audit trail gets richer, not more opaque.
     *(v0.13.0 shipped this documented as "what fraction of scorers would
     mark this". That was an untested claim and it is wrong; see the v0.13.1
     entry. `p_scored` ranks events, it is not a probability.)*
  5. **Strictness is one axis** instead of three parameter combinations.

  Scope is hypopneas only. Apneas keep the existing detector (F1 0.83–0.93
  on PSG-IPA, with effort-based subtyping); there is no deficit there for
  this to fix.

  **Measured on PSG-IPA (5 recordings, 12 scorers each, legacy matcher).**

  The operating point was chosen with a **rule declared before the sweep**:
  take the strictness where the AHI bias crosses zero, *not* the strictness
  that maximises F1 — the latter would be fitting on the outcome measure.
  That rule lands on 0.50. F1 and percentile are therefore reported as
  non-fitted outcomes.

  | config | F1 median | F1 mean | pct | AHI bias | MAE | severity | hyp |
  |---|---|---|---|---|---|---|---|
  | `aasm_v3_rec` (previous default) | 0.343 | 0.460 | p6 | +1.77 | 1.84 | 4/5 | 208 |
  | breath, strictness 0.35 | 0.447 | 0.522 | p17 | +2.73 | 2.73 | 3/5 | 242 |
  | breath, strictness 0.45 | 0.430 | 0.515 | p17 | +1.13 | 1.13 | 4/5 | 192 |
  | **breath, strictness 0.50** | **0.434** | **0.511** | **p17** | **+0.17** | **0.29** | 4/5 | 163 |
  | breath, strictness 0.55 | 0.426 | 0.510 | p14 | −0.89 | 0.89 | **5/5** | 131 |
  | breath, strictness 0.62 | 0.438 | — | p9 | −1.57 | 1.57 | 5/5 | 110 |
  | breath, strictness 0.70 | 0.396 | 0.495 | p14 | −2.61 | 2.61 | 4/5 | 79 |

  Per recording at strictness 0.50, with the human-human distribution for
  scale (66 pairwise F1s per recording):

  | rec | human median | F1 previous | F1 breath | Δ | pct |
  |---|---|---|---|---|---|
  | SN1 | 0.826 | 0.470 | 0.662 | **+0.192** | p0 → p0 |
  | SN2 | 0.549 | 0.317 | 0.380 | +0.063 | p9 → **p23** |
  | SN3 | 0.948 | 0.886 | 0.897 | +0.011 | p2 → p5 |
  | SN4 | 0.553 | 0.286 | 0.184 | **−0.102** | p17 → p17 |
  | SN5 | 0.556 | 0.343 | 0.434 | +0.091 | p6 → **p18** |

  Better on every aggregate: median F1, mean F1, percentile, bias, MAE;
  severity concordance equal at 4/5. MAE drops from 1.84 to **0.29** AHI
  points.

  The detector diagnostics confirm the mechanism rather than just the
  outcome. The patient-specific SpO₂ lag comes out at 21/12/15/19/17 s —
  plausible and genuinely per-patient, which is the whole point of shift 2 —
  and the template duration is 15–21 s, i.e. actual hypopnea durations.

  **Known limitations.**

  - **SN4 regresses (0.286 → 0.184) and no strictness value fixes it.**
    Of its 24 events with ≥6/12 scorer consensus, **12 never become a
    candidate at all**: at those locations there is no breath-level flow
    reduction of ≥15% sustained over 10 s. Compare SN1, where 33 of 34
    consensus events do produce a candidate. This is a sensitivity ceiling
    in candidate formation, not a threshold that can be turned down. Its
    percentile is unchanged at p17 either way, because SN4's own scorers
    disagree strongly there (pairwise F1 p10 = 0.087, p25 = 0.462) — but
    that is context, not an excuse.
  - **n = 5, and the operating-point rule was applied to the same five
    recordings the result is reported on.** See the MESA held-out result
    below, which was run afterwards with nothing re-tuned.
  - On the recordings where scorers *do* agree, the algorithm remains at or
    below the bottom of their distribution (SN1 p0 against a human median
    of 0.826; SN3 p5 against 0.948).

- **`compute_pre_event_baseline()`** in `signal.py` — the AASM-conforming
  baseline: only breaths in the window *before* the event, breath-amplitude
  based. Stable breathing (CV below threshold) gives the mean amplitude;
  otherwise the mean of the N largest, which is the operationalisation the
  AASM gives when stable breathing cannot be determined. Returns `None`
  rather than a fabricated number when the window holds no usable breathing
  (start of recording, after a gap, or entirely in wake) so the caller can
  fall back deliberately.

- **`rule1a_arousal_enabled` in `PostProcessingRules`** (default **False**)
  and `rule1a_gap_max_breaths` (default 1, the previous hard-coded value).

  The plumbing is repaired, but *enabling* the limb is a behaviour change,
  so it stays off. Measured on PSG-IPA with the limb on:

  | rec | AHI off | AHI on | hypopneas | tested | coupled | qualified |
  |---|---|---|---|---|---|---|
  | SN1 | 8.1 | 9.3 | 32 -> 39 | 74 | 11 | 7 |
  | SN3 | 53.8 | 56.0 | 45 -> 58 | 70 | 20 | 13 |
  | SN5 | 11.4 | 14.8 | 63 -> 87 | 170 | 38 | 24 |

  Coupling is far from universal — 11/74, 20/70, 38/170 — which matches the
  phase-1 finding that only ~17% of rejected candidates have an arousal
  inside the 15 s window. Window and gap are now profile-tunable so phase 4
  can determine them empirically instead of by assumption.

- **`baseline_mode` in `PostProcessingRules`** — `"rolling"` (current) or
  `"pre_event"`. **Every profile keeps `"rolling"`**, including `mesa_shhs`;
  nothing switches until phase 4 justifies it. The rolling baseline stays in
  place for signal quality and the existing visualisations either way.

  Wired into the hypopnea threshold assessment: with `"pre_event"` both
  sides of the ratio come from the breath segmentation (candidate mean
  amplitude vs pre-event baseline), so they measure the same quantity. The
  envelope used by the rolling path is a different scale and is deliberately
  not mixed in. When the baseline is unavailable the event falls back to the
  rolling validation rather than being silently dropped.

  `PSGSCORING_BASELINE_MODE` overrides the profile, so phase 4 can measure
  both settings without mutating profiles (same pattern as
  `PSGSCORING_AROUSAL_DERIVATION`).

  First measurement on PSG-IPA SN1 (reference scorer median AHI 5.96):

  | mode | AHI | events | hypopneas | rejected | local_reduction rejects |
  |---|---|---|---|---|---|
  | rolling | 8.1 | 47 | 32 | 74 | **56** |
  | pre_event | 11.6 | 67 | 52 | 54 | **1** |

  The predicted by-catch is confirmed and it is large: Fix 6
  (`local_reduction`) drops from 56 rejections to 1, i.e. it becomes almost
  entirely redundant once the baseline is measured before the event instead
  of around it. Fix 1 and Fix 6 are not removed here — phase 4 measures what
  they still contribute first.

  AHI rises on this recording, away from the scorer median. That is not by
  itself a verdict: the decision measure for this work is event-level F1
  against human scorers and the percentile within the inter-scorer
  distribution, not AHI bias, precisely because a better bias can come from
  errors that cancel. Phase 4 settles it.

  Why it matters: `compute_dynamic_baseline()` uses a *centred* 5-minute
  window, so it includes the recovery hyperpnoea that follows an event. That
  inflates the baseline and shrinks the measured reduction. Fix 1 and Fix 6
  are patches on precisely that design.



**Rename with aliases — no behaviour change** (golden regression green;
PSG-IPA output byte-identical).

## Changed

- **The arousal qualifier is AASM Rule 1A, not 1B.** The AASM places the
  arousal criterion in Rule 1A (">=30% flow reduction AND (>=3% desaturation
  OR arousal)"); Rule 1B is the >=4%-desaturation variant that explicitly
  *excludes* arousals. The code had it the other way round.

  | was | is |
  |---|---|
  | `reinstate_rule1b_hypopneas()` | `reinstate_rule1a_arousal_hypopneas()` |
  | event `classify_detail.rule = "1B_arousal"` | `"1A_arousal"` (+ `rule_legacy`) |
  | event flag `rule1b` | `rule1a_arousal` |
  | `respiratory.rule1b_reinstated` | `respiratory.rule1a_arousal_reinstated` |

## Deprecated (kept working)

Every old name is retained as an alias and is still emitted in the output.
This is not cosmetic caution — three consumers depend on them:
YASAFlaskified imports `reinstate_rule1b_hypopneas` in `pneumo_analysis.py`
and reads `rule1b_reinstated` in both `generate_pdf_report.py` and
`generate_psg_report.py`, and `psgscoring.ml_classifier` uses the candidate
flag `rule1b` as the trained LightGBM feature `is_rule1b` — dropping it
would silently deprive the model of an input. `tests/test_rule1a_arousal_naming.py`
pins all of it.

Note this rename does not by itself make the arousal limb fire; that is a
separate plumbing defect (issue #16).
# v0.12.3 — 2026-07-29 — NSRR nasal pressure detected as flow_pressure, not pulse

**Channel-detection fix — no scoring-logic change** (golden regression byte-identical;
PSG-IPA output byte-identical, md5 5ddbcf42360d965cd20ce1b8796221da before and after).

## Fixed

- **`Pres` (the NSRR/MESA/SHHS nasal-pressure channel) was claimed by the `pulse` role.**
  Channel matching is case-insensitive substring, first-match-wins per role, so pattern
  *order* is semantics. The `pulse` list contained `"pr"` — a substring of `"pres"` — and
  no `flow_pressure` pattern matched a bare `"Pres"`. Two silent consequences on MESA:
  `flow_pressure` stayed empty, so `_resolve_flow_channels()` ran **both** apnea and
  hypopnea detection on the thermistor (amplitude ~1500× smaller than the nasal pressure);
  and the `pulse` role took the nasal pressure instead of `"HR"`.
  `"pres"` is now in `flow_pressure` (deliberately *after* the specific patterns, so an
  explicit `"Nasal Pressure"` still wins) and `"pr"` moved to the end of `pulse`.
  MESA now resolves `flow_pressure=Pres`, `flow_thermistor=Therm`, `pulse=HR`.

Recordings that already resolved their channels correctly are unaffected — PSG-IPA has
neither a `Pres` nor an `HR` channel, and its full 5-recording output is byte-identical.
On MESA the hypopnea F1 barely moves (median 0.304 → 0.321) even though the hypopnea
sensor switches off a 1500× smaller channel: detection normalises, so amplitude scarcely
matters. The value is correctness of sensor assignment, not a metric gain.

# v0.12.2 — 2026-07-27 — docs: absolute DISCLAIMER link (fix dead link on PyPI)

**Docs-only — no code change** (golden regression byte-identical).

- README: the `DISCLAIMER.md` link is now absolute
  (`https://github.com/bartromb/psgscoring/blob/main/DISCLAIMER.md`). Relative links
  break on the PyPI project page (404); this release re-renders the README on PyPI with
  the working link. No API or behaviour change.

# v0.12.1 — 2026-07-26 — ventilatory burden made breath-based (fixes over-count)

**Output-additive — no AHI/OSAS-grade change** (golden regression byte-identical).

## Fixed

- **Ventilatory burden is now breath-based.** v0.12.0 computed VB as the *time-fraction*
  of the normalized flow envelope below 0.5, which over-counted heavily (the smoothed
  Hilbert envelope dips between breaths even during normal breathing, and the baseline is
  the 95th percentile) — a real severe-OSA recording gave an implausible **82.9 %**.
  VB is now the **proportion of breaths whose peak amplitude is < 50 % of the eupneic
  baseline** (per breath, using `output["respiratory"]["_breaths"]`), matching the AJRCCM
  2023 definition and excluding inter-breath troughs. Signature:
  `compute_ventilatory_burden(flow_norm, sf_flow, breaths, hypno=None, threshold=0.5)`.

# v0.12.0 — 2026-07-26 — VB recalibration + saturation bands + arousal-aetiology fix

**Output-additive — no AHI/OSAS-grade change** (golden regression byte-identical).
Three report-driven fixes found while verifying a real v0.11.0/v0.15.0 report.

## Changed

- **Ventilatory burden recalibrated to the validated metric.** `summary["ventilatory_burden"]`
  is now **the percentage of sleep with airflow < 50% of the eupneic baseline** (proportion
  of "small breaths"), per *Ventilatory Burden*, AJRCCM 2023;208(11):1153 & 1216 — a bounded
  0–100% measure that predicts CV/all-cause mortality (normative ≈ ≤25%). Replaces the earlier
  unbounded %·min/h area integral (which produced implausible values, e.g. ~1074). Computed on
  the normalized flow envelope restricted to sleep. `compute_ventilatory_burden` signature is
  now `(flow_norm, sf_flow, hypno=None, threshold=0.5)`; `VB_NORMATIVE_MAX = 25.0` exported.
- **Arousal-aetiology indices now reconcile with the arousal index.** `respiratory_arousal_index`
  + `spontaneous_arousal_index` are derived by splitting `arousal_index` by aetiology fraction,
  so they **sum to the arousal index exactly** (previously divided the raw counts by a
  differently-computed TST, so resp + spont < AI). `plm_arousal_index` is reported as a subset
  of the spontaneous group.

## Added

- **Time-in-saturation-bands** in the SpO2 summary: `time_95_100_min`/`pct_95_100`,
  `time_90_95_min`/`pct_90_95`, `time_80_90_min`/`pct_80_90`, `time_70_80_min`/`pct_70_80`,
  `time_below_70_min` (the report's band table read these keys, which did not exist → all 0.0).

All output-additive; AHI/OSAS/CSAS grade and arousal index unchanged.

# v0.11.0 — 2026-07-26 — AASM v3 clinical enrichments (dual-AHI, CSR density, arousal aetiology)

**Output-additive — no AHI/OSAS-grade change** (golden regression byte-identical).
Derived from the manual re-read in `docs/aasm/` (AASM Scoring Manual v3, 2023).

## Added

- **Dual AHI (A1)** — `summary["ahi_dual"]`: AASM v3 hypopnea **Rule 1A** (≥30% flow +
  ≥3% desat OR arousal — the recommended standard) and **Rule 1B / CMS** (≥4% desat)
  AHI side by side, with severity per rule. Reuses the existing 3-profile confidence
  pass (`standard`=aasm_v3_rec, `strict`=aasm_v3_strict); no extra detection pass.
- **Cheyne-Stokes density criterion (A2)** — `cheyne_stokes` now also reports the AASM
  G.1(b) criterion: `central_events_per_h`, `monitoring_hours`, `density_criterion_met`
  (≥5 central apneas/hypopneas per hour over ≥2 h), and `criteria_met` (periodicity
  G.1(a) **and** density G.1(b)).
- **Arousal aetiology indices (A3)** — `arousal["summary"]`: `respiratory_arousal_index`,
  `spontaneous_arousal_index`, and `plm_arousal_index` (+ `n_plm_arousals`) per hour of
  sleep (AASM V.A Note 4). Counts existed; now exposed as clinical indices.
- **Hypopnea criterion string (A5)** — `meta["hypopnea_criterion"]`: the exact scoring
  rule in words (AASM v3 VIII.D Note 1 requires the criterion be stated in the report).
- **Hypoventilation scope statement (A6)** — `summary["hypoventilation"]` explicitly
  marks it *not assessed* (no PCO2/capnography channel), rather than silently omitting it.

## Changed

- **Apnea/hypopnea max-duration cap (A4)** — the split cap stays profile-default (90 s /
  60 s → **byte-identical**) but is now overridable per site via
  `PSGSCORING_APNEA_MAX_DUR_S` / `PSGSCORING_HYPOPNEA_MAX_DUR_S` (AASM imposes no maximum
  apnea duration; splitting a genuinely long *central* apnea over-counts). Apneas sitting
  at the cap are flagged in `summary["n_apneas_at_max_dur"]`.

All of the above are output-additive; the AHI, OSAS/CSAS grade and arousal index are
unchanged from v0.10.0.

# v0.10.0 — 2026-07-25 — clinical phenotypes (POSA, REM-predominant) + ventilatory burden

**Output-additive — no AHI/OSAS-grade change** (golden regression byte-identical;
validated on PSG-IPA: SN1 AHI 8.1 unchanged).

## Added

- **Phenotype flags** in the respiratory summary (`summary["phenotypes"]`), derived
  from the already-computed position + REM/NREM indices (`_compute_phenotypes()`):
  - **Positional OSA (Cartwright):** supine AHI ≥ 2× non-supine AHI, with OSA present
    (AHI ≥ 5) and ≥ 30 min sleep in both the supine and non-supine groups. Reports
    supine/non-supine AHI + ratio + positional-therapy candidacy (non-supine AHI < 5).
    Requires a body-position channel.
  - **REM-predominant OSA:** REM-AHI ≥ 2× NREM-AHI, with ≥ 30 min REM.
- **Ventilatory burden** (`summary["ventilatory_burden"]`, %·min/h;
  `compute_ventilatory_burden` in new module `ventilation.py`): total event-associated
  airflow deficit relative to the eupneic baseline — pairs with the hypoxic burden as a
  cardiovascular-risk duo beyond the AHI. Method after Labarca et al. 2023.
  ⚠️ The exact parameterization/scale should be confirmed against Labarca 2023 before
  clinical interpretation (no reference range asserted yet).

Both are output-additive; the AHI and all existing indices are unchanged.

# v0.9.0 — 2026-07-25 — multi-derivation arousal detection is now the DEFAULT

**Behaviour change (clinical profiles only).** Arousal detection now defaults to
**multi-derivation** (central + occipital + frontal, event-level union + EOG-reject)
for all `family="clinical"` profiles (`aasm_v3_rec`/`_strict`/`_sensitive` and their
aliases). `single` is retained as an explicit option.

## Changed

- **Default arousal mode per profile family** (`constants.py`,
  `AROUSAL_DERIVATION_MODE`): **clinical → `multi`**, **dataset → `single`**
  (`mesa_shhs` and any NSRR-reproduction profile stay single-channel — their
  reference was scored on one central derivation, so this keeps MESA/SHHS
  reproduction byte-identical), legacy/exploratory → `multi`.
- Choose explicitly at any time with env `PSGSCORING_AROUSAL_DERIVATION=single|multi`
  (overrides the profile) or the profile field. With < 2 usable EEG derivations,
  `multi` degrades to `single` automatically.

## Impact & reproducibility

- **The AHI is unchanged** by this flip on the validation cohort (arousals
  contribute 0 arousal-only events; the golden cases carry no EEG so they are
  unaffected). The **arousal index rises** (multi is more sensitive: PSG-IPA
  sens 0.38 → 0.47 vs the scorer consensus).
- **For exact single-channel reproduction of the paper's PSG-IPA numbers**, set
  `PSGSCORING_AROUSAL_DERIVATION=single`. MESA reproduction is unaffected
  (`mesa_shhs` is a dataset profile → already single).
- Rationale: clinicians score arousals by scanning the whole montage; multi
  (union + EOG-reject) is the more sensitive, more human-like operating point.
  Note the Fase-3 finding stands — the gain is *generic sensitivity*, not an
  occipital-specific recovery (see v0.8.1 notes) — so this is a deliberate
  sensitivity-first product choice, not an accuracy improvement.

# v0.8.1 — 2026-07-25 — multi-derivation arousal detection (opt-in; default unchanged)

**No default behaviour change — `single` mode is byte-identical to v0.8.0.**

## Added

- **Multi-derivation arousal scoring** (`arousal.detect_arousals_multi` + event-level
  `_union_arousals`; `pipeline._pick_eeg_multi`). Runs the mature single-channel
  detector independently on central (C4-M1) + occipital (O2-M1) + frontal (F4-M1)
  and unions overlapping events, keeping per-channel validation (spindle exclusion,
  K-complex, REM-EMG) intact. Events gain `derivation`/`derivations` provenance.
- Opt-in via env `PSGSCORING_AROUSAL_DERIVATION=multi` (or a future profile field
  `AROUSAL_DERIVATION_MODE`). **Default stays `single`**; with < 2 usable
  derivations it degrades to single automatically.
- **Hard invariant** (unit-tested): multi with one derivation == `detect_arousals`
  byte-for-byte.

### Fase 2 — human-like refinement (also opt-in)

- **Per-channel detection thresholds are now parameters** (`detect_arousals(...,
  ratio_thresh=, abrupt_thresh=)`), replacing module-global mutation — concurrency-safe
  (8 workers + the multi-derivation loop) and enabling per-derivation calibration.
  Defaults unchanged → **byte-identical** (unit-tested), incl. the LGBM hybrid path.
- **`detect_arousals_multi(..., per_channel_thresh=, eog_data=, eog_reject=)`**: each
  derivation can run at its own calibrated threshold, and an **EOG-based reject drops
  occipital-only events that coincide with a large eye movement** (EOG-doorslag) —
  mirroring a scorer cross-referencing the EOG. Cross-channel-confirmed events are
  never touched. All default-off.

## Validation (PSG-IPA, 5 recordings × 12 scorers, consensus ≥6/12)

- **Per-channel sweep vs scorer consensus** — best single-channel F1: C4-M1 0.28,
  O2-M1 0.32, **F4-M1 0.41** (frontal > occipital > central), i.e. the standard
  single central derivation is the *weakest* for arousals. F1 peaks near the current
  defaults; frontal benefits from ratio 2.5.
- **Payoff (single vs multi-default vs multi-tuned+EOG-reject):**
  sens **0.38 → 0.53 → 0.47**, PPV **0.36 → 0.30 → 0.32**, F1 **0.37 / 0.38 / 0.38**.
  The tuning+EOG-reject **cuts ~16% of the naïve-union detections (mostly false
  positives) and recovers PPV while keeping most of the sensitivity gain** — but no
  configuration dominates on F1 (arousal-vs-consensus agreement is fundamentally
  modest, consistent with low inter-scorer reliability).
- **Net:** multi (esp. tuned+EOG-reject) is a defensible, more sensitive, more
  human-like operating point (its value is *sensitivity* — catching arousals the
  single central channel misses — not overall accuracy). The **AHI is unaffected**
  (0 arousal-only events on this cohort). Kept **opt-in**; no default flip. The
  scorer consensus is itself an imperfect reference (low inter-scorer agreement),
  so F1 understates true performance.

### Fase 3 — pipeline-wired + the occipital question settled

- **Multi mode is now fully reachable through `run_pneumo_analysis`** (not just the
  low-level API): set `PSGSCORING_AROUSAL_DERIVATION=multi` (or profile field
  `AROUSAL_DERIVATION_MODE`). In multi mode the pipeline unions the available
  central/occipital/frontal derivations **and applies the EOG-reject by default**
  (picks an EOG channel; disable with `PSGSCORING_AROUSAL_EOG_REJECT=0`). New
  `pipeline._pick_eog`. **Default stays `single` → byte-identical** (re-verified:
  SN1 8.1/32 unchanged).
- **The original occipital hypothesis is NOT supported by the data.** Per-derivation
  recall on scorer-consensus arousals split by where scorers marked them
  (posterior/occipital-involving vs anterior): C4-M1 **0.29 post / 0.23 ant** (no
  posterior blind spot — central is if anything slightly *better* posteriorly),
  O2-M1 **0.31 / 0.31** (occipital is not specifically better at occipital-evident
  arousals), **F4-M1 0.39 / 0.46 (frontal is the strongest single channel)**, multi
  0.50 / 0.55 (a *generic* sensitivity gain across both classes). So multi-derivation
  is a coverage/sensitivity choice, not a fix for a central occipital blind spot.
- **Design decision:** ship multi as a well-engineered, EOG-aware, **opt-in
  high-sensitivity mode**; keep single-central as the reproducible default. No
  default flip is justified by the current evidence (F1 does not improve; the AHI is
  unchanged; occipital adds no specific class of arousals).

# v0.8.0 — 2026-07-25 — arousal & RERA detection moved in-package (byte-identical)

**Structural — no scoring change. AHI / ODI / events / hypoxic burden byte-identical.**
Validated on the real PSG-IPA cohort (5 recordings): AHI, arousal counts and
arousal index unchanged to the digit (SN1 8.1/32 arousals, SN3 53.8/185, …;
0/516 AH-events arousal-only — the AHI is desaturation-driven).

## Added / Changed

- **New module `psgscoring.arousal`** — EEG arousal detection, RERA detection,
  flow-limitation detection and respiratory-arousal coupling now live **inside
  psgscoring**. Ported verbatim from YASAFlaskified `arousal_analysis.py` so the
  library is self-contained; `run_pneumo_analysis` no longer depends on an
  external, optionally-importable module. New public API: `detect_arousals`,
  `detect_reras`, `run_arousal_respiratory_analysis`.
- `pipeline.py` imports the detector in-package (`from .arousal import …`) instead
  of the fragile `from arousal_analysis import …` optional import.
- Added `from __future__ import annotations` to the ported module — fixes a
  Python 3.9 crash (PEP 604 `X | None` unions evaluated at def-time).
- Optional LightGBM arousal re-classifier carried over; model path/env made
  psgscoring-neutral (`PSGSCORING_AROUSAL_LGBM[_MODEL/_THRESHOLD]`, old
  `YASAFLASKIFIED_*` env still honoured). Default off → pure rule-based, identical.
- YASAFlaskified `arousal_analysis.py` becomes a thin re-export shim
  (requires psgscoring ≥ 0.8.0; deploy the pair together).

This lands the groundwork for **multi-derivation arousal scoring** (central +
occipital + frontal), which will be added as an opt-in mode on top.

# v0.7.6 — 2026-07-22 — fix: hypoxic-burden TST denominator excludes invalid SpO2

**Numerics-changing — hypoxic burden only; no AHI/ODI/event change.** Closes #2
(PR #3).

## Fixed

- **Hypoxic-burden TST denominator now excludes invalid SpO2 samples**
  (`spo2.py`, `compute_hypoxic_burden`). The per-event desaturation-area
  numerator already drops NaN / out-of-[50,100] samples, but the TST
  denominator was built from the hypnogram alone (`sleep_mask`), so sensor
  dropouts during sleep inflated the denominator and **deflated** the burden.
  `tst_h` now uses `sleep_mask & ~np.isnan(spo2)`, matching the de Chazal
  `calcHB.m` reference (`HourSleep`). On a recording with ~32 min of in-sleep
  SpO2 < 50 the reference TST shifts 7.20 h → 6.67 h (higher, correct HB).
- Only `hypoxic_burden` changes, and only on recordings with invalid in-sleep
  SpO2; recordings with clean oximetry are byte-identical (`~np.isnan` is all
  True). AHI / ODI / events / all other fields are untouched. Golden 6/6
  unchanged (synthetic cases have no in-sleep dropouts). New unit test
  (`test_spo2_numeric.py`) asserts HB rises by exactly the TST reduction.
- **MESA A/B (2026-07-22):** on the same 16-recording sample, `hypoxic_burden`
  changed on 5 recordings — all **raised** (e.g. 156.18→167.52, 17.06→18.34),
  never lowered — while AHI/events stayed byte-identical, confirming the
  denominator correction behaves as intended on real data.

# v0.7.5 — 2026-07-22 — fix: RERA/RDI dropped on Cheyne-Stokes nights

> Stacks on **v0.7.4** (the output-preserving robustness/test PR); merge that first.

**Numerics-changing — but strictly additive: no AHI, event, or SpO2 number
changes.** On recordings where Cheyne-Stokes respiration is detected, the RERA
index, RDI, and REM/NREM AHI silently vanished from `summary`; they are now
retained.

## Fixed

- **RERA/RDI/REM-NREM AHI no longer wiped on CSR-positive nights**
  (`pipeline.py`). `_compute_rera_rdi` (step 8b) wrote `rera_index` / `rdi` /
  `n_rera` / `rem_ahi` / `nrem_ahi` into the respiratory summary, but the
  Cheyne-Stokes "Fix 3" step then replaced `output["respiratory"]["summary"]`
  wholesale with a fresh `_compute_summary()` — dropping every one of those keys
  whenever `csr_detected` was true. `_compute_rera_rdi` now runs **after** the
  CSR summary recompute, so the keys survive. Non-CSR nights are unaffected
  (the CSR block does not fire, and nothing between the old and new call
  position touches the summary → byte-identical); CSR nights now report RDI et
  al. instead of `None`.

## Validation

- The fix is a pure statement reorder. `_compute_rera_rdi` only ever **reads**
  `ahi_total` and **writes** the RERA-family keys, so it cannot move any AHI /
  OAHI / event / SpO2 value — RDI is derived as `ahi_total + rera_index`, never
  the reverse.
- **Golden harness (6/6):** the 3 CSR-positive synthetic cases show exactly one
  changed field — `resp.rdi: null → value` (= `ahi_total`, no arousals) — with
  `ahi_total`, every event, and all other summary fields byte-identical;
  re-blessed accordingly. The 3 non-CSR cases are unchanged.
- **PSG-IPA reproducibility:** byte-identical (clinical cohort, non-CSR).
- **New regression tests** (`test_rera_csr_ordering.py`, 4 cases) build a
  CSR-positive synthetic recording (periodic apneas) and assert the full RERA
  family — including non-trivial values with arousals (`rera_index > 0`) and REM
  (`rem_ahi` populated) — survives to the final output.
- **MESA empirical A/B — CONFIRMED (2026-07-22).** Ran `scripts/ab_rera_csr.py`
  on a 16-recording MESA sample (9 CSR-positive) with the validated `score_mesa`
  harness (validation-mode tuning, NSRR hypnogram + arousals): 0.7.3 vs 0.7.6.
  Result — **0 invariant fields moved** (`ahi_total` / `ahi_incl_uncertain` /
  `n_events` byte-identical on all 16), and the RERA family restored (None→value)
  on exactly the 9 CSR-positive recordings (45 keys). Confirms the fix is
  strictly additive on real clinical data.

# v0.7.4 — 2026-07-22 — robustness & test coverage (output-preserving)

Code-review follow-up. **No scoring changes** — golden harness + PSG-IPA
reproducibility byte-identical; full suite green (129 passed).

- **Graceful degradation for ancillary steps.** A failure in any single
  ancillary analysis (SpO2, position, heart rate, snore, PLM, arousal) now
  degrades to a `{"success": False, "error": …}` result via a new `_run_step`
  helper instead of aborting the whole `run_pneumo_analysis`, matching the
  pattern the interval/ML/CSR/hypoxic-burden/post-processing steps already used.
- **`apply_ml_reclassification` honours its docstring contract.** The whole
  featurise → predict → sort body is guarded, so a malformed candidate (missing
  `onset_s`), a booster shape/NaN mismatch, or the onset sort now falls back to
  the rule-based result rather than crashing.
- **`ecg_effort.detect_r_peaks` guards low sample rates.** The 5–30 Hz QRS
  bandpass would raise for `sf ≤ 60` (Nyquist ≤ 30); it now returns no peaks,
  which also stops `compute_tecg` crashing on low-rate ECG. Never fires on real
  PSG ECG (128–512 Hz), so output is unchanged.
- **Removed dead recomputation in `detect_respiratory_events`.** The initial
  hypopnea mask (peak + envelope + OR, plus a full breath-amplitude pass) was
  computed and then discarded — only the post-apnea-corrected mask is consumed.
  Deleting it removes redundant work per profile with byte-identical output.
- **New numeric unit tests** (`test_spo2_numeric`, `test_respiratory_core`,
  `test_postprocess_numeric`, `test_crash_safety`) so ODI / T90 / hypoxic
  burden / breath segmentation / dynamic baseline / CII and the crash-safety
  guards are checked on every `pytest tests/` — previously the only numeric
  coverage was the env-gated golden test.
- **Packaging:** ship `py.typed` (PEP 561) so downstream mypy/pyright see the
  inline annotations.
- Housekeeping: `signal_quality_channels.py` gets its own logger name (was
  colliding with `signal_quality.py`), a correct filename docstring, and the
  fictitious "v0.8.30" stamp removed; dropped a redundant inline
  `preprocess_flow` re-import in `pipeline.py`.

# v0.7.3 — 2026-06-09 — documentation / terminology

Docs and terminology only — **no code or scoring changes** (golden harness
byte-identical; full suite green).

- **Dropped the "AASM 2.6" version label throughout** (project description, README,
  DISCLAIMER, docstrings and code comments). The library supports AASM v1 / v2 / v3
  via scoring profiles (default `aasm_v3_rec` = AASM 2023), so pinning the prose to the
  2.6 manual was inaccurate. Text now reads "AASM-compliant" / "AASM" / the specific
  profile name.
- **Refreshed the developer handbook** (`docs/developer_handbook.md`) to the current
  state: v0.7.2 / YASAFlaskified v0.12.4, psgscoring now pip-installed (not bundled),
  the git → PR → CI → GitHub-Release/OIDC → rsync workflow, the v0.7.x profile set +
  3-profile AHI interval + v0.7.2 shared-preprocessing speed-up, and the paper-v37
  validation table. Authors section updated.

# v0.7.2 — 2026-06-07 — performance (shared preprocessing)

**No scoring changes — output is byte-identical.** Speeds up `run_pneumo_analysis`
by ~1.8–2.0× by removing redundant work in the 3-profile AHI confidence interval.

## Performance

- **Preprocessing computed once across the AHI-interval profiles** (`pipeline.py`,
  `respiratory.py`). The confidence interval ran `detect_respiratory_events` 4×
  per recording (primary + strict/standard/sensitive), each redoing the full
  preprocessing: Hilbert envelopes (~43 s), dynamic baseline / rolling percentile
  (~24 s), position-change detection (~10 s), MMSD, effort/SpO₂ baselines, breath
  detection. All of this depends only on the raw signals and on baseline params
  that are identical across the three interval profiles, so it is byte-identical
  across the reruns. A shared `_precomputed` cache now computes it once; only
  per-profile event qualification reruns. Baseline-dependent caches are keyed by
  `(BASELINE_WINDOW_S, BASELINE_PERCENTILE)` so a non-v3 primary stays correct.
- **Position changes computed once** (part of the cached baseline block).
- **Fixed an interval reuse bug:** the primary result was matched against the
  legacy alias (`standard`), so canonical names (`aasm_v3_rec`) never matched and
  the primary was needlessly re-scored a 4th time. Now matched on `_PROFILE_NAME`.

Validated byte-identical (every summary field, AHI interval, and individual
event matches the previous output exactly) against:
- the golden harness (6/6) and the full unit suite (104 passed, 11 skipped);
- the **MESA q7 holdout** — all 92 locally-available recordings, via the
  `score_one_mesa` validation path (arousal injection + artifact epochs +
  the `aasm_v2_rec` profile with the validation-mode tuning);
- the **PSG-IPA clinical cohort** (SN1–SN5, profile `standard` = `aasm_v3_rec`);
- the `cms_medicare` param-keyed cache path (MESA id 301).

Measured speedup on the analysis: MESA id 301 125.8 s → 62.5 s (2.0×),
id 33 90.5 s → 49.7 s (1.8×).

# v0.7.1 — 2026-06-03 — documentation

Docs-only release — **no code or scoring changes** (identical scoring to
v0.7.0). Corrects the README / PyPI project description:

- Quick Start uses the canonical profile name `aasm_v3_rec` (not the
  deprecated `standard` alias) and the correct `results["ahi_interval"]` key.
- Architecture section: drop the removed `pipeline_profiles` module, add
  `ml_classifier`; refresh module/test/line counts (17 submodules, 115 tests).
- PSG-IPA validation figure corrected to the validated mean |ΔAHI| = 1.8/h
  (Pearson r = 0.997).

# v0.7.0 — 2026-06-03 — Tier-1 scoring-accuracy fixes

These fixes correct over-detection on degraded signal and profile-specific
counting. They were **validated to leave both paper cohorts byte-identical**
(PSG-IPA clinical and the MESA q=7 holdout: 0 recordings changed vs v0.6.2)
and to have negligible real-data impact on the MESA q∈[2,4] POOR cohort
(1/94 recordings changed; agreement vs the scorer reference unchanged) — i.e.
they fix genuine edge-case bugs without moving any validation number. The
large effects on synthetic stress cases (a literal flat-line channel; the
`cms_medicare` profile) do not arise on real recordings. Clean-signal output
is unchanged.

## Fixed

- **Dead/flat signal regions no longer scored as apneas**
  (`respiratory.py` `_detect_signal_gaps`). A frozen/dead channel had
  `flow_norm ≈ 0` across the flat span and scored as back-to-back apneas;
  the span itself is now excluded from event detection (not just the
  post-gap recovery ramp). Large effect on POOR-quality / dropout
  recordings — golden `poor_quality`: 14→2 events, AHI 88.4→12.6;
  `flat_dropout`: 5→4, AHI 31.6→25.3.
- **CMS / AASM-v1 profiles no longer reinstate arousal-only hypopneas**
  (`pipeline.py` Rule 1B gated on `DESAT_OR_AROUSAL`). `cms_medicare` and
  `aasm_v1_rec` score hypopneas on desaturation only; arousal-coupled
  reinstatement is now skipped for them — golden `cms_arousal`:
  `rule1b_reinstated` 2→0, AHI 37.9→25.3. No effect on `aasm_v3_*` /
  `mesa_shhs` (`DESAT_OR_AROUSAL=True`).
- **Hypopnea baseline honors the profile window/percentile on the
  mixed-sample-rate / RIPsum-fallback path** (`respiratory.py`
  `_setup_hypop_channel`). Previously reverted to the 300 s / 95th
  defaults instead of e.g. `mesa_shhs`'s 120 s / 85th. Affects `mesa_shhs`
  on mixed-sample-rate / degraded-nasal recordings — needs real-data
  validation (single-sfreq synthetic cases do not exercise it).
- **SpO2 sensor-dropout gaps no longer manufacture desaturations**
  (`spo2.py` `detect_desaturations`). NaN gaps were filled with a constant
  95%, creating a fake plateau at gap edges that registered as a
  desaturation; gaps are now interpolated for smoothing and the dropout
  regions are excluded from detection.
- **Mixed-apnea decomposition is NaN-safe** (`postprocess.py`). A NaN in
  the effort segment made `np.max` → NaN, silently defeating central-portion
  detection; now uses `np.nanmax` with a finite guard. (Type label only;
  no AHI change.)

## Validation status

#1 and #3 are quantified by the golden harness (above). #4 and #6 are
implemented but need real `mesa_shhs` / MESA validation. Before any 0.7.0
release: run the q7 cohort on 0.7.x vs 0.6.2 (golden_snapshot / score_mesa)
and re-run the PSG-IPA clinical validation to confirm the clinical headline
is unchanged.

# v0.6.2 — 2026-06-03

Dual AHI reporting for unsubtyped apneas. No change to event detection or to
any existing field; adds two summary keys.

## Added

- **`summary["ahi_incl_uncertain"]`** — scorer-calibrated AHI that also counts
  apneas the effort-based classifier could not subtype (`type == "uncertain"`,
  typically when the RIP/effort signal is degraded). `ahi_total` continues to
  exclude these (conservative, flag-for-review). On the MESA q=7 holdout the
  inclusive index is essentially unbiased against the NSRR scorer reference
  (bias ≈ −0.3/h), whereas `ahi_total` runs ≈1.5/h lower; both are now
  reported so downstream consumers can choose.
- **`summary["n_uncertain_apnea"]`** — count of detected-but-unsubtyped apneas
  (the events that distinguish the two indices), for transparency / review.

## Notes

- An `uncertain` apnea is still a scored apnea; AHI by definition counts every
  apnea regardless of obstructive/central/mixed subtype. Clinical (non-ML)
  profiles produce no `uncertain` apneas, so `ahi_incl_uncertain == ahi_total`
  there and PSG-IPA reproducibility is unchanged.

# v0.6.1 — 2026-06-03

Robustness and reproducibility patch. Fixes two POOR-quality scoring
crashes, a Python 3.9 import regression, and a signal-quality grading
bug; adds a golden-output regression harness. **Clinical AASM profiles
are unchanged** — PSG-IPA reproducibility (10/10) is intact and the
fixes only recover recordings that previously crashed; they do not
alter the scoring of any recording that already produced a result.

## Fixed

- **Rule 1B reinstatement crash (`KeyError: 'stage'`).** The
  stable-breathing rejection filter stored rejected hypopnea
  candidates without `stage`/`epoch`, so `reinstate_rule1b_hypopneas`
  crashed whenever such a candidate coincided with an arousal — i.e.
  any recording scored with EEG arousal detection (the normal clinical
  path). The Rule 1B call had no `try/except`, so the whole analysis
  aborted.
- **ML re-classification crash (`KeyError: 'type'`).** The `mesa_shhs`
  LightGBM re-classifier promotes pooled candidates into the accepted
  list, but rejected hypopnea candidates carried no `type` key, so a
  promoted one was type-less and crashed `_compute_summary`. Recovered
  ~64% of the MESA q∈[2,4] graceful-degradation cohort (30/100 → 94/100
  scored). No effect on ML decisions (feature extraction already
  defaulted `type` to `"hypopnea"`).
- **Python 3.9 import crash.** `signal_quality_channels.py` used a
  PEP 604 `list | None` annotation without
  `from __future__ import annotations`, making the module unimportable
  on Python 3.9 — silently disabling per-channel quality grading
  (`channel_quality: "unknown"`) for all 3.9 users.
- **`_count_flat_samples` overcount.** The flat-sample count was
  inflated by ~the window length (a `/len*len` cancellation), so
  `flat_pct` could exceed 100% and clean channels were mis-graded
  `"poor"`. Metadata only — no effect on AHI.
- **Robustness guards.** Empty-flow input in `_detect_signal_gaps`;
  out-of-range event epoch in `analyze_position` (one bad epoch no
  longer drops the whole per-position summary).

## Added

- `tests/test_golden_output.py` + `tests/golden/` — golden-output
  regression harness (6 deterministic synthetic cases; gated behind
  the `PSGSCORING_GOLDEN` env var, out of the default CI matrix).
- `scripts/golden_snapshot.py` — bless/check pipeline output on real
  EDFs with a per-recording AHI-delta table.
- `tests/test_rejected_candidate_invariant.py` — guards the invariant
  that rejected candidates carry `type`/`stage`/`epoch`.

## Changed

- `_types.PLMSummary` field names aligned with `analyze_plm` output
  (`plm_index`, `n_resp_associated`, …); added the missing keys.
- Removed the unreferenced `pipeline_profiles.py` stub (stale
  duplicate `run_pneumo_analysis`).

# v0.6.0 — 2026-05-05

LightGBM candidate-level re-classifier as an optional post-detection
step. Trained on the q$\geq$5∖q=7 stratum of the MESA cohort
(n=653 recordings, ~210k labelled candidates) with 5-fold group-CV
by mesaid; held out q=7 entirely from training. Default in the
`mesa_shhs` profile; clinical profiles leave it None and skip the
step (PSG-IPA paper-v31 reproducibility 10/10 pass).

## Added

- `psgscoring/ml_classifier.py` — module providing `load_booster`,
  `apply_ml_reclassification`, and a runtime feature extractor
  (`_extract_candidate_features`) mirroring the training-time
  `build_lightgbm_dataset.extract_features` (32 features per
  candidate: event-intrinsic, sleep-stage, cluster context,
  recording-level, surrounding arousals).
- `PostProcessingRules.ml_classifier_path: str | None = None`
  — path (absolute or relative to package data dir) to a LightGBM
  booster file. None disables the step (default for clinical).
- `PostProcessingRules.ml_threshold: float = 0.65`
  — bias-near-zero operating point established on q=7 holdout.
- `psgscoring/data/lightgbm_v06_q7holdout.txt` — shipped 810 KB
  trained model. Top-5 features by gain: `desaturation_pct`,
  `n_arousals_per_h`, `stage_r`, `time_to_next_event_s`,
  `n_arousals_within_30s`.
- `pyproject.toml` — `ml` extra (`pip install psgscoring[ml]`)
  installs `lightgbm>=3.0`; package-data section ships
  `data/*.txt`.
- `pipeline.py` — Step 8a (between Rule 1B and RERA/RDI) calls
  `apply_ml_reclassification` when profile sets a path.

## Changed

- `mesa_shhs` profile sets
  `ml_classifier_path="data/lightgbm_v06_q7holdout.txt"` and
  `ml_threshold=0.65`. Clinical profiles unchanged.

## Validation

- **PSG-IPA reproducibility:** 10/10 tests pass in 11:59
  (clinical-profile defaults unchanged → paper v31 strict / standard
  / sensitive numerics bit-identical to v0.5.2 and earlier).
- **MESA q=7 holdout:** with the natively-loaded `mesa_shhs`
  profile and threshold 0.65,
  **bias $-0.02$/h, MAE 5.34/h, Pearson $r$ 0.872, weighted $\kappa$
  0.497, severity-match 63\%** vs the v0.5.2 rule-based baseline
  (bias $+1.10$, $r$ 0.804, $\kappa$ 0.481, sev 59\%). Threshold
  sweep (paper v35 §3.6.1) exposes the calibration curve from
  0.45 to 0.70.
- **Cross-validation:** 5-fold AUC $0.818\pm 0.006$;
  within-distribution test AUC $0.811$.

## Known limitations carried forward

- Severe-AHI under-detection on Compumedics (paper v34 §S5.7–S5.8:
  mesaid 6382 with 91% never-seen events) is upstream of this
  re-classifier — the LightGBM cannot recover events the rule-based
  detector never proposes. Closing that residual is targeted for
  v0.7 (multi-channel candidate fusion or deep-feature extraction).

# v0.5.2 — 2026-05-04

`mesa_shhs` profile: cohort-specific re-enablement of envelope smoothing
and a lower consecutive-breath threshold for peak-based detection. No
psgscoring source-code changes — purely two field overrides on the
`mesa_shhs` PostProcessingRules. Clinical profile defaults
(`aasm_v3_*`, `aasm_v2_rec`, `aasm_v1_rec`, `cms_medicare`,
`chicago_1999`) are unchanged and PSG-IPA reproducibility is preserved.

## Changed (`mesa_shhs` profile only)

- `mesa_shhs.post_processing.flow_smoothing_s = 3.0` (was 0.0).
  Re-enables the 3-second envelope smoothing that was the pre-v0.2.8
  default. v0.2.8 removed it from clinical defaults because it caused
  +54 false hypopneas on PSG-IPA SN1 (severity drift Mild → Moderate),
  but the MESA Compumedics signal characteristics differ from the
  PSG-IPA Vitalograph hardware — the smoothing bridges brief noise
  excursions in the Pres envelope and lets legitimate ≥10s
  flow-reduction periods form contiguous below-threshold runs in the
  candidate-formation step.
- `mesa_shhs.post_processing.peak_min_consecutive_breaths = 2`
  (was 3). Lowers the run-length requirement for peak-based detection
  to match the existing sensitive profile. Recovers brief
  high-amplitude-drop sequences typical of dense MESA event clusters
  that the 3-breath rule lets slip through.

## Validation

- **PSG-IPA reproducibility:** clinical profiles unchanged → expected
  10/10 pass; verified post-commit.
- **MESA q=7 n=99:** with the v0.5.2 `mesa_shhs` profile,
  bias **+1.10**/h (was −1.55 on v0.5.1, still within Anderer 2022
  stretch target ≤3),
  MAE 6.06 (≈ unchanged),
  SD 8.43 (down from 8.97),
  Pearson $r$ **0.804** (up from 0.775, +0.029),
  weighted $\kappa$ **0.481** (up from 0.400, +0.081 — into the
  DRIVEN range 0.55-0.65 lower bound),
  severity-match **59%** (up from 53%, +6 pct).
- **Mesaid 6382 specifically:** algo AHI 4.7 vs v0.5.1's 4.3 — the
  noise on this single recording is too extreme even for the
  smoothing-plus-min-breaths-2 combination; cohort-level lift comes
  from other recordings benefiting from the smoother envelope.

## Caveat

The smoothing re-enablement is justified because clinical profiles
keep `flow_smoothing_s=0.0` and so cannot regress on PSG-IPA. Any
future deployment of `mesa_shhs` for non-MESA-style cohorts should
re-evaluate whether 3.0s is still appropriate for the target sensor
characteristics.

# v0.5.1 — 2026-05-03

Profile-tunable dynamic baseline parameters and opt-in RIPsum fallback
for the hypopnea channel. Both adaptations were motivated by the
research review of best-performing tools on MESA/SHHS (Vaquerizo-Villar
DRIVEN, Nassi WaveNet, Lazazzera per-sample digitised, Koley & Dey
robust airflow envelope tracking). Defaults preserve paper v31
PSG-IPA reproducibility (10/10 pass on
`tests/test_psgipa_reproducibility.py`).

## Added

- `PostProcessingRules.baseline_window_s` (default `300`).
  Sliding-window length (seconds) for `signal.compute_dynamic_baseline`.
  Previously hard-coded.
- `PostProcessingRules.baseline_percentile` (default `95.0`).
  Envelope percentile used as the local baseline anchor in
  `compute_dynamic_baseline`. Previously hard-coded as 95.
- `PostProcessingRules.flow_fallback_strategy` (default `"none"`).
  When set to `"ripsum_on_nasal_failure"`, the pipeline checks
  the Pres-signal amplitude excursion; if median 30-second
  peak-to-trough excursion is below 0.5% of the 99th-percentile
  amplitude, OR the night-wide excursion-CV is below 0.10
  (signal flat / sensor disconnected), the thoracoabdominal RIP
  sum (thorax + abdomen) is substituted as the hypopnea
  detection input. The quality test runs in
  `pipeline._maybe_apply_ripsum_fallback`.

## Changed (`mesa_shhs` profile only)

- `mesa_shhs.post_processing.baseline_window_s = 120`
  (Lazazzera 2020-style 2-minute window; clinical profiles keep 300).
- `mesa_shhs.post_processing.baseline_percentile = 85.0`
  (Lazazzera/Koley range 80–90; clinical profiles keep 95).
- `mesa_shhs.post_processing.flow_fallback_strategy = "ripsum_on_nasal_failure"`.

## Validation

- **PSG-IPA reproducibility (regression):** 10/10 tests pass in 11:58.
  Paper v31 strict/standard/sensitive numerics on SN1–SN5 are
  bit-identical because clinical-profile defaults are unchanged.
- **MESA q=7 n=99:** with the v0.5.1 `mesa_shhs` profile,
  bias $-1.55$/h (was $-0.78$ on v0.5.0), MAE 6.05 (≈unchanged),
  Pearson $r$ 0.775 (up from 0.759, +0.016), weighted $\kappa$ 0.40
  (unchanged), severity-match 53% (≈unchanged).
- **Per-recording diagnostic on `mesaid` 6382:** the RIPsum
  fallback did NOT trigger (Pres signal `rel_exc=0.352`,
  `cv=2.808`; both well above the trigger thresholds), confirming
  that the under-detection on this recording is not driven by
  nasal-pressure quality but by something deeper in the
  airflow-envelope or breath-segmentation logic. The MESA cohort
  outliers thus remain a v0.6 (real algorithmic rework) target;
  v0.5.1 nevertheless ships these knobs because they (a) are useful
  for cohorts where the Pres signal does degrade, and (b) the
  baseline window/percentile tuning produced a small but real
  $r$ improvement on the highest-quality MESA stratum.

## Known limitations carried forward

- Severe under-detection on dense-cluster OSA recordings
  (\S~S5.7–S5.8 of paper v34) remains. The flow-detection-sensitivity
  gap on `mesaid` 6382 (91% never-seen candidates) is not closed by
  v0.5.1's profile-tunable baseline; the gap appears upstream of the
  baseline computation in the per-breath segmentation or Hilbert
  envelope construction. Identified as the v0.6 priority.

# v0.5.0 — 2026-05-03

Profile-tunable local-baseline validator and Rule 1B arousal-coupling
window. Three previously-hardcoded thresholds in `respiratory.py` are
now exposed as fields on `PostProcessingRules`, enabling per-profile
cohort-specific tuning. The MESA/SHHS dataset profile (`mesa_shhs`)
gets a corrected metadata block plus the cohort-tuned values
established in paper v34 §S5.6. Clinical profiles (`aasm_v3_*`,
`aasm_v2_rec`, `aasm_v1_rec`, `cms_medicare`, `chicago_1999`) keep the
released defaults; PSG-IPA reproducibility 10/10 pass — paper v31
numerics bit-identical.

## Added (profile-tunable; defaults preserve paper v31 reproducibility)

- `PostProcessingRules.local_baseline_min_reduction_pct`
  (default `20.0`). Floor for the local-baseline-validator's
  reduction requirement, previously the hard-coded
  `min_reduction_pct=20.0` parameter default in
  `respiratory._validate_local_reduction`.
- `PostProcessingRules.local_baseline_pre_win_s`
  (default `30.0`). Pre-event window (seconds) for the local baseline
  computation, previously hard-coded as `pre_win_s=30.0`.
- `PostProcessingRules.rule1b_arousal_window_s`
  (default `15.0`). Window within which a scored arousal must follow
  a rejected hypopnea candidate for AASM Rule 1B reinstatement,
  previously the module-level constant `RULE1B_AROUSAL_WINDOW_S=15.0`.

These three fields are wired through `constants.py:_profile_to_legacy_dict`
into the legacy SCORING_PROFILES dict, then read in
`respiratory.detect_respiratory_events` and passed down to
`_detect_hypopneas` → `_validate_local_reduction`. The Rule 1B
window is plumbed via a new `arousal_window_s` parameter on
`reinstate_rule1b_hypopneas` (kw-only; falls back to module-level
constant if `None`), and `pipeline.py` forwards
`profile["RULE1B_AROUSAL_WINDOW_S"]` from the legacy dict.

## Changed (`mesa_shhs` profile only)

- `mesa_shhs` metadata block corrected: `sensor` is now
  `"nasal_pressure_primary"` (was `"rip_bands_primary"`, which
  contradicted the MESA Sleep PSG Scoring Manual);
  `desat_threshold=0.03` (was `None` which fell back to the legacy
  default), `desat_or_arousal=True` and `desat_required=False`,
  matching the canonical NSRR `nsrr_ahi_hp3u` clinical AHI definition
  (≥30% airflow reduction with ≥3% desat OR coupled arousal).
- `mesa_shhs.post_processing` cohort-tuning per paper v34 §S5.6:
  `local_baseline_min_reduction_pct=15.0`,
  `local_baseline_pre_win_s=60.0`,
  `rule1b_arousal_window_s=5.0`.

## Validation

- **PSG-IPA reproducibility:** 10/10 tests pass (`tests/test_psgipa_reproducibility.py`).
  Paper v31 strict/standard/sensitive numerics on SN1–SN5 are
  bit-identical to v0.3.2 and v0.4.5 because clinical-profile
  `PostProcessingRules` defaults are unchanged.
- **MESA q=7 n=99 (full highest-quality stratum):** with the
  natively-tuned `mesa_shhs` profile (no monkey-patches),
  bias **$-0.78$/h**, MAE 6.04/h, SD 9.20/h, Pearson $r$ 0.76,
  weighted $\kappa$ 0.40, severity-match 54%. Within Anderer 2022
  stretch target ($|\text{bias}|<3$/h). Bit-identical to the
  monkey-patched v0.4.5 recipe documented in paper v34 §S5.6,
  confirming clean source-level integration.

## Known limitations carried forward

- The flow-detection-sensitivity gap on severe MESA recordings
  (\S~S5.7–S5.8 of paper v34: `mesaid` 6139 with 40% never-seen
  candidates, `mesaid` 6382 with 91%) is upstream of these
  profile-tunable knobs and remains a v0.5.x/v0.6 algorithmic
  rework target.

# v0.4.5 — 2026-05-02

External-arousal injection for dataset-faithful validation. Motivated
by MESA cohort smoke runs where comparison to NSRR ``ahi_hp3u``
(3%-desat OR arousal) was systematically biased low (−9.4/h on n=30,
q≥5 cohort) because the algorithm's Rule 1B reinstatement was firing
against EEG-detected arousals (or, on quiet recordings, no arousals
at all) instead of the scorer-determined arousals embedded in the
NSRR XML. Default behaviour unchanged; PSG-IPA reproducibility 10/10
pass.

## Added

- ``run_pneumo_analysis(arousal_events=...)`` — optional list of
  pre-scored arousals to use for Rule 1B reinstatement, bypassing
  internal EEG-based detection. Each item must be a dict with at
  least ``onset_s`` and ``duration_s``. Use this for dataset-faithful
  validation against scorer-derived AHI variants that include
  arousal-coupled hypopneas. When ``None`` (default), the existing
  EEG-based path runs as before.

## Fixed

- ``pipeline.py`` — removed a duplicate local import of
  ``_compute_summary`` inside ``run_pneumo_analysis`` that shadowed
  the module-level binding and would have raised
  ``UnboundLocalError`` whenever Rule 1B reinstatement actually fired
  on a recording. The bug was latent because PSG-IPA's EEG-detected
  arousal stream rarely produces reinstatable hypopneas; on MESA with
  injected arousals the path lights up and the shadowing surfaced.

## Validation context (informational, not part of the release)

- MESA n=30, q≥5, seed=42, profile ``aasm_v2_rec`` + injected NSRR
  arousals: bias **−2.52/h** (within Anderer 2022 reasonable target
  ≤5), MAE 7.46, weighted κ 0.241, severity-match 51.7%. Same cohort
  with no arousals: bias −9.43, κ 0.045, severity-match 44.8%.
- A diagnostic on mesaid 6139 (severe AHI, ref 42.4/h → algo 10.9/h
  default): 406/411 hypopnea candidates rejected by
  ``_validate_local_reduction``. Even with the profile-tunable
  stability branch fully relaxed, only ~16 events recoverable due to
  a hardcoded ``min_reduction_pct=20.0`` floor that is **not**
  profile-aware. Making it profile-tunable is queued for v0.5; the
  larger gap (~198 events the algorithm never sees as candidates) is
  a flow-detection-sensitivity issue specific to MESA Compumedics
  data and out of scope for v0.4.x.

# v0.4.4 — 2026-05-01

Algorithm-review release. An internal v0.4.x review flagged 8
behavioural concerns and 3 AASM-mapping documentation gaps. After
PSG-IPA cross-validation, the changes that materially affected the
paper v31 numerics were demoted from default-changing fixes to
**documented opt-in parameters** so default behaviour is unchanged
and paper v31 reproduction passes. The genuinely-defensive fixes
(B1, B5, B8) and the documentation gaps are applied as defaults.

## Fixed (default behaviour change)

- **B1** `respiratory.py:_validate_local_reduction()` — when <3 s of
  pre-event signal is available, the validator was returning
  ``(True, 100.0)`` and downstream consumers treated this sentinel as
  a real measurement. Now returns ``(True, float('nan'))`` so the
  "not measured" case is unambiguous. Same for flat-line baselines.
- **B5** `ecg_effort.ecg_effort_assessment()` — added an
  ``evidence_strength`` field (``'dual'`` vs ``'spectral_only'``) so
  the upstream confidence penalty in `classify.py:Rule 5b` is
  inspectable. The penalty itself was already correctly applied
  (Rule 5b uses 0.75 vs 0.85 based on ``ecg_effort_present``).
- **B8** `plm._detect_lm_channel()` — the ``unit='auto'`` heuristic
  was 1000× wrong for mV-scaled EDF data. Replaced with a three-band
  heuristic (V → ×1e6, mV → ×1e3, µV → no scaling) and added an
  explicit ``leg_unit`` parameter so callers can pass the EDF
  physical unit rather than relying on amplitude inference. The 8 µV
  AASM amplitude threshold is unit-sensitive.

## Added (opt-in parameters; defaults preserve paper v31 numerics)

- **B7** `spo2.get_desaturation()` gained
  ``global_baseline_min_local_pct`` (default ``None`` = paper v31
  always-override behaviour). Set to a value (e.g. 88) to gate the
  global-baseline override so it only fires when the local baseline
  is implausibly low. Helps avoid artificially inflating the baseline
  for chronic-desaturator patients (COPD, OHS). The
  ``early_nadir_min_drop_pct`` default stays at 5.0 (paper v31);
  pass 3.0 to align with the AASM ≥3% criterion.

## Documented (no behaviour change)

- **B2** `_validate_local_reduction()` — full docstring rewrite with
  explicit AASM-mapping note, paper reference, and instructions for
  disabling the stability-aware tightening per profile (set
  ``stability_strict_reduction == min_reduction_pct``).
- **B3** `classify.py:Rule 6` — comment added documenting the
  deliberate AASM-deviation (effort 0.30–0.40 defaults to central,
  not obstructive) introduced in v0.8.30 to handle cardiac-pulsation
  artefact. Default unchanged; lower the 0.40 threshold to 0.30 in a
  fork to revert to AASM-strict behaviour.
- **B4** `signal_quality.py:FALLBACK_OBSTRUCTIVE_RATIO` — comment
  added flagging that single-channel-fallback may misclassify
  cardiac-pulsation-only events as obstructive at the 0.50
  threshold. A 0.70 threshold would be more conservative; default
  unchanged for backward compatibility.
- **B6** `ancillary.detect_cheyne_stokes()` autocorrelation peak
  threshold — docstring NOTE added pointing out that the literature
  uses tighter thresholds (Trinder *Sleep* 1991: >0.4; He et al.
  *EHJ* 2023: >0.5). Default kept at 0.3 for paper v31 compatibility;
  v0.5 will expose the threshold as a parameter.
- **G1** `classify.py:Rule 5b` — added comment noting that
  pattern-level CSR reclassification (the AASM v3 ≥3-consecutive-
  central + crescendo-decrescendo + ≥40 s rule) is detected by
  `ancillary.detect_cheyne_stokes()` and applied downstream by
  `postprocess.reclassify_csr_events()`, not in classify.py.
- **G2** `postprocess.decompose_mixed_apneas()` — documented the
  AASM-conform "leading low-effort = central phase" assumption.
- **G3** `postprocess.reclassify_csr_events()` — documented that the
  preserved ``original_type`` field provides v0.4.4-interim audit-
  trail rollback for false-positive CSR reclassifications. Full
  append-only audit log is on the v0.5 roadmap.

## Reproducibility

PSG-IPA standard-profile aggregate (n=5) under v0.4.4 reproduces
paper v31 metrics bit-identically (default parameters). The
``test_psgipa_reproducibility.py`` integration tests pass with
``PSGIPA_DATA_DIR`` set.

---

# v0.4.3 — 2026-05-01

## Added

- **`tests/test_psgipa_reproducibility.py`** — pytest that asserts
  paper v31 metrics on PSG-IPA (bias, MAE, Pearson r, F1 SN3, mean Δt)
  within tolerance. Skipped when `PSGIPA_DATA_DIR` is not set, so CI
  without the dataset still passes; gates against silent algorithmic
  drift on full runs.
- **Robustness-grade output** in `validate_psgipa.py` (per-recording
  A/B/C grade computed across the three clinical profiles).

## Changed

- **`validate_psgipa.py` fully rewritten.** The previous v3 script
  read scorer-1 stages from `Sleep_stages/Annotations/manual/` and
  events from `Resp_events/Annotations/manual/` and applied a
  `meas_date` shift to align them; that cross-subtree alignment
  introduced small epoch-attribution errors and produced
  bias +3.6/h on PSG-IPA instead of paper v31's +1.8/h.
  The new harness is faithful to paper v31 supplement S3.2: scorer-1
  stages and events are both read from
  `Resp_events/Annotations/manual/{SN}_Respiration_manual_scorer1.edf`,
  which shares its time axis with the primary Respiration EDF.
  Reproduces paper v31 standard-profile metrics bit-identically and
  emits a robustness grade per recording.
- The harness now runs all three clinical profiles
  (`aasm_v3_strict`, `aasm_v3_rec`, `aasm_v3_sensitive`) per recording
  and emits a JSON payload consumed by `validation_report.py`.

## Reproducibility

- PSG-IPA standard-profile aggregate (n=5):
  bias +1.77/h, MAE 1.84/h, SD 2.00/h, LoA [-2.15, +5.68]/h,
  Pearson r 0.997, weighted κ 0.84, F1 SN3 0.886, mean Δt SN3 1.97 s.
  Standard-profile per-recording AHIs reproduce paper v31 Table 1
  bit-identically; strict and sensitive per-recording AHIs differ
  from v31 because v0.4.0 retuned those profile parameters (see
  the v0.4.0 entry below).

---

# v0.4.2 — 2026-04-29

## Fixed
- **Local baseline validation now profile-aware.** The hardcoded
  `local_cv < 0.30` stability check in `_validate_local_reduction`
  is now driven by two new profile parameters
  (`local_baseline_cv_threshold` and `local_baseline_strict_reduction`).
- **Scope bug fix:** `sp` dict was incorrectly referenced inside
  `_detect_hypopneas` (which doesn't receive `sp`); the new
  parameters are threaded through the call chain via function
  arguments.

## Added
- `PostProcessingRules.local_baseline_cv_threshold` (default 0.30)
- `PostProcessingRules.local_baseline_strict_reduction` (default 25.0)
- Per-profile values:
    - `aasm_v3_strict`: cv=0.30, strict_reduction=30.0
    - `aasm_v3_rec`: cv=0.30, strict_reduction=25.0
    - `aasm_v3_sensitive`: cv=0.20, strict_reduction=20.0
    - 5 other profiles: defaults

## Changed
- `_detect_hypopneas` and `_validate_local_reduction` signatures
  extended (backward compatible — defaults match legacy behaviour)
- `_profile_to_legacy_dict` exports new `LOCAL_BL_CV_THRESHOLD` and
  `LOCAL_BL_STRICT_RED` keys

## Validation
- PSG-IPA aggregate metrics improved: r=0.994, kappa=0.800,
  F1 SN3=0.860, mean Δt=1.39s
- Severity concordance 4/5 (paper v31 claim retained)
- Profile-sweep monotonie not yet fully restored on borderline
  cases (SN2, SN4); to be addressed in future release after
  deeper review of flow_smoothing × peak_detection × local_baseline
  interaction

---

# v0.4.1 — 2026-04-27

## Fixed
- **Profile parameter integration bug** (cause of monotonie violations
  in v0.4.0). The hardcoded stability filter threshold `0.45` in
  `respiratory.py` ignored the per-profile `stability_filter_cv` and
  `peak_min_consecutive_breaths` parameters. Now correctly read from
  scoring profile dict, restoring intended profile differentiation.
  PSG-IPA validation re-run shows expected monotonic ordering
  (strict ≤ standard ≤ sensitive for hypopnea-dominated recordings).

## Added
- **3-point clinically calibrated confidence sweep** in scoring summary:
    - `oahi_sweep`: `{lenient: c≥0.30, primary: c≥0.47, strict: c≥0.65}`
    - `oahi_sweep_width`: max−min spread in /h
    - `robustness_grade`: 'A' (<5/h), 'B' (5-10/h), 'C' (≥10/h)
  Calibrated to AASM inter-scorer variability (~10-20% AHI).
  Mean sweep width on PSG-IPA: 3.9/h. Replaces use of legacy 4-point
  `oahi_thresholds` for clinical interpretation; the latter is
  preserved for backward compatibility.
- New TypedDict `OAHISweep3pt` for IDE/mypy support.

## Changed
- `oahi_thresholds` (legacy 4-point sweep) is no longer used in
  clinical UI displays but kept in output for compatibility.
- Profile parameters `STABILITY_FILTER_CV` and
  `PEAK_MIN_CONSECUTIVE_BREATHS` are now properly threaded through
  to the detection pipeline.

## Notes
- The monotonie-fix is a behavioural change: profile differentiation
  now produces meaningfully different OAHI values. Re-validation
  on PSG-IPA recommended for users comparing to v0.4.0 results.
- All 8 historical profiles (aasm_v3_rec/strict/sensitive,
  aasm_v2_rec, aasm_v1_rec, cms_medicare, mesa_shhs, chicago_1999)
  remain available.

---

# v0.4.0 — 2026-04-26

Major refactor: introduces the unified scoring-profile framework.
Eight named profiles ship in `psgscoring.PROFILES`, exposed via the
`scoring_profile=` kwarg of `run_pneumo_analysis()`.

## Added

- **Three clinical profiles** (`PROFILE_GROUPS["clinical"]`):
  - `aasm_v3_strict`   — conservative variant of AASM v3 Rule 1A
  - `aasm_v3_rec`      — recommended (3%-or-arousal hypopnea)
  - `aasm_v3_sensitive` — UARS-oriented sensitive variant
- **Five historical / dataset profiles**:
  `aasm_v2_rec`, `aasm_v1_rec`, `cms_medicare`, `mesa_shhs`, `chicago_1999`.
- Profile dataclasses: `HypopneaRules`, `ApneaRules`, `SpO2Rules`,
  `PostProcessingRules`, aggregated by `Profile`.
- `PROFILE_GROUPS`: convenience aliases (`clinical`, `aasm_era`,
  `coverage`, `dataset`, `full_6`, `all`).
- Legacy aliases `strict` / `standard` / `sensitive` accepted for
  backward compatibility (deprecation-warning, removal planned in v0.5.0).

## Changed — strict vs. v0.3.x defaults

The strict profile is a **deliberate tightening** relative to the
single hardcoded default of v0.3.x:

- `stability_filter_cv` 0.30 (no longer hardcoded 0.45)
- `breath_level_detection` off  ·  `flow_smoothing_s` 0
- `spo2.nadir_search_s` 30 s  ·  `local_baseline_strict_reduction` 30

## Changed — sensitive vs. v0.3.x defaults

The sensitive profile is a **deliberate loosening** for UARS detection:

- `hypopnea.flow_reduction_threshold` 0.25 (vs. 0.30 in rec/strict)
- `hypopnea.max_duration_s` 90 s (vs. 60 s in rec/strict)
- `flow_smoothing_s` 5.0  ·  `breath_level_detection` on
- `peak_min_consecutive_breaths` 2 (vs. 3 in rec/strict)
- `stability_filter_cv` 0.50  ·  `local_baseline_cv_threshold` 0.20
- `local_baseline_strict_reduction` 20.0
- `artefact_flank_exclusion` off (deliberate; reduces false negatives
  on flow recovery slopes)
- `apnea.max_duration_s` 120 s (vs. 90 s in rec/strict)

## Reproducibility note vs. paper v31

Paper v31 (Rombaut et al. 2026) was generated against
**psgscoring v0.3.2**, where strict / standard / sensitive were
configurable presets sharing a single hardcoded stability-filter
threshold. The v0.4.0 profile system makes that threshold (and
several other rules) profile-specific, which causes the strict and
sensitive per-recording AHIs on PSG-IPA SN1-SN5 to diverge from the
v31 Table 1 values. The standard (`aasm_v3_rec`) profile remains
parameter-equivalent for the rules active on this dataset and
reproduces v31's standard-profile AHIs and aggregate metrics
(bias +1.8/h, MAE 1.8/h, r 0.997, F1 SN3 0.886) bit-identically.
Users wishing to reproduce v31 Table 1 verbatim should pin to v0.3.2:
`pip install psgscoring==0.3.2`.

## Known issue (fixed in v0.4.1)

The profile parameters introduced in v0.4.0 were not actually read
by `respiratory.py`, which kept a hardcoded 0.45 stability-filter
threshold. PSG-IPA monotonie was therefore not yet established in
v0.4.0; the v0.4.1 release wires the parameters through.

---

# v0.3.2 — 2026-04-21

Bugfix release.

## Fixed
- `signal_quality_channels._check_montage()`: numpy boolean-ambiguity error
  caused by `flow = _get("flow") or _get("flow_pressure")` when both channels
  returned ndarrays. Replaced with explicit `None`-check. This bug was
  silently caught by the pipeline exception handler, leaving
  `output["channel_quality"]` populated with `{"overall_grade": "unknown"}`,
  and was a no-op for classification (which reads the separate
  `output["signal_quality"]` from `compare_rip_pair`), but prevented
  channel-level quality metadata from reaching PDF reports and validation
  exports. Detected during PSG-IPA re-validation on 2026-04-21.

# Changelog

## v0.3.1 — 2026-04-21

### Added

- `classify_apnea_type()` accepts optional `signal_quality` parameter
  (output of `compare_rip_pair`). When gate reports
  `recommended_mode="single-channel"`, classification routes to
  `single_channel_fallback_classify()` on the working channel instead
  of the bilateral 7-rule chain. When `"unreliable"`, returns
  `"uncertain"`.

### Fixed

- **Bug 2: respiratory classifier now consumes the RIP-pair quality
  gate.** The v0.2.962 gate detected single-sensor failures correctly,
  but `classify_apnea_type` ignored the signal, defaulting to
  obstructive classification for dead-sensor events. This caused the
  index case (April 2026) to appear as 100% obstructive while the
  true underlying pathology was likely CSAS (CAI 45.1 on
  abdomen-only analysis).

### Changed

- Classifier decision chain has new Rule -1 (RIP pair quality gate)
  before Rule 0 (phase angle). With `signal_quality=None` or
  `recommended_mode="bilateral"`, behavior is unchanged from v0.2.963.
- Pipeline reorders signal_quality computation to run BEFORE respiratory
  event detection (previously was after, as a documentation-only step).

### Clinical impact

Patients with single RIP sensor failures now receive classification
based on the working channel instead of a mechanical obstructive
default. The clinically important shift is for central sleep apnea
syndrome (CSAS) detection in patients whose thorax or abdomen RIP
sensor fails during the recording.

### Test coverage

- `tests/test_bug2_classifier_quality_gate.py`: 9 passing tests
  covering fallback in isolation, end-to-end classifier routing,
  bilateral preservation, and unreliable-gate scenarios.

---



## v0.2.963 — 2026-04-20

### Fixed

- **assess_rip_channel 2D input regression** — MNE's `raw.get_data(picks=[ch])`
  returns shape `(1, N)` even for single-channel requests. The welch()
  PSD computation on a 2D input produced a 2D output, which then broke
  1D boolean masking in the breath-band energy calculation. The fix
  squeezes the input to 1D at the top of `assess_rip_channel()` and
  returns a defensive 'failed' status for genuinely higher-dimensional
  input.

### Clinical impact

  Without this fix, signal quality assessment silently failed in the
  real deployment pipeline, leaving the RIP pair quality gate
  ineffective at detecting single-sensor failures. The index case
  (April 2026, thorax RIP dead, ratio 6862×) was the motivating
  clinical scenario.

### Added

- `tests/test_signal_quality_2d.py` — 5 regression tests covering
  1D baseline, 2D MNE-shape input, higher-dimensional defensive
  rejection, and index-case-like single-sensor failure scenarios.

---



All notable changes to **psgscoring** are documented in this file.
The format is based on [Keep a Changelog](https://keepachangelog.com/en/1.1.0/),
and this project adheres to [Semantic Versioning](https://semver.org/spec/v2.0.0.html).

---

## [0.2.951] 

### Added

- **Ensemble-averaged hypoxic burden** (`baseline_method="ensemble"`).
  Subject-specific search window derived from the ensemble average of all
  time-aligned SpO₂ curves, reproducing the original Azarbarzin et al.
  (Eur Heart J 2019) method.
- Pre-event baseline = SpO₂ at left peak of ensemble curve; area
  integrated within the ensemble-derived search window.
- Automatic fallback to percentile method when fewer than 3 events available.
- Helper function `_ensemble_search_window()` for ensemble curve computation.

### Changed

- `compute_hypoxic_burden()` now accepts a `baseline_method` parameter:
  `"percentile"` (default, backward compatible) or `"ensemble"`.
- Return dict now includes `baseline_method` and `ensemble_window_s` keys.
- `spo2.py`: 395 → 545 lines (+150).

### References

- Azarbarzin A et al. The hypoxic burden of sleep apnoea predicts
  cardiovascular disease-related mortality. *Eur Heart J*.
  2019;40(14):1149-1157.
- He S, Cistulli PA, de Chazal P. Comparison of oximetry event
  desaturation transient area-based methods. *IEEE EMBC*. 2024.

---

## [0.2.95]

### Changed

- Maintenance release consolidating v0.2.93 and v0.2.94 fixes prior to
  the ensemble-HB addition in v0.2.951.
- Internal cleanup of post-processing return dictionary keys for
  consistency across CSR, mixed decomposition, and CII outputs.

---

## [0.2.94] 

### Fixed

- Stale documentation references to v0.2.92 updated to v0.2.93 in
  `DISCLAIMER.md` and module-level docstrings.
- Minor correction to CSR cycle-matching tolerance (±2 s) in
  `postprocess.reclassify_csr_events()` to avoid over-reclassification
  on recordings with irregular CSR periodicity.

---

## [0.2.93]

### Added

- **iSLEEPS validation** (Maiti et al., *Sci Data* 2026, 39 ischemic
  stroke patients). Mean absolute error 3.3 /h for normal/mild severity;
  systematic under-scoring at moderate/severe consistent with the high
  prevalence of central and mixed apneas in stroke populations.
- **Event-level temporal validation** on PSG-IPA severe-OSA recording
  (SN3, 322 reference events): F1 = 0.890, IoU = 0.866, mean onset
  difference Δt = 2.3 s (IoU ≥ 0.20 matching).

### Changed

- CSR reclassification threshold tuned from v0.2.92 pilot runs on
  iSLEEPS (365 events reclassified across 36/96 studies).

---

## [0.2.92] 

### Added

- **Hypoxic burden** (`spo2.compute_hypoxic_burden`).
  Total area of SpO₂ desaturation associated with respiratory events,
  normalised per hour of sleep (%·min/h), following Azarbarzin et al.
  (AJRCCM 2019).
  - Per-event integration from onset to SpO₂ recovery.
  - Pre-event baseline (90th percentile, 120 s window) with global
    95th-percentile fallback.
  - Clinical thresholds: <20 low, 20–73 moderate, >73 high CV risk.
  - Automatically computed in `run_pneumo_analysis()` (Step 10).
  - Available at `output["hypoxic_burden"]` and
    `output["spo2"]["summary"]["hypoxic_burden"]`.
  - NumPy ≥2.0 compatible (`np.trapezoid` with `np.trapz` fallback).
- **Post-processing module** (`postprocess.py` — new).
  - `reclassify_csr_events()`: CSR-flagged obstructive/mixed events
    reclassified as central (addresses cardiac pulsation artefact in
    heart failure).
  - `decompose_mixed_apneas()`: analyses effort signal to measure
    central vs. obstructive portion; reclassifies to central if the
    central portion is ≥10 s.
  - `compute_central_instability_index()`: quantifies
    profile-dependent uncertainty in obstructive/central
    classification on a 0–1 scale.
  - `postprocess_respiratory_events()`: master function calling all
    three.
  - Automatically runs in `run_pneumo_analysis()` (Step 11).
  - Results at `output["postprocess"]`.

### Changed

- Pipeline now has 11 steps (was 9): Step 10 added hypoxic burden
  computation; Step 11 added post-processing.
- Public API: 42 exports (was 38). New: `compute_hypoxic_burden`,
  `postprocess_respiratory_events`, `reclassify_csr_events`,
  `decompose_mixed_apneas`, `compute_central_instability_index`.

### References

- Azarbarzin A et al. The hypoxic burden of sleep apnoea is an
  independent predictor of incident cardiovascular outcomes.
  *AJRCCM*. 2019;200(2):211-219.

---

## [0.2.91] 

### Added

- **External validation on PSG-IPA** (PhysioNet, Bakker et al.
  *Physiol Meas* 2021): 5 recordings, 59 scorer sessions from up to
  12 certified RPSGT/ESRS technologists.
  Mean AHI bias +1.6 /h, mean |ΔAHI| = 1.8 /h, Pearson r = 0.990,
  AASM severity concordance 4/5 (80 %).
- **Stability-aware threshold** (Fix 6 refinement): when local breath
  coefficient of variation is <0.30, the 70 % hypopnea threshold is
  tightened to 30 % reduction to avoid over-counting in stable
  breathing.
- **Consecutive breath requirement** (Fix 7 refinement): peak-based
  hypopnea detection now requires ≥3 consecutive sub-threshold
  breaths before flagging, reducing sensitivity to single aberrant
  breaths.

### Changed

- Documentation: added "AHI confidence interval" as a named feature
  in README and PyPI project description.
- DUA-ready project description updated for MESA/SHHS data-access
  applications (primary dataset MESA due to dual-sensor support;
  SHHS secondary for thermistor-only validation).

---

## [0.2.9]

### Added

- **Dual-sensor flow detection** per AASM.
  Apneas are now scored on the oronasal thermistor signal; hypopneas
  on the nasal pressure transducer, following AASM recommendations.
  - Channel auto-detection via transducer metadata and channel-name
    patterns.
  - Intelligent fallback: when only one flow channel is available, it
    is used for both event types (backward compatible).
  - Result metadata (`meta.flow_channels`) logs which sensor was used
    for which event type.

### Fixed

- Channel-name matching is now order-independent (earlier versions
  picked the first match, which could cause thermistor
  misclassification on devices that list both channels generically).

---

## [0.2.8] 

### Added

- **AHI confidence interval** with robustness grading.
  Every analysis now runs three scoring profiles simultaneously and
  reports the AHI as an interval rather than a point estimate.
  - **Profiles**: `strict`, `standard` (default), `sensitive`.
  - **Robustness grade**: `A` (all three profiles agree on severity
    — treatment decision unambiguous), `B` (two of three concordant
    — probable, clinical correlation recommended), `C` (all discordant
    — manual review recommended).
  - Output at `results["ahi_interval"]` with fields `strict`,
    `standard`, `sensitive`, and `robustness_grade`.
- **Breath-amplitude stability filter** (Fix 6).
  For each hypopnea candidate, the coefficient of variation of breath
  amplitudes in the surrounding four minutes is computed. Candidates
  with CV < 0.45 (stable, non-pathological breathing) are rejected
  as normal variability rather than true events.
  - Ablation on PSG-IPA SN4 (normal OSA): 56 false-positive hypopneas
    rejected, correcting Mild → Normal.
  - Ablation on PSG-IPA SN3 (severe OSA): 11 events rejected (−3 %),
    confirming the filter targets false positives rather than true
    pathology.

### Removed

- **3-second flow smoothing** removed from the standard profile.
  Ablation analysis on PSG-IPA SN1 identified 3-second smoothing as
  the dominant source of over-counting, bridging recovery breaths into
  continuous "reduced flow" segments and generating +54 false
  hypopneas on a single mild-OSA recording. The smoothing shifted
  severity classification from Mild to Moderate.
  - SN1 standard-profile AHI: 15.9 → 8.1 (−49 %).
  - SN2 standard-profile AHI: 21.9 → 9.3 (−57 %).
  - SN4 standard-profile AHI: 13.6 → 4.3 (−68 %).
  - SN3 (severe) standard-profile AHI: 55.6 → 53.8 (−3 %,
    true events preserved).
- `HYPOPNEA_SMOOTH_S` constant deprecated (now 0.0 for standard).

### Changed

- Scoring profiles module reorganised into a central
  `constants.SCORING_PROFILES` dictionary.
- `run_pneumo_analysis()` now accepts a `scoring_profile` parameter
  (default `"standard"`).
- Internal event-detection pipeline calls all three profiles in
  sequence and combines results into the interval/grade structure.

---

## [0.2.7] 

### Changed

- Stability release of the TECG and spectral-effort modules
  introduced in v0.2.4. Reference version cited in manuscript v25.
- Minor performance improvement in R-peak detection for noisy ECG:
  fallback to Pan-Tompkins when WFDB method fails.

### Fixed

- `ecg_effort.ecg_effort_assessment()` previously returned `None` when
  the ECG channel was short (<30 s); now returns a dict with
  `assessment="insufficient_data"` and no reclassification is applied.

---

## [0.2.6] 

### Fixed

- Edge case in `classify.classify_apnea_type()` where ECG-based Rule
  5b reclassification could conflict with Rule 0 (Hilbert
  phase-angle), producing inconsistent labels. Rule precedence now
  documented: 0 → 5 → 5b, with 5b only applied when Rule 5 produced
  an "uncertain" result.
- Minor numerical stability fix in Hilbert phase-angle computation
  for recordings with intermittent RIP channel dropouts.

---

## [0.2.4] 

### Added

- **ECG-derived effort classification** (new module
  `psgscoring/ecg_effort.py`).
  - **Transformed ECG (TECG)** method (Berry et al., *JCSM* 2019):
    QRS blanking + 30 Hz high-pass filtering to reveal inspiratory
    EMG bursts from intercostal muscles.
  - **Spectral effort classifier**: cardiac (0.8–2.5 Hz) vs.
    respiratory (0.1–0.5 Hz) power analysis on RIP bands during
    apnea events; flags cardiac dominance.
  - **Combined reclassification logic**: events reclassified as
    central when *both* TECG (no inspiratory bursts) *and* spectral
    analysis (cardiac spectral dominance) agree.
  - New output field `n_ecg_reclassified_central` in respiratory
    results.
- Public API: `ecg_effort_assessment`, `compute_tecg`,
  `detect_r_peaks`, `qrs_blanking`, `detect_inspiratory_bursts`,
  `spectral_effort_classifier`.

### Changed

- `pipeline.py`: ECG channel now extracted and passed to respiratory
  scoring when available; graceful degradation when absent.
- `respiratory.py`: TECG computed once per recording; the ECG
  assessment is passed to both apnea and hypopnea
  `classify_apnea_type()` calls.
- `classify.py`: ECG-based reclassification integrated as Rule 5b in
  the 7-rule decision tree.

### References

- Berry RB et al. Use of a transformed ECG signal to detect
  respiratory effort during apnea. *JCSM*. 2019;15(11):1653-1660.

---

## [0.2.3] 

### Notes

- Content-identical re-release of v0.2.2 for PyPI. The v0.2.2 package
  name was temporarily unavailable on PyPI at the time of publication;
  v0.2.3 was published with the same source to guarantee PyPI
  availability and avoid long-term ambiguity.

### Added

- `signal_quality.py` module: per-channel flat-line, clipping,
  disconnect, line-noise, and montage-plausibility checks.
- **Flattening-based RERA** detection (Hosselet et al. *AJRCCM*
  1998): sequences of ≥3 consecutive breaths with flattening index
  >0.30 spanning ≥10 s, terminated by an arousal.
- Dual-source RDI computation: `RDI = AHI + (FRI-RERA + flattening-RERA) / TST`.
- Hypopnea subtype counts in summary output: `n_hypopnea_obstr`,
  `n_hypopnea_central`, `n_hypopnea_mixed`.
- `assess_signal_quality()` added to public exports.

### Changed

- Pipeline now 11 steps (was 10): Step 1b added for signal-quality
  assessment, executed before event detection.

### References

- Hosselet J et al. Detection of flow limitation with a nasal
  cannula/pressure transducer system. *AJRCCM*. 1998;157(5):1461-1467.

---

## [0.2.2] 

### Added

- Initial implementation of signal-quality assessment and flattening
  RERA (see v0.2.3 notes for the content description; this version
  was tagged on GitHub but its PyPI publication was delayed to
  v0.2.3).

---

## [0.2.0] 

### Added

Initial public release of `psgscoring` as a standalone library,
extracted from the YASAFlaskified clinical platform.

**Core algorithms** (pure scipy / NumPy, no deep learning, no GPU):

- Square-root linearisation of nasal pressure (Bernoulli correction,
  Thurnheer et al. *AJRCCM* 2001).
- Dynamic 5-minute rolling baseline (95th percentile) with
  stage-specific blending.
- Hilbert envelope for instantaneous amplitude.
- MMSD artefact validation (Lee et al. 2008, κ = 0.78).
- Dual-sensor detection with exclusion masking.
- Temporally constrained SpO₂ coupling (Uddin et al. 2021).
- Two-pass Rule 1B hypopnea detection with breath-cycle validation.
- 7-rule apnea type classification (obstructive / central / mixed)
  with Hilbert phase-angle analysis.
- Two-phase arousal detection with spindle exclusion and
  cardiovascular reactivity (CVR) coupling.
- PLM scoring per AASM and WASM criteria (Zucconi 2006).
- Cheyne-Stokes detection via autocorrelation.

**Package**:

- 21 unit tests, example script, BSD-3 licence.
- GitHub Actions CI (Python 3.9 – 3.12).

### References

- Thurnheer R, Xie X, Bloch KE. Accuracy of nasal cannula pressure
  recordings. *AJRCCM*. 2001;164(10):1914-1919.
- Lee H et al. Detection of apneic events from single-channel nasal
  airflow. *Physiol Meas*. 2008;29:N37-N45.
- Uddin A et al. Automated detection of respiratory events during
  sleep from pulse oximetry and airflow signals. *Sleep Breath*.
  2021;25(1):127-138.
- Vallat R, Walker MP. An open-source, high-performance tool for
  automated sleep staging. *eLife*. 2021;10:e70092.

---

## Versions not on PyPI

The following version numbers appear in internal development history
but were never published as separate PyPI artefacts:

- **0.1.x** — pre-release development, internal only.
- **0.2.1** — skipped; improvements rolled into v0.2.2.
- **0.2.5** — skipped; improvements rolled into v0.2.6.
