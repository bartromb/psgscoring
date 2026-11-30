# Voorbij de AHI: fenotype- en endotypematen uit de standaard-PSG

Stand 29-11-2026. Aanleiding: de voordracht "OSA: one size does not fit all"
(UZ Gent, 2026) en een literatuursearch naar wat daarvan uit een
routine-PSG te berekenen is.

Alles in deze notitie is een **rapportmaat**: geen enkele verandert een index,
een event of een detectiestap.

## 1. Wat er gebouwd is

| Maat | Functie | Uitvoer | Bron |
|---|---|---|---|
| Hypoxic burden uit de oximetrie alleen (2 % en 3 %) | `spo2.compute_hypoxic_burden_oximetry` | `hypoxic_burden_variants["oximetry"]`, `["oximetry_3pct"]` | Esmaeili 2023 |
| Hypoxic burden, gepubliceerde eventgebonden definitie: sinds 29-11 het gerapporteerde getal op de klinische profielen | `spo2.compute_hypoxic_burden(baseline_method="azarbarzin")` (bestond) | `hypoxic_burden_variants["azarbarzin"]` | Azarbarzin 2019 |
| ΔHR (pulsrespons) | `ancillary.compute_event_delta_hr` | `delta_hr`, `heart_rate.summary.event_delta_hr_bpm` | Azarbarzin 2021 |
| Endotype-aanwijzingen | `beyond_ahi.compute_endotype_clues`, `endotype_clue_rows` | `endotype_clues` | Edwards 2014 (score), rest beschrijvend |
| Arousal burden | `beyond_ahi.compute_arousal_burden` | `arousal_burden`, `arousal.summary.arousal_burden_pct` | Shahrbabaki 2021 |
| Ventilatory burden: bron en methode rechtgezet | `ventilation.VB_METHOD`, `VB_NORMATIVE_MAX_APPLIES` | `respiratory.summary.ventilatory_burden_method` | Parekh 2023 |
| Ernstfiguur AHI × hypoxic burden | `phenotype_plot.plot_severity_map` | matplotlib-figuur | — |

Tests: `tests/test_beyond_ahi.py`.

## 2. Wat elk getal betekent, en wat de bibliotheek zelf kiest

### 2.1 Hypoxic burden: drie getallen naast elkaar

**Beslissing Bart 29-11-2026:** het gerapporteerde getal
(`hypoxic_burden`, `spo2.summary.hypoxic_burden`) volgt op alle profielen
behalve `mesa_shhs` en `chicago_1999` de gepubliceerde definitie
(profielveld `hypoxic_burden_method = "azarbarzin"`). Tot dan was het de eigen
methode `percentile`, die niet te vergelijken is met gepubliceerde grenzen
(`hypoxic_burden_bevinding.md`). **Het getal in het rapport daalt hierdoor op
de meeste nachten** (zie §2.7: vaak rond de helft). Alle definities staan
naast elkaar in `hypoxic_burden_variants`:

- `percentile`: de eigen methode (het gerapporteerde getal tot 0.39.0).
- `azarbarzin`: de gepubliceerde eventgebonden definitie. SpO2-segmenten van
  alle events gesynchroniseerd op het eventeinde en gemiddeld; het zoekvenster
  is het interval tussen de twee pieken van die kromme; basislijn = hoogste
  SpO2 in de 100 s vóór het eventeinde. Alleen voor deze definitie gelden de
  gepubliceerde grenzen.
- `oximetry` (2 %) en `oximetry_3pct`: zonder eventlijst. Automatisch gevonden
  desaturaties, gesynchroniseerd op het dal, zelfde venstergedachte.

Keuzes van de bibliotheek in de oximetrieversie (de methodesectie van Esmaeili
is niet gelezen, alleen het abstract):

- de pieken zijn de eerste pieken links en rechts van het dal, niet het globale
  maximum van ±60 s;
- overlappende vensters stoppen halverwege twee dalen, zodat geen seconde twee
  keer telt;
- het venster dekt minstens de hele gedetecteerde desaturatie;
- basislijn = hoogste SpO2 in de 100 s vóór het dal;
- dezelfde signaaltoets als de eventgebonden burden (sinds 0.40.1; tot 0.40.0 een
  vast plafond van 150 %·min/u, zie `hypoxic_burden_signaaltoets_20261130.md`).

**Het niveau is niet uitwisselbaar.** De drempel van 2 % vindt veel meer
desaturaties dan er events gescoord worden. De waarde van de oximetrieversie
zit in haar onafhankelijkheid van de respiratoire scoring.

**Fout in het bestaande venster, en het herstel.**
`_ensemble_search_window` vlakt de gemiddelde kromme af met
`np.convolve(..., mode="same")`. Dat vult de randen met nullen aan, zodat de
eerste en laatste samples kunstmatig laag uitkomen en het "dal" van de kromme
altijd op een rand van het segment ligt. Gevolg: het venster loopt tot aan de
rand (−60 of +60 s) of valt terug op −30/+30 s, ook op een schone opname met
alleenstaande events. Gemeten: een rand op 4 van 5 PSG-IPA-opnames en 8 van 12
MESA-nachten, vijf keer een venster dat vóór het eventeinde ophoudt.

**Beslissing Bart 29-11-2026: hersteld.** `window_method="flanking"` is de
standaard van `compute_hypoxic_burden`: afvlakking met randopvulling, het
eerste dal ná het eventeinde dat minstens half zo diep is als het diepste, en
de eerste piek links en rechts ervan. De uitvoer meldt `window_method` en
`window_source` ("ensemble" of "fallback"). Het oude venster blijft oproepbaar
als `window_method="global"`, alleen om eerdere metingen na te spelen; de
tabellen in `hypoxic_burden_bevinding.md` zijn met dat oude venster gemaakt.
Het nieuwe venster is een reconstructie van figuur 1 van Azarbarzin, niet
ertegen geverifieerd. Twee eigenschappen om te kennen: de regel "half zo diep"
is een harde grens (een eerste dal op 45 % van een later, dieper dal wordt
overgeslagen), en zonder desaturatie in de gemiddelde kromme (minder dan 0,5 %)
valt het venster terug op −30/+30 s.

**Grens van de oximetrieversie.** Aanhoudende hypoxemie is geen desaturatie:
van een daling die langer dan ongeveer twee minuten op het dal blijft, telt
alleen het begin. T90 meet de rest.

### 2.2 ΔHR en hartslagstijging zijn twee maten

| | ΔHR (Azarbarzin 2021) | hartslagstijging (Huang 2026) |
|---|---|---|
| teller | hoogste puls ná het event, in een patiënt-eigen venster | hoogste puls van onset tot 15 s na het einde |
| aftrek | laagste puls tijdens het event | gemiddelde van de 60 s vóór het event |
| uitvoer | `delta_hr` | `hr_surge` |

De vensterconstructie van ΔHR is een reconstructie (de oorspronkelijke
methodesectie was niet bereikbaar). De pulsreeksen van alle events in slaap
worden gesynchroniseerd op het eventeinde en gemiddeld; het dal van die kromme
wordt gezocht rond het eventeinde (−20 tot +5 s) en vandaar de eerste piek. Het
venster loopt van het dal, maar nooit van vóór het eventeinde, tot even ver
voorbij de piek. Stijgt de gemiddelde kromme minder dan 1 bpm, dan geldt 0 tot
30 s (`window_source` = "fallback").

Gemeten op vier MESA-nachten: het dal ligt 5 tot 9 s vóór het eventeinde, de
stijging vlakt af rond +10 tot +15 s en bedraagt 1,5 tot 3 bpm. Een scherpe
piek is er niet. Een eerste versie zocht het hoogste punt tot +45 s en koos op
twee nachten een venster dat pas 11 of 21 s na het einde begon.

Twee voorbehouden bij het getal:

- De gepubliceerde grenzen (laag ≤ 5,8, hoog > 10,1 bpm in SHHS; > 9,4 bpm in
  de gepoolde RCT-analyse) horen bij de oorspronkelijke constructie. Het
  rapport toont het getal, geen risicolabel.
- Een maximum min een minimum is nooit negatief. Ruis zonder respons geeft een
  positief getal (2 bpm ruis op 1 Hz: ongeveer 7 bpm).

### 2.3 Endotype-aanwijzingen

Eén gevalideerde score, de rest beschrijvend (veld `evidence`):

- **Lage arousaldrempel** (`validated_score`): Edwards. Eén punt voor AHI < 30,
  laagste SpO2 > 82,5 %, hypopneufractie > 58,3 %; twee of meer = lage
  arousaldrempel waarschijnlijk. Alleen bij AHI ≥ 5 en met oximetrie.
  Afgeleid op manueel gescoorde studies; de hypopneufractie hangt af van de
  hypopneuregel van het profiel. Niet-onderverdeelde apneus vallen buiten de
  AHI en de fractie; boven 20 % daarvan draagt het blok een `caveat`.
- **Loop gain** (`descriptive`): aandeel centrale en gemengde events,
  Cheyne-Stokes-minuten, NREM-AHI / REM-AHI. Geen getal voor loop gain: het
  klinische voorspelmodel van Schmickl haalt r = 0,48. Let op: de
  Cheyne-Stokes-detector meet periodiciteit en slaat ook aan op regelmatig
  terugkerende obstructieve events.
- **Collapsibiliteit** (`descriptive`): apneufractie, aandeel obstructieve
  apneus, positioneel OSA, hypoxic burden.
- **Spierrespons** (`descriptive`): REM-AHI / NREM-AHI.
- **Eventduur**: aantal, gemiddelde, mediaan per type en per stadium.

De centrale-instabiliteitsindex (`postprocess`) hoort hier **niet** bij: die
meet hoe gevoelig de classificatie is voor het scoringsprofiel, niet de
ademhalingsregulatie.

### 2.4 Arousal burden

Cumulatieve arousalduur / slaaptijd × 100. Gepubliceerd bovenste kwartiel:
> 8,5 % (mannen), > 6,5 % (vrouwen). De maat steunt op de eindtijden van de
arousals; onze detector is gevalideerd op het vinden van arousals, niet op hun
eindtijd, en de grenzen komen van manuele scoring. Er wordt per seconde
geteld: overlappende arousals één keer, en alleen seconden in slaap.

### 2.5 Ventilatory burden

De maat is van Parekh, Ayappa en Rapoport (AJRCCM 2023), niet van de groep
waaraan de docstring ze toeschreef. Onze berekening (piek van de genormeerde
envelope per teug, tegen een adaptieve basislijn, alleen teugen in slaap) is
niet het gepubliceerde algoritme (gemiddelde flow in het middelste derde van
de inspiratie, tegen de 10 voorgaande niet-flowgelimiteerde teugen, alle
teugen). De grens van 25 % is voor ons getal niet aangetoond.

### 2.6 De figuren

- **AHI × hypoxic burden**: één studie tegen een referentiepopulatie. De
  referentie moet met dezelfde burden-methode berekend zijn. Geen afkapwaarde
  op de burden-as.
- **Endotypes**: een tabel (`endotype_clue_rows`), geen xy-figuur en geen vier
  balken. Maar één van de vier assen heeft een gevalideerde schaal.

## 2.7 Controle op echte opnames (29-11-2026)

Geen validatie, wel een controle dat de getallen plausibel zijn: 5
PSG-IPA-opnames en 12 MESA-nachten (hergebruik, geregistreerd), profiel
`aasm_v3_rec`, niets afgesteld.

- **ΔHR**: patiënt-eigen venster op 12 van 12 MESA-nachten (begin 0 tot 1 s,
  einde 14 tot 36 s na het eventeinde); nachtwaarden 5,9 tot 11,1 bpm. PSG-IPA
  heeft geen pulskanaal: geen getal, met reden.
- **Hypoxic burden, drie getallen** (11 MESA-nachten onder het plafond):
  het vroegere rapportgetal (`percentile`) ligt op 9 van de 11 nachten boven de
  variant `azarbarzin`, vaak rond het dubbele (bijvoorbeeld 69 tegen 22 en 132
  tegen 53). Spearman tussen `azarbarzin` en de oximetrieversie: 0,52 (2 %) en
  0,59 (3 %); gepubliceerd is 0,81 op duizenden opnames. Met elf nachten is dat
  geen uitspraak over de methode.
- De oximetrieversie ligt op elke nacht hoger dan `azarbarzin`, op één nacht
  bijna vijf keer (150 tegen 32 bij AHI 14): veel desaturaties van 2 % zonder
  gescoord event.
- Op één PSG-IPA-opname begint het venster van `azarbarzin` pas 33 s na het
  eventeinde. Niet uit te maken of dat een trage circulatie is of een verkeerd
  gekozen dal.
- **Arousal burden**: 1,5 tot 13,2 %.
- **Edwards-score**: 2 of 3 op alle nachten met AHI 5 tot 30; 0 op de twee
  nachten met AHI boven 50.

Voorbeeld van de ernstfiguur: `figures/ernstfiguur_voorbeeld_20261129.png`.

## 3. Wat niet gebouwd is, en waarom

- **Volledige endotypering (PUP, Sands/Terrill)**: loop gain, arousaldrempel,
  Vpassive, Vactive uit een model op de nasale druk. Hoge inspanning; code en
  licentie niet teruggevonden; **geen validatie op volledig automatisch
  gescoorde PSG's** (open vraag in het ATS-statement van 2025). Dit is een
  onderzoeksvraag, geen rapportmaat.
- **PWAD-index**: een lage index is het risicosignaal; de drempels zijn
  toestelafhankelijk.
- **PSG-clusters (Zinchuk 2018)**: clustercentra niet overdraagbaar.
- **Flow-shape-modellen** (flow:drive, plaats van collaps): coëfficiënten in
  supplementen, geen open code, vragen ongefilterde DC-gekoppelde nasale druk.
- **Ventilatory burden volgens Parekh**: niet herbouwd; alleen de bron en het
  label zijn rechtgezet.

## 4. Nog niet geleverd

De velden staan in de bibliotheek. YASAFlaskified leest ze nog niet: rapport
en resultaatpagina tonen ze pas na een release van psgscoring en een aanpassing
in YASAFlaskified. De referentiepopulatie voor de ernstfiguur (de eigen
kliniek) vraagt de burden per studie van de server.

## 5. Bronnen

Nagelezen op het niveau dat tussen haakjes staat: [V] volledige tekst, [A]
abstract, [T] alleen titel en citatie.

Hypoxic burden
- Azarbarzin A e.a. Eur Heart J 2019;40:1149. doi 10.1093/eurheartj/ehy624 [V]
- Esmaeili N e.a. Ann Am Thorac Soc 2023. doi 10.1513/AnnalsATS.202303-248OC [A]
- Trzepizur W e.a. AJRCCM 2022. doi 10.1164/rccm.202105-1274OC [A]
- Pinilla L e.a. Eur Respir J 2023. doi 10.1183/13993003.00828-2023 [A]
- Azarbarzin A e.a. Eur Heart J 2026;47:2077. doi 10.1093/eurheartj/ehaf447 [V, deels]
- He S e.a. IEEE EMBC 2023. doi 10.1109/EMBC40787.2023.10340410 [A]
- Parekh A. Curr Opin Pulm Med 2024. doi 10.1097/MCP.0000000000001122 [V]
- Cohen O e.a. (ATS-workshop) Ann Am Thorac Soc 2025;22:1. doi 10.1513/AnnalsATS.202409-981ST [A]
- Mari e.a. Sleep Med 2026. doi 10.1016/j.sleep.2026.109354 [A]

Hartslag en pleth
- Azarbarzin A e.a. AJRCCM 2021;203:1546. doi 10.1164/rccm.202010-3900OC [A]
- Messineo L e.a. Hypertension 2024. doi 10.1161/HYPERTENSIONAHA.123.22444 [V]
- Huang Z e.a. JACC Asia 2026. doi 10.1016/j.jacasi.2026.08.040 [A]
- Solelhac G e.a. AJRCCM 2023;207:1620. doi 10.1164/rccm.202206-1223OC [V]

Ventilatie, eventduur, arousals
- Parekh A e.a. AJRCCM 2023;208:1216. doi 10.1164/rccm.202301-0109OC [V]
- Labarca G e.a. AJRCCM 2023;208:802. doi 10.1164/rccm.202209-1808OC [A]
- Butler MP e.a. AJRCCM 2019;199:903. doi 10.1164/rccm.201804-0758OC [A]
- Borker PV e.a. AJRCCM 2021. doi 10.1164/rccm.202005-1808OC [A]
- Shahrbabaki SS e.a. Eur Heart J 2021;42:2088. doi 10.1093/eurheartj/ehab151 [V]

Endotypes
- Edwards BA e.a. AJRCCM 2014;190:1293. doi 10.1164/rccm.201404-0718OC [A]
- Zinchuk A e.a. J Clin Sleep Med 2018. doi 10.5664/jcsm.7112 [A]
- Schmickl CN e.a. BMC Pulm Med 2022. doi 10.1186/s12890-022-01950-y [V]
- Terrill PI e.a. Eur Respir J 2015. doi 10.1183/09031936.00062914 [A]
- Sands SA e.a. AJRCCM 2018;197:1187. doi 10.1164/rccm.201707-1435OC [A]
- Sands SA e.a. Sleep 2018. doi 10.1093/sleep/zsx183 [A]
- Finnsson E e.a. Sleep 2021. doi 10.1093/sleep/zsaa168 [V]
- Tolbert TM e.a. Sleep 2023. doi 10.1093/sleep/zsad058 [A]
- Tolbert TM e.a. (ATS research statement) AJRCCM 2025;211:1562. doi 10.1164/rccm.202507-1574ST [V]
- Edwards BA e.a. Sleep Med 2025;126:260. doi 10.1016/j.sleep.2024.12.021 [A]
- Eckert DJ. Drugs 2026;86:143. doi 10.1007/s40265-025-02268-9 [A]
- Op de Beeck S e.a. Ann Am Thorac Soc 2025;22:1567. doi 10.1513/AnnalsATS.202408-871OC [A]
- Op de Beeck S e.a. Eur Respir J 2024. doi 10.1183/13993003.00261-2024 [A]

Fenotypes
- Zinchuk AV e.a. Thorax 2018;73:472. doi 10.1136/thoraxjnl-2017-210431 [A]
- Mokhlesi B e.a. AJRCCM 2014. doi 10.1164/rccm.201406-1136OC [A]
- Aurora RN e.a. AJRCCM 2018. doi 10.1164/rccm.201706-1112OC [A]
- Keenan BT e.a. Sleep 2025. doi 10.1093/sleep/zsaf082 [A]

Niet aan een bron getoetst: de definitie "REM-AHI / NREM-AHI ≥ 2" voor
REM-predominant OSA (in gebruik in `_compute_phenotypes`) en de klasseregels
van APOC.
