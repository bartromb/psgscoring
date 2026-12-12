# Resultaat — de vier meetvlaggen op MESA (60 nachten), 12-12-2026

Hoort bij `docs/blok4_meetvlaggen_preregistratie_20261212.md`. Ruwe rijen, analysescript en
uitvoer staan in `docs/blok4_meetvlaggen_20261212/` (`analyse.py`, `analyse_uitvoer.md`,
`samenvatting.json`); de ruwe rijen staan buiten git (zie `RUWE_RIJEN.txt` daar).

## Uitvoering

- 60 van 60 nachten met uitvoer, geen enkele arm mislukt. Bibliotheek zoals op commit e67c61e
  (HEAD tijdens de meting was 2541aff, dat alleen script en preregistratie toevoegt), profiel
  `aasm_v3_rec`, 8 workers, thermische bewaker greep niet in (piek 75 °C, drempel 78 °C).
- De notitie is onafhankelijk nagerekend vanuit de ruwe rijen; twee nachten zijn in een vers
  proces herdraaid (één met de armen in omgekeerde volgorde) en gaven identieke rijen.
- Geen verse steekproef (zie preregistratie). Geen van de vier velden is op MESA afgesteld.
- BASE op deze 60 nachten: mediane F1 0,398 tegen `aasm15`, mediane AHI-fout −5,83 /u.
- Mediaan 13,3 % van het SpO2-kanaal is uitval (niet-eindig of buiten 50–100 %), gerekend over
  de hele opname, dus inclusief de stukken vóór en na de nacht.
- Eén nacht (TST 3,4 u, 49 % SpO2-uitval) geeft in elke arm nul events tegen 23 in de referentie.
  Waarom is niet onderzocht; de nacht telt gewoon mee.

## Oordeel per vlag volgens de vooraf vastgelegde regels

| vlag | oordeel | kern |
|---|---|---|
| `spo2_dropout_margin_s` = 5 | **veilig**, niet beter | ΔF1 mediaan 0,0000 (4 beter / 2 slechter, p = 0,60); gemiddelde AHI-fout 11,22 → 11,26 /u |
| `spo2_dropout_margin_s` = 15 | **veilig**, niet beter | ΔF1 mediaan 0,0000 (7 / 3, p = 0,33); 11,22 → 11,29 /u |
| `desat_lookback_window` | **geen uitspraak** | eventlijst identiek op 60/60; ODI3-fout 2,20 → 2,00 (p = 0,78); ODI4-fout 1,61 → 1,90 (p = 0,056) |
| `single_channel_rhythm_amp_floor` = 0,15 | **te weinig data op MESA** | verandert iets op 2 nachten (regel vraagt ≥ 10) |
| `csr_band_fixed_rate` | **veilig** | eventlijst, F1 en subtype-overeenstemming identiek op 60/60 |

Geen enkele vlag haalt *beter*. Geen enkele vlag is aangezet.

## Per vlag

### SpO2-marge rond uitval

- De eventlijst verandert op 6 (5 s) en 11 (15 s) van de 60 nachten, samen −11 en −23 events.
  Alle veranderingen vallen op nachten met meer dan 1 % uitval (6/54 en 11/54; 0/6 daaronder).
- ODI3 verschuift nauwelijks: gemiddeld −0,04 en −0,09 /u, grootste verschil 0,7 en 1,7 /u.
- De oordelen *veilig* zeggen weinig: 54 en 49 van de 60 nachten veranderen niet, dus de
  mediaan ΔF1 moest nul zijn. De slechtste nacht verliest 0,019 F1; alle verdwenen events zijn
  hypopneeën; de AHI-fout groeit per nacht hoogstens 0,6 en 0,9 /u. De p-waarden zijn de normale
  benadering (exact op de niet-nulverschillen: 0,69 en 0,375).
- Zes nachten hebben minder dan 1 % uitval; "0/6 verandert" is dus geen bewijs van samenhang.

**Secundaire uitkomst, de grootste bevinding van deze meting: de minimum-SpO2.**

- De minimum-SpO2 verandert op 13 nachten. Op 12 van de 60 nachten (20 %) geeft BASE een minimum
  van 50,0–50,2 %, precies de ondergrens van het geldige bereik. Met 5 s marge liggen die twaalf
  minima tussen 72,7 en 92,7 %.
- **Oorzaak (nagekeken op het ruwe signaal van twee van die nachten): het opsampelen bij het
  laden, niet de sensor.** Het opgenomen SpO2-kanaal (1 Hz) springt bij uitval in één sample van
  0 naar 95 of 85, zonder tussenwaarde. MNE sampelt het kanaal op naar 256 Hz en schiet rond die
  stap door (waarden van −27 tot 107). De 50 % is een waarde uit dat doorschot die net binnen
  het geldige bereik valt.
- Het minimum van de geldige slaapsamples op 1 Hz is op die twee nachten 74 en 78 %. Met 5 s
  marge geeft de 256 Hz-reeks 73,1 en 75,9 %: lager dan het opgenomen minimum, dus 5 s laat nog
  doorschot staan. Met 15 s is het 81,9 en 79,7 %: hoger dan het opgenomen minimum, dus 15 s
  knipt ook echte (of twijfelachtige) lage waarden vlak bij een uitval weg.
- De marge verhelpt dus een symptoom, en geen van beide waarden doet het zuiver. Het eigenlijke
  herstel hoort bij het laden: het SpO2-kanaal niet met doorschot opsampelen (of na het laden
  terugbrengen naar de opgenomen waarden).
- Niet onderzocht: de andere tien nachten op 50 %, een dertiende nacht die verandert zonder de
  ondergrens te raken (87,7 → 91,6), en twee nachten met een BASE-minimum van 60,0 en 63,5 % die
  met de marge niet veranderen.
- Op drie nachten verschilt 5 s van 15 s (75,9/79,7, 73,1/81,9 en 92,7/92,8 %).
- Kiezen tussen 5 en 15 s op deze nachten is afstellen (preregistratie); dat vraagt een tweede set.
- De telling "BASE ≤ 50,5 %" en de inspectie van het ruwe signaal zijn achteraf toegevoegd.
  Δmin-SpO2 stond als secundaire uitkomst in de preregistratie.

### Terugkijkend venster voor desaturaties

- Raakt de respiratoire events niet (identiek op 60/60), zoals bedoeld.
- De ODI daalt gemiddeld: ODI3 −0,22 /u (lager op 32 nachten, hoger op 24), ODI4 −0,64 /u (lager
  op 39, hoger op 13).
- Tegen de NSRR-desaturaties: op 3 % geen verschil in fout (28 nachten beter, 28 slechter); op
  4 % groeit de fout op 30 nachten en krimpt ze op 22, en de bias gaat van −0,54 naar −1,18 /u.
  De mediane fout op 4 % gaat van 0,74 naar 1,21 /u. Tweezijdig p = 0,056 (0,074 als de
  nulverschillen meetellen), dus volgens de regel geen uitspraak, maar de richting op 4 % is
  ongunstig. De daling van de gemiddelde fout op 3 % komt van enkele nachten; de mediaan is 0.
- De NSRR-desaturaties komen van een ander algoritme; dit is een verschuiving, geen bewijs.

### Amplitudevloer in de eenkanaalsfallback

- 57 nachten draaien bilateraal, 2 op één kanaal, 1 "unreliable". Het veld kan dus maar op
  2 nachten iets doen, en doet dat ook: op elk van beide wordt één apneu die BASE goed
  obstructief noemde centraal (6/6 → 5/6 en 7/7 → 6/7). Daarnaast krijgen vier hypopneeën een
  ander subtype (drie naar `hypopnea_central`, één naar `hypopnea_uncertain`). Samen zes events;
  aantal en tijden blijven gelijk.
- Zes events op twee nachten is geen uitspraak. De richting op de apneus is wel negatief.
- De meting hoort op nachten met één afgekeurde band (kliniekdata of PSG-IPA).

### Vaste bandbreedte voor Cheyne-Stokes

- `csr_detected`: 6/60 in BASE, 3/60 met de vlag (3 keer ja → nee, 0 keer nee → ja). Het aantal
  CSR-gevlagde events gaat van 351 naar 200. De nachten waar CSR blijft houden exact hun periode.
- Het oordeel *veilig* is leeg: de vlag raakt alleen `csr_detected` en `n_csr_flagged`, niet de
  eventlijst, dus de regel kon niet falen.
- Achteraf bekeken: de drie nachten waar CSR blijft hebben 15, 77 en 56 centrale apneus; de drie
  waar ze vervalt hebben er 0, 10 en 0 (één daarvan: 207 hypopneeën en 112 CSR-gevlagde events
  zonder centrale apneu; dat is ook een eenkanaalsnacht). Dat past bij minder vals-positieven, maar er is geen CSR-referentie en
  het zijn zes nachten.

### ECG-inspanningstoets (D2), alleen geteld

- 16 645 aanroepen op 60 nachten. `ecg_effort_present` is 119 keer False (0,71 %), verspreid over
  36 nachten; hoogstens 17 op één nacht. `evidence_strength` is één keer "dual", nooit
  "spectral_only".
- De verwachting uit de codelezing klopt: de toets zegt vrijwel altijd "inspanning aanwezig".
  Ter vergelijking: van de 825 apneus die een referentie-apneu overlappen noemt de referentie er
  170 centraal. Of de 119 keer False terecht zijn, is niet onderzocht.

## Wat dit niet zegt

- Niets over kliniekdata. Of kliniek-EDF's bij uitval ook in één stap naar 0 gaan en hetzelfde
  doorschot krijgen, is niet gemeten.
- Niets over de juistheid van de minimum-SpO2 of van de CSR-uitspraak: voor geen van beide is
  er een referentie in deze meting.
- De amplitudevloer en de CSR-vlag zijn op MESA nauwelijks te toetsen (2 en 6 nachten).

## Beslissingen voor Bart

1. Minimum-SpO2: op een vijfde van de MESA-nachten is ze een artefact van het opsampelen. De
   marge verbergt dat maar herstelt het niet zuiver. Voorstel: eerst nagaan of kliniek-EDF's het
   ook hebben, dan het herstel bij het laden bouwen en meten; de marge tot dan uit laten.
2. `desat_lookback_window`: geen winst aangetoond, lichte ongunstige richting op 4 %. Laten staan.
3. `single_channel_rhythm_amp_floor`: meten op nachten met één afgekeurde band.
4. `csr_band_fixed_rate`: veilig, beschrijvend gunstig; vraagt nachten met bekende CSR.
5. ECG-toets: herontwerp is gerechtvaardigd door de telling, maar is een eigen project.
