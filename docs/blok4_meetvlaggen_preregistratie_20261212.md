# Preregistratie — de vier meetvlaggen van de codelezing van 11-12-2026 op MESA (60 nachten)

Datum: 2026-12-12, geschreven vóór de meting (na één proefnacht om het script te toetsen; die nacht
zit in de steekproef en wordt niet anders behandeld). Opdracht van Bart: "ga door met blok 4".

## Vraag

Vier velden zijn gebouwd met default uit (`CHANGELOG.md`, blok 4). Elk herstelt een fout die op
synthetisch signaal is aangetoond. De vraag is wat ze op echte nachten doen: verandert er iets,
en zo ja, wordt de overeenstemming met de NSRR-referentie beter, gelijk of slechter?

## Steekproef en invoer

60 MESA-nachten, willekeurig getrokken uit de 2055 nachten met EDF en NSRR-annotatie
(`random.Random(20261212).shuffle`, de eerste 60; `docs/blok4_meetvlaggen_20261212/ids.txt`).
**Geen verse steekproef:** alle MESA-nachten zijn eerder gebruikt. Geen van de vier velden is op
MESA afgesteld. Geregistreerd in `/srv/DATA/MESA/gebruikte_mesa_ids.txt`.
NSRR-hypnogram en referentie `aasm15` via `validate_mesa.parse_nsrr`; EDF volledig geladen (dus
alle kanalen op 256 Hz, zoals in de kliniek). Profiel `aasm_v3_rec`, arousaldetector volgens het
profiel. psgscoring-werkboom op commit e67c61e. Z6: 8 workers, `systemd-run` CPUQuota 800 %, één
thread per proces, thermische bewaker 78 °C / 3 / 10 s.

## Armen (per nacht, zelfde raw, zelfde hypnogram)

| arm | veld | waarde |
|---|---|---|
| BASE | — | — |
| MARGE5 | `spo2_dropout_margin_s` | 5,0 |
| MARGE15 | `spo2_dropout_margin_s` | 15,0 |
| LOOKBACK | `desat_lookback_window` | True |
| VLOER | `single_channel_rhythm_amp_floor` | 0,15 |
| CSR | `csr_band_fixed_rate` | True |

## Uitkomsten en beslisregels (elk gepaard tegen BASE, Wilcoxon tweezijdig)

Een nacht waarop een arm faalt valt voor die arm uit; het aantal wordt gemeld.

1. **MARGE5 en MARGE15.** Primair: ΔF1 tegen `aasm15`. Secundair: Δ|AHI − AHI_ref|, Δmin-SpO2,
   het aantal nachten waarop de eventlijst verandert, en de samenhang met het aandeel
   SpO2-uitval.
   - *Veilig* als mediaan ΔF1 ≥ −0,002 én de gemiddelde |AHI-fout| niet meer dan 0,3 /u groeit.
   - *Beter* als bovendien ΔF1 > 0 met p < 0,05.
   - Kiezen tussen 5 en 15 op deze 60 nachten is afstellen; een keuze vraagt een tweede set.
2. **LOOKBACK.** De eventlijst mag niet veranderen (controle: identiek aan BASE). Primair: de
   absolute fout van de ODI tegen de NSRR-desaturaties (≥ 3 % en ≥ 4 %, begin in slaap, per uur
   TST). *Beter* als de absolute fout daalt met p < 0,05 op beide drempels; *slechter* als ze
   stijgt met p < 0,05 op een van beide; anders *geen uitspraak*. De NSRR-desaturaties zijn door
   een ander algoritme gemaakt: een verschil is een verschuiving, geen bewijs van juistheid.
3. **VLOER.** Het veld werkt alleen in de eenkanaalsfallback. Primair: de overeenstemming
   centraal/obstructief over apneus die een referentie-apneu overlappen. Gemeld wordt op
   hoeveel nachten iets verandert. Verandert er op minder dan 10 nachten iets, dan is de
   uitspraak *te weinig data op MESA* en hoort de meting op nachten met één afgekeurde band.
   Anders: *veilig* als de overeenstemming niet daalt (mediaan Δ ≥ 0), *beter* als ze stijgt met
   p < 0,05.
4. **CSR.** Er is geen CSR-referentie. Beschrijvend: hoe vaak `csr_detected` omslaat, hoe de
   periode verschuift, en wat dat doet met `n_csr_flagged`, de eventlijst, F1 en de
   subtype-overeenstemming. *Veilig* als mediaan ΔF1 ≥ −0,002 en de subtype-overeenstemming niet
   daalt.
5. **ECG-inspanningstoets (D2), alleen tellen in BASE.** Het aandeel aanroepen van
   `_get_ecg_assessment` waarin `ecg_effort_present` False is, en hoe vaak `evidence_strength`
   "dual" of "spectral_only" is. Verwachting uit de codelezing: vrijwel nooit False.

Geen enkele uitkomst zet een veld aan. De beslissing is aan Bart.
