"""
phenotype_plot.py — de ernstfiguur: AHI tegen hypoxic burden.

De AHI telt events (frequentie); de hypoxic burden weegt ze (duur en diepte van
de desaturatie). Twee patiënten met dezelfde AHI kunnen een heel verschillende
hypoxische last dragen. Deze figuur zet één studie in dat vlak, met een
referentiepopulatie als achtergrond.

Vereist matplotlib (``pip install psgscoring[plot]``); de import gebeurt pas bij
de aanroep, zodat de bibliotheek er zonder blijft werken.

Voor de endotypes bestaat er bewust geen xy-figuur: het zijn vier assen waarvan
er één een gevalideerde schaal heeft. Daarvoor dient de tabel uit
``beyond_ahi.endotype_clue_rows``.
"""
from __future__ import annotations

from typing import Iterable, Optional, Sequence

AHI_CLASS_BOUNDS = (5.0, 15.0, 30.0)
AHI_CLASS_LABELS = ("geen", "mild", "matig", "ernstig")
#: Ondergrens van de logaritmische assen. Waarden eronder (ook nul) komen op de
#: ondergrens te staan; de as noemt die tik "< 1".
LOG_FLOOR = 1.0
_LOG_TICKS_X = (5.0, 15.0, 30.0, 60.0, 120.0)
_LOG_TICKS_Y = (5.0, 20.0, 50.0, 150.0, 500.0)

_INK = "#1f2933"
_MUTED = "#6b7280"
_CLOUD = "#b6bcc6"
_GRID = "#e5e7eb"
_STUDY = "#b4462f"


def plot_severity_map(
    ahi: float,
    hypoxic_burden: Optional[float],
    reference: Optional[Iterable[Sequence[float]]] = None,
    burden_method: Optional[str] = None,
    reference_label: str = "referentiepopulatie",
    study_label: str = "deze studie",
    ax=None,
    scale: str = "linear",
    labels: Optional[dict] = None,
    decimal: str = ",",
):
    """Eén studie in het vlak AHI × hypoxic burden.

    Parameters
    ----------
    ahi, hypoxic_burden : de studie. Zonder burden is er geen punt te zetten:
        ``ValueError`` (een punt op nul zou als meting lezen).
    reference : iterable van (ahi, burden)-paren, met DEZELFDE burden-methode
        berekend als de studie. Paren met een ontbrekende waarde vallen weg.
    burden_method : komt in het aslabel. De burden bestaat in meerdere
        definities die op dezelfde opname sterk uiteenlopen
        (docs/hypoxic_burden_bevinding.md); zonder methode is de as niet te
        lezen.

    scale : ``"linear"`` of ``"log"``. Een klinische populatie is scheef
        verdeeld (eigen kliniek, n = 305: mediaan 31, maximum 783 %·min/u);
        op lineaire assen zit alles onder AHI 30 in de hoek. ``"log"`` geeft
        elke AHI-klasse ruimte. Waarden onder ``LOG_FLOOR`` komen op de
        ondergrens; het bijschrift toont altijd de echte waarde.

    labels : eigen bewoording (het verslag bestaat in meerdere talen).
        Sleutels: ``"x"``, ``"y"`` (mag ``{method}`` bevatten), ``"classes"``
        (vier namen) en ``"annotation"`` (met ``{ahi}`` en ``{burden}``).
        Wat ontbreekt, valt terug op de Nederlandse standaardtekst.
    decimal : decimaalteken in het bijschrift.

    De verticale lijnen zijn de AHI-klassegrenzen (5, 15, 30/u). Er staat
    bewust GEEN afkapwaarde op de burden-as: de gepubliceerde grenzen gelden
    voor de definitie van Azarbarzin en zijn cohortkwintielen.

    Returns
    -------
    matplotlib.figure.Figure
    """
    if ahi is None:
        raise ValueError("geen AHI: er is geen punt te zetten")
    if hypoxic_burden is None:
        raise ValueError("geen hypoxic burden: er is geen punt te zetten")
    if scale not in ("linear", "log"):
        raise ValueError(f"scale moet 'linear' of 'log' zijn, niet {scale!r}")
    import matplotlib.pyplot as plt
    log = scale == "log"
    lab_ = dict(labels or {})
    klassen = tuple(lab_.get("classes") or AHI_CLASS_LABELS)
    if len(klassen) != len(AHI_CLASS_LABELS):
        raise ValueError("labels['classes'] moet vier namen bevatten")

    def _p(v: float) -> float:
        return max(float(v), LOG_FLOOR) if log else float(v)

    ref = [(float(a), float(b)) for a, b in (reference or [])
           if a is not None and b is not None]

    if ax is None:
        fig, ax = plt.subplots(figsize=(6.4, 4.6), dpi=150)
    else:
        fig = ax.figure

    xs = [a for a, _ in ref] + [float(ahi)]
    ys = [b for _, b in ref] + [float(hypoxic_burden)]
    if log:
        x_min = y_min = LOG_FLOOR * 0.8
        x_max = max(130.0, max(xs) * 1.15)
        y_max = max(600.0, max(ys) * 1.6)
        ax.set_xscale("log")
        ax.set_yscale("log")
    else:
        x_min = y_min = 0.0
        x_max = max(40.0, max(xs) * 1.08)
        y_max = max(40.0, max(ys) * 1.12)

    for g in AHI_CLASS_BOUNDS:
        ax.plot([g, g], [y_min, y_max], color=_GRID, linewidth=1.0, zorder=1)
    grenzen = (x_min,) + AHI_CLASS_BOUNDS + (x_max,)
    for i, lab in enumerate(klassen):
        lo, hi = grenzen[i], grenzen[i + 1]
        if hi - lo <= 0:
            continue
        midden = (lo * hi) ** 0.5 if log else (lo + hi) / 2
        top = y_max / 1.12 if log else y_max * 0.985
        ax.text(midden, top, lab, ha="center", va="top",
                fontsize=8, color=_MUTED, zorder=2)

    if ref:
        ax.scatter([_p(a) for a, _ in ref], [_p(b) for _, b in ref], s=22,
                   color=_CLOUD, edgecolors="white", linewidths=0.6,
                   label=f"{reference_label} (n = {len(ref)})", zorder=3)
    ax.scatter([_p(ahi)], [_p(hypoxic_burden)], s=95, color=_STUDY,
               edgecolors="white", linewidths=1.6, label=study_label, zorder=5)
    naar_links = (float(ahi) > 45.0) if log else (float(ahi) > 0.7 * x_max)
    ax.annotate(
        str(lab_.get("annotation") or "AHI {ahi}/u\nburden {burden}").format(
            ahi=f"{float(ahi):.1f}".replace(".", decimal),
            burden=f"{float(hypoxic_burden):.1f}".replace(".", decimal)),
        (_p(ahi), _p(hypoxic_burden)),
        xytext=(-10 if naar_links else 10, 8), textcoords="offset points",
        ha="right" if naar_links else "left", va="bottom",
        fontsize=8.5, color=_INK, zorder=6,
        bbox={"facecolor": "white", "alpha": 0.85, "edgecolor": "none",
              "pad": 1.5})

    ax.set_xlim(x_min, x_max)
    ax.set_ylim(y_min, y_max)
    if log:
        from matplotlib.ticker import NullLocator
        onder = f"< {LOG_FLOOR:g}"
        ax.set_xticks((LOG_FLOOR,) + _LOG_TICKS_X)
        ax.set_xticklabels([onder] + [f"{t:g}" for t in _LOG_TICKS_X])
        ty = tuple(t for t in _LOG_TICKS_Y if t < y_max)
        ax.set_yticks((LOG_FLOOR,) + ty)
        ax.set_yticklabels([onder] + [f"{t:g}" for t in ty])
        ax.xaxis.set_minor_locator(NullLocator())
        ax.yaxis.set_minor_locator(NullLocator())
    ax.set_xlabel(lab_.get("x") or "AHI (events per uur slaap): frequentie",
                  color=_INK)
    methode = f", methode {burden_method}" if burden_method else ""
    if lab_.get("y"):
        ax.set_ylabel(str(lab_["y"]).format(method=burden_method or ""),
                      color=_INK)
    else:
        ax.set_ylabel(f"Hypoxic burden (%·min/u{methode}): dosis", color=_INK)
    for side in ("top", "right"):
        ax.spines[side].set_visible(False)
    for side in ("left", "bottom"):
        ax.spines[side].set_color(_MUTED)
    ax.tick_params(colors=_MUTED, labelsize=8.5)
    ax.legend(loc="lower right" if log else "upper left",
              bbox_to_anchor=(1.0, 0.02) if log else (0.0, 0.93), frameon=False,
              fontsize=8.5, labelcolor=_INK)
    fig.tight_layout()
    return fig
