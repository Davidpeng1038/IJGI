"""Section 3.4 - Table 3 (validation designs) and Section 3.8 - Figure 2 (two-phase procedure)."""
import pandas as pd
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch
from common import save_table, FIG, plot_style


def table3():
    rows = [
        ("Random five-fold", "Can the model fill in valuations in areas that already have many transactions?",
         "Mass valuation in existing markets; data cleaning", "Optimistic upper bound; benchmark"),
        ("Location-grouped / spatial-block five-fold", "Can unseen buildings or blocks within the same station area be valued?",
         "New developments within a station area", "Size of the optimism caused by spatial autocorrelation"),
        ("Temporal holdout / rolling origin", "Can past data predict future sales?", "Periodic revaluation; AVM updates",
         "Isolates temporal extrapolation"),
        ("Leave-one-city-out", "Can the model be transferred to another city?", "Extending a model across cities and counties",
         "Coarser spatial extrapolation"),
        ("LOSAO", "Can the model be used in a new, unseen station area?", "Planning of new hubs; development appraisal",
         "Core design for spatial extrapolation"),
        ("LOSAO + future period", "Can the model be deployed in a new station area at a future time?",
         "Valuation after a new hub opens", "Closest to deployment; used for calibration and the probe threshold"),
    ]
    t = pd.DataFrame(rows, columns=["Validation design", "Practical question answered", "Typical application", "Use in this study"])
    save_table(t, "Table03_validation_designs", note="AVM, automated valuation model; LOSAO, leave-one-station-area-out.")
    # Table S1-style operational definitions used by the code
    s1 = pd.DataFrame([
        ("random", "KFold(5, shuffle, seed 42)"), ("location", "GroupKFold(5) on rounded coordinates"),
        ("block", "GroupKFold(5) on 1-km TWD97 grid cells"), ("temporal", "train < final-20% date, test >= it"),
        ("temporal_may2024", "train < 2024-05-01"), ("rolling", "yearly origins 2018-2026, train on all earlier data"),
        ("loco", "leave one city/county out"), ("losao", "leave one station area out"),
        ("losao_future", "train on other areas before 2022-11-09; evaluate held-out area after it")],
        columns=["Design key", "Definition"])
    save_table(s1, "TableS1_design_definitions")


def box(ax, x, y, w, h, text, fc, fs=8.2, bold=False):
    ax.add_patch(FancyBboxPatch((x, y), w, h, boxstyle="round,pad=0.012,rounding_size=0.015", fc=fc, ec="#333", lw=0.8))
    ax.text(x + w / 2, y + h / 2, text, ha="center", va="center", fontsize=fs, wrap=True,
            fontweight="bold" if bold else "normal")


def arrow(ax, x0, y0, x1, y1, text=None, color="#333"):
    ax.annotate("", (x1, y1), (x0, y0), arrowprops=dict(arrowstyle="-|>", lw=1.0, color=color))
    if text:
        ax.text((x0 + x1) / 2 + 0.01, (y0 + y1) / 2, text, fontsize=7.3, va="center", color=color)


def figure2():
    plot_style()
    fig, ax = plt.subplots(figsize=(9.6, 6.6))
    ax.set_xlim(0, 1.04); ax.set_ylim(0, 1.03); ax.axis("off")
    A, B = "#DCE9F5", "#FBE5D3"
    xs, w = (0.02, 0.355, 0.69), 0.27
    ax.text(0.02, 1.0, "Phase A  Pre-deployment screening (no prices from the new area)", fontsize=9.5, fontweight="bold", color="#1F4E79")
    a_txt = ["A1  Transferability audit\nLOSAO on existing areas\nFailure: |level bias| ≥ 10%\nor relative MAPE ≥ 2",
             "A2  Applicability check\nDI / AOA, adversarial AUC\n(detect P(x) shift; blind to\nconditional shift)",
             "A3  Baseline prior\nnode–place + metropolitan\ncore; price-free prior with\nLOSO error interval"]
    for x, t in zip(xs, a_txt):
        box(ax, x, 0.72, w, 0.2, t, A)
    arrow(ax, xs[0] + w, 0.82, xs[1], 0.82); arrow(ax, xs[1] + w, 0.82, xs[2], 0.82)
    box(ax, 0.22, 0.585, 0.56, 0.08, "Decision A: provisional values with a wide interval, or none;\nno individual valuations", "#FFFFFF", 8)
    arrow(ax, xs[2] + w / 2, 0.72, 0.70, 0.665)
    ax.text(0.02, 0.495, "Phase B  Post-deployment monitoring\nand recalibration (local sales)", va="bottom",
            fontsize=9.5, fontweight="bold", color="#A04000")
    arrow(ax, 0.5, 0.585, 0.5, 0.485)
    b_txt = ["B1  Probe\nmean signed % error on 30\nlocal sales (random, last 12\nmonths) vs null distribution",
             "B2  Recalibration\nweighted retraining (weight 10)\nprovisional at k = 30,\nupdated at k = 100",
             "B3  Ex post evaluation\nlevel bias vs within-area\nstructure; ratio studies;\nrestore model if worse"]
    for x, t in zip(xs, b_txt):
        box(ax, x, 0.285, w, 0.2, t, B)
    arrow(ax, xs[0] + w, 0.385, xs[1], 0.385)
    ax.text(xs[0] + w + 0.032, 0.43, "|probe| > τ", fontsize=7.4, ha="center")
    ax.text(xs[0] + w + 0.032, 0.345, "τ = 20%", fontsize=7.4, ha="center")
    arrow(ax, xs[1] + w, 0.385, xs[2], 0.385)
    arrow(ax, xs[0] + w / 2, 0.285, xs[0] + w / 2, 0.205)
    ax.text(xs[0] + w / 2 + 0.01, 0.245, "|probe| ≤ τ", fontsize=7.4)
    box(ax, xs[0], 0.06, w + 0.03, 0.14, "Keep model; re-probe every\n30 new sales (enlarge the probe\nif |probe| is 15–25%)", "#FFFFFF", 7.8)
    box(ax, xs[1] + 0.06, 0.06, w + 0.25, 0.14, "Flag areas where many unit prices lie outside\nthe 1st–99th percentile of training prices\n(tree predictions bounded by training range)", "#FFFFFF", 7.8)
    # feedback B3 -> A1 routed around the right edge and the top
    c = "#777"
    ax.plot([xs[2] + w, 1.0, 1.0, xs[0] + w / 2], [0.385, 0.385, 0.95, 0.95], ls="--", lw=0.9, color=c)
    ax.annotate("", (xs[0] + w / 2, 0.925), (xs[0] + w / 2, 0.95), arrowprops=dict(arrowstyle="-|>", lw=0.9, color=c))
    ax.text(1.012, 0.80, "feedback to A1 for the next new area", rotation=90, va="center", fontsize=7.5, color="#555", style="italic")
    fig.savefig(FIG / "Figure02_two_phase_procedure.png", bbox_inches="tight")
    plt.close(fig)


if __name__ == "__main__":
    table3()
    figure2()
