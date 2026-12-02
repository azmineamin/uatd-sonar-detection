"""Numbers published in the Sonar-FERT paper, and the LaTeX tables that compare them with ours.

Source: Sun & Lian, "Sonar-FERT", ICPR 2026, LNCS 16818, pp. 697-711,
doi 10.1007/978-3-032-31397-3_46. Values are transcribed unchanged, in percent, including
the ones that look wrong (see the notes in the report). Our values come from the shared
evaluator's metrics files; nothing of ours is typed here.

Imported by ``make_report_assets.py`` for ``--model sonar_fert``.
"""

from __future__ import annotations

from pathlib import Path

PAPER = "Sonar-FERT (paper)"
# Table 1: model -> (P, R, F1, mAP50, mAP50:95, Params M, GFLOPs, FPS); None = not reported
TABLE1 = {
    "test1": {
        "YOLOv5s": (82.9, 82.3, 82.6, 79.9, 36.8, 2.51, 7.08, 460.62),
        "YOLOv5m": (83.9, 81.5, 82.7, 79.7, 38.2, 25.07, 63.99, 155.18),
        "YOLOv8s": (83.7, 81.7, 82.7, 79.3, 37.3, 11.14, 28.45, 269.25),
        "YOLOv8m": (84.7, 81.9, 83.3, 79.3, 37.7, 25.86, 78.72, 138.37),
        "YOLO11s": (84.4, 81.8, 83.1, 80.2, 38.1, 9.43, 21.44, 273.00),
        "YOLO11m": (83.7, 80.1, 81.9, 79.7, 35.9, 20.06, 67.81, 134.59),
        "FLS Detector": (82.3, 75.7, 83.1, 75.6, None, 14.50, 57.20, 138.90),
        "FLSD-Net": (86.7, 81.9, 84.2, 80.3, None, 1.75, 5.40, 90.75),
        PAPER: (88.4, 86.9, 87.3, 83.6, 38.4, 26.94, 62.26, 100.03),
    },
    "test2": {
        "YOLOv5s": (83.5, 82.0, 82.7, 81.3, 37.1, 2.51, 7.08, 460.62),
        "YOLOv5m": (86.4, 84.8, 85.6, 84.4, 38.0, 25.07, 63.99, 155.18),
        "YOLOv8s": (83.7, 81.7, 82.7, 79.3, 37.3, 11.14, 28.45, 269.25),
        "YOLOv8m": (84.7, 81.9, 83.3, 79.3, 37.7, 25.86, 78.72, 138.37),
        "YOLO11s": (84.4, 81.8, 83.1, 80.2, 38.1, 9.43, 21.44, 273.00),
        "YOLO11m": (83.7, 80.1, 81.9, 79.7, 35.9, 20.06, 67.81, 134.59),
        "FLS Detector": (86.3, 84.6, 85.1, 80.9, None, 14.50, 57.20, 138.90),
        "FLSD-Net": (86.1, 84.1, 85.1, 83.7, None, 1.75, 5.40, 90.75),
        PAPER: (88.6, 87.4, 87.6, 84.7, 38.4, 26.94, 62.26, 100.03),
    },
}
# Table 1 rows that are identical on Test 1 and Test 2 in the paper (marked in our table)
IDENTICAL = [m for m in TABLE1["test1"] if TABLE1["test1"][m] == TABLE1["test2"][m]]

# Table 2 (Water Tank Marine Debris): P, R, F1, mAP50, mAP50:95, mAP small / medium / large
TABLE2 = {
    "YOLOv5s": (89.0, 87.1, 88.0, 89.2, 68.6, 49.5, 65.8, 67.2),
    "YOLOv5m": (87.4, 87.1, 87.3, 87.4, 66.7, 47.1, 62.3, 82.0),
    "YOLOv8s": (86.3, 90.8, 88.5, 88.7, 66.1, 53.0, 62.5, 67.6),
    "YOLOv8m": (87.9, 86.6, 87.3, 86.8, 67.2, 50.7, 62.6, 62.4),
    "YOLO11m": (87.4, 87.6, 87.4, 88.9, 68.4, 51.2, 64.9, 78.2),
    "YOLO11s": (88.1, 89.6, 88.8, 89.1, 68.5, 58.9, 64.5, 78.6),
    PAPER: (92.2, 89.3, 90.7, 89.3, 69.0, 55.0, 65.9, 83.1),
}

# Table 3 (ablation on UATD): P, R, F1, mAP50, mAP50:95, Params M, GFLOPs
ABLATION = ["RT-DETR baseline", "+ FMD-LKA", "+ FMD-LKA + EGA"]
TABLE3 = {
    "test1": [
        (85.7, 84.4, 84.7, 79.7, 36.9, 20.1, 61.196),
        (87.5, 84.7, 85.6, 80.7, 37.9, 21.6, 62.220),
        (88.4, 86.9, 87.3, 83.6, 38.4, 26.94, 62.260),
    ],
    "test2": [
        (87.0, 87.4, 86.9, 83.6, 37.4, 20.1, 61.196),
        (88.3, 87.3, 87.4, 84.3, 38.3, 21.6, 62.220),
        (88.6, 87.4, 87.6, 84.7, 38.4, 26.94, 62.260),
    ],
}
KEYS = ("P", "R", "F1", "mAP50", "mAP50_95")
HEAD = ["P", "R", "F1", "mAP50", "mAP50:95"]
LABEL = {"test1": "Test 1", "test2": "Test 2"}


def _n(x, d: int = 1) -> str:
    return "--" if x is None else f"{x:.{d}f}"


def _d(x: float) -> str:
    """Signed difference in points; a rounded zero has no sign."""
    return "$0.0$" if abs(x) < 0.05 else f"${x:+.1f}$"


def write_paper_tables(metrics: dict, n_params: int, gen: Path, write_table) -> None:
    """metrics: our shared-evaluator metrics per split (fractions)."""
    params = n_params / 1e6
    ours = {s: [100 * metrics[s][k] for k in KEYS] for s in LABEL}
    bf = lambda s: rf"\textbf{{{s}}}"  # noqa: E731

    # every row of Table 1 plus our run
    rows, mids = [], []
    for s in LABEL:
        if rows:
            mids.append(len(rows))
        for i, (m, v) in enumerate(TABLE1[s].items()):
            mark = r"$^\ddagger$" if m in IDENTICAL else ""
            mark = r"$^\S$" if (s, m) == ("test1", "FLS Detector") else mark
            cells = [*(_n(x) for x in v[:5]), _n(v[5], 2), _n(v[6], 2), _n(v[7], 1)]
            rows.append([LABEL[s] if i == 0 else "", m + mark, *cells])
        rows.append(
            ["", bf("Sonar-FERT (ours)"), *(bf(_n(x)) for x in ours[s]), bf(_n(params, 2))]
            + ["--", "--"]
        )
    write_table(
        gen / "tab_paper_table1.tex",
        "llrrrrrrrr",
        ["Split", "Model", *HEAD, "Params (M)", "GFLOPs", "FPS"],
        rows,
        mid=tuple(mids),
    )

    # difference: ours minus the paper's Sonar-FERT and its RT-DETR baseline (points)
    rows, mids = [], []
    for s in LABEL:
        if rows:
            mids.append(len(rows))
        full, base = TABLE1[s][PAPER][:5], TABLE3[s][0][:5]
        rows.append([LABEL[s], "Ours", *(_n(x) for x in ours[s])])
        rows.append(["", "Paper, Sonar-FERT", *(_n(x) for x in full)])
        rows.append(
            [
                "",
                bf("Ours $-$ paper"),
                *(_d(a - b) for a, b in zip(ours[s], full, strict=True)),
            ]
        )
        rows.append(
            [
                "",
                "Ours $-$ paper's RT-DETR",
                *(_d(a - b) for a, b in zip(ours[s], base, strict=True)),
            ]
        )
    write_table(
        gen / "tab_paper_delta.tex", "llrrrrr", ["Split", "Row", *HEAD], rows, mid=tuple(mids)
    )

    # Table 3 with our full model; our two smaller variants were built but not trained
    rows, mids = [], []
    for s in LABEL:
        if rows:
            mids.append(len(rows))
        for i, (name, v) in enumerate(zip(ABLATION, TABLE3[s], strict=True)):
            rows.append(
                [LABEL[s] if i == 0 else "", f"Paper: {name}", *(_n(x) for x in v[:5])]
                + [_n(v[5], 2), _n(v[6], 2)]
            )
        rows.append(
            ["", bf("Ours: + FMD-LKA + EGA"), *(bf(_n(x)) for x in ours[s])]
            + [bf(_n(params, 2)), "--"]
        )
    write_table(
        gen / "tab_paper_table3.tex",
        "llrrrrrrr",
        ["Split", "Configuration", *HEAD, "Params (M)", "GFLOPs"],
        rows,
        mid=tuple(mids),
    )

    # Table 2: another dataset, authors only
    rows = [[m, *(_n(x) for x in v)] for m, v in TABLE2.items()]
    rows.append([bf("Sonar-FERT (ours)"), *(["not run"] + ["--"] * 7)])
    write_table(
        gen / "tab_paper_table2.tex",
        "lrrrrrrrr",
        ["Model", *HEAD, r"mAP$_S$", r"mAP$_M$", r"mAP$_L$"],
        rows,
    )
