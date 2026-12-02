"""Reporting tables and figures for Chapters 5 and 6.

Run scripts/make_report_tables.py to build every table and figure from
RESULTS/runs.jsonl.
"""

from hargap.report.tables import (
    eligible_runs,
    generate_table_rq1_gap,
    generate_table_rq2_rankings,
    generate_table_rq3_mitigations,
    rq3_verdict,
    subject_scores,
)
from hargap.report.figures import (
    set_matplotlib_style,
    plot_rq1_gap,
    plot_rq3_gains,
    plot_confusion_heatmap,
)

__all__ = [
    "eligible_runs",
    "generate_table_rq1_gap",
    "generate_table_rq2_rankings",
    "generate_table_rq3_mitigations",
    "rq3_verdict",
    "subject_scores",
    "set_matplotlib_style",
    "plot_rq1_gap",
    "plot_rq3_gains",
    "plot_confusion_heatmap",
]
