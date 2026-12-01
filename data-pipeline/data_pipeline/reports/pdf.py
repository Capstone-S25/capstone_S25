"""Report PDFs, each locked with the reader's own password."""

import secrets
from datetime import date, datetime
from typing import Any

from fpdf import FPDF
from fpdf.enums import EncryptionMethod
from fpdf.fonts import FontFace

from data_pipeline.database.models import ReportKind

TITLES = {
    ReportKind.DAILY: "Daily report",
    ReportKind.WEEKLY: "Weekly report",
    ReportKind.CUSTOM: "Report",
}
HEADINGS = FontFace(emphasis="BOLD", fill_color=(235, 235, 235))


def report_password(staff_id: str, date_of_birth: date) -> str:
    """The password on a person's report PDFs: staff ID then DDMMYYYY.

    e.g. S0001 born 1 Jan 1990 -> "S000101011990". The exact format is
    still to be decided (Open Items); this is the one place it is set.
    """
    return f"{staff_id}{date_of_birth:%d%m%Y}"


def describe_period(start: date, end: date) -> str:
    if start == end:
        return f"{start:%d %b %Y}"
    return f"{start:%d %b} to {end:%d %b %Y}"


def _latin1(text: Any) -> str:
    return str(text).encode("latin-1", "replace").decode("latin-1")


def _label(name: str) -> str:
    return name.replace("_", " ").capitalize()


def _duration(seconds: int | None) -> str:
    if seconds is None:
        return "-"
    minutes, seconds = divmod(int(seconds), 60)
    hours, minutes = divmod(minutes, 60)
    if hours:
        return f"{hours} h {minutes} min"
    return f"{minutes} min {seconds} s" if minutes else f"{seconds} s"


def _table(pdf: FPDF, rows: list[list[Any]], widths: list[int]) -> None:
    pdf.set_font("Helvetica", size=9)
    with pdf.table(
        col_widths=widths,
        width=sum(widths),
        align="LEFT",
        headings_style=HEADINGS,
        line_height=5.5,
        text_align="LEFT",
    ) as table:
        for row in rows:
            table.row([_latin1(cell) for cell in row])
    pdf.ln(4)


def _section(pdf: FPDF, title: str) -> None:
    pdf.set_font("Helvetica", "B", 11)
    pdf.cell(0, 7, title, new_x="LMARGIN", new_y="NEXT")


def report_pdf(
    *,
    kind: ReportKind,
    period_start: date,
    period_end: date,
    summary: dict[str, Any],
    created_at: datetime,
    reader: str,
    password: str,
    incident_url,
) -> bytes:
    """Render a report as an A4 PDF that opens only with the given password.

    Args:
        kind: Report kind, for the title.
        period_start: First day covered.
        period_end: Last day covered, inclusive.
        summary: Figures from repositories.reports.build_summary.
        created_at: When the report was made.
        reader: Name printed as "Prepared for".
        password: Password needed to open the file (report_password).
        incident_url: Function from incident ID to its dashboard link.

    Returns:
        The PDF file's bytes, AES-256 encrypted.
    """
    pdf = FPDF(format="A4")
    pdf.set_encryption(
        owner_password=secrets.token_urlsafe(24),
        user_password=password,
        encryption_method=EncryptionMethod.AES_256,
    )
    pdf.set_title(f"{TITLES[kind]}, {describe_period(period_start, period_end)}")
    pdf.set_auto_page_break(auto=True, margin=14)
    pdf.add_page()

    pdf.set_font("Helvetica", "B", 18)
    pdf.cell(0, 10, TITLES[kind], new_x="LMARGIN", new_y="NEXT")
    pdf.set_font("Helvetica", size=10)
    for line in (
        describe_period(period_start, period_end),
        f"Prepared for {reader}. Made {created_at:%d %b %Y, %H:%M} UTC.",
    ):
        pdf.cell(0, 5.5, _latin1(line), new_x="LMARGIN", new_y="NEXT")
    pdf.ln(4)

    outcomes = summary["outcomes"]
    escalations = summary["escalations"]
    real_pct = summary["confirmed_real_pct"]
    _section(pdf, "Summary")
    _table(
        pdf,
        [
            ["Figure", "Value"],
            ["Incidents flagged", summary["incidents"]],
            [
                "Real incidents (accepted or escalated)",
                outcomes["accepted"] + outcomes["escalated"],
            ],
            ["False alarms (dismissed)", outcomes["dismissed"]],
            ["Waiting for review", outcomes["pending"]],
            ["Confirmed real", "-" if real_pct is None else f"{real_pct}%"],
            [
                "Escalations",
                f"{escalations['total']} ({escalations['open']} open, "
                f"{escalations['resolved']} resolved, "
                f"{escalations['dismissed']} dismissed)",
            ],
            [
                "Footage recorded",
                f"{summary['footage_hours']} h from "
                f"{summary['cameras_recording']} cameras",
            ],
            ["Median time to review", _duration(summary["median_review_seconds"])],
        ],
        [80, 90],
    )

    _section(pdf, "By severity")
    _table(
        pdf,
        [["Severity", "Incidents"]]
        + [[_label(k), v] for k, v in summary["by_severity"].items()],
        [60, 30],
    )
    if summary["by_type"]:
        _section(pdf, "By type")
        _table(
            pdf,
            [["Type", "Incidents"]]
            + [[_label(t["event_type"]), t["count"]] for t in summary["by_type"]],
            [60, 30],
        )
    if summary["by_camera"]:
        _section(pdf, "By camera")
        _table(
            pdf,
            [["Camera", "Incidents"]]
            + [[c["camera_id"], c["count"]] for c in summary["by_camera"]],
            [60, 30],
        )

    _section(pdf, "Per day")
    _table(
        pdf,
        [["Day", "Real", "False alarm", "Pending"]]
        + [
            [
                date.fromisoformat(d["date"]).strftime("%a %d %b"),
                d["real"],
                d["false"],
                d["pending"],
            ]
            for d in summary["per_day"]
        ],
        [40, 25, 25, 25],
    )

    _section(pdf, "Critical incidents")
    critical = summary["critical_incidents"]
    if not critical:
        pdf.set_font("Helvetica", "I", 10)
        pdf.cell(0, 6, "None in this period.", new_x="LMARGIN", new_y="NEXT")
        return bytes(pdf.output())
    pdf.set_font("Helvetica", size=9)
    widths = [18, 45, 30, 45, 40]
    with pdf.table(
        col_widths=widths,
        width=sum(widths),
        align="LEFT",
        headings_style=HEADINGS,
        line_height=5.5,
        text_align="LEFT",
    ) as table:
        table.row(["Clip", "Type", "Camera", "First seen (UTC)", "Outcome"])
        for item in critical:
            row = table.row()
            # The clip ID opens the incident page on the dashboard.
            row.cell(f"#{item['id']:03d}", link=incident_url(item["id"]))
            row.cell(_latin1(_label(item["event_type"])))
            row.cell(_latin1(item["camera_id"]))
            seen = datetime.fromisoformat(item["first_anomaly_at"])
            row.cell(f"{seen:%d %b %Y, %H:%M}")
            outcome = _label(item["outcome"])
            if item["settlement"]:
                outcome += f", {item['settlement']}"
            row.cell(_latin1(outcome))
    pdf.set_font("Helvetica", "I", 8)
    pdf.ln(2)
    pdf.cell(0, 5, "Click a clip ID to open it on the dashboard.")
    return bytes(pdf.output())
