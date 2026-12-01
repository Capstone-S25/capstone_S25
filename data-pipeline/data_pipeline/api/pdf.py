"""Build PDF files for the dashboard's export buttons.

Uses fpdf2's built-in Helvetica, which covers Latin-1 only; other
characters are replaced with "?" rather than failing the export.
"""

from collections.abc import Sequence
from datetime import datetime

from fpdf import FPDF
from fpdf.fonts import FontFace

from data_pipeline.api.schemas.review_history import ReviewHistoryItem

HISTORY_COLUMNS = (
    ("ID", 14),
    ("Incident", 60),
    ("Camera", 30),
    ("Date & time (UTC)", 40),
    ("Severity", 24),
    ("Outcome", 24),
    ("Reviewed by", 26),
    ("Reviewed at (UTC)", 40),
)


def _latin1(text: str) -> str:
    return text.encode("latin-1", "replace").decode("latin-1")


def _when(moment: datetime) -> str:
    # TODO: Show the site's time zone once settings exist; UTC for now.
    return moment.strftime("%d %b %Y, %H:%M")


def review_history_pdf(
    items: Sequence[ReviewHistoryItem],
    *,
    total: int,
    filters: Sequence[str],
    generated_at: datetime,
    generated_by: str,
) -> bytes:
    """Render review history rows as a landscape A4 table.

    Args:
        items: Rows to print, in table order.
        total: Number of rows matching the filters; more than len(items)
            when the export was capped, which the header then says.
        filters: Human-readable filter descriptions, e.g. "Outcome: accepted".
        generated_at: When the export was made.
        generated_by: Name of the user who made it.

    Returns:
        The PDF file's bytes.
    """
    pdf = FPDF(orientation="landscape", format="A4")
    pdf.set_title("Review history")
    pdf.set_auto_page_break(auto=True, margin=12)
    pdf.add_page()

    pdf.set_font("Helvetica", "B", 16)
    pdf.cell(0, 9, "Review history", new_x="LMARGIN", new_y="NEXT")
    pdf.set_font("Helvetica", size=9)
    shown = (
        f"{total} reviewed clips"
        if len(items) == total
        else f"First {len(items)} of {total} reviewed clips"
    )
    lines = [
        f"Exported {_when(generated_at)} UTC by {generated_by}. {shown}.",
        "Filters: " + ("; ".join(filters) if filters else "none"),
    ]
    for line in lines:
        pdf.cell(0, 5, _latin1(line), new_x="LMARGIN", new_y="NEXT")
    pdf.ln(3)

    if not items:
        pdf.set_font("Helvetica", "I", 10)
        pdf.cell(0, 8, "No reviewed clips match these filters.")
        return bytes(pdf.output())

    pdf.set_font("Helvetica", size=8)
    with pdf.table(
        col_widths=[width for _, width in HISTORY_COLUMNS],
        headings_style=FontFace(emphasis="BOLD", fill_color=(235, 235, 235)),
        line_height=5,
        text_align="LEFT",
        repeat_headings=1,
    ) as table:
        table.row([name for name, _ in HISTORY_COLUMNS])
        for item in items:
            incident = item.event_type.replace("_", " ")
            if item.corrected_type:
                incident += f" (corrected: {item.corrected_type.replace('_', ' ')})"
            table.row(
                [
                    _latin1(cell)
                    for cell in (
                        f"#{item.id:03d}",
                        incident,
                        item.camera_id,
                        _when(item.first_anomaly_at),
                        item.severity.capitalize(),
                        item.outcome.capitalize(),
                        f"User {item.reviewer_id}",
                        _when(item.reviewed_at),
                    )
                ]
            )
    return bytes(pdf.output())
