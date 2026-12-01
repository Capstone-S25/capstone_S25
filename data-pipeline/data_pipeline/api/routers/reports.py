from datetime import UTC, datetime
from typing import Annotated

from fastapi import APIRouter, Depends, HTTPException, Query, Request, Response, status
from sqlalchemy.orm import Session

from data_pipeline.api.auth import CurrentUser, require_admin
from data_pipeline.api.database import get_db
from data_pipeline.api.schemas.reports import (
    ReportDetail,
    ReportGenerate,
    ReportListItem,
    ReportPage,
)
from data_pipeline.database.models import Report, ReportKind, User
from data_pipeline.database.repositories import reports as repository
from data_pipeline.reports.pdf import report_password, report_pdf

# Reports are for admins (API List section 11).
router = APIRouter(
    prefix="/api/v1/reports",
    tags=["reports"],
    dependencies=[Depends(require_admin)],
)

DbSession = Annotated[Session, Depends(get_db)]
Admin = Annotated[CurrentUser, Depends(require_admin)]


def _list_item(report: Report) -> ReportListItem:
    return ReportListItem(
        id=report.id,
        kind=report.kind,
        period_start=report.period_start,
        period_end=report.period_end,
        created_at=report.created_at,
        created_by=report.created_by,
        incidents=report.summary["incidents"],
    )


def _detail(report: Report) -> ReportDetail:
    return ReportDetail(**_list_item(report).model_dump(), summary=report.summary)


def _get(db: Session, report_id: int) -> Report:
    report = repository.get_report(db, report_id)
    if report is None:
        raise HTTPException(status.HTTP_404_NOT_FOUND, "Report not found")
    return report


@router.get("", response_model=ReportPage)
def list_reports(
    db: DbSession,
    kind: ReportKind | None = None,
    page: Annotated[int, Query(ge=1)] = 1,
    page_size: Annotated[int, Query(ge=1, le=100)] = 20,
) -> ReportPage:
    """List daily, weekly and custom reports, latest period first (API List #47).

    Daily and weekly reports are made automatically each morning (UTC).
    """
    reports, total = repository.list_reports(
        db, kind=kind, limit=page_size, offset=(page - 1) * page_size
    )
    return ReportPage(
        items=[_list_item(r) for r in reports],
        total=total,
        page=page,
        page_size=page_size,
    )


@router.get("/{report_id}", response_model=ReportDetail)
def get_report(db: DbSession, report_id: int) -> ReportDetail:
    """One report with all its figures, for the Workload summary page (#48)."""
    return _detail(_get(db, report_id))


@router.get(
    "/{report_id}/download",
    response_class=Response,
    responses={200: {"content": {"application/pdf": {}}}},
)
def download_report(
    request: Request, db: DbSession, admin: Admin, report_id: int
) -> Response:
    """Download your own copy of a report as a password-locked PDF (#49).

    The password is your staff ID followed by your date of birth as
    DDMMYYYY. 409 if your account has no staff ID or date of birth.
    """
    report = _get(db, report_id)
    account = db.get(User, admin.id)
    if account is None or not account.staff_id or not account.date_of_birth:
        raise HTTPException(
            status.HTTP_409_CONFLICT,
            "Your account needs a staff ID and date of birth to lock the PDF",
        )
    content = report_pdf(
        kind=report.kind,
        period_start=report.period_start,
        period_end=report.period_end,
        summary=report.summary,
        created_at=report.created_at,
        reader=account.name,
        password=report_password(account.staff_id, account.date_of_birth),
        incident_url=request.app.state.notification_settings.incident_url,
    )
    filename = (
        f"{report.kind}-report-{report.period_start:%Y%m%d}"
        f"-{report.period_end:%Y%m%d}.pdf"
    )
    return Response(
        content,
        media_type="application/pdf",
        headers={"Content-Disposition": f'attachment; filename="{filename}"'},
    )


@router.post("/generate", response_model=ReportDetail, status_code=201)
def generate_report(db: DbSession, admin: Admin, body: ReportGenerate) -> ReportDetail:
    """Make a report for any date range up to today (#50)."""
    if body.date_to > datetime.now(UTC).date():
        raise HTTPException(
            status.HTTP_422_UNPROCESSABLE_CONTENT, "date_to cannot be in the future"
        )
    report = repository.create_report(
        db, ReportKind.CUSTOM, body.date_from, body.date_to, created_by=admin.id
    )
    db.flush()
    db.refresh(report)
    return _detail(report)
