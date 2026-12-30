"""XSS/SSRF-safe ReportLab PDF case exporter (FR-10 / Slot D).

Security guardrails:
- Every user-supplied text field is strictly XML/HTML-escaped (`html.escape(..., quote=True)`)
  and stripped of unsafe control characters before passing to ReportLab `Paragraph`.
- Images are accepted strictly as in-memory `bytes` (e.g. from `PhotoVault.read_working_verified`),
  never as URLs or arbitrary file paths — preventing SSRF and local file disclosure.
- All outputs carry the mandatory Human-in-the-Loop (HITL) disclaimer.
"""

from __future__ import annotations

import html
import io
import re
from dataclasses import dataclass, field
from datetime import datetime, timezone
from pathlib import Path
from typing import Optional, Sequence, Tuple

_CTRL_RE = re.compile(r"[\x00-\x08\x0b\x0c\x0e-\x1f\x7f]")


class ReportError(Exception):
    """Base exception for invalid PDF report input."""


class ReportDependencyError(ReportError):
    """Raised when ReportLab is not installed."""


def sanitize_plain_text(value: object) -> str:
    """Strip unsafe control characters for plain ReportLab Table cells and PDF metadata."""
    raw = "" if value is None else str(value)
    return _CTRL_RE.sub("", raw)


def escape_text(value: object) -> str:
    """Escape any value safely for ReportLab Paragraph XML and HTML contexts."""
    return html.escape(sanitize_plain_text(value), quote=True)


@dataclass(frozen=True)
class PhotoReportEntry:
    """Single photograph section in a forensic case PDF."""

    image_uuid: str
    view_label: str = "Unknown"
    raw_sha256_hash: str = ""
    working_sha256_hash: str = ""
    overall_quality: str = "Unknown"
    blur_score: Optional[float] = None
    lighting_score: Optional[float] = None
    contrast_score: Optional[float] = None
    warnings: Tuple[str, ...] = field(default_factory=tuple)
    thumbnail_bytes: Optional[bytes] = None  # In-memory bytes only (never URLs)

    def __post_init__(self) -> None:
        if self.thumbnail_bytes is not None and not isinstance(
            self.thumbnail_bytes, (bytes, bytearray)
        ):
            raise ReportError(
                "thumbnail_bytes must be in-memory bytes (URLs and paths are forbidden to prevent SSRF)."
            )


@dataclass(frozen=True)
class CaseReportData:
    """Structured case payload for PDF generation."""

    case_uuid: str
    case_number: str
    person_uuid: str
    case_type: str = "Investigation"
    notes: str = ""
    generated_by: str = "Unknown Reviewer"
    generated_at_utc: str = field(
        default_factory=lambda: datetime.now(timezone.utc).isoformat()
    )
    photos: Sequence[PhotoReportEntry] = field(default_factory=tuple)


def _import_reportlab():
    try:
        from reportlab.lib import colors  # type: ignore[import-untyped]
        from reportlab.lib.pagesizes import A4  # type: ignore[import-untyped]
        from reportlab.lib.styles import getSampleStyleSheet  # type: ignore[import-untyped]
        from reportlab.lib.units import cm  # type: ignore[import-untyped]
        from reportlab.platypus import (  # type: ignore[import-untyped]
            Image as RLImage,
            Paragraph,
            SimpleDocTemplate,
            Spacer,
            Table,
            TableStyle,
        )
    except ImportError as exc:
        raise ReportDependencyError(
            "ReportLab is required to export PDF reports (`pip install reportlab`)."
        ) from exc
    return colors, A4, getSampleStyleSheet, cm, RLImage, Paragraph, SimpleDocTemplate, Spacer, Table, TableStyle


def generate_case_pdf(
    report: CaseReportData,
    output_path: Optional[Path] = None,
) -> bytes:
    """Render an escaped forensic case report PDF and return its bytes.

    If `output_path` is provided, writes the PDF bytes there as well.
    """
    if not isinstance(report, CaseReportData):
        raise ReportError("report must be a CaseReportData instance.")

    (
        colors,
        A4,
        getSampleStyleSheet,
        cm,
        RLImage,
        Paragraph,
        SimpleDocTemplate,
        Spacer,
        Table,
        TableStyle,
    ) = _import_reportlab()

    buf = io.BytesIO()
    doc = SimpleDocTemplate(
        buf,
        pagesize=A4,
        leftMargin=1.8 * cm,
        rightMargin=1.8 * cm,
        topMargin=1.8 * cm,
        bottomMargin=1.8 * cm,
        title=f"Case Report {sanitize_plain_text(report.case_number)}",
        author=sanitize_plain_text(report.generated_by),
    )
    styles = getSampleStyleSheet()
    story = []

    story.append(Paragraph("Forensic Case Analysis Report", styles["Title"]))
    story.append(
        Paragraph(
            "<b>Operational Notice:</b> Academic/pilot prototype output. All similarity "
            "leads and quality indicators require mandatory Human-in-the-Loop (HITL) "
            "verification by an authorised reviewer.",
            styles["BodyText"],
        )
    )
    story.append(Spacer(1, 0.4 * cm))

    meta_rows = [
        ["Case Number", sanitize_plain_text(report.case_number)],
        ["Case UUID", sanitize_plain_text(report.case_uuid)],
        ["Person UUID", sanitize_plain_text(report.person_uuid)],
        ["Case Type", sanitize_plain_text(report.case_type)],
        ["Generated By", sanitize_plain_text(report.generated_by)],
        ["Generated At (UTC)", sanitize_plain_text(report.generated_at_utc)],
    ]
    meta_table = Table(meta_rows, colWidths=[4.5 * cm, 12.5 * cm])
    meta_table.setStyle(
        TableStyle(
            [
                ("BACKGROUND", (0, 0), (0, -1), colors.HexColor("#E8EEF5")),
                ("GRID", (0, 0), (-1, -1), 0.5, colors.grey),
                ("FONTNAME", (0, 0), (0, -1), "Helvetica-Bold"),
                ("FONTSIZE", (0, 0), (-1, -1), 9),
                ("VALIGN", (0, 0), (-1, -1), "TOP"),
            ]
        )
    )
    story.append(meta_table)
    story.append(Spacer(1, 0.4 * cm))

    if report.notes:
        story.append(Paragraph("Case Notes (Escaped)", styles["Heading2"]))
        story.append(Paragraph(escape_text(report.notes).replace("\n", "<br/>"), styles["BodyText"]))
        story.append(Spacer(1, 0.4 * cm))

    story.append(Paragraph(f"Photographic Records ({len(report.photos)})", styles["Heading2"]))
    if not report.photos:
        story.append(Paragraph("No photographs attached to this record.", styles["BodyText"]))
    else:
        for idx, photo in enumerate(report.photos, start=1):
            story.append(
                Paragraph(
                    f"{idx}. Image UUID: {escape_text(photo.image_uuid)} — "
                    f"View: {escape_text(photo.view_label)} — "
                    f"Quality: {escape_text(photo.overall_quality)}",
                    styles["Heading3"],
                )
            )
            if photo.thumbnail_bytes:
                try:
                    img_stream = io.BytesIO(bytes(photo.thumbnail_bytes))
                    story.append(
                        RLImage(img_stream, width=4.0 * cm, height=4.0 * cm, kind="proportional")
                    )
                except Exception as exc:
                    raise ReportError(
                        f"Broken or unreadable thumbnail for image_uuid={photo.image_uuid}."
                    ) from exc
                story.append(Spacer(1, 0.15 * cm))

            photo_rows = [
                ["Raw SHA-256", sanitize_plain_text(photo.raw_sha256_hash or "N/A")],
                ["Working SHA-256", sanitize_plain_text(photo.working_sha256_hash or "N/A")],
                [
                    "Blur / Lighting / Contrast",
                    sanitize_plain_text(
                        f"{photo.blur_score if photo.blur_score is not None else 'N/A'} / "
                        f"{photo.lighting_score if photo.lighting_score is not None else 'N/A'} / "
                        f"{photo.contrast_score if photo.contrast_score is not None else 'N/A'}"
                    ),
                ],
            ]
            pt = Table(photo_rows, colWidths=[4.5 * cm, 12.5 * cm])
            pt.setStyle(
                TableStyle(
                    [
                        ("GRID", (0, 0), (-1, -1), 0.5, colors.grey),
                        ("FONTSIZE", (0, 0), (-1, -1), 8),
                    ]
                )
            )
            story.append(pt)
            if photo.warnings:
                story.append(Paragraph("<b>Caveats / Warnings:</b>", styles["BodyText"]))
                for w in photo.warnings:
                    story.append(Paragraph(f"- {escape_text(w)}", styles["BodyText"]))
            story.append(Spacer(1, 0.35 * cm))

    doc.build(story)
    pdf_bytes = buf.getvalue()

    if output_path is not None:
        out = Path(output_path)
        out.parent.mkdir(parents=True, exist_ok=True)
        out.write_bytes(pdf_bytes)

    return pdf_bytes
