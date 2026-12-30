"""Structured, XSS/SSRF-safe case PDF report generation (Slot D / FR-10)."""

from .pdf_exporter import (
    CaseReportData,
    PhotoReportEntry,
    ReportDependencyError,
    ReportError,
    escape_text,
    generate_case_pdf,
    sanitize_plain_text,
)

__all__ = [
    "CaseReportData",
    "PhotoReportEntry",
    "ReportDependencyError",
    "ReportError",
    "escape_text",
    "generate_case_pdf",
    "sanitize_plain_text",
]
