"""Unit tests for reports/pdf_exporter.py (escaping, SSRF guard, missing ReportLab)."""

from __future__ import annotations

import types
import unittest
from unittest.mock import patch

from reports import (
    CaseReportData,
    PhotoReportEntry,
    ReportDependencyError,
    ReportError,
    escape_text,
    generate_case_pdf,
)


def _make_fake_reportlab(captured_texts: list[str]):
    """Minimal ReportLab stub to verify escaping and flow without requiring reportlab."""
    colors = types.SimpleNamespace(HexColor=lambda c: c, grey="grey")
    platypus = types.SimpleNamespace()

    class _Paragraph:
        def __init__(self, text, style=None):
            captured_texts.append(text)
            self.text = text

    class _Table:
        def __init__(self, data, colWidths=None):
            for row in data:
                for cell in row:
                    captured_texts.append(str(cell))
        def setStyle(self, style):
            pass

    class _TableStyle:
        def __init__(self, cmds):
            pass

    class _Spacer:
        def __init__(self, w, h):
            pass

    class _Image:
        def __init__(self, stream, width=None, height=None, kind=None):
            pass

    class _Doc:
        def __init__(self, buf, **kwargs):
            self._buf = buf
            captured_texts.append(str(kwargs.get("title", "")))
            captured_texts.append(str(kwargs.get("author", "")))
        def build(self, story):
            self._buf.write(b"%PDF-1.4\n%stub\n")

    platypus.Paragraph = _Paragraph
    platypus.Table = _Table
    platypus.TableStyle = _TableStyle
    platypus.Spacer = _Spacer
    platypus.Image = _Image
    platypus.SimpleDocTemplate = _Doc

    styles_mod = types.SimpleNamespace(
        getSampleStyleSheet=lambda: {
            "Title": "T",
            "BodyText": "B",
            "Heading2": "H2",
            "Heading3": "H3",
        }
    )
    pagesizes_mod = types.SimpleNamespace(A4=(595, 842))
    units_mod = types.SimpleNamespace(cm=28.35)
    lib_mod = types.SimpleNamespace(colors=colors, pagesizes=pagesizes_mod, styles=styles_mod, units=units_mod)
    rl_mod = types.SimpleNamespace(lib=lib_mod, platypus=platypus)
    return {
        "reportlab": rl_mod,
        "reportlab.lib": lib_mod,
        "reportlab.lib.pagesizes": pagesizes_mod,
        "reportlab.lib.styles": styles_mod,
        "reportlab.lib.units": units_mod,
        "reportlab.platypus": platypus,
    }


class TestReportsExporter(unittest.TestCase):
    def test_escape_text_neutralises_xss_xml_and_control_chars(self) -> None:
        payload = '<script>alert("x")</script> & <img src=\'http://evil\'/>\x00\x07'
        escaped = escape_text(payload)
        self.assertNotIn("<script>", escaped)
        self.assertNotIn("<img", escaped)
        self.assertNotIn("\x00", escaped)
        self.assertNotIn("\x07", escaped)
        self.assertIn("&lt;script&gt;", escaped)
        self.assertIn("&amp;", escaped)
        self.assertIn("&quot;x&quot;", escaped)
        self.assertIn("&#x27;http://evil&#x27;", escaped)

    def test_ssrf_guard_rejects_url_or_path_for_thumbnail(self) -> None:
        with self.assertRaises(ReportError):
            PhotoReportEntry(
                image_uuid="img-1",
                thumbnail_bytes="http://169.254.169.254/latest/meta-data",  # type: ignore[arg-type]
            )

    def test_generate_case_pdf_escapes_all_user_fields(self) -> None:
        captured: list[str] = []
        report = CaseReportData(
            case_uuid="case-uuid-1",
            case_number="CASE/<script>1</script>",
            person_uuid="person-uuid-1",
            notes="Line1\n<para>inject</para> & \"quote\"",
            generated_by="<b>Officer</b>",
            photos=[
                PhotoReportEntry(
                    image_uuid="img-1",
                    view_label="Frontal",
                    raw_sha256_hash="a" * 64,
                    working_sha256_hash="b" * 64,
                    overall_quality="Good",
                    blur_score=142.5,
                    lighting_score=120.1,
                    contrast_score=55.3,
                    warnings=("Sharp <bg> warning",),
                )
            ],
        )
        with patch.dict("sys.modules", _make_fake_reportlab(captured)):
            pdf_bytes = generate_case_pdf(report)

        self.assertTrue(pdf_bytes.startswith(b"%PDF-"))
        joined = "\n".join(captured)
        self.assertNotIn("<script>", joined)
        self.assertNotIn("<para>", joined)
        self.assertNotIn("<b>Officer</b>", joined)
        self.assertIn("&lt;script&gt;1&lt;/script&gt;", joined)
        self.assertIn("&lt;para&gt;inject&lt;/para&gt;", joined)
        self.assertIn("Human-in-the-Loop", joined)

    def test_missing_reportlab_raises_dependency_error(self) -> None:
        report = CaseReportData(case_uuid="c1", case_number="N1", person_uuid="p1")
        with patch.dict("sys.modules", {"reportlab": None}):
            with self.assertRaises(ReportDependencyError):
                generate_case_pdf(report)


if __name__ == "__main__":
    unittest.main()
