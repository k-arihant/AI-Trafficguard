"""ReportLab generator for AI TrafficGuard complaint/evidence PDF drafts."""

from dataclasses import dataclass
from datetime import datetime, timezone
import os
from pathlib import Path
from typing import Optional

from reportlab.lib import colors
from reportlab.lib.pagesizes import A4
from reportlab.lib.styles import ParagraphStyle, getSampleStyleSheet
from reportlab.lib.units import mm
from reportlab.platypus import (
    Image as RLImage,
    Paragraph,
    SimpleDocTemplate,
    Spacer,
    Table,
    TableStyle,
)


@dataclass
class ComplaintReportContext:
    """All evidence, measurement, and audit fields required for a complaint PDF draft."""

    violation_id: str
    observation_id: str
    camera_id: str
    location_label: str
    road_segment: str
    event_timestamp_sec: float
    vehicle_class: str
    plate_text: str
    plate_raw_text: Optional[str]
    plate_confidence: float
    observation_review_status: str
    speed_kmph: float
    speed_limit_kmph: float
    excess_speed_kmph: float
    calibration_profile_id: str
    measurement_quality: str
    violation_review_status: str
    reviewed_by: Optional[str]
    reviewed_at: Optional[str]
    review_notes: Optional[str]
    video_filename: str
    video_file_hash: str
    evidence_image_path: Optional[str] = None
    plate_crop_path: Optional[str] = None
    api_lookup_status: str = "not_requested"
    registered_owner_name: Optional[str] = None
    registry_provider_name: Optional[str] = None
    registry_provider_reference: Optional[str] = None
    registry_lookup_timestamp: Optional[str] = None
    registry_is_simulation: bool = False
    notice_status: str = "draft"
    official_notice_number: Optional[str] = None
    generated_by: str = "OFFICER-01"


def _build_kv_table(rows, col_widths=(58 * mm, 114 * mm)) -> Table:
    table = Table(rows, colWidths=list(col_widths))
    table.setStyle(
        TableStyle(
            [
                ("BACKGROUND", (0, 0), (0, -1), colors.HexColor("#F1F5F9")),
                ("TEXTCOLOR", (0, 0), (-1, -1), colors.HexColor("#0F172A")),
                ("FONTNAME", (0, 0), (0, -1), "Helvetica-Bold"),
                ("FONTNAME", (1, 0), (1, -1), "Helvetica"),
                ("FONTSIZE", (0, 0), (-1, -1), 9),
                ("GRID", (0, 0), (-1, -1), 0.5, colors.HexColor("#CBD5E1")),
                ("VALIGN", (0, 0), (-1, -1), "TOP"),
                ("LEFTPADDING", (0, 0), (-1, -1), 6),
                ("RIGHTPADDING", (0, 0), (-1, -1), 6),
                ("TOPPADDING", (0, 0), (-1, -1), 4),
                ("BOTTOMPADDING", (0, 0), (-1, -1), 4),
            ]
        )
    )
    return table


def _safe_image_flowable(image_path: Optional[str], max_width: float, max_height: float):
    if not image_path or not os.path.exists(image_path):
        return None
    try:
        img = RLImage(image_path)
        if img.imageWidth <= 0 or img.imageHeight <= 0:
            return None
        scale = min(max_width / img.imageWidth, max_height / img.imageHeight, 1.0)
        img.drawWidth = img.imageWidth * scale
        img.drawHeight = img.imageHeight * scale
        return img
    except Exception:
        return None


def generate_complaint_pdf_draft(
    context: ComplaintReportContext,
    output_path: str,
) -> str:
    """Render a complaint/evidence PDF draft using ReportLab and return the output path."""
    target = Path(output_path)
    target.parent.mkdir(parents=True, exist_ok=True)

    generated_at = datetime.now(timezone.utc).strftime("%Y-%m-%d %H:%M:%S UTC")
    report_id = f"RPT-{context.violation_id}"
    is_issued = context.notice_status in {"issued", "served"}
    banner_label = (
        f"OFFICIAL NOTICE REFERENCE: {context.official_notice_number or 'ISSUED'}"
        if is_issued
        else "DRAFT — NOT ISSUED (FOR AUTHORIZED OFFICER REVIEW ONLY)"
    )

    styles = getSampleStyleSheet()
    title_style = ParagraphStyle(
        "TGTitle",
        parent=styles["Heading1"],
        fontSize=15,
        textColor=colors.HexColor("#0F172A"),
        spaceAfter=4,
    )
    section_style = ParagraphStyle(
        "TGSection",
        parent=styles["Heading2"],
        fontSize=11,
        textColor=colors.HexColor("#1E3A8A"),
        spaceBefore=10,
        spaceAfter=4,
    )
    body_style = ParagraphStyle(
        "TGBody",
        parent=styles["Normal"],
        fontSize=9,
        leading=12,
        textColor=colors.HexColor("#334155"),
    )
    banner_style = ParagraphStyle(
        "TGBanner",
        parent=styles["Normal"],
        fontName="Helvetica-Bold",
        fontSize=10,
        alignment=1,
        textColor=colors.HexColor("#991B1B") if not is_issued else colors.HexColor("#166534"),
    )

    doc = SimpleDocTemplate(
        str(target),
        pagesize=A4,
        leftMargin=18 * mm,
        rightMargin=18 * mm,
        topMargin=16 * mm,
        bottomMargin=16 * mm,
        title=f"AI TrafficGuard Evidence Draft - {context.violation_id}",
        author=context.generated_by,
    )

    story = []

    # 1. Header & DRAFT Banner
    story.append(Paragraph("AI TrafficGuard — Speed Violation Evidence & Complaint Draft", title_style))
    banner_tbl = Table([[Paragraph(banner_label, banner_style)]], colWidths=[172 * mm])
    banner_tbl.setStyle(
        TableStyle(
            [
                ("BACKGROUND", (0, 0), (-1, -1), colors.HexColor("#FEE2E2") if not is_issued else colors.HexColor("#DCFCE7")),
                ("BOX", (0, 0), (-1, -1), 1.0, colors.HexColor("#DC2626") if not is_issued else colors.HexColor("#16A34A")),
                ("TOPPADDING", (0, 0), (-1, -1), 6),
                ("BOTTOMPADDING", (0, 0), (-1, -1), 6),
            ]
        )
    )
    story.append(banner_tbl)
    story.append(Spacer(1, 6))

    # 2-5. Report, Case, Camera & Vehicle Identification
    story.append(Paragraph("1. Case & Observation Summary", section_style))
    case_rows = [
        ["Report ID / Generated", f"{report_id} | {generated_at} (by {context.generated_by})"],
        ["Violation ID / Observation ID", f"{context.violation_id} / {context.observation_id}"],
        ["Camera & Road Segment", f"{context.camera_id} — {context.location_label} ({context.road_segment})"],
        ["Event Timestamp (Video)", f"{context.event_timestamp_sec:.2f} s"],
        ["Vehicle Category", context.vehicle_class],
        [
            "Plate Reading & Confidence",
            f"{context.plate_text} (raw OCR: {context.plate_raw_text or 'N/A'}, "
            f"conf: {context.plate_confidence:.2f}, obs status: {context.observation_review_status})",
        ],
    ]
    story.append(_build_kv_table(case_rows))

    # 7-9. Speed Measurement & Calibration Integrity
    story.append(Paragraph("2. Speed Measurement & Calibration Profile", section_style))
    speed_rows = [
        ["Estimated Speed / Limit", f"{context.speed_kmph:.1f} km/h (limit: {context.speed_limit_kmph:.1f} km/h)"],
        ["Excess Speed", f"+{context.excess_speed_kmph:.1f} km/h"],
        ["Measurement Method", "Fixed-camera planar homography (road-contact displacement / elapsed time)"],
        ["Calibration Profile ID", context.calibration_profile_id],
        ["Measurement Quality Status", context.measurement_quality],
        ["Source Video & SHA-256", f"{context.video_filename} ({context.video_file_hash})"],
    ]
    story.append(_build_kv_table(speed_rows))

    # 10-11. Visual Evidence Crops
    story.append(Paragraph("3. Photographic Evidence", section_style))
    veh_img = _safe_image_flowable(context.evidence_image_path, max_width=78 * mm, max_height=50 * mm)
    plate_img = _safe_image_flowable(context.plate_crop_path, max_width=78 * mm, max_height=50 * mm)
    ev_cells = [
        [
            veh_img if veh_img else Paragraph("Vehicle evidence image not available", body_style),
            plate_img if plate_img else Paragraph("License plate crop not available", body_style),
        ],
        [
            Paragraph(f"Vehicle crop: {context.evidence_image_path or 'N/A'}", body_style),
            Paragraph(f"Plate crop: {context.plate_crop_path or 'N/A'}", body_style),
        ],
    ]
    ev_tbl = Table(ev_cells, colWidths=[86 * mm, 86 * mm])
    ev_tbl.setStyle(
        TableStyle(
            [
                ("GRID", (0, 0), (-1, -1), 0.5, colors.HexColor("#CBD5E1")),
                ("ALIGN", (0, 0), (-1, 0), "CENTER"),
                ("VALIGN", (0, 0), (-1, -1), "MIDDLE"),
                ("TOPPADDING", (0, 0), (-1, -1), 5),
                ("BOTTOMPADDING", (0, 0), (-1, -1), 5),
            ]
        )
    )
    story.append(ev_tbl)

    # 13-16. Registry Lookup & Officer Approval Audit
    story.append(Paragraph("4. Officer Review & Registered Owner Lookup", section_style))
    owner_text = context.registered_owner_name or "Unavailable (authorized department lookup not completed)"
    if context.registry_is_simulation and context.registered_owner_name:
        owner_text = f"{owner_text} — SIMULATION ONLY (not official data)"

    audit_rows = [
        ["Violation Review Status", f"{context.violation_review_status.upper()}"],
        ["Reviewed By / At", f"{context.reviewed_by or 'Pending'} | {context.reviewed_at or 'N/A'}"],
        ["Reviewer Notes", context.review_notes or "None recorded"],
        ["Registry API Lookup Status", context.api_lookup_status],
        ["Registered Owner (not driver)", owner_text],
        [
            "Registry Source & Reference",
            f"{context.registry_provider_name or 'N/A'} / {context.registry_provider_reference or 'N/A'} "
            f"({context.registry_lookup_timestamp or 'N/A'})",
        ],
        [
            "Notice Status / Reference",
            f"{context.notice_status.upper()} | Official Ref: {context.official_notice_number or 'Not issued'}",
        ],
    ]
    story.append(_build_kv_table(audit_rows))

    # 17. Disclaimer
    story.append(Paragraph("5. Evidentiary & Legal Disclaimer", section_style))
    story.append(
        Paragraph(
            "This document is an automated evidence-support draft prepared for authorized officer review. "
            "It is NOT a legally binding fine or official government notice unless formally approved and issued "
            "through the competent authority's dispatch workflow. A vehicle registration record identifies the "
            "registered owner only and does not independently establish who was driving at the time of the event.",
            body_style,
        )
    )

    doc.build(story)
    return str(target)
