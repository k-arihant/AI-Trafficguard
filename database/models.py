"""SQLAlchemy ORM models for AI TrafficGuard database."""

from datetime import datetime
from typing import Optional
from sqlalchemy import (
    Column,
    String,
    Integer,
    Float,
    Boolean,
    DateTime,
    ForeignKey,
    Text,
)
from sqlalchemy.orm import declarative_base, relationship

Base = declarative_base()


class Camera(Base):
    """Monitored camera source record."""
    __tablename__ = "cameras"

    id = Column(String(50), primary_key=True)
    camera_name = Column(String(100), nullable=False)
    location_label = Column(String(100), default="Highway Sector 4")
    road_segment = Column(String(100), default="Northbound Lane 1-2")
    camera_type = Column(String(50), default="fixed")  # fixed, moving, uploaded_video
    is_active = Column(Boolean, default=True)
    created_at = Column(DateTime, default=datetime.utcnow)

    videos = relationship("Video", back_populates="camera")
    observations = relationship("VehicleObservation", back_populates="camera")


class Video(Base):
    """Ingested traffic video metadata and processing state."""
    __tablename__ = "videos"

    id = Column(String(50), primary_key=True)
    camera_id = Column(String(50), ForeignKey("cameras.id"), nullable=False)
    filename = Column(String(255), nullable=False)
    storage_path = Column(String(500), nullable=False)
    file_hash = Column(String(64), nullable=False)
    fps = Column(Float, nullable=False)
    frame_width = Column(Integer, nullable=False)
    frame_height = Column(Integer, nullable=False)
    frame_count = Column(Integer, nullable=False)
    duration_seconds = Column(Float, nullable=False)
    uploaded_at = Column(DateTime, default=datetime.utcnow)
    processing_status = Column(String(50), default="processed")

    camera = relationship("Camera", back_populates="videos")
    observations = relationship("VehicleObservation", back_populates="video")


class VehicleObservation(Base):
    """Individual vehicle observation record matching Dashboard 1 specification."""
    __tablename__ = "vehicle_observations"

    id = Column(String(50), primary_key=True)  # e.g. OBS-0001
    video_id = Column(String(50), ForeignKey("videos.id"), nullable=False)
    camera_id = Column(String(50), ForeignKey("cameras.id"), nullable=False)
    track_id = Column(Integer, nullable=False)
    vehicle_class = Column(String(50), nullable=False)
    first_seen_timestamp = Column(Float, nullable=False)
    last_seen_timestamp = Column(Float, nullable=False)
    
    # Plate OCR Data
    plate_raw_text = Column(String(50), nullable=True)
    plate_clean_text = Column(String(50), nullable=True)
    plate_reviewed_text = Column(String(50), nullable=True)
    plate_confidence = Column(Float, nullable=True)
    
    # Speed Estimation Data
    estimated_speed_kmph = Column(Float, nullable=True)
    speed_quality_status = Column(String(50), default="valid")
    calibration_profile_id = Column(String(50), nullable=True)

    # Evidence File Paths
    evidence_image_path = Column(String(500), nullable=True)
    plate_crop_path = Column(String(500), nullable=True)

    # Review Lifecycle
    review_status = Column(String(50), default="unreviewed")  # unreviewed, verified, uncertain, rejected
    created_at = Column(DateTime, default=datetime.utcnow)

    video = relationship("Video", back_populates="observations")
    camera = relationship("Camera", back_populates="observations")
    violations = relationship("Violation", back_populates="observation")

    def to_dict(self):
        """Serialize observation to dictionary for Dashboard 1 display."""
        return {
            "id": self.id,
            "video_id": self.video_id,
            "camera_id": self.camera_id,
            "track_id": self.track_id,
            "vehicle_class": self.vehicle_class,
            "first_seen": round(self.first_seen_timestamp, 2),
            "last_seen": round(self.last_seen_timestamp, 2),
            "plate_raw_text": self.plate_raw_text,
            "plate_clean_text": self.plate_clean_text or "UNREADABLE",
            "plate_reviewed_text": self.plate_reviewed_text,
            "plate_confidence": round(self.plate_confidence, 2) if self.plate_confidence else 0.0,
            "estimated_speed_kmph": round(self.estimated_speed_kmph, 1) if self.estimated_speed_kmph else None,
            "speed_quality_status": self.speed_quality_status,
            "review_status": self.review_status,
            "evidence_image_path": self.evidence_image_path,
            "plate_crop_path": self.plate_crop_path,
            "created_at": self.created_at.strftime("%Y-%m-%d %H:%M:%S") if self.created_at else None,
        }


class Violation(Base):
    """Overspeeding violation case matching Dashboard 2 specification."""
    __tablename__ = "violations"

    id = Column(String(50), primary_key=True)  # e.g. VIOL-0001
    observation_id = Column(String(50), ForeignKey("vehicle_observations.id"), nullable=False)
    speed_kmph = Column(Float, nullable=False)
    speed_limit_kmph = Column(Float, nullable=False)
    excess_speed_kmph = Column(Float, nullable=False)
    event_timestamp = Column(Float, nullable=False)
    evidence_path = Column(String(500), nullable=True)
    calibration_profile_id = Column(String(50), nullable=False)
    measurement_quality = Column(String(50), default="valid")
    
    # Reviewer workflow
    review_status = Column(String(50), default="pending_review")  # pending_review, verified, rejected, needs_remeasurement
    reviewed_by = Column(String(100), nullable=True)
    reviewed_at = Column(DateTime, nullable=True)
    review_notes = Column(Text, nullable=True)

    # Department API & Notice Lifecycle (Phases 7, 8, 9)
    api_lookup_status = Column(String(50), default="not_requested")  # not_requested, authorized, successful, unavailable, failed
    registered_owner = Column(String(255), nullable=True)
    complaint_pdf_path = Column(String(500), nullable=True)
    notice_status = Column(String(50), default="draft")  # draft, approved, issued, served, cancelled, disputed

    created_at = Column(DateTime, default=datetime.utcnow)

    observation = relationship("VehicleObservation", back_populates="violations")

    def to_dict(self):
        return {
            "id": self.id,
            "observation_id": self.observation_id,
            "speed_kmph": round(self.speed_kmph, 1),
            "speed_limit_kmph": round(self.speed_limit_kmph, 1),
            "excess_speed_kmph": round(self.excess_speed_kmph, 1),
            "event_timestamp": round(self.event_timestamp, 2),
            "calibration_profile_id": self.calibration_profile_id,
            "measurement_quality": self.measurement_quality,
            "review_status": self.review_status,
            "reviewed_by": self.reviewed_by,
            "reviewed_at": self.reviewed_at.strftime("%Y-%m-%d %H:%M:%S") if self.reviewed_at else None,
            "review_notes": self.review_notes,
            "evidence_path": self.evidence_path,
            "api_lookup_status": self.api_lookup_status,
            "registered_owner": self.registered_owner,
            "complaint_pdf_path": self.complaint_pdf_path,
            "notice_status": self.notice_status,
            "created_at": self.created_at.strftime("%Y-%m-%d %H:%M:%S") if self.created_at else None,
        }


class AuditLog(Base):
    """Immutable audit trail for reviewer decisions, plate corrections, and notice lifecycle."""
    __tablename__ = "audit_logs"

    id = Column(Integer, primary_key=True, autoincrement=True)
    entity_type = Column(String(50), nullable=False)  # violation, observation, notice
    entity_id = Column(String(50), nullable=False)
    action = Column(String(50), nullable=False)  # STATUS_CHANGE, PLATE_CORRECTION, NOTE_ADDED, SPEED_REMEASURED
    performed_by = Column(String(100), nullable=False)
    old_value = Column(Text, nullable=True)
    new_value = Column(Text, nullable=True)
    notes = Column(Text, nullable=True)
    created_at = Column(DateTime, default=datetime.utcnow)

    def to_dict(self):
        return {
            "id": self.id,
            "entity_type": self.entity_type,
            "entity_id": self.entity_id,
            "action": self.action,
            "performed_by": self.performed_by,
            "old_value": self.old_value,
            "new_value": self.new_value,
            "notes": self.notes,
            "created_at": self.created_at.strftime("%Y-%m-%d %H:%M:%S") if self.created_at else None,
        }


class VehicleRegistryLookup(Base):
    """Audit-tracked department registry lookup records (Phase 8)."""
    __tablename__ = "vehicle_registry_lookups"

    id = Column(Integer, primary_key=True, autoincrement=True)
    violation_id = Column(String(50), ForeignKey("violations.id"), nullable=False)
    plate_submitted = Column(String(50), nullable=False)
    requesting_user_id = Column(String(100), nullable=False)
    provider_name = Column(String(100), nullable=False)
    provider_reference = Column(String(100), nullable=True)
    request_timestamp = Column(DateTime, nullable=False)
    response_timestamp = Column(DateTime, nullable=False)
    response_status = Column(String(50), nullable=False)  # successful, unavailable, denied, failed
    registered_owner_name = Column(String(255), nullable=True)
    permitted_vehicle_fields = Column(Text, nullable=True)  # JSON serialized permitted fields
    access_audit_reference = Column(String(120), nullable=False)
    is_simulation = Column(Boolean, default=False)

    def to_dict(self):
        return {
            "id": self.id,
            "violation_id": self.violation_id,
            "plate_submitted": self.plate_submitted,
            "requesting_user_id": self.requesting_user_id,
            "provider_name": self.provider_name,
            "provider_reference": self.provider_reference,
            "request_timestamp": self.request_timestamp.strftime("%Y-%m-%d %H:%M:%S") if self.request_timestamp else None,
            "response_timestamp": self.response_timestamp.strftime("%Y-%m-%d %H:%M:%S") if self.response_timestamp else None,
            "response_status": self.response_status,
            "registered_owner_name": self.registered_owner_name,
            "permitted_vehicle_fields": self.permitted_vehicle_fields,
            "access_audit_reference": self.access_audit_reference,
            "is_simulation": self.is_simulation,
        }


class Notice(Base):
    """Issued fine / violation notice record matching Dashboard 3 specification."""
    __tablename__ = "notices"

    id = Column(String(50), primary_key=True)  # e.g. NTC-0001
    violation_id = Column(String(50), ForeignKey("violations.id"), nullable=False, unique=True)
    official_notice_number = Column(String(100), nullable=False, unique=True)
    notice_type = Column(String(50), default="overspeeding_notice")
    amount = Column(Float, nullable=False)
    currency = Column(String(10), default="INR")
    issued_at = Column(DateTime, nullable=False)
    due_at = Column(DateTime, nullable=False)
    notice_status = Column(String(50), default="issued")  # issued, served, disputed, cancelled
    pdf_path = Column(String(500), nullable=True)
    approved_by = Column(String(100), nullable=False)
    created_at = Column(DateTime, default=datetime.utcnow)

    payments = relationship("Payment", back_populates="notice")

    def to_dict(self):
        return {
            "id": self.id,
            "violation_id": self.violation_id,
            "official_notice_number": self.official_notice_number,
            "notice_type": self.notice_type,
            "amount": round(self.amount, 2),
            "currency": self.currency,
            "issued_at": self.issued_at.strftime("%Y-%m-%d %H:%M:%S") if self.issued_at else None,
            "due_at": self.due_at.strftime("%Y-%m-%d %H:%M:%S") if self.due_at else None,
            "notice_status": self.notice_status,
            "pdf_path": self.pdf_path,
            "approved_by": self.approved_by,
        }


class Payment(Base):
    """Fine payment and authoritative reconciliation record (Phase 9)."""
    __tablename__ = "payments"

    id = Column(String(50), primary_key=True)  # e.g. PAY-0001
    notice_id = Column(String(50), ForeignKey("notices.id"), nullable=False)
    amount = Column(Float, nullable=False, default=0.0)
    payment_status = Column(String(50), default="pending")
    payment_reference = Column(String(120), nullable=True)
    payment_provider = Column(String(100), nullable=True)
    paid_at = Column(DateTime, nullable=True)
    reconciled_at = Column(DateTime, nullable=True)
    reconciliation_source = Column(String(80), nullable=False, default="system_issue")
    is_authoritative = Column(Boolean, default=False)
    recorded_by = Column(String(100), nullable=False)
    notes = Column(Text, nullable=True)
    created_at = Column(DateTime, default=datetime.utcnow)

    notice = relationship("Notice", back_populates="payments")

    def to_dict(self):
        return {
            "id": self.id,
            "notice_id": self.notice_id,
            "amount": round(self.amount, 2),
            "payment_status": self.payment_status,
            "payment_reference": self.payment_reference,
            "payment_provider": self.payment_provider,
            "paid_at": self.paid_at.strftime("%Y-%m-%d %H:%M:%S") if self.paid_at else None,
            "reconciled_at": self.reconciled_at.strftime("%Y-%m-%d %H:%M:%S") if self.reconciled_at else None,
            "reconciliation_source": self.reconciliation_source,
            "is_authoritative": self.is_authoritative,
            "recorded_by": self.recorded_by,
            "notes": self.notes,
        }

