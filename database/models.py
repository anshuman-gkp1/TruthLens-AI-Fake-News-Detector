"""
=============================================================================
PHASE 8 — database/models.py  (SQLAlchemy ORM Models)
=============================================================================
SCHEMA DESIGN:
  Table 1: users           — authentication and user management
  Table 2: predictions     — every prediction made by any user
  Table 3: fact_checks     — per-article fact verification records
  Table 4: claim_results   — individual claim verdicts within a fact check
  Table 5: source_records  — cached source credibility scores

ER DIAGRAM (text representation):
  users ──────────< predictions >──────── fact_checks
                                              │
                                          claim_results
  source_records (independent lookup cache)

ORM (Object-Relational Mapping):
  SQLAlchemy maps Python classes → database tables.
  Instead of writing SQL, you work with Python objects:
    user = User(email="a@b.com", username="alice")
    db.add(user)
    db.commit()
=============================================================================
"""

import uuid
from datetime import datetime
from sqlalchemy import (
    Column, String, Float, Integer, Boolean,
    DateTime, Text, ForeignKey, JSON, Index, Uuid
)
from sqlalchemy.orm import relationship, declarative_base
from sqlalchemy.sql import func

Base = declarative_base()


# =============================================================================
# User Table
# =============================================================================
class User(Base):
    """
    Stores registered users.
    Passwords are stored as bcrypt hashes — NEVER plain text.
    """
    __tablename__ = "users"

    id         = Column(Uuid(as_uuid=True), primary_key=True, default=uuid.uuid4)
    username   = Column(String(50),  unique=True, nullable=False, index=True)
    email      = Column(String(255), unique=True, nullable=False, index=True)
    hashed_password = Column(String(255), nullable=False)
    is_active  = Column(Boolean, default=True)
    is_admin   = Column(Boolean, default=False)
    created_at = Column(DateTime(timezone=True), server_default=func.now())
    updated_at = Column(DateTime(timezone=True), onupdate=func.now())

    # Relationship: one user → many predictions
    predictions = relationship("Prediction", back_populates="user", lazy="dynamic")

    def __repr__(self):
        return f"<User {self.username}>"


# =============================================================================
# Prediction Table
# =============================================================================
class Prediction(Base):
    """
    Stores every prediction request made through the API.
    Acts as the audit log for the system.
    """
    __tablename__ = "predictions"

    id             = Column(Uuid(as_uuid=True), primary_key=True, default=uuid.uuid4)
    user_id        = Column(Uuid(as_uuid=True), ForeignKey("users.id"), nullable=True)  # NULL for anonymous

    # Input
    text_content   = Column(Text,         nullable=False)
    source_url     = Column(String(2048), nullable=True)

    # Final result
    final_score    = Column(Float,   nullable=False)
    final_verdict  = Column(String(20), nullable=False)   # REAL, LIKELY_FAKE, etc.
    is_fake        = Column(Boolean, nullable=False)
    confidence     = Column(Float,   nullable=False)

    # Individual signal scores
    ml_score           = Column(Float, nullable=True)
    bert_score         = Column(Float, nullable=True)
    baseline_score     = Column(Float, nullable=True)
    fact_check_score   = Column(Float, nullable=True)
    source_score       = Column(Float, nullable=True)

    # Source info
    source_domain      = Column(String(255), nullable=True)
    source_verdict     = Column(String(50),  nullable=True)

    # Metadata
    processing_time_ms = Column(Float,   nullable=True)
    explanation        = Column(Text,    nullable=True)
    created_at         = Column(DateTime(timezone=True), server_default=func.now())

    # Relationships
    user       = relationship("User", back_populates="predictions")
    fact_check = relationship("FactCheck", back_populates="prediction", uselist=False)

    # Indexes for fast querying
    __table_args__ = (
        Index("ix_predictions_created_at", "created_at"),
        Index("ix_predictions_verdict",    "final_verdict"),
        Index("ix_predictions_user_id",    "user_id"),
    )

    def __repr__(self):
        return f"<Prediction {self.final_verdict} score={self.final_score:.3f}>"


# =============================================================================
# Fact Check Table
# =============================================================================
class FactCheck(Base):
    """Stores fact verification results for a prediction."""
    __tablename__ = "fact_checks"

    id              = Column(Uuid(as_uuid=True), primary_key=True, default=uuid.uuid4)
    prediction_id   = Column(Uuid(as_uuid=True), ForeignKey("predictions.id"), nullable=False)

    verdict_summary     = Column(String(50),  nullable=False)   # WELL_SUPPORTED, SUSPICIOUS, etc.
    fact_trust_score    = Column(Float,       nullable=False)
    claims_analyzed     = Column(Integer,     default=0)
    claims_supported    = Column(Integer,     default=0)
    claims_partial      = Column(Integer,     default=0)
    claims_not_found    = Column(Integer,     default=0)
    claims_contradicted = Column(Integer,     default=0)
    evidence_urls       = Column(JSON,        nullable=True)    # List of URLs
    processing_time_ms  = Column(Float,       nullable=True)
    created_at          = Column(DateTime(timezone=True), server_default=func.now())

    prediction    = relationship("Prediction", back_populates="fact_check")
    claim_results = relationship("ClaimResult", back_populates="fact_check")

    def __repr__(self):
        return f"<FactCheck {self.verdict_summary} score={self.fact_trust_score:.3f}>"


# =============================================================================
# Claim Result Table
# =============================================================================
class ClaimResult(Base):
    """Stores individual claim verdicts within a fact check."""
    __tablename__ = "claim_results"

    id            = Column(Uuid(as_uuid=True), primary_key=True, default=uuid.uuid4)
    fact_check_id = Column(Uuid(as_uuid=True), ForeignKey("fact_checks.id"), nullable=False)

    claim_text        = Column(Text,        nullable=False)
    verdict           = Column(String(20),  nullable=False)   # SUPPORTED, CONTRADICTED, etc.
    similarity_score  = Column(Float,       nullable=True)
    trust_contribution = Column(Float,      nullable=True)
    fact_check_rating = Column(String(100), nullable=True)
    best_evidence_url = Column(String(2048),nullable=True)
    best_evidence_src = Column(String(50),  nullable=True)
    explanation       = Column(Text,        nullable=True)

    fact_check = relationship("FactCheck", back_populates="claim_results")


# =============================================================================
# Source Credibility Cache Table
# =============================================================================
class SourceRecord(Base):
    """
    Caches source credibility scores.
    Avoids re-scoring the same domain on every request.
    Updated periodically when the source database changes.
    """
    __tablename__ = "source_records"

    id          = Column(Uuid(as_uuid=True), primary_key=True, default=uuid.uuid4)
    domain      = Column(String(255), unique=True, nullable=False, index=True)
    score       = Column(Float,   nullable=False)
    tier        = Column(Integer, nullable=True)
    label       = Column(String(255), nullable=True)
    verdict     = Column(String(50),  nullable=True)
    in_database = Column(Boolean, default=False)
    lookup_count = Column(Integer, default=0)   # How many times this domain was queried
    created_at  = Column(DateTime(timezone=True), server_default=func.now())
    updated_at  = Column(DateTime(timezone=True), onupdate=func.now())

    def __repr__(self):
        return f"<SourceRecord {self.domain} score={self.score:.2f}>"
