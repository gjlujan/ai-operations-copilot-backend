from datetime import datetime

from sqlalchemy import CheckConstraint, DateTime, ForeignKey, Index, Numeric, String, Text
from sqlalchemy.orm import Mapped, mapped_column, relationship

from database import Base, SCHEMA_NAME


class Resource(Base):
    __tablename__ = "resources"
    __table_args__ = (
        CheckConstraint("health_score >= 0 AND health_score <= 100"),
        Index("ix_resources_code", "code"),
        Index("ix_resources_status", "status"),
        {"schema": SCHEMA_NAME},
    )

    id: Mapped[int] = mapped_column(primary_key=True)
    code: Mapped[str] = mapped_column(String(50), unique=True, nullable=False)
    name: Mapped[str] = mapped_column(String(255), nullable=False)
    resource_type: Mapped[str] = mapped_column(String(50), nullable=False)
    location: Mapped[str] = mapped_column(String(255), nullable=False)
    status: Mapped[str] = mapped_column(String(50), nullable=False)
    health_score: Mapped[int] = mapped_column(nullable=False)
    last_updated_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), nullable=False)

    alerts: Mapped[list["Alert"]] = relationship(back_populates="resource")
    work_orders: Mapped[list["WorkOrder"]] = relationship(back_populates="resource")


class Alert(Base):
    __tablename__ = "alerts"
    __table_args__ = (
        Index("ix_alerts_resource_id", "resource_id"),
        Index("ix_alerts_status", "status"),
        Index("ix_alerts_severity", "severity"),
        {"schema": SCHEMA_NAME},
    )

    id: Mapped[int] = mapped_column(primary_key=True)
    resource_id: Mapped[int] = mapped_column(
        ForeignKey(f"{SCHEMA_NAME}.resources.id"),
        nullable=False,
    )
    alert_type: Mapped[str] = mapped_column(String(100), nullable=False)
    severity: Mapped[str] = mapped_column(String(50), nullable=False)
    status: Mapped[str] = mapped_column(String(50), nullable=False)
    message: Mapped[str] = mapped_column(Text, nullable=False)
    detected_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), nullable=False)
    resolved_at: Mapped[datetime | None] = mapped_column(DateTime(timezone=True))

    resource: Mapped[Resource] = relationship(back_populates="alerts")
    work_orders: Mapped[list["WorkOrder"]] = relationship(back_populates="alert")


class WorkOrder(Base):
    __tablename__ = "work_orders"
    __table_args__ = (
        CheckConstraint("estimated_hours > 0"),
        Index("ix_work_orders_code", "code"),
        Index("ix_work_orders_resource_id", "resource_id"),
        Index("ix_work_orders_status", "status"),
        Index("ix_work_orders_priority", "priority"),
        {"schema": SCHEMA_NAME},
    )

    id: Mapped[int] = mapped_column(primary_key=True)
    resource_id: Mapped[int] = mapped_column(
        ForeignKey(f"{SCHEMA_NAME}.resources.id"),
        nullable=False,
    )
    alert_id: Mapped[int | None] = mapped_column(
        ForeignKey(f"{SCHEMA_NAME}.alerts.id")
    )
    code: Mapped[str] = mapped_column(String(50), unique=True, nullable=False)
    title: Mapped[str] = mapped_column(String(255), nullable=False)
    priority: Mapped[str] = mapped_column(String(50), nullable=False)
    status: Mapped[str] = mapped_column(String(50), nullable=False)
    assigned_to: Mapped[str | None] = mapped_column(String(255))
    estimated_hours: Mapped[float] = mapped_column(Numeric(10, 2), nullable=False)
    created_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), nullable=False)
    scheduled_at: Mapped[datetime | None] = mapped_column(DateTime(timezone=True))
    completed_at: Mapped[datetime | None] = mapped_column(DateTime(timezone=True))

    resource: Mapped[Resource] = relationship(back_populates="work_orders")
    alert: Mapped[Alert | None] = relationship(back_populates="work_orders")
