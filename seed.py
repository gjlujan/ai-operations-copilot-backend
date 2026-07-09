from datetime import datetime, timedelta, timezone

from database import Base, ensure_schema_exists, get_engine, session_scope
from models import Alert, Resource, WorkOrder


RESOURCE_ROWS = [
    ("MIX-001", "Mixer Truck 01", "MIXER", "Plant A", "AVAILABLE", 92),
    ("MIX-002", "Mixer Truck 02", "MIXER", "Plant A", "MAINTENANCE", 58),
    ("MIX-003", "Mixer Truck 03", "MIXER", "Plant B", "IN_OPERATION", 84),
    ("MIX-004", "Mixer Truck 04", "MIXER", "Plant B", "OUT_OF_SERVICE", 34),
    ("PMP-001", "Concrete Pump 01", "PUMP", "Plant A", "IN_OPERATION", 79),
    ("PMP-002", "Concrete Pump 02", "PUMP", "Plant C", "AVAILABLE", 88),
    ("GEN-001", "Generator 01", "GENERATOR", "Plant A", "MAINTENANCE", 61),
    ("GEN-002", "Generator 02", "GENERATOR", "Plant C", "AVAILABLE", 90),
    ("CMP-001", "Compressor 01", "COMPRESSOR", "Plant B", "IN_OPERATION", 76),
    ("CMP-002", "Compressor 02", "COMPRESSOR", "Plant C", "AVAILABLE", 83),
    ("CNV-001", "Conveyor 01", "CONVEYOR", "Plant A", "IN_OPERATION", 74),
    ("CNV-002", "Conveyor 02", "CONVEYOR", "Plant B", "MAINTENANCE", 55),
    ("SIL-001", "Silo 01", "SILO", "Plant A", "AVAILABLE", 95),
    ("SIL-002", "Silo 02", "SILO", "Plant C", "OUT_OF_SERVICE", 41),
    ("MIX-005", "Mixer Truck 05", "MIXER", "Plant C", "AVAILABLE", 87),
]


def _dt(hours_ago: int) -> datetime:
    return datetime.now(timezone.utc) - timedelta(hours=hours_ago)


ALERT_ROWS = [
    ("MIX-001", "MAINTENANCE", "LOW", "RESOLVED", "Routine maintenance completed", 140, 100),
    ("MIX-002", "ENGINE", "HIGH", "OPEN", "Engine service overdue", 18, None),
    ("MIX-003", "FUEL", "MEDIUM", "ACKNOWLEDGED", "Fuel consumption above threshold", 24, None),
    ("MIX-004", "SAFETY", "CRITICAL", "OPEN", "Brake pressure critically low", 5, None),
    ("PMP-001", "HYDRAULIC", "HIGH", "OPEN", "Hydraulic pressure unstable", 14, None),
    ("PMP-002", "SENSOR", "LOW", "RESOLVED", "Flow sensor recalibrated", 130, 120),
    ("GEN-001", "TEMPERATURE", "MEDIUM", "ACKNOWLEDGED", "Cooling temperature rising", 12, None),
    ("GEN-002", "POWER", "LOW", "RESOLVED", "Short voltage dip detected", 80, 70),
    ("CMP-001", "VIBRATION", "HIGH", "OPEN", "Vibration outside normal range", 8, None),
    ("CMP-002", "FILTER", "MEDIUM", "RESOLVED", "Filter replacement logged", 90, 60),
    ("CNV-001", "BELT", "MEDIUM", "OPEN", "Belt alignment drift detected", 16, None),
    ("CNV-002", "MOTOR", "HIGH", "ACKNOWLEDGED", "Motor current overload trend", 7, None),
    ("SIL-001", "LEVEL", "LOW", "RESOLVED", "Level sensor recovered", 110, 90),
    ("SIL-002", "STRUCTURE", "CRITICAL", "OPEN", "Structural inspection required", 20, None),
    ("MIX-005", "TIRES", "LOW", "OPEN", "Tire wear threshold reached", 10, None),
]


WORK_ORDER_ROWS = [
    ("WO-1001", "MIX-001", None, "Inspect drum bearings", "LOW", "COMPLETED", "Alex", 2.5, 150, 145, 120),
    ("WO-1002", "MIX-002", "ENGINE", "Replace engine oil and filters", "HIGH", "IN_PROGRESS", "Maria", 6.0, 18, 17, None),
    ("WO-1003", "MIX-003", "FUEL", "Audit fuel system", "MEDIUM", "OPEN", None, 3.0, 24, None, None),
    ("WO-1004", "MIX-004", "SAFETY", "Repair brake pressure system", "CRITICAL", "SCHEDULED", "Juan", 8.0, 6, 4, None),
    ("WO-1005", "PMP-001", "HYDRAULIC", "Inspect hydraulic valves", "HIGH", "OPEN", "Sofia", 5.5, 14, None, None),
    ("WO-1006", "PMP-002", None, "Calibrate flow sensor", "LOW", "COMPLETED", "Lucas", 2.0, 130, 125, 121),
    ("WO-1007", "GEN-001", "TEMPERATURE", "Check cooling circuit", "MEDIUM", "IN_PROGRESS", None, 4.0, 13, 12, None),
    ("WO-1008", "GEN-002", None, "Battery inspection", "LOW", "COMPLETED", "Ana", 1.5, 85, 84, 80),
    ("WO-1009", "CMP-001", "VIBRATION", "Balance compressor assembly", "HIGH", "SCHEDULED", "Diego", 7.0, 8, 6, None),
    ("WO-1010", "CMP-002", None, "Replace intake filter", "MEDIUM", "COMPLETED", "Elena", 2.5, 95, 92, 88),
    ("WO-1011", "CNV-001", "BELT", "Align conveyor belt", "MEDIUM", "OPEN", None, 3.5, 17, None, None),
    ("WO-1012", "CNV-002", "MOTOR", "Inspect overload relay", "HIGH", "IN_PROGRESS", "Pablo", 4.5, 7, 6, None),
    ("WO-1013", "SIL-001", None, "Clean silo level sensor", "LOW", "COMPLETED", "Marta", 1.0, 111, 108, 104),
    ("WO-1014", "SIL-002", "STRUCTURE", "Perform structural inspection", "CRITICAL", "OPEN", "Irene", 9.0, 21, None, None),
    ("WO-1015", "MIX-005", "TIRES", "Replace front tire set", "MEDIUM", "SCHEDULED", None, 3.0, 11, 10, None),
]


def create_schema_and_tables() -> None:
    engine = get_engine()
    ensure_schema_exists(engine)
    Base.metadata.create_all(bind=engine)


def seed_resources() -> int:
    inserted = 0
    with session_scope() as session:
        existing_codes = set(session.query(Resource.code).all())
        existing_codes = {item[0] for item in existing_codes}
        for code, name, resource_type, location, status, health_score in RESOURCE_ROWS:
            if code in existing_codes:
                continue
            session.add(
                Resource(
                    code=code,
                    name=name,
                    resource_type=resource_type,
                    location=location,
                    status=status,
                    health_score=health_score,
                    last_updated_at=_dt(inserted + 1),
                )
            )
            inserted += 1
        session.commit()
    return inserted


def seed_alerts() -> int:
    inserted = 0
    with session_scope() as session:
        resources = {
            resource.code: resource
            for resource in session.query(Resource).all()
        }
        existing_signatures = {
            (
                alert.resource_id,
                alert.alert_type,
                alert.message,
                alert.detected_at,
            )
            for alert in session.query(Alert).all()
        }

        for code, alert_type, severity, status, message, detected_hours, resolved_hours in ALERT_ROWS:
            resource = resources[code]
            detected_at = _dt(detected_hours)
            signature = (resource.id, alert_type, message, detected_at)
            if signature in existing_signatures:
                continue
            session.add(
                Alert(
                    resource_id=resource.id,
                    alert_type=alert_type,
                    severity=severity,
                    status=status,
                    message=message,
                    detected_at=detected_at,
                    resolved_at=_dt(resolved_hours) if resolved_hours is not None else None,
                )
            )
            inserted += 1
        session.commit()
    return inserted


def seed_work_orders() -> int:
    inserted = 0
    with session_scope() as session:
        resources = {
            resource.code: resource
            for resource in session.query(Resource).all()
        }
        alerts = session.query(Alert).all()
        alert_by_signature = {(alert.resource.code, alert.alert_type): alert for alert in alerts}
        existing_codes = {item[0] for item in session.query(WorkOrder.code).all()}

        for code, resource_code, alert_type, title, priority, status, assigned_to, estimated_hours, created_hours, scheduled_hours, completed_hours in WORK_ORDER_ROWS:
            if code in existing_codes:
                continue
            resource = resources[resource_code]
            linked_alert = alert_by_signature.get((resource_code, alert_type)) if alert_type else None
            session.add(
                WorkOrder(
                    code=code,
                    resource_id=resource.id,
                    alert_id=linked_alert.id if linked_alert else None,
                    title=title,
                    priority=priority,
                    status=status,
                    assigned_to=assigned_to,
                    estimated_hours=estimated_hours,
                    created_at=_dt(created_hours),
                    scheduled_at=_dt(scheduled_hours) if scheduled_hours is not None else None,
                    completed_at=_dt(completed_hours) if completed_hours is not None else None,
                )
            )
            inserted += 1
        session.commit()
    return inserted


def main() -> None:
    create_schema_and_tables()
    resources_inserted = seed_resources()
    alerts_inserted = seed_alerts()
    work_orders_inserted = seed_work_orders()
    print(
        "Seed complete:",
        f"resources_inserted={resources_inserted}",
        f"alerts_inserted={alerts_inserted}",
        f"work_orders_inserted={work_orders_inserted}",
    )


if __name__ == "__main__":
    main()
