import json
import os
import unicodedata
from datetime import datetime
from threading import Lock
from typing import Any
from uuid import uuid4

from chatkit.server import ChatKitServer, NonStreamingResult, StreamingResult
from chatkit.store import NotFoundError, Store
from chatkit.types import (
    AssistantMessageContent,
    AssistantMessageItem,
    InferenceOptions,
    Page,
    ThreadItemDoneEvent,
    ThreadMetadata,
    UserMessageItem,
    UserMessageTextContent,
)
from fastapi import FastAPI, HTTPException, Request, Response
from fastapi.concurrency import run_in_threadpool
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import StreamingResponse
from openai import OpenAI, OpenAIError
from pydantic import BaseModel, ValidationError
from sqlalchemy import case, desc, select
from sqlalchemy.orm import joinedload

from database import session_scope
from models import Alert, Resource, WorkOrder
from database import get_openai_api_key
from openai.lib._pydantic import to_strict_json_schema

COPILOT_INSTRUCTIONS = (
    "You are an operations copilot. "
    "Use the available tools when the user asks about alerts, resources, "
    "maintenance status, or work orders. "
    "Use only tool results for operational facts. "
    "Return the final answer as the required JSON object. "
    "Write summary in the user's language using exactly one concise declarative sentence. "
    "Set critical_alerts to the number of critical alerts supported by tool results that are relevant to the request, or 0 if none are relevant. "
    "recommended_actions must contain brief operational actions, or [] when none are needed. "
    "Never ask a question. Never offer additional help. "
    "Do not invent operational data."
)
CHAT_INTERPRETATION_INSTRUCTIONS = (
    "You are an operations copilot. Use only the operational data provided by the backend. "
    "Do not invent alerts, resources, measurements, costs, or work orders. "
    "Answer briefly in the user's language. Prioritize critical alerts first. "
    "If there is not enough data, say that the available information is limited."
)
MAX_TOOL_ITERATIONS = 3
MAX_STRUCTURED_OUTPUT_TOKENS = 320
MAX_CHAT_OUTPUT_TOKENS = 220
MODEL = os.getenv("OPENAI_MODEL", "gpt-4.1-mini")

MODEL_PRICING: dict[str, dict[str, float]] = {
    "gpt-4.1-mini": {
        "input_per_million": 0.40,
        "output_per_million": 1.60,
    },
}

SESSION_STATE = {
    "generated_recommendations": 0,
    "last_copilot_query": None,
    "session_estimated_cost_usd": 0.0,
}
SESSION_LOCK = Lock()


class ToolExecutionError(Exception):
    pass


class QueryRequest(BaseModel):
    message: str


class UsageResponse(BaseModel):
    input_tokens: int
    output_tokens: int
    total_tokens: int


class CostResponse(BaseModel):
    estimated_cost_usd: float | None
    input_cost_usd: float | None
    output_cost_usd: float | None
    currency: str
    is_estimate: bool
    note: str | None


class StructuredOutput(BaseModel):
    summary: str
    critical_alerts: int
    recommended_actions: list[str]


class QueryResponse(BaseModel):
    structured_output: StructuredOutput
    tools_called: list[str]
    model_called: bool
    usage: UsageResponse
    cost: CostResponse
    model: str


class OperationalSummaryResponse(BaseModel):
    open_alerts: int
    critical_alerts: int
    monitored_resources: int
    resources_with_alerts: int
    system_status: str
    last_updated: str


class AlertListItem(BaseModel):
    id: int
    severity: str
    resource_code: str
    resource_name: str
    alert_type: str
    description: str
    status: str
    created_at: str
    recommended_action: str | None


class ResourceListItem(BaseModel):
    id: int
    code: str
    name: str
    type: str
    status: str
    has_open_alert: bool
    max_alert_severity: str | None
    last_measurement: str | None


class IndicatorsResponse(BaseModel):
    open_alerts: int
    critical_alerts: int
    monitored_resources: int
    resources_with_alerts: int
    resources_with_alert_percentage: float
    generated_recommendations: int
    last_copilot_query: str | None
    session_estimated_cost_usd: float


class ChatRequest(BaseModel):
    message: str


class ChatUsageResponse(BaseModel):
    input_tokens: int
    output_tokens: int
    total_tokens: int
    estimated_cost_usd: float


class ChatResponse(BaseModel):
    answer: str
    used_model: bool
    model: str | None
    usage: ChatUsageResponse | None
    source: str


class ChatAIOutput(BaseModel):
    answer: str
    recommended_actions: list[str]


class InMemoryChatKitStore(Store[dict[str, Any]]):
    def __init__(self) -> None:
        self._threads: dict[str, ThreadMetadata] = {}
        self._items: dict[str, list[Any]] = {}
        self._attachments: dict[str, Any] = {}
        self._lock = Lock()

    def generate_thread_id(self, context: dict[str, Any]) -> str:
        return f"thread-{uuid4().hex}"

    def generate_item_id(
        self,
        item_type: str,
        thread: ThreadMetadata,
        context: dict[str, Any],
    ) -> str:
        return f"{item_type}-{uuid4().hex}"

    async def load_thread(
        self,
        thread_id: str,
        context: dict[str, Any],
    ) -> ThreadMetadata:
        with self._lock:
            thread = self._threads.get(thread_id)
            if thread is None:
                raise NotFoundError(f"Thread '{thread_id}' was not found.")
            return thread

    async def save_thread(
        self,
        thread: ThreadMetadata,
        context: dict[str, Any],
    ) -> None:
        with self._lock:
            self._threads[thread.id] = thread
            self._items.setdefault(thread.id, [])

    async def load_threads(
        self,
        limit: int,
        after: str | None,
        order: str,
        context: dict[str, Any],
    ) -> Page[ThreadMetadata]:
        with self._lock:
            threads = list(self._threads.values())
        data = self._paginate(threads, after, limit, order)
        next_after = data[-1].id if data and len(data) == max(limit, 0) else None
        return Page(data=data, has_more=False, after=next_after)

    async def load_thread_items(
        self,
        thread_id: str,
        after: str | None,
        limit: int,
        order: str,
        context: dict[str, Any],
    ) -> Page[Any]:
        with self._lock:
            items = list(self._items.get(thread_id, []))
        data = self._paginate(items, after, limit, order)
        next_after = data[-1].id if data and len(data) == max(limit, 0) else None
        return Page(data=data, has_more=False, after=next_after)

    async def add_thread_item(
        self,
        thread_id: str,
        item: Any,
        context: dict[str, Any],
    ) -> None:
        with self._lock:
            if thread_id not in self._threads:
                raise NotFoundError(f"Thread '{thread_id}' was not found.")
            self._items.setdefault(thread_id, []).append(item)

    async def save_item(
        self,
        thread_id: str,
        item: Any,
        context: dict[str, Any],
    ) -> None:
        with self._lock:
            items = self._items.setdefault(thread_id, [])
            for index, existing in enumerate(items):
                if existing.id == item.id:
                    items[index] = item
                    break
            else:
                items.append(item)

    async def load_item(
        self,
        thread_id: str,
        item_id: str,
        context: dict[str, Any],
    ) -> Any:
        with self._lock:
            items = self._items.get(thread_id, [])
            for item in items:
                if item.id == item_id:
                    return item
        raise NotFoundError(f"Item '{item_id}' was not found.")

    async def delete_thread(
        self,
        thread_id: str,
        context: dict[str, Any],
    ) -> None:
        with self._lock:
            self._threads.pop(thread_id, None)
            self._items.pop(thread_id, None)

    async def delete_thread_item(
        self,
        thread_id: str,
        item_id: str,
        context: dict[str, Any],
    ) -> None:
        with self._lock:
            items = self._items.get(thread_id, [])
            self._items[thread_id] = [
                item for item in items if item.id != item_id
            ]

    async def save_attachment(
        self,
        attachment: Any,
        context: dict[str, Any],
    ) -> None:
        with self._lock:
            self._attachments[attachment.id] = attachment

    async def load_attachment(
        self,
        attachment_id: str,
        context: dict[str, Any],
    ) -> Any:
        with self._lock:
            attachment = self._attachments.get(attachment_id)
            if attachment is None:
                raise NotFoundError(f"Attachment '{attachment_id}' was not found.")
            return attachment

    async def delete_attachment(
        self,
        attachment_id: str,
        context: dict[str, Any],
    ) -> None:
        with self._lock:
            self._attachments.pop(attachment_id, None)

    def _paginate(
        self,
        items: list[Any],
        after: str | None,
        limit: int,
        order: str,
    ) -> list[Any]:
        ordered_items = list(items)
        if order == "desc":
            ordered_items.reverse()

        if after:
            for index, item in enumerate(ordered_items):
                if item.id == after:
                    ordered_items = ordered_items[index + 1 :]
                    break

        if limit <= 0:
            return ordered_items

        return ordered_items[:limit]


class CopilotChatKitServer(ChatKitServer[dict[str, Any]]):
    async def respond(
        self,
        thread: ThreadMetadata,
        input_user_message: UserMessageItem | None,
        context: dict[str, Any],
    ):
        try:
            message = extract_chatkit_message_text(input_user_message)
            if not message:
                answer = "No se recibio ninguna consulta operativa."
            else:
                chat_response = await run_in_threadpool(run_chat_query, message)
                answer = chat_response.answer
        except Exception:
            answer = (
                "No pude generar la respuesta operativa en este momento. "
                "Intenta nuevamente."
            )

        yield ThreadItemDoneEvent(
            item=AssistantMessageItem(
                id=self.store.generate_item_id("message", thread, context),
                thread_id=thread.id,
                created_at=datetime.utcnow().isoformat(),
                content=[AssistantMessageContent(text=answer)],
            )
        )


app = FastAPI(title="AI Operations Copilot")

app.add_middleware(
    CORSMiddleware,
    allow_origins=[
        "http://localhost:5173",
        "http://127.0.0.1:5173",
        "http://[::1]:5173",
    ],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

CHATKIT_STORE = InMemoryChatKitStore()
CHATKIT_SERVER = CopilotChatKitServer(store=CHATKIT_STORE)


def get_openai_client() -> OpenAI:
    return OpenAI(api_key=get_openai_api_key())


def extract_chatkit_message_text(message: UserMessageItem | None) -> str:
    if message is None:
        return ""

    parts: list[str] = []
    for content_part in message.content:
        text = getattr(content_part, "text", "")
        if text:
            parts.append(text)

    return "\n".join(parts).strip()


def _severity_rank():
    return case(
        (Alert.severity == "CRITICAL", 0),
        (Alert.severity == "HIGH", 1),
        (Alert.severity == "MEDIUM", 2),
        else_=3,
    )


def _priority_rank():
    return case(
        (WorkOrder.priority == "CRITICAL", 0),
        (WorkOrder.priority == "HIGH", 1),
        (WorkOrder.priority == "MEDIUM", 2),
        else_=3,
    )


def _severity_order_value(severity: str | None) -> int:
    ordering = {
        "CRITICAL": 0,
        "HIGH": 1,
        "MEDIUM": 2,
        "LOW": 3,
    }
    if severity is None:
        return 99
    return ordering.get(severity.upper(), 99)


def _normalize_text(value: str) -> str:
    normalized = unicodedata.normalize("NFKD", value)
    return "".join(char for char in normalized if not unicodedata.combining(char)).lower()


def _is_open_alert_status(status: str) -> bool:
    return status.upper() in {"OPEN", "ACKNOWLEDGED"}


def _is_open_work_order_status(status: str) -> bool:
    return status.upper() in {"OPEN", "SCHEDULED", "IN_PROGRESS"}


def _format_timestamp(value: datetime) -> str:
    return value.isoformat()


def _fallback_recommended_action(alert: Alert) -> str:
    resource_name = alert.resource.name
    actions = {
        "ENGINE": f"Inspeccionar el sistema de motor de {resource_name}.",
        "FUEL": f"Revisar el consumo de combustible y posibles fugas en {resource_name}.",
        "SAFETY": f"Detener {resource_name} e inspeccionar el sistema de frenos de inmediato.",
        "HYDRAULIC": f"Estabilizar la presión hidráulica e inspeccionar el circuito de {resource_name}.",
        "SENSOR": f"Verificar y recalibrar el sensor afectado en {resource_name}.",
        "TEMPERATURE": f"Inspeccionar el sistema de refrigeración de {resource_name}.",
        "POWER": f"Revisar la alimentación eléctrica de {resource_name}.",
        "VIBRATION": f"Inspeccionar el origen de las vibraciones anormales en {resource_name}.",
        "FILTER": f"Revisar y reemplazar el filtro afectado en {resource_name}.",
        "BELT": f"Corregir la alineación y tensión de la correa en {resource_name}.",
        "MOTOR": f"Inspeccionar la carga y condición del motor en {resource_name}.",
        "LEVEL": f"Verificar el nivel reportado y confirmar la estabilidad de {resource_name}.",
        "STRUCTURE": f"Realizar una inspección estructural urgente en {resource_name}.",
        "TIRES": f"Inspeccionar el desgaste de neumáticos y programar servicio en {resource_name}.",
        "MAINTENANCE": f"Completar la intervención de mantenimiento requerida en {resource_name}.",
    }
    return actions.get(
        alert.alert_type.upper(),
        f"Revisar la alerta '{alert.alert_type}' en {resource_name}.",
    )


def _recommended_action_for_alert(alert: Alert) -> str | None:
    open_work_orders = [
        work_order
        for work_order in alert.work_orders
        if _is_open_work_order_status(work_order.status)
    ]
    if open_work_orders:
        primary_work_order = sorted(
            open_work_orders,
            key=lambda item: (
                _severity_order_value(item.priority),
                item.created_at,
            ),
        )[0]
        return f"{primary_work_order.title} ({primary_work_order.code})."

    if _is_open_alert_status(alert.status):
        return _fallback_recommended_action(alert)

    return None


def fetch_open_alert_records() -> list[Alert]:
    with session_scope() as session:
        query = (
            select(Alert)
            .options(joinedload(Alert.resource), joinedload(Alert.work_orders))
            .where(Alert.status.in_(["OPEN", "ACKNOWLEDGED"]))
            .order_by(_severity_rank(), desc(Alert.detected_at))
        )
        return session.scalars(query).unique().all()


def fetch_resource_records() -> list[Resource]:
    with session_scope() as session:
        query = (
            select(Resource)
            .options(joinedload(Resource.alerts))
            .order_by(Resource.code)
        )
        return session.scalars(query).unique().all()


def format_alert_item(alert: Alert) -> AlertListItem:
    return AlertListItem(
        id=alert.id,
        severity=alert.severity.lower(),
        resource_code=alert.resource.code,
        resource_name=alert.resource.name,
        alert_type=alert.alert_type,
        description=alert.message,
        status=alert.status.lower(),
        created_at=_format_timestamp(alert.detected_at),
        recommended_action=_recommended_action_for_alert(alert),
    )


def format_resource_item(resource: Resource) -> ResourceListItem:
    open_alerts = [
        alert for alert in resource.alerts if _is_open_alert_status(alert.status)
    ]
    max_alert = min(
        open_alerts,
        key=lambda alert: _severity_order_value(alert.severity),
    ) if open_alerts else None

    last_measurement = None
    if open_alerts:
        latest_alert = sorted(open_alerts, key=lambda alert: alert.detected_at, reverse=True)[0]
        last_measurement = latest_alert.message

    return ResourceListItem(
        id=resource.id,
        code=resource.code,
        name=resource.name,
        type=resource.resource_type,
        status=resource.status.lower(),
        has_open_alert=bool(open_alerts),
        max_alert_severity=max_alert.severity.lower() if max_alert else None,
        last_measurement=last_measurement,
    )


def build_open_alert_items() -> list[AlertListItem]:
    return [format_alert_item(alert) for alert in fetch_open_alert_records()]


def build_resource_items() -> list[ResourceListItem]:
    return [format_resource_item(resource) for resource in fetch_resource_records()]


def build_operational_summary() -> OperationalSummaryResponse:
    alert_records = fetch_open_alert_records()
    resource_records = fetch_resource_records()
    alerts = [format_alert_item(alert) for alert in alert_records]
    resources = [format_resource_item(resource) for resource in resource_records]

    open_alerts = len(alerts)
    critical_alerts = sum(1 for alert in alerts if alert.severity == "critical")
    monitored_resources = len(resources)
    resources_with_alerts = sum(1 for resource in resources if resource.has_open_alert)

    system_status = "normal"
    if critical_alerts > 0:
        system_status = "attention_required"
    elif open_alerts > 0:
        system_status = "monitoring"

    last_updated_candidates = [
        resource.last_updated_at for resource in resource_records
    ] + [alert.detected_at for alert in alert_records]
    last_updated = (
        max(last_updated_candidates).isoformat()
        if last_updated_candidates
        else datetime.utcnow().isoformat()
    )

    return OperationalSummaryResponse(
        open_alerts=open_alerts,
        critical_alerts=critical_alerts,
        monitored_resources=monitored_resources,
        resources_with_alerts=resources_with_alerts,
        system_status=system_status,
        last_updated=last_updated,
    )


def get_session_metrics() -> dict[str, Any]:
    with SESSION_LOCK:
        return {
            "generated_recommendations": SESSION_STATE["generated_recommendations"],
            "last_copilot_query": SESSION_STATE["last_copilot_query"],
            "session_estimated_cost_usd": round(
                SESSION_STATE["session_estimated_cost_usd"],
                8,
            ),
        }


def update_session_metrics(
    *,
    last_copilot_query: str,
    estimated_cost_usd: float = 0.0,
    generated_recommendations: int = 0,
) -> None:
    with SESSION_LOCK:
        SESSION_STATE["last_copilot_query"] = last_copilot_query
        SESSION_STATE["session_estimated_cost_usd"] += estimated_cost_usd
        SESSION_STATE["generated_recommendations"] += generated_recommendations


def model_to_dict(model: BaseModel) -> dict[str, Any]:
    if hasattr(model, "model_dump"):
        return model.model_dump()
    return model.dict()


def build_indicators() -> IndicatorsResponse:
    summary = build_operational_summary()
    session_metrics = get_session_metrics()
    resources_with_alert_percentage = 0.0
    if summary.monitored_resources > 0:
        resources_with_alert_percentage = round(
            summary.resources_with_alerts / summary.monitored_resources * 100,
            2,
        )

    return IndicatorsResponse(
        open_alerts=summary.open_alerts,
        critical_alerts=summary.critical_alerts,
        monitored_resources=summary.monitored_resources,
        resources_with_alerts=summary.resources_with_alerts,
        resources_with_alert_percentage=resources_with_alert_percentage,
        generated_recommendations=session_metrics["generated_recommendations"],
        last_copilot_query=session_metrics["last_copilot_query"],
        session_estimated_cost_usd=session_metrics["session_estimated_cost_usd"],
    )


def get_open_alerts() -> dict[str, Any]:
    with session_scope() as session:
        query = (
            select(Alert)
            .options(joinedload(Alert.resource))
            .where(Alert.status.in_(["OPEN", "ACKNOWLEDGED"]))
            .order_by(_severity_rank(), desc(Alert.detected_at))
        )
        alerts = session.scalars(query).all()

    return {
        "count": len(alerts),
        "alerts": [
            {
                "id": alert.id,
                "alert_type": alert.alert_type,
                "severity": alert.severity,
                "status": alert.status,
                "message": alert.message,
                "detected_at": alert.detected_at.isoformat(),
                "resolved_at": alert.resolved_at.isoformat()
                if alert.resolved_at
                else None,
                "resource": {
                    "code": alert.resource.code,
                    "name": alert.resource.name,
                    "status": alert.resource.status,
                },
            }
            for alert in alerts
        ],
        "data_source": "postgresql",
    }


def get_resource_status(resource_code: str | None = None) -> dict[str, Any]:
    normalized_code = resource_code.strip().upper() if resource_code else None

    with session_scope() as session:
        query = select(Resource).order_by(Resource.code)
        if normalized_code:
            query = query.where(Resource.code == normalized_code)
        resources = session.scalars(query).all()

    return {
        "count": len(resources),
        "resources": [
            {
                "id": resource.id,
                "code": resource.code,
                "name": resource.name,
                "resource_type": resource.resource_type,
                "location": resource.location,
                "status": resource.status,
                "health_score": resource.health_score,
                "last_updated_at": resource.last_updated_at.isoformat(),
            }
            for resource in resources
        ],
        "data_source": "postgresql",
    }


def get_open_work_orders() -> dict[str, Any]:
    with session_scope() as session:
        query = (
            select(WorkOrder)
            .options(joinedload(WorkOrder.resource), joinedload(WorkOrder.alert))
            .where(WorkOrder.status.in_(["OPEN", "SCHEDULED", "IN_PROGRESS"]))
            .order_by(_priority_rank(), desc(WorkOrder.created_at))
        )
        work_orders = session.scalars(query).all()

    return {
        "count": len(work_orders),
        "work_orders": [
            {
                "id": work_order.id,
                "code": work_order.code,
                "title": work_order.title,
                "priority": work_order.priority,
                "status": work_order.status,
                "assigned_to": work_order.assigned_to,
                "estimated_hours": float(work_order.estimated_hours),
                "created_at": work_order.created_at.isoformat(),
                "scheduled_at": work_order.scheduled_at.isoformat()
                if work_order.scheduled_at
                else None,
                "completed_at": work_order.completed_at.isoformat()
                if work_order.completed_at
                else None,
                "resource": {
                    "code": work_order.resource.code,
                    "name": work_order.resource.name,
                    "status": work_order.resource.status,
                },
                "alert_id": work_order.alert_id,
            }
            for work_order in work_orders
        ],
        "data_source": "postgresql",
    }


TOOL_HANDLERS = {
    "get_open_alerts": get_open_alerts,
    "get_resource_status": get_resource_status,
    "get_open_work_orders": get_open_work_orders,
}

TOOLS = [
    {
        "type": "function",
        "name": "get_open_alerts",
        "description": "Returns the current open or acknowledged operational alerts.",
        "parameters": {
            "type": "object",
            "properties": {},
            "additionalProperties": False,
        },
    },
    {
        "type": "function",
        "name": "get_resource_status",
        "description": "Returns resource status for one resource code or all resources.",
        "parameters": {
            "type": "object",
            "properties": {
                "resource_code": {
                    "type": "string",
                    "description": "Optional resource code such as MIX-002.",
                }
            },
            "additionalProperties": False,
        },
    },
    {
        "type": "function",
        "name": "get_open_work_orders",
        "description": "Returns active work orders including open, scheduled, and in-progress.",
        "parameters": {
            "type": "object",
            "properties": {},
            "additionalProperties": False,
        },
    },
]

STRUCTURED_SUMMARY_SCHEMA: dict[str, Any] = to_strict_json_schema(StructuredOutput)


@app.get("/health")
def health() -> dict[str, str]:
    return {"status": "ok"}


def extract_usage(response: Any) -> UsageResponse:
    usage = getattr(response, "usage", None)
    return UsageResponse(
        input_tokens=getattr(usage, "input_tokens", 0) or 0,
        output_tokens=getattr(usage, "output_tokens", 0) or 0,
        total_tokens=getattr(usage, "total_tokens", 0) or 0,
    )


def merge_usage(usages: list[UsageResponse]) -> UsageResponse:
    return UsageResponse(
        input_tokens=sum(item.input_tokens for item in usages),
        output_tokens=sum(item.output_tokens for item in usages),
        total_tokens=sum(item.total_tokens for item in usages),
    )


def resolve_pricing_model(
    model: str,
    pricing: dict[str, dict[str, float]] | None = None,
) -> str | None:
    pricing = pricing if pricing is not None else MODEL_PRICING

    if model in pricing:
        return model

    matching_models = [
        configured_model
        for configured_model in pricing
        if model.startswith(f"{configured_model}-")
    ]

    if not matching_models:
        return None

    return max(matching_models, key=len)


def calculate_cost(
    model: str,
    usage: UsageResponse,
    pricing: dict[str, dict[str, float]] | None = None,
) -> CostResponse:
    pricing = pricing if pricing is not None else MODEL_PRICING
    pricing_model = resolve_pricing_model(model, pricing)
    if pricing_model is None:
        return CostResponse(
            estimated_cost_usd=None,
            input_cost_usd=None,
            output_cost_usd=None,
            currency="USD",
            is_estimate=True,
            note=f"Pricing is not configured for model '{model}'.",
        )

    model_prices = pricing[pricing_model]
    input_cost = usage.input_tokens / 1_000_000 * model_prices["input_per_million"]
    output_cost = (
        usage.output_tokens / 1_000_000 * model_prices["output_per_million"]
    )
    return CostResponse(
        estimated_cost_usd=round(input_cost + output_cost, 8),
        input_cost_usd=round(input_cost, 8),
        output_cost_usd=round(output_cost, 8),
        currency="USD",
        is_estimate=True,
        note=None,
    )


def validate_structured_output(payload: Any) -> StructuredOutput:
    if isinstance(payload, StructuredOutput):
        return payload

    if not isinstance(payload, dict):
        raise HTTPException(
            status_code=500,
            detail="Model returned invalid structured output.",
        )

    expected_keys = {"summary", "critical_alerts", "recommended_actions"}
    if set(payload.keys()) != expected_keys:
        raise HTTPException(
            status_code=500,
            detail="Model returned invalid structured output.",
        )

    if hasattr(StructuredOutput, "model_validate"):
        return StructuredOutput.model_validate(payload)
    return StructuredOutput.parse_obj(payload)


def parse_structured_output(response: Any) -> StructuredOutput:
    parsed = getattr(response, "output_parsed", None)
    if parsed is not None:
        return validate_structured_output(parsed)

    output_text = (getattr(response, "output_text", None) or "").strip()
    if not output_text:
        raise HTTPException(status_code=500, detail="Model returned no text.")

    try:
        payload = json.loads(output_text)
    except json.JSONDecodeError as exc:
        raise HTTPException(
            status_code=500,
            detail="Model returned invalid structured output.",
        ) from exc

    try:
        return validate_structured_output(payload)
    except Exception as exc:
        if isinstance(exc, HTTPException):
            raise
        raise HTTPException(
            status_code=500,
            detail="Model returned invalid structured output.",
        ) from exc


def parse_chat_ai_output(response: Any) -> ChatAIOutput:
    parsed = getattr(response, "output_parsed", None)
    if isinstance(parsed, ChatAIOutput):
        return parsed

    if isinstance(parsed, dict):
        if hasattr(ChatAIOutput, "model_validate"):
            return ChatAIOutput.model_validate(parsed)
        return ChatAIOutput.parse_obj(parsed)

    output_text = (getattr(response, "output_text", None) or "").strip()
    if not output_text:
        raise HTTPException(status_code=500, detail="Model returned no text.")

    try:
        payload = json.loads(output_text)
    except json.JSONDecodeError as exc:
        raise HTTPException(
            status_code=500,
            detail="Model returned invalid structured output.",
        ) from exc

    try:
        if hasattr(ChatAIOutput, "model_validate"):
            return ChatAIOutput.model_validate(payload)
        return ChatAIOutput.parse_obj(payload)
    except Exception as exc:
        raise HTTPException(
            status_code=500,
            detail="Model returned invalid structured output.",
        ) from exc


def is_deterministic_chat_query(message: str) -> bool:
    normalized = _normalize_text(message)

    deterministic_patterns = [
        ("cuantas alertas", "alert"),
        ("cantidad de alertas", "alert"),
        ("total de alertas", "alert"),
        ("hay alertas criticas", "critic"),
        ("cuantos recursos", "recurso"),
        ("cantidad de recursos", "recurso"),
        ("recursos con alerta", "alert"),
        ("recursos afectados", "alert"),
        ("que alertas abiertas hay", "alert"),
        ("que recursos estan comprometidos", "recurso"),
        ("que recursos tienen alerta", "recurso"),
    ]

    if any(
        phrase in normalized and keyword in normalized
        for phrase, keyword in deterministic_patterns
    ):
        if any(
            keyword in normalized
            for keyword in ["operador", "priorizar", "recom", "resume", "ejecutiv"]
        ):
            return False
        return True

    return False


def build_deterministic_chat_answer(
    message: str,
    summary: OperationalSummaryResponse,
    alerts: list[AlertListItem],
    resources: list[ResourceListItem],
) -> str:
    normalized = _normalize_text(message)
    affected_resources = [resource for resource in resources if resource.has_open_alert]
    critical_alerts = [alert for alert in alerts if alert.severity == "critical"]

    if "critic" in normalized and "alert" in normalized and "hay" in normalized:
        if summary.critical_alerts == 0:
            return "No hay alertas críticas abiertas."
        return f"Sí, hay {summary.critical_alerts} alertas críticas abiertas."

    if any(phrase in normalized for phrase in ["cuantas alertas", "cantidad de alertas", "total de alertas"]):
        if "critic" in normalized:
            return f"Hay {summary.critical_alerts} alertas críticas abiertas."
        return f"Hay {summary.open_alerts} alertas abiertas."

    if any(phrase in normalized for phrase in ["cuantos recursos", "cantidad de recursos"]):
        if any(keyword in normalized for keyword in ["con alerta", "afectados", "tienen alerta"]):
            return f"Hay {summary.resources_with_alerts} recursos con alerta abierta."
        return f"Hay {summary.monitored_resources} recursos monitoreados."

    if "que recursos estan comprometidos" in normalized or "que recursos tienen alerta" in normalized:
        if not affected_resources:
            return "No hay recursos comprometidos con alertas abiertas."
        resource_labels = ", ".join(
            f"{resource.name} ({resource.code})"
            for resource in affected_resources[:5]
        )
        return f"Los recursos comprometidos son {resource_labels}."

    if "que alertas abiertas hay" in normalized:
        if not alerts:
            return "No hay alertas abiertas."
        if critical_alerts:
            critical_labels = ", ".join(
                f"{alert.resource_name} ({alert.resource_code})"
                for alert in critical_alerts[:3]
            )
            return (
                f"Hay {summary.open_alerts} alertas abiertas, incluyendo "
                f"{summary.critical_alerts} críticas en {critical_labels}."
            )
        top_alert = alerts[0]
        return (
            f"Hay {summary.open_alerts} alertas abiertas. "
            f"La más prioritaria afecta a {top_alert.resource_name} ({top_alert.resource_code})."
        )

    return f"Hay {summary.open_alerts} alertas abiertas y {summary.resources_with_alerts} recursos afectados."


def is_deterministic_chat_query_v2(message: str) -> bool:
    normalized = _normalize_text(message)

    if ("priorizar" in normalized or "deberia hacer el operador" in normalized) and (
        "alert" in normalized or "recurso" in normalized or "operador" in normalized
    ):
        return True

    if any(keyword in normalized for keyword in ["urgente", "mas urgente"]) and any(
        keyword in normalized for keyword in ["resumen", "ahora", "operador"]
    ):
        return True

    if "resumen corto" in normalized and any(
        keyword in normalized for keyword in ["urgente", "prioridad", "operador"]
    ):
        return True

    return is_deterministic_chat_query(message)


def build_deterministic_chat_answer_v2(
    message: str,
    summary: OperationalSummaryResponse,
    alerts: list[AlertListItem],
    resources: list[ResourceListItem],
) -> str:
    normalized = _normalize_text(message)

    if any(keyword in normalized for keyword in ["urgente", "mas urgente"]) and any(
        keyword in normalized for keyword in ["resumen", "ahora", "operador"]
    ):
        prioritized_alerts = sorted(
            alerts,
            key=lambda alert: (
                _severity_order_value(alert.severity),
                alert.created_at,
            ),
        )

        if not prioritized_alerts:
            return "No hay alertas abiertas urgentes en este momento."

        critical_alerts = [
            alert for alert in prioritized_alerts if alert.severity == "critical"
        ]

        if critical_alerts:
            top_critical_alerts = critical_alerts[:2]
            alert_targets = ", ".join(
                f"{alert.resource_name} ({alert.resource_code})"
                for alert in top_critical_alerts
            )
            answer = (
                f"Lo mas urgente ahora son {summary.critical_alerts} alertas criticas en "
                f"{alert_targets}."
            )
            recommended_actions = [
                alert.recommended_action
                for alert in top_critical_alerts
                if alert.recommended_action
            ]
            if recommended_actions:
                answer += f" Acciones inmediatas: {' '.join(recommended_actions)}"
            return answer

        top_alert = prioritized_alerts[0]
        answer = (
            f"La alerta mas prioritaria ahora afecta a {top_alert.resource_name} "
            f"({top_alert.resource_code})."
        )
        if top_alert.recommended_action:
            answer += f" Accion inmediata: {top_alert.recommended_action}"
        return answer

    if "priorizar" in normalized or ("operador" in normalized and "deberia" in normalized):
        prioritized_alerts = sorted(
            alerts,
            key=lambda alert: (
                _severity_order_value(alert.severity),
                alert.created_at,
            ),
        )

        if not prioritized_alerts:
            return "No hay alertas abiertas para priorizar."

        top_alerts = prioritized_alerts[:2]
        priority_targets = ", ".join(
            f"{alert.resource_name} ({alert.resource_code})"
            for alert in top_alerts
        )
        answer = (
            f"Hay {summary.open_alerts} alertas abiertas. "
            f"El operador deberia priorizar {priority_targets}."
        )

        recommended_actions = [
            alert.recommended_action for alert in top_alerts if alert.recommended_action
        ]
        if recommended_actions:
            answer += f" Acciones inmediatas: {' '.join(recommended_actions)}"

        return answer

    return build_deterministic_chat_answer(message, summary, alerts, resources)


def build_chat_operational_context(
    message: str,
    summary: OperationalSummaryResponse,
    alerts: list[AlertListItem],
    resources: list[ResourceListItem],
) -> dict[str, Any]:
    affected_resources = [resource for resource in resources if resource.has_open_alert]
    return {
        "question": message,
        "operational_summary": model_to_dict(summary),
        "open_alerts": [model_to_dict(alert) for alert in alerts],
        "affected_resources": [model_to_dict(resource) for resource in affected_resources],
    }


def create_chat_interpretation_response(client: OpenAI, context: dict[str, Any]) -> Any:
    return client.responses.parse(
        model=MODEL,
        instructions=CHAT_INTERPRETATION_INSTRUCTIONS,
        input=json.dumps(context, ensure_ascii=False),
        text_format=ChatAIOutput,
        max_output_tokens=MAX_CHAT_OUTPUT_TOKENS,
    )


def run_chat_query(message: str) -> ChatResponse:
    summary = build_operational_summary()
    alerts = build_open_alert_items()
    resources = build_resource_items()

    if is_deterministic_chat_query_v2(message):
        update_session_metrics(last_copilot_query=message)
        return ChatResponse(
            answer=build_deterministic_chat_answer_v2(
                message,
                summary,
                alerts,
                resources,
            ),
            used_model=False,
            model=None,
            usage=None,
            source="backend",
        )

    client = get_openai_client()
    context = build_chat_operational_context(message, summary, alerts, resources)
    response = create_chat_interpretation_response(client, context)
    parsed = parse_chat_ai_output(response)
    usage = extract_usage(response)
    actual_model = getattr(response, "model", MODEL) or MODEL
    cost = calculate_cost(actual_model, usage)
    estimated_cost_usd = cost.estimated_cost_usd or 0.0

    update_session_metrics(
        last_copilot_query=message,
        estimated_cost_usd=estimated_cost_usd,
        generated_recommendations=len(parsed.recommended_actions),
    )

    return ChatResponse(
        answer=parsed.answer,
        used_model=True,
        model=actual_model,
        usage=ChatUsageResponse(
            input_tokens=usage.input_tokens,
            output_tokens=usage.output_tokens,
            total_tokens=usage.total_tokens,
            estimated_cost_usd=estimated_cost_usd,
        ),
        source="backend_tools",
    )

    try:
        return validate_structured_output(payload)
    except Exception as exc:
        if isinstance(exc, HTTPException):
            raise
        raise HTTPException(
            status_code=500,
            detail="Model returned invalid structured output.",
        ) from exc


def execute_function_calls(
    function_calls: list[Any],
) -> tuple[list[dict[str, str]], list[str]]:
    outputs: list[dict[str, str]] = []
    tools_called: list[str] = []

    for function_call in function_calls:
        name = getattr(function_call, "name", "")
        handler = TOOL_HANDLERS.get(name)
        if handler is None:
            raise ToolExecutionError(f"Unknown tool requested by model: {name}")

        arguments_text = getattr(function_call, "arguments", "") or "{}"
        try:
            arguments = json.loads(arguments_text)
        except json.JSONDecodeError as exc:
            raise ToolExecutionError(f"Invalid tool arguments for {name}.") from exc

        if not isinstance(arguments, dict):
            raise ToolExecutionError(f"Invalid tool arguments for {name}.")

        try:
            result = handler(**arguments)
        except TypeError as exc:
            raise ToolExecutionError(f"Invalid tool arguments for {name}.") from exc

        tools_called.append(name)
        outputs.append(
            {
                "type": "function_call_output",
                "call_id": getattr(function_call, "call_id"),
                "output": json.dumps(result, ensure_ascii=False),
            }
        )

    return outputs, tools_called


def create_initial_response(client: OpenAI, message: str) -> Any:
    return client.responses.parse(
        model=MODEL,
        instructions=COPILOT_INSTRUCTIONS,
        input=message,
        tools=TOOLS,
        text_format=StructuredOutput,
        max_output_tokens=MAX_STRUCTURED_OUTPUT_TOKENS,
    )


def continue_response(
    client: OpenAI,
    previous_response_id: str,
    outputs: list[dict[str, str]],
) -> Any:
    return client.responses.parse(
        model=MODEL,
        instructions=COPILOT_INSTRUCTIONS,
        previous_response_id=previous_response_id,
        input=outputs,
        tools=TOOLS,
        text_format=StructuredOutput,
        max_output_tokens=MAX_STRUCTURED_OUTPUT_TOKENS,
    )


def run_copilot_query(message: str) -> QueryResponse:
    client = get_openai_client()
    response = create_initial_response(client, message)
    responses = [response]
    collected_tools: list[str] = []

    for _ in range(MAX_TOOL_ITERATIONS):
        function_calls = [
            item
            for item in getattr(response, "output", [])
            if getattr(item, "type", None) == "function_call"
        ]
        if not function_calls:
            break

        outputs, tools_called = execute_function_calls(function_calls)
        collected_tools.extend(tools_called)
        response = continue_response(client, response.id, outputs)
        responses.append(response)
    else:
        raise HTTPException(
            status_code=500,
            detail="Tool calling iteration limit reached.",
        )

    structured_output = parse_structured_output(response)
    total_usage = merge_usage([extract_usage(item) for item in responses])
    actual_model = getattr(response, "model", MODEL) or MODEL
    cost = calculate_cost(actual_model, total_usage)
    update_session_metrics(
        last_copilot_query=message,
        estimated_cost_usd=cost.estimated_cost_usd or 0.0,
        generated_recommendations=len(structured_output.recommended_actions),
    )

    return QueryResponse(
        structured_output=structured_output,
        tools_called=list(dict.fromkeys(collected_tools)),
        model_called=True,
        usage=total_usage,
        cost=cost,
        model=actual_model,
    )


@app.post("/api/copilot/query", response_model=QueryResponse)
def query_copilot(request: QueryRequest) -> QueryResponse:
    message = request.message.strip()
    if not message:
        raise HTTPException(status_code=400, detail="Message cannot be empty.")

    try:
        return run_copilot_query(message)
    except HTTPException:
        raise
    except ToolExecutionError as exc:
        raise HTTPException(status_code=500, detail=str(exc)) from exc
    except ValidationError:
        raise HTTPException(
            status_code=500,
            detail="Model returned invalid structured output.",
        ) from None
    except OpenAIError:
        raise HTTPException(
            status_code=502,
            detail="OpenAI request failed.",
        ) from None


@app.get("/operational-summary", response_model=OperationalSummaryResponse)
def operational_summary() -> OperationalSummaryResponse:
    return build_operational_summary()


@app.get("/alerts/open", response_model=list[AlertListItem])
def open_alerts() -> list[AlertListItem]:
    return build_open_alert_items()


@app.get("/resources", response_model=list[ResourceListItem])
def resources() -> list[ResourceListItem]:
    return build_resource_items()


@app.get("/indicators", response_model=IndicatorsResponse)
def indicators() -> IndicatorsResponse:
    return build_indicators()


@app.post("/chat", response_model=ChatResponse)
def chat(request: ChatRequest) -> ChatResponse:
    message = request.message.strip()
    if not message:
        raise HTTPException(status_code=400, detail="Message cannot be empty.")

    try:
        return run_chat_query(message)
    except HTTPException:
        raise
    except ValidationError:
        raise HTTPException(
            status_code=500,
            detail="Model returned invalid structured output.",
        ) from None
    except OpenAIError:
        raise HTTPException(
            status_code=502,
            detail="OpenAI request failed.",
        ) from None


@app.post("/chatkit")
async def chatkit(request: Request) -> Response:
    result = await CHATKIT_SERVER.process(await request.body(), context={})

    if isinstance(result, StreamingResult):
        return StreamingResponse(result, media_type="text/event-stream")

    if isinstance(result, NonStreamingResult):
        return Response(content=result.json, media_type="application/json")

    raise HTTPException(status_code=500, detail="Unsupported ChatKit response.")
