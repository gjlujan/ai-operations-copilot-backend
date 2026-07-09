import asyncio
import unittest
from types import SimpleNamespace
from unittest.mock import patch

from fastapi import HTTPException
from pydantic import ValidationError

import main


class BackendTests(unittest.TestCase):
    def make_summary(self) -> main.OperationalSummaryResponse:
        return main.OperationalSummaryResponse(
            open_alerts=10,
            critical_alerts=2,
            monitored_resources=15,
            resources_with_alerts=7,
            system_status="attention_required",
            last_updated="2026-07-05T13:00:00",
        )

    def make_alerts(self) -> list[main.AlertListItem]:
        return [
            main.AlertListItem(
                id=1,
                severity="critical",
                resource_code="MIX-004",
                resource_name="Mixer Truck 04",
                alert_type="SAFETY",
                description="Brake pressure critically low",
                status="open",
                created_at="2026-07-05T12:30:00",
                recommended_action="Stop the unit and inspect brake system immediately.",
            ),
            main.AlertListItem(
                id=2,
                severity="critical",
                resource_code="SIL-002",
                resource_name="Silo 02",
                alert_type="STRUCTURE",
                description="Structural inspection required",
                status="open",
                created_at="2026-07-05T12:20:00",
                recommended_action="Perform urgent structural inspection.",
            ),
        ]

    def make_resources(self) -> list[main.ResourceListItem]:
        return [
            main.ResourceListItem(
                id=1,
                code="MIX-004",
                name="Mixer Truck 04",
                type="Mixer",
                status="available",
                has_open_alert=True,
                max_alert_severity="critical",
                last_measurement="Brake pressure critically low",
            ),
            main.ResourceListItem(
                id=2,
                code="SIL-002",
                name="Silo 02",
                type="Silo",
                status="maintenance",
                has_open_alert=True,
                max_alert_severity="critical",
                last_measurement="Structural inspection required",
            ),
        ]

    def make_chatkit_thread(self) -> main.ThreadMetadata:
        return main.ThreadMetadata(
            id="thread-1",
            created_at="2026-07-06T10:00:00",
        )

    def make_chatkit_user_message(self) -> main.UserMessageItem:
        return main.UserMessageItem(
            id="message-1",
            thread_id="thread-1",
            created_at="2026-07-06T10:01:00",
            content=[
                main.UserMessageTextContent(
                    text="Que alertas abiertas hay y que deberia hacer el operador?"
                )
            ],
            attachments=[],
            quoted_text=None,
            inference_options=main.InferenceOptions(),
        )

    def test_unknown_tool_is_rejected(self):
        function_call = SimpleNamespace(
            name="unknown_tool",
            arguments="{}",
            call_id="call-1",
        )

        with self.assertRaises(main.ToolExecutionError):
            main.execute_function_calls([function_call])

    def test_cost_calculation_with_known_prices(self):
        usage = main.UsageResponse(
            input_tokens=1_500,
            output_tokens=500,
            total_tokens=2_000,
        )
        pricing = {
            "test-model": {
                "input_per_million": 1.0,
                "output_per_million": 2.0,
            }
        }

        cost = main.calculate_cost("test-model", usage, pricing=pricing)

        self.assertAlmostEqual(cost.input_cost_usd or 0, 0.0015)
        self.assertAlmostEqual(cost.output_cost_usd or 0, 0.001)
        self.assertAlmostEqual(cost.estimated_cost_usd or 0, 0.0025)

    def test_model_without_price_returns_null_cost(self):
        usage = main.UsageResponse(
            input_tokens=100,
            output_tokens=50,
            total_tokens=150,
        )

        cost = main.calculate_cost("missing-model", usage, pricing={})

        self.assertIsNone(cost.estimated_cost_usd)
        self.assertIsNone(cost.input_cost_usd)
        self.assertIsNone(cost.output_cost_usd)

    def test_resolve_pricing_model_exact_match(self):
        self.assertEqual(
            main.resolve_pricing_model(
                "gpt-4.1-mini",
                pricing=main.MODEL_PRICING,
            ),
            "gpt-4.1-mini",
        )

    def test_resolve_pricing_model_versioned_match(self):
        self.assertEqual(
            main.resolve_pricing_model(
                "gpt-4.1-mini-2025-04-14",
                pricing=main.MODEL_PRICING,
            ),
            "gpt-4.1-mini",
        )

    def test_resolve_pricing_model_unknown(self):
        self.assertIsNone(
            main.resolve_pricing_model(
                "unknown-model",
                pricing=main.MODEL_PRICING,
            )
        )

    def test_tool_handler_names_are_preserved(self):
        self.assertEqual(
            set(main.TOOL_HANDLERS.keys()),
            {
                "get_open_alerts",
                "get_resource_status",
                "get_open_work_orders",
            },
        )

    def test_structured_summary_schema_is_strict(self):
        schema = main.STRUCTURED_SUMMARY_SCHEMA

        self.assertEqual(schema["type"], "object")
        self.assertFalse(schema["additionalProperties"])
        self.assertEqual(set(schema["required"]), {"summary", "critical_alerts", "recommended_actions"})
        self.assertEqual(
            schema["properties"]["recommended_actions"]["items"]["type"],
            "string",
        )

    def test_parse_structured_output_returns_validated_model(self):
        response = SimpleNamespace(
            output_parsed=main.StructuredOutput(
                summary="Vehicle CAM24 has a critical brake alert.",
                critical_alerts=1,
                recommended_actions=["Inspect vehicle CAM24 immediately."],
            )
        )

        structured_output = main.parse_structured_output(response)

        self.assertEqual(
            structured_output.summary,
            "Vehicle CAM24 has a critical brake alert.",
        )
        self.assertEqual(structured_output.critical_alerts, 1)
        self.assertEqual(
            structured_output.recommended_actions,
            ["Inspect vehicle CAM24 immediately."],
        )

    def test_create_initial_response_uses_tools_and_text_format(self):
        recorded_kwargs: dict[str, object] = {}

        class FakeResponses:
            def parse(self, **kwargs):
                recorded_kwargs.update(kwargs)
                return SimpleNamespace()

        client = SimpleNamespace(responses=FakeResponses())

        main.create_initial_response(
            client,
            "What alerts are open for CAM24?",
        )

        self.assertEqual(
            recorded_kwargs["instructions"],
            main.COPILOT_INSTRUCTIONS,
        )
        self.assertEqual(recorded_kwargs["tools"], main.TOOLS)
        self.assertEqual(recorded_kwargs["text_format"], main.StructuredOutput)
        self.assertEqual(
            recorded_kwargs["max_output_tokens"],
            main.MAX_STRUCTURED_OUTPUT_TOKENS,
        )

    def test_continue_response_uses_tools_and_text_format(self):
        recorded_kwargs: dict[str, object] = {}

        class FakeResponses:
            def parse(self, **kwargs):
                recorded_kwargs.update(kwargs)
                return SimpleNamespace()

        client = SimpleNamespace(responses=FakeResponses())
        outputs = [
            {
                "type": "function_call_output",
                "call_id": "call-1",
                "output": "{}",
            }
        ]

        main.continue_response(client, "resp-1", outputs)

        self.assertEqual(recorded_kwargs["instructions"], main.COPILOT_INSTRUCTIONS)
        self.assertEqual(recorded_kwargs["tools"], main.TOOLS)
        self.assertEqual(recorded_kwargs["previous_response_id"], "resp-1")
        self.assertEqual(recorded_kwargs["input"], outputs)
        self.assertEqual(recorded_kwargs["text_format"], main.StructuredOutput)
        self.assertEqual(
            recorded_kwargs["max_output_tokens"],
            main.MAX_STRUCTURED_OUTPUT_TOKENS,
        )

    def test_parse_structured_output_rejects_extra_fields(self):
        response = SimpleNamespace(
            output_parsed={
                "summary": "ok",
                "critical_alerts": 0,
                "recommended_actions": [],
                "extra": "unexpected",
            }
        )

        with self.assertRaises(HTTPException):
            main.parse_structured_output(response)

    def test_parse_structured_output_falls_back_to_output_text(self):
        response = SimpleNamespace(
            output_text=(
                '{"summary":"Fallback text response.",'
                '"critical_alerts":0,'
                '"recommended_actions":[]}'
            )
        )

        structured_output = main.parse_structured_output(response)

        self.assertEqual(structured_output.summary, "Fallback text response.")
        self.assertEqual(structured_output.critical_alerts, 0)
        self.assertEqual(structured_output.recommended_actions, [])

    def test_run_copilot_query_returns_structured_contract(self):
        initial_response = SimpleNamespace(
            id="resp-1",
            output=[
                SimpleNamespace(
                    type="function_call",
                    name="get_open_alerts",
                    arguments="{}",
                    call_id="call-1",
                )
            ],
            usage=SimpleNamespace(
                input_tokens=100,
                output_tokens=10,
                total_tokens=110,
            ),
        )
        final_response = SimpleNamespace(
            output_parsed=main.StructuredOutput(
                summary="CAM24 has one critical open alert.",
                critical_alerts=1,
                recommended_actions=["Inspect CAM24 immediately."],
            ),
            output=[],
            usage=SimpleNamespace(
                input_tokens=120,
                output_tokens=20,
                total_tokens=140,
            ),
            model="gpt-4.1-mini-2025-04-14",
        )

        with patch.object(main, "get_openai_client", return_value=object()), patch.object(
            main,
            "create_initial_response",
            return_value=initial_response,
        ), patch.object(
            main,
            "execute_function_calls",
            return_value=([{"type": "function_call_output", "call_id": "call-1", "output": "{}"}], ["get_open_alerts"]),
        ), patch.object(
            main,
            "continue_response",
            return_value=final_response,
        ):
            result = main.run_copilot_query("What alerts are open for CAM24?")

        self.assertEqual(
            result.structured_output.summary, "CAM24 has one critical open alert."
        )
        self.assertEqual(result.structured_output.critical_alerts, 1)
        self.assertEqual(
            result.structured_output.recommended_actions,
            ["Inspect CAM24 immediately."],
        )
        self.assertEqual(result.tools_called, ["get_open_alerts"])
        self.assertEqual(result.model, "gpt-4.1-mini-2025-04-14")
        self.assertEqual(result.usage.input_tokens, 220)
        self.assertEqual(result.usage.output_tokens, 30)
        self.assertEqual(result.usage.total_tokens, 250)
        self.assertAlmostEqual(result.cost.estimated_cost_usd or 0, 0.000136)

    def test_query_copilot_converts_validation_error_to_http_exception(self):
        request = main.QueryRequest(message="What alerts are open?")

        with patch.object(main, "run_copilot_query", side_effect=ValidationError.from_exception_data("StructuredOutput", [])):
            with self.assertRaises(HTTPException) as caught:
                main.query_copilot(request)

        self.assertEqual(caught.exception.status_code, 500)
        self.assertEqual(
            caught.exception.detail,
            "Model returned invalid structured output.",
        )

    def test_deterministic_chat_query_detection(self):
        self.assertTrue(main.is_deterministic_chat_query("Cuántas alertas abiertas hay?"))
        self.assertTrue(main.is_deterministic_chat_query("Qué recursos están comprometidos?"))
        self.assertFalse(main.is_deterministic_chat_query("Qué debería hacer el operador?"))

    def test_run_chat_query_without_model(self):
        summary = self.make_summary()
        alerts = self.make_alerts()
        resources = self.make_resources()

        with patch.object(main, "build_operational_summary", return_value=summary), patch.object(
            main, "build_open_alert_items", return_value=alerts
        ), patch.object(
            main, "build_resource_items", return_value=resources
        ), patch.object(
            main, "update_session_metrics"
        ) as update_session_metrics, patch.object(
            main, "get_openai_client", side_effect=AssertionError("should not call OpenAI")
        ):
            result = main.run_chat_query("Qué alertas abiertas hay?")

        self.assertFalse(result.used_model)
        self.assertIsNone(result.model)
        self.assertIsNone(result.usage)
        self.assertEqual(result.source, "backend")
        self.assertIn("Hay 10 alertas abiertas", result.answer)
        update_session_metrics.assert_called_once()

    def test_run_chat_query_with_model(self):
        summary = self.make_summary()
        alerts = self.make_alerts()
        resources = self.make_resources()
        fake_response = SimpleNamespace(
            output_parsed=main.ChatAIOutput(
                answer="Hay 10 alertas abiertas y el operador debe priorizar Mixer Truck 04 y Silo 02.",
                recommended_actions=[
                    "Inspeccionar Mixer Truck 04 de inmediato.",
                    "Realizar inspección estructural urgente en Silo 02.",
                ],
            ),
            usage=SimpleNamespace(
                input_tokens=200,
                output_tokens=50,
                total_tokens=250,
            ),
            model="gpt-4.1-mini-2025-04-14",
        )

        with patch.object(main, "build_operational_summary", return_value=summary), patch.object(
            main, "build_open_alert_items", return_value=alerts
        ), patch.object(
            main, "build_resource_items", return_value=resources
        ), patch.object(
            main, "get_openai_client", return_value=object()
        ), patch.object(
            main, "create_chat_interpretation_response", return_value=fake_response
        ), patch.object(
            main, "update_session_metrics"
        ) as update_session_metrics:
            result = main.run_chat_query("Resume la situacion operativa.")

        self.assertTrue(result.used_model)
        self.assertEqual(result.model, "gpt-4.1-mini-2025-04-14")
        self.assertIsNotNone(result.usage)
        self.assertEqual(result.source, "backend_tools")
        self.assertIn("priorizar Mixer Truck 04 y Silo 02", result.answer)
        self.assertEqual(result.usage.input_tokens, 200)
        self.assertEqual(result.usage.output_tokens, 50)
        self.assertEqual(result.usage.total_tokens, 250)
        self.assertAlmostEqual(result.usage.estimated_cost_usd, 0.00016)
        update_session_metrics.assert_called_once()

    def test_build_indicators_uses_summary_and_session_metrics(self):
        summary = self.make_summary()
        session_metrics = {
            "generated_recommendations": 4,
            "last_copilot_query": "Qué alertas abiertas hay?",
            "session_estimated_cost_usd": 0.0008,
        }

        with patch.object(main, "build_operational_summary", return_value=summary), patch.object(
            main, "get_session_metrics", return_value=session_metrics
        ):
            indicators = main.build_indicators()

        self.assertEqual(indicators.open_alerts, 10)
        self.assertEqual(indicators.critical_alerts, 2)
        self.assertEqual(indicators.monitored_resources, 15)
        self.assertEqual(indicators.resources_with_alerts, 7)
        self.assertAlmostEqual(indicators.resources_with_alert_percentage, 46.67)
        self.assertEqual(indicators.generated_recommendations, 4)
        self.assertEqual(indicators.last_copilot_query, "Qué alertas abiertas hay?")
        self.assertAlmostEqual(indicators.session_estimated_cost_usd, 0.0008)

    def test_deterministic_chat_query_detection_v2_for_prioritization(self):
        self.assertTrue(
            main.is_deterministic_chat_query_v2(
                "Que alertas abiertas hay y que deberia priorizar el operador?"
            )
        )

    def test_run_chat_query_prioritization_without_model(self):
        summary = self.make_summary()
        alerts = self.make_alerts()
        resources = self.make_resources()

        with patch.object(main, "build_operational_summary", return_value=summary), patch.object(
            main, "build_open_alert_items", return_value=alerts
        ), patch.object(
            main, "build_resource_items", return_value=resources
        ), patch.object(
            main, "update_session_metrics"
        ) as update_session_metrics, patch.object(
            main, "get_openai_client", side_effect=AssertionError("should not call OpenAI")
        ):
            result = main.run_chat_query(
                "Que alertas abiertas hay y que deberia priorizar el operador?"
            )

        self.assertFalse(result.used_model)
        self.assertEqual(result.source, "backend")
        self.assertIn("El operador deberia priorizar", result.answer)
        self.assertIn("Mixer Truck 04 (MIX-004)", result.answer)
        self.assertIn("Silo 02 (SIL-002)", result.answer)
        update_session_metrics.assert_called_once()

    def test_run_chat_query_urgent_summary_without_model(self):
        summary = self.make_summary()
        alerts = self.make_alerts()
        resources = self.make_resources()

        with patch.object(main, "build_operational_summary", return_value=summary), patch.object(
            main, "build_open_alert_items", return_value=alerts
        ), patch.object(
            main, "build_resource_items", return_value=resources
        ), patch.object(
            main, "update_session_metrics"
        ) as update_session_metrics, patch.object(
            main, "get_openai_client", side_effect=AssertionError("should not call OpenAI")
        ):
            result = main.run_chat_query(
                "Soy operador de planta. Dame un resumen corto de lo mas urgente ahora."
            )

        self.assertFalse(result.used_model)
        self.assertEqual(result.source, "backend")
        self.assertIn("Lo mas urgente ahora son 2 alertas criticas", result.answer)
        self.assertIn("Mixer Truck 04 (MIX-004)", result.answer)
        self.assertIn("Silo 02 (SIL-002)", result.answer)
        update_session_metrics.assert_called_once()

    def test_extract_chatkit_message_text(self):
        message = self.make_chatkit_user_message()

        extracted = main.extract_chatkit_message_text(message)

        self.assertEqual(
            extracted,
            "Que alertas abiertas hay y que deberia hacer el operador?",
        )

    def test_chatkit_server_respond_reuses_run_chat_query(self):
        thread = self.make_chatkit_thread()
        message = self.make_chatkit_user_message()
        expected_response = main.ChatResponse(
            answer="Hay 10 alertas abiertas. El operador deberia priorizar Mixer Truck 04.",
            used_model=False,
            model=None,
            usage=None,
            source="backend",
        )

        async def collect_events():
            return [
                event
                async for event in main.CHATKIT_SERVER.respond(
                    thread,
                    message,
                    {},
                )
            ]

        with patch.object(main, "run_chat_query", return_value=expected_response):
            events = asyncio.run(collect_events())

        self.assertEqual(len(events), 1)
        self.assertEqual(events[0].item.content[0].text, expected_response.answer)

    def test_chatkit_server_respond_handles_internal_error(self):
        thread = self.make_chatkit_thread()
        message = self.make_chatkit_user_message()

        async def collect_events():
            return [
                event
                async for event in main.CHATKIT_SERVER.respond(
                    thread,
                    message,
                    {},
                )
            ]

        with patch.object(main, "run_chat_query", side_effect=RuntimeError("boom")):
            events = asyncio.run(collect_events())

        self.assertEqual(len(events), 1)
        self.assertIn(
            "No pude generar la respuesta operativa en este momento.",
            events[0].item.content[0].text,
        )

    def test_chatkit_store_load_threads_is_async(self):
        store = main.InMemoryChatKitStore()
        thread = self.make_chatkit_thread()

        async def exercise_store():
            await store.save_thread(thread, {})
            page = await store.load_threads(limit=20, after=None, order="desc", context={})
            return page

        page = asyncio.run(exercise_store())

        self.assertEqual(len(page.data), 1)
        self.assertEqual(page.data[0].id, "thread-1")


if __name__ == "__main__":
    unittest.main()
