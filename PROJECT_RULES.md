# Cost Control Rule

Before adding any new OpenAI-powered feature, the backend must expose usage data per call.

Every OpenAI call must answer:
1. How many input tokens were used?
2. How many output tokens were used?
3. How many total tokens were used?
4. Which model was used?
5. Could this have been solved without calling the model?

Implementation constraints:
- Keep prompts short.
- Keep responses short.
- Use the cheapest valid model available.
- Do not use RAG.
- Do not use File Search.
- Do not use images.
- Do not use audio.
- Do not add unnecessary reasoning.
- Do not add extra architecture.

Architecture principle:
- Deterministic logic stays outside the model.
- Use Python/FastAPI/PostgreSQL/SQL for deterministic processing.
- Use OpenAI only for interpretation, summarization, explanation, reasoning, and natural language generation.

MVP goal:
- Complete the MVP spending ideally less than USD 1 from the available credit.