import time
from dataclasses import dataclass
from groq import Groq, NotFoundError, AuthenticationError, RateLimitError


@dataclass
class AgentResult:
    agent_name: str
    output: str
    latency_sec: float
    tokens_used: int


AGENT_PROMPTS = {
    "scout": (
        "You are Agent 1: Trip Constraint Scout. "
        "Analyze the user's raw trip request and extract structured bullet points for: "
        "1) Destination & Region, 2) Duration & Best Pace, 3) Season/Weather Considerations, "
        "4) Estimated Budget Tier, and 5) Top 3 Traveler Priorities. Keep it crisp and factual."
    ),
    "architect": (
        "You are Agent 2: Route & Itinerary Architect. "
        "Using the extracted trip constraints, design an optimized day-by-day itinerary "
        "(Morning, Afternoon, Evening) that groups nearby attractions to minimize travel backtracking. "
        "Include local food spots and realistic transit pacing."
    ),
    "logistics": (
        "You are Agent 3: Local Logistics & Budget Specialist. "
        "Based on the human-approved itinerary and original trip goal, generate: "
        "1) Tailored Packing Checklist (weather & activity specific), "
        "2) Local Transport & Booking Tips, and "
        "3) Estimated Daily Cost Breakdown (Accommodation, Food, Transit, Activities)."
    ),
}


def get_available_models(api_key: str) -> list[str]:
    """Fetches active chat-capable models enabled for this Groq API key."""
    fallback_models = [
        "openai/gpt-oss-120b",
        "openai/gpt-oss-20b",
        "llama-3.3-70b-versatile",
        "llama-3.1-8b-instant",
    ]
    try:
        client = Groq(api_key=api_key.strip())
        models_resp = client.models.list()
        excluded = ("whisper", "guard", "orpheus", "tts")
        active = [
            m.id
            for m in models_resp.data
            if getattr(m, "active", True) and not any(x in m.id.lower() for x in excluded)
        ]
        return sorted(active) if active else fallback_models
    except Exception:
        return fallback_models


def execute_agent(
    api_key: str,
    model: str,
    agent_key: str,
    user_input: str,
    temperature: float = 0.4,
) -> AgentResult:
    """Runs a single Groq LLM agent step and returns output with telemetry."""
    client = Groq(api_key=api_key.strip())
    start_time = time.perf_counter()

    try:
        response = client.chat.completions.create(
            model=model,
            messages=[
                {"role": "system", "content": AGENT_PROMPTS[agent_key]},
                {"role": "user", "content": user_input},
            ],
            temperature=temperature,
        )
    except NotFoundError as e:
        raise RuntimeError(
            f"Model '{model}' was not found or is disabled in your Groq project. "
            f"Pick another model from the sidebar dropdown. Details: {e}"
        ) from e
    except AuthenticationError as e:
        raise RuntimeError("Invalid Groq API key. Double-check your key in the sidebar.") from e
    except RateLimitError as e:
        raise RuntimeError(f"Groq rate limit hit for '{model}'. Wait a moment or switch models.") from e

    elapsed = round(time.perf_counter() - start_time, 2)
    tokens = response.usage.total_tokens if response.usage else 0
    content = response.choices[0].message.content or ""

    return AgentResult(
        agent_name=agent_key,
        output=content,
        latency_sec=elapsed,
        tokens_used=tokens,
    )
