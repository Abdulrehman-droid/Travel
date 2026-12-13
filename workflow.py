import time
from dataclasses import dataclass
from groq import Groq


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


def execute_agent(
    api_key: str,
    model: str,
    agent_key: str,
    user_input: str,
    temperature: float = 0.4,
) -> AgentResult:
    """Runs a single Groq LLM agent step and returns output with telemetry."""
    client = Groq(api_key=api_key)
    start_time = time.perf_counter()

    response = client.chat.completions.create(
        model=model,
        messages=[
            {"role": "system", "content": AGENT_PROMPTS[agent_key]},
            {"role": "user", "content": user_input},
        ],
        temperature=temperature,
    )

    elapsed = round(time.perf_counter() - start_time, 2)
    tokens = response.usage.total_tokens if response.usage else 0
    content = response.choices[0].message.content or ""

    return AgentResult(
        agent_name=agent_key,
        output=content,
        latency_sec=elapsed,
        tokens_used=tokens,
    )
