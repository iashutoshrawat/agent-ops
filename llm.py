"""
llm.py — the ONE place that knows how to build a chat model.

WHY a factory (read this, it's the whole point):
Every agent needs an LLM, but no agent should hardcode *which* LLM. If the
provider lives behind a single function, you can swap gemma4:12b -> a bigger
local model -> OpenAI by changing ONE line, and all four agents follow along.
This is dependency injection: agents depend on the *interface* ("something I
can .invoke()"), never on the concrete provider. You'll thank yourself in
Phase 6 when you want to A/B two models without touching agent code.
"""
from langchain_ollama import ChatOllama

# Default to the local Gemma you already have pulled in Ollama.
DEFAULT_MODEL = "gemma4:12b"


def get_llm(model: str = DEFAULT_MODEL, temperature: float = 0.0, **kwargs):
    """Return a LangChain chat model.

    temperature=0  -> near-deterministic. For ops/decision agents (Monitor,
    Impact, Resolution) you want this: consistent, defensible classifications,
    not creativity. The Comms agent that writes passenger notes is the one
    place you'll later raise it.
    """
    return ChatOllama(model=model, temperature=temperature, **kwargs)


# --- Phase 0 demo: run `uv run python llm.py` to see two core LangChain ideas ---
if __name__ == "__main__":
    from typing import Literal
    from langchain_core.messages import SystemMessage, HumanMessage
    from pydantic import BaseModel, Field

    llm = get_llm()

    # IDEA 1 — A chat model takes a LIST OF MESSAGES and returns one AIMessage.
    # SystemMessage sets the persona/rules; HumanMessage is the user turn.
    # This message-list shape is the atom everything else is built on.
    print("=== plain call ===")
    resp = llm.invoke([
        SystemMessage(content="You are an airline operations assistant. Be terse."),
        HumanMessage(content="Flight RX123 JFK->LHR is delayed 3 hours. "
                             "In one sentence: the main passenger risk?"),
    ])
    print(resp.content)

    # IDEA 2 — Structured output. The power move for multi-agent systems:
    # instead of agents passing prose to each other, force the model to fill a
    # TYPED schema. with_structured_output() binds a Pydantic model, so .invoke()
    # returns a VALIDATED object (result.severity, not regex-on-a-string).
    # This is how Monitor will hand clean data to Impact in Phase 2.
    class DisruptionAssessment(BaseModel):
        # Literal makes the TYPE the constraint: the JSON schema sent to the model
        # lists only these four values, AND Pydantic rejects anything else. A bare
        # `str` would let "high" sneak through and break downstream routing.
        severity: Literal["none", "minor", "major", "critical"] = Field(
            description="severity of the disruption"
        )
        reason: str = Field(description="one short sentence")
        passengers_at_risk: bool

    print("\n=== structured call ===")
    structured_llm = llm.with_structured_output(DisruptionAssessment)
    result = structured_llm.invoke(
        "Flight RX123 JFK->LHR is cancelled. 180 passengers, 40 with tight connections."
    )
    print(result)
    print("typed access -> severity:", result.severity)
