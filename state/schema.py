"""
schema.py — the shared State and the agent output types.

═══════════════════════════════════════════════════════════════════════════
THE ONE BIG IDEA: State is the "case file" that flows through the graph.
═══════════════════════════════════════════════════════════════════════════
A LangGraph app is a set of nodes (your agents) connected by edges. They do
NOT call each other directly and they do NOT pass arguments to each other.
Instead, there is ONE shared object — the State — that LangGraph hands to each
node. A node reads what it needs and returns a small dict of UPDATES, which
LangGraph merges back into the State before calling the next node.

  flights ─► [Monitor] writes assessments ─► [Impact] reads assessments,
            writes impact ─► [Resolution] ... ─► [Comms] ...

So the way Monitor "talks to" Impact is: Monitor writes `assessments` into the
State; Impact later reads `state["assessments"]`. The State IS the communication
channel. Get this and you understand 80% of LangGraph.

We use a TypedDict (not a Pydantic model) for the State because that's what
LangGraph expects as the graph's schema — its keys define the "channels" that
nodes can read and write.
"""
from typing import TypedDict, Literal
from pydantic import BaseModel, Field


# ── The Monitor agent's PER-FLIGHT output ───────────────────────────────────
# This is a Pydantic model (exactly like your exercise) because the LLM fills
# it via with_structured_output. Pydantic = "the shape the LLM must return".
# TypedDict (below) = "the shape of the shared graph state". Two different jobs.
class FlightAssessment(BaseModel):
    flight_id: str = Field(description="the flight number, e.g. RX101")
    status: Literal["on_time", "delayed", "cancelled", "diverted"] = Field(
        description="the operational status of the flight"
    )
    severity: Literal["none", "minor", "major", "critical"] = Field(
        description="how serious the disruption is for passengers and operations"
    )
    reason: str = Field(description="one short sentence justifying the severity")
    passengers_at_risk: bool = Field(
        description="true if any passengers face missed connections or stranding"
    )


# ── The Impact agent's PER-FLIGHT output ────────────────────────────────────
# Impact reasons about DOWNSTREAM effects: who misses connections, crew/aircraft
# knock-ons, how many people actually need rebooking. The narrative + priority
# are judgement (LLM); passengers_to_rebook is a number you could compute OR let
# the LLM estimate — your call when you fill the node.
class FlightImpact(BaseModel):
    flight_id: str = Field(description="the flight number this impact is for")
    summary: str = Field(
        description="2-3 sentences on the downstream effects: broken connections, "
                    "crew/aircraft knock-ons, network ripple"
    )
    passengers_to_rebook: int = Field(
        ge=0, description="how many passengers will need rebooking"
    )
    priority: Literal["low", "medium", "high"] = Field(
        description="how urgently ops must act on this flight"
    )


# ── The Resolution agent's PER-FLIGHT output ────────────────────────────────
# Resolution proposes what to DO. In Phase 2 it just reasons; in Phase 3 we give
# it real tools (search alternates, compute compensation) and it stops guessing.
class FlightResolution(BaseModel):
    flight_id: str = Field(description="the flight number this resolution is for")
    recommended_action: str = Field(
        description="the concrete recommended action, e.g. 'Rebook affected pax on "
                    "RX-220 via DXB departing 19:40'"
    )
    compensation_tier: Literal["none", "meal_voucher", "hotel", "cash"] = Field(
        description="what compensation passengers are owed"
    )
    hotel_required: bool = Field(description="whether overnight accommodation is needed")


# ── The Comms agent's PER-FLIGHT output ─────────────────────────────────────
# Comms drafts the passenger-facing message. This is the ONE agent where you'll
# want HIGHER temperature — tone and empathy matter, unlike the ops agents.
class PassengerMessage(BaseModel):
    flight_id: str = Field(description="the flight number this message is for")
    channel: Literal["sms", "email", "app_push"] = Field(
        description="best channel given urgency (sms/push for urgent, email for detail)"
    )
    subject: str = Field(description="short subject/headline")
    body: str = Field(description="the passenger-facing message, warm and clear")


# ── The shared graph State ───────────────────────────────────────────────────
# It GROWS as the pipeline grows. Each agent owns exactly one channel: it READS
# upstream channels and WRITES its own. That ownership rule is what keeps a
# multi-agent system understandable.
class DisruptionState(TypedDict):
    flights: list[dict]                      # INPUT: the raw feed
    assessments: list[FlightAssessment]      # Monitor writes this
    impact: list[FlightImpact]               # Impact writes this    (you build)
    resolutions: list[FlightResolution]      # Resolution writes this (you build)
    messages: list[PassengerMessage]         # Comms writes this      (you build)
