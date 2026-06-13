"""
monitor.py — the Monitor agent, implemented as a LangGraph node.

═══════════════════════════════════════════════════════════════════════════
WHAT IS A "NODE"? Just a function with this exact contract:

    def node(state: State) -> dict:   # take the whole case file,
        ...                           # do your work,
        return {"some_key": value}    # return ONLY the keys you changed.

LangGraph calls it, then MERGES your returned dict into the State. You never
mutate the state in place; you return updates. (This functional style is what
makes the graph replayable and debuggable later in MLflow.)
═══════════════════════════════════════════════════════════════════════════

Monitor's job: turn the raw feed into a typed severity assessment per flight.
Note the genuine "agent" value — the feed already says `status: delayed`, but
it doesn't say *how bad that is*. Whether a 195-min delay is "major" or
"critical" depends on passengers, connections, route. That judgement — fuzzy,
context-dependent, explained in words — is what we hand to the LLM.

(Honest aside: for crisp rules you'd often skip the LLM. We use it here because
(a) it's the pattern every other agent will follow, and (b) real feeds arrive
as messy free text the LLM is genuinely better at normalizing. Don't reach for
an LLM when a regex will do — but DO learn the pattern here.)
"""
import json
from langchain_core.messages import SystemMessage, HumanMessage

from llm import get_llm
from state.schema import DisruptionState, FlightAssessment


# The rubric lives in the system prompt — this is prompt engineering doing the
# real work. A clear severity scale here is what keeps gemma's answers stable.
MONITOR_SYSTEM_PROMPT = """You are the Monitor agent in an airline disruption \
operations system for Riyadh Air. Given ONE flight's status data, assess how \
serious the disruption is.

Use this severity rubric:
- none:     on time, no passenger impact.
- minor:    short delay (under ~60 min) with few or no passengers connecting.
- major:    long delay, OR a meaningful number of passengers at risk of missing \
connections.
- critical: cancellation, diversion, or large-scale passenger stranding.

Be decisive and base severity on passenger impact, not just the raw status."""


def monitor_node(state: DisruptionState) -> dict:
    """Assess every flight in the feed and write the assessments back to state."""
    # 1. READ from the case file. Monitor only needs the raw feed.
    flights = state["flights"]

    # 2. Build the structured-output LLM once (reuse across flights).
    llm = get_llm().with_structured_output(FlightAssessment)

    # 3. Classify ONE FLIGHT AT A TIME.
    #    Remember Task C's "Tom Reilly" duplicates? Asking a small model to
    #    emit a *list* of many items is where it fell apart. So instead of one
    #    call returning all assessments, we loop and make N single-item calls.
    #    Slower, but far more reliable — a real engineering trade-off.
    assessments: list[FlightAssessment] = []
    for flight in flights:
        if flight["status"] != "on_time" and flight["pax_with_tight_connections"] > 0:   # skip on-time flights — we know they're "none" severity
            passenger_at_risk = True
        else:
            passenger_at_risk = False
            
        result = llm.invoke([
            SystemMessage(content=MONITOR_SYSTEM_PROMPT),
            # We hand the flight as JSON so the model sees clean key/values.
            HumanMessage(content=f"Assess this flight:\n{json.dumps(flight, indent=2)}"),
        ])
        result.passengers_at_risk = passenger_at_risk  # add this bit of logic ourselves
        assessments.append(result)

    # 4. RETURN only what changed. LangGraph merges this into the State, so
    #    downstream nodes will find it at state["assessments"].
    return {"assessments": assessments}
