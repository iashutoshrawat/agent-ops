"""
resolution.py — the Resolution agent (YOU build the node body).

Job: for each impacted flight, propose a concrete resolution — what action to
take, what compensation passengers are owed, whether a hotel is needed.

Reads the `impact` channel (Impact already filtered to disrupted flights, so you
DON'T need to re-filter — just act on every impact entry).

NOTE: in Phase 2 the LLM just *reasons* about options (it might invent a flight
number — that's fine for now). In Phase 3 we hand it real TOOLS to look up actual
alternates and compute compensation, and the guessing stops. Feel that gap as
you build this — it's the motivation for tools.
"""
import json
from langchain_core.messages import SystemMessage, HumanMessage

from llm import get_llm
from state.schema import DisruptionState, FlightResolution


RESOLUTION_SYSTEM_PROMPT = """You are the Resolution agent in Riyadh Air's \
disruption operations system. Given a flight's impact analysis, propose ONE \
concrete resolution: the recommended action (rebooking plan), the compensation \
tier passengers are owed, and whether overnight accommodation is required. Be \
specific and decisive."""


def resolution_node(state: DisruptionState) -> dict:
    # 1. READ the Impact agent's output.
    impacts = state["impact"]

    resolutions: list[FlightResolution] = []
    llm = get_llm().with_structured_output(FlightResolution)
    # 2. TODO: loop over `impacts`, and for each one:
    #      - bind a structured-output LLM to FlightResolution
    #      - invoke with RESOLUTION_SYSTEM_PROMPT + the impact as JSON
    #      - append to `resolutions`
    for i in impacts:
        result = llm.invoke([
            SystemMessage(content=RESOLUTION_SYSTEM_PROMPT),
            HumanMessage(content=f"For the flight with the impact as {i.model_dump()}, suggest the resolution plan"),
        ])
        resolutions.append(result)

    # 3. RETURN your channel.
    return {"resolutions": resolutions}
