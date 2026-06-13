"""
impact.py — the Impact agent (YOU build the node body).

Job: read the Monitor's assessments and reason about DOWNSTREAM effects —
broken connections, crew/aircraft knock-ons, how many passengers need rebooking.

This is the SAME node pattern as monitor.py. Two new wrinkles to notice:
  • It reads TWO channels: `assessments` (severity) AND `flights` (passenger
    counts live here, not in the assessment). Agents can read anything upstream.
  • It should SKIP healthy flights — no point analysing an on-time flight.
    Only assessments with severity != "none" deserve work.
"""
import json
from langchain_core.messages import SystemMessage, HumanMessage

from llm import get_llm
from state.schema import DisruptionState, FlightImpact


IMPACT_SYSTEM_PROMPT = """You are the Impact agent in Riyadh Air's disruption \
operations system. Given a disrupted flight and its severity assessment, reason \
about the downstream operational impact: how many connections break, crew or \
aircraft knock-on effects, and how many passengers realistically need rebooking. \
Be concrete and quantitative where you can."""


def impact_node(state: DisruptionState) -> dict:
    # 1. READ upstream channels.
    assessments = state["assessments"]
    flights = state["flights"]

    # Handy lookup so you can fetch a flight's passenger data by id.
    # (assessments carry severity; flights carry passenger/connection counts.)
    flights_by_id = {f["flight_id"]: f for f in flights}

    impacts: list[FlightImpact] = []

    # 2. TODO: loop over `assessments`. SKIP any where a.severity == "none".
    #    For each disrupted flight:
    #      - grab its raw data:  flight = flights_by_id[a.flight_id]
    #      - build a structured-output LLM bound to FlightImpact
    #      - invoke it with IMPACT_SYSTEM_PROMPT + a HumanMessage containing both
    #        the assessment (a.model_dump()) and the flight data (json.dumps(flight))
    #      - append the result to `impacts`
    #
    #    Pattern reminder (from monitor.py):
    #      llm = get_llm().with_structured_output(FlightImpact)
    #      result = llm.invoke([SystemMessage(...), HumanMessage(...)])
    llm = get_llm().with_structured_output(FlightImpact)

    for a in assessments:
        if a.severity != "none":
          flight = flights_by_id[a.flight_id]
          result = llm.invoke([
            SystemMessage(content=IMPACT_SYSTEM_PROMPT),
            HumanMessage(content=f"For the flight data {json.dumps(flight)} and with the assesment as {a.model_dump()} find the impact"),               
          ])
          impacts.append(result)

    # 3. RETURN only your channel.
    return {"impact": impacts}
