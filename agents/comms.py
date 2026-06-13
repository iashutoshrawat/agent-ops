"""
comms.py — the Comms agent (YOU build the node body).

Job: draft the passenger-facing notification for each resolved flight — pick a
channel, write a subject and a warm, clear body.

This agent is DIFFERENT from the ops agents in one important way: tone matters.
A delay notification should sound human and reassuring, not robotic. That's the
one place where you WANT some model creativity.

  → So here you raise the temperature:  get_llm(temperature=0.7)
    (the ops agents used the default 0.0 for consistent, defensible decisions.)

Reads `resolutions` so the message can tell the passenger what's being done for
them. You may also read `flights` / `assessments` for extra context if you like.
"""
from langchain_core.messages import SystemMessage, HumanMessage

from llm import get_llm
from state.schema import DisruptionState, PassengerMessage


# TODO: write a system prompt that sets a warm, empathetic, concise airline-comms
# voice. Tell it to acknowledge the disruption, state what's being done, and what
# the passenger should do next — WITHOUT over-promising. This prompt is where the
# agent's "personality" lives.
COMMS_SYSTEM_PROMPT = """You are Riyadh Air's customer agent"""


def comms_node(state: DisruptionState) -> dict:
    # 1. READ the resolutions (and anything else you want for context).
    resolutions = state["resolutions"]

    messages: list[PassengerMessage] = []

    # 2. TODO: loop over `resolutions`. For each:
    #      - build a HIGHER-temperature structured LLM:
    #            llm = get_llm(temperature=0.7).with_structured_output(PassengerMessage)
    #      - invoke with COMMS_SYSTEM_PROMPT + the resolution as context
    #      - append to `messages`
    for r in resolutions:
        llm = get_llm().with_structured_output(PassengerMessage)
        result = llm.invoke([
            SystemMessage(content=COMMS_SYSTEM_PROMPT),
            HumanMessage(content=f""),
        ])
        messages.append(result)
    # 3. RETURN your channel.
    return {"messages": messages}
