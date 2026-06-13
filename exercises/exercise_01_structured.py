"""
Exercise 01 — LangChain messages + structured output.

Goal: get fluent with the two atoms from Phase 0 before we build agents.
Run with:  uv run python exercises/exercise_01_structured.py

Fill in the three TODO blocks (A, B, C). Hints are inline. The print
harness at the bottom already calls your functions — don't touch it until
everything runs. Solution check: ask me to review when you're done.
"""
from typing import Literal
from langchain.messages import SystemMessage, HumanMessage
from pydantic import BaseModel, Field

# Reuse YOUR factory from Phase 0 — note how it pays off already.
import sys, os
sys.path.append(os.path.dirname(os.path.dirname(__file__)))
from llm import get_llm


# ─────────────────────────────────────────────────────────────────────────────
# TASK A — a plain chat call (warm-up)
# Write a function that asks the model to summarize a delay in <= 10 words.
# Use a SystemMessage to set the persona and a HumanMessage for the input.
# Return the string text (remember: .content).
# ─────────────────────────────────────────────────────────────────────────────
def summarize_delay(delay_text: str) -> str:
    from langchain_core.messages import SystemMessage, HumanMessage
    llm = get_llm()
    resp = llm.invoke([
        SystemMessage(content="You are an airline operations assistant."),
        HumanMessage(content=f"Summarize this delay in 10 words or less: {delay_text}"),
    ])
    return resp.content

# ─────────────────────────────────────────────────────────────────────────────
# TASK B — structured extraction
# Define a schema for a passenger's rebooking request, then a function that
# extracts it from free text using with_structured_output().
#
# Your RebookingRequest must include AT LEAST:
#   - preferred_cabin : Literal of economy / premium / business / first
#   - needs_hotel     : bool
#   - max_layovers    : int   (use Field(ge=0) to forbid negatives)
#   - special_requests: list[str]
#   - urgency         : Literal of low / medium / high
# Add a description= to each field — the model reads those as instructions.
# ─────────────────────────────────────────────────────────────────────────────
class RebookingRequest(BaseModel):
    preferred_cabin: Literal["economy", "premium", "business", "first"] = Field(
        description="the customer's preferred cabin class"
    )
    needs_hotel: bool = Field(description="whether the customer needs a hotel")
    max_layovers: int = Field(ge=0, description="the maximum number of layovers the customer is willing to accept")
    special_requests: list[str] = Field(description="a list of any special requests the customer has")
    urgency: Literal["low", "medium", "high"] = Field(description="the urgency level of the rebooking request")


def parse_rebooking(text: str) -> RebookingRequest:
    llm = get_llm()
    resp = llm.with_structured_output(RebookingRequest).invoke(text)
    return resp

# ─────────────────────────────────────────────────────────────────────────────
# TASK C (stretch) — a NESTED model
# A dispatcher paragraph mentions several passengers. Extract them all.
# This is the shape Monitor will use: a top-level object holding a LIST of
# sub-objects. Notice you only change the SCHEMA — the call is identical.
# ─────────────────────────────────────────────────────────────────────────────
class Passenger(BaseModel):
    name: str = Field(description="the passenger's full name")
    has_connection: bool = Field(description="whether the passenger is connecting to another flight or not")
    tier: Literal["blue", "silver", "gold"] = Field(description="the passenger's loyalty tier")


class PassengerManifest(BaseModel):
    passengers: list[Passenger] = Field(description="a list of passengers affected by the disruption")

def parse_manifest(text: str) -> "PassengerManifest":
    llm = get_llm()
    resp = llm.with_structured_output(PassengerManifest).invoke([
        SystemMessage(content="You are an airline operations assistant. Extract the passenger manifest from this dispatcher note. Extract distinct passengers, even if they are mentioned multiple times."),
        HumanMessage(content=f"This is the dispatcher note: {text}"),
    ])
    return resp


# ─────────────────────────────────────────────────────────────────────────────
# Print harness — leave as-is. Comment out tasks you haven't reached yet.
# ─────────────────────────────────────────────────────────────────────────────
if __name__ == "__main__":
    print("=== Task A ===")
    print(summarize_delay("RX450 DXB->LHR delayed 5h due to a crew timeout in Dubai."))

    print("\n=== Task B ===")
    req = parse_rebooking(
        "Hi, my flight got cancelled. I'd really like business class if possible, "
        "I'll need a hotel for tonight, and please no more than one stop. "
        "I'm travelling with a service dog. This is urgent — I have a wedding tomorrow."
    )
    print(req)
    print("typed access -> cabin:", req.preferred_cabin, "| layovers:", req.max_layovers)

    print("\n=== Task C (stretch) ===")
    manifest = parse_manifest(
        "On the cancelled RX450 we have Aisha Khan, a gold-tier flyer with a tight "
        "connection to Riyadh; Tom Reilly, silver tier, no onward connection; and "
        "Maria Santos, blue tier, connecting to Jeddah."
    )
    for p in manifest.passengers:
        print(p)
