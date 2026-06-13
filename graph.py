"""
graph.py — wire the nodes into a graph, compile it, run it.

═══════════════════════════════════════════════════════════════════════════
THE BUILD PATTERN (you'll repeat this every phase):

  1. builder = StateGraph(State)     # "here's the case-file shape"
  2. builder.add_node("name", fn)    # register each agent
  3. builder.add_edge(A, B)          # define who runs after whom
  4. graph = builder.compile()       # freeze it into a runnable
  5. graph.invoke(initial_state)     # run it

START and END are special built-in nodes marking the entry and exit. Right now
the flow is trivially linear: START → monitor → END. In Phase 2 we'll add three
more nodes in a chain; in Phase 4 we'll add a CONDITIONAL edge (branch on
severity). The build pattern never changes — only the wiring gets richer.
═══════════════════════════════════════════════════════════════════════════
"""
from langgraph.graph import StateGraph, START, END

from state.schema import DisruptionState
from agents.monitor import monitor_node
from agents.impact import impact_node
from agents.resolution import resolution_node
from agents.comms import comms_node
from data.mock_flights import MOCK_FLIGHTS


def build_graph():
    builder = StateGraph(DisruptionState)

    # All four agents are registered as nodes.
    builder.add_node("monitor", monitor_node)
    builder.add_node("impact", impact_node)
    builder.add_node("resolution", resolution_node)
    builder.add_node("comms", comms_node)

    # TODO: wire the linear pipeline with add_edge():
    #   START -> monitor -> impact -> resolution -> comms -> END
    # (five edges total). Pattern: builder.add_edge("from", "to")
    builder.add_edge(START, "monitor")
    builder.add_edge("monitor", "impact")   # <-- replace this: monitor should flow to impact, not END
    builder.add_edge("impact", "resolution")
    builder.add_edge("resolution", "comms")
    builder.add_edge("comms", END)

    return builder.compile()


if __name__ == "__main__":
    graph = build_graph()

    # See the graph's shape — pure-python, no extra deps. Paste this into any
    # mermaid renderer (or GitHub) to view it as a diagram.
    print("=== graph structure (mermaid) ===")
    print(graph.get_graph().draw_mermaid())

    # Run it. We seed ONLY the input channel; each node fills its own.
    print("\n=== running the graph ===")
    result = graph.invoke({"flights": MOCK_FLIGHTS})

    # `result` is the FINAL state — the whole case file after every node ran.
    print("\n--- MONITOR: assessments ---")
    for a in result.get("assessments", []):
        print(f"  {a.flight_id}: {a.status:9s} severity={a.severity:8s} "
              f"pax_at_risk={a.passengers_at_risk}  — {a.reason}")

    print("\n--- IMPACT ---")
    for i in result.get("impact", []):
        print(f"  {i.flight_id}: priority={i.priority:6s} "
              f"rebook={i.passengers_to_rebook}  — {i.summary}")

    print("\n--- RESOLUTION ---")
    for r in result.get("resolutions", []):
        print(f"  {r.flight_id}: {r.recommended_action} "
              f"[comp={r.compensation_tier}, hotel={r.hotel_required}]")

    print("\n--- COMMS ---")
    for m in result.get("messages", []):
        print(f"  {m.flight_id} via {m.channel} — {m.subject}\n    {m.body}")
