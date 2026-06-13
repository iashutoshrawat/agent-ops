"""
mock_flights.py — a deterministic, controllable flight feed for development.

WHY mock first: a real feed (OpenSky/AviationStack) is rate-limited, async,
and never gives you the exact disruption you want to test. With a fixed list
you can design the agents against KNOWN scenarios — an on-time flight, a short
delay, a long delay, a full cancellation — and assert they behave. We swap in
the live OpenSky client in Phase 4, behind the same shape.

Each flight is a plain dict (what an API would hand you). Note the fields the
Monitor will REASON over: delay length, passenger count, and how many of those
passengers have tight onward connections — that's what turns "a delay" into
"a crisis".
"""

MOCK_FLIGHTS = [
    {
        "flight_id": "RX101",
        "origin": "RUH", "dest": "LHR",
        "status": "delayed",
        "delay_minutes": 195,          # 3h15 — long-haul, big knock-on
        "passengers": 280,
        "pax_with_tight_connections": 45,
        "aircraft": "A321neo",
    },
    {
        "flight_id": "RX205",
        "origin": "JED", "dest": "DXB",
        "status": "on_time",
        "delay_minutes": 0,
        "passengers": 180,
        "pax_with_tight_connections": 0,
        "aircraft": "A320neo",
    },
    {
        "flight_id": "RX330",
        "origin": "RUH", "dest": "JFK",
        "status": "cancelled",          # the worst case: 310 pax stranded
        "delay_minutes": None,
        "passengers": 310,
        "pax_with_tight_connections": 120,
        "aircraft": "B787-9",
    },
    {
        "flight_id": "RX412",
        "origin": "RUH", "dest": "CAI",
        "status": "delayed",
        "delay_minutes": 40,            # short delay, almost nobody connecting
        "passengers": 160,
        "pax_with_tight_connections": 8,
        "aircraft": "A320neo",
    },
]
