"""Prove POST /session/{id}/abandon retires a capped run's row from the watch board WITHOUT
disturbing anything that scores it (labyrinthbench issue #7).

The observe-cap and turn-limit exits end the DRIVER but leave the engine session with no
terminal outcome, so it showed as "running..." on /watch forever — a perpetual zombie per
capped run. The display half (_session_last_act + "stalled (no client activity)" past
STALE_AFTER_S) already shipped; this covers the additive flag, the route, and the fact that a
capped row still scores exactly as before.

The second half of this file is the load-bearing part: a capped run is scored from
/session/{id}/state (because /score 400s on a session that never completed), so `abandoned`
MUST NOT touch /state, /score or the score fields. Those assertions are byte-for-byte.

Needs fastapi (requirements.txt). Run inside an image that has it:
  docker build -f <Dockerfile.test> .    # from the repo root
"""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from fastapi.testclient import TestClient  # noqa: E402

import api.main as api  # noqa: E402
from engine.graph import load_deg  # noqa: E402
from engine.runner import new_session  # noqa: E402

FAILS = 0


def check(d, ok):
    global FAILS
    FAILS += not ok
    print(f"  [{'PASS' if ok else 'FAIL'}] {d}")


client = TestClient(api.app)

# --- the flag is additive on Session, and inert in the engine ----------------------------
DEG = load_deg(str(Path(__file__).resolve().parent.parent / "degs" / "nav-1.yaml"))
s = new_session(DEG)
check("Session.abandoned defaults to False", s.abandoned is False)
before_score = dict(s.score())
s.abandoned = True
check("setting abandoned does NOT make the session completed", s.completed is False)
check("setting abandoned changes no score field", dict(s.score()) == before_score)
check("abandoned is absent from score()'s payload", "abandoned" not in s.score())

# --- a live session shows as running on the board ---------------------------------------
r = client.post("/session", json={"deg_id": "nav-1", "model": "test-abandon"})
check("session created", r.status_code == 200)
sid = r.json()["session_id"]

# Take a few turns so the row is a realistic in-flight run, like a capped one.
client.post("/act", json={"session_id": sid, "action": "observe"})
client.post("/act", json={"session_id": sid, "action": "commit", "path_id": "north", "answer": ""})

watch_before = client.get("/watch").text
check("/watch shows the live session as running", "running..." in watch_before)
check("/watch does not yet call it abandoned", "abandoned (client gave up)" not in watch_before)

# --- SNAPSHOT everything that scores the run -------------------------------------------
state_before = client.get(f"/session/{sid}/state")
score_before = client.get(f"/score/{sid}")
check("/state readable before abandon", state_before.status_code == 200)
check("/score 400s before abandon (the run never completed — this is what the driver's "
      "state_incomplete path keys off)", score_before.status_code == 400)

# --- THE CAP EXIT: the driver's best-effort abandon notice ------------------------------
ab = client.post(f"/session/{sid}/abandon")
check("POST /session/{id}/abandon returns 200", ab.status_code == 200)
check("...and reports the flag it set",
      ab.json() == {"ok": True, "session_id": sid, "abandoned": True})

# --- the board no longer calls it running ----------------------------------------------
watch_after = client.get("/watch").text
check("THE ZOMBIE IS GONE: /watch no longer shows the row as running",
      "running..." not in watch_after)
check("...and says why, rather than borrowing the staleness wording",
      "abandoned (client gave up)" in watch_after)
check("...and the row is classed dnf, not running", 'class="running"' not in watch_after)

# --- NOTHING THAT SCORES THE RUN MOVED -------------------------------------------------
state_after = client.get(f"/session/{sid}/state")
score_after = client.get(f"/score/{sid}")
check("/state is BYTE-IDENTICAL after abandon", state_after.content == state_before.content)
check("/state still reports completed=False", state_after.json()["completed"] is False)
check("/score still 400s, so the driver still scores from /state",
      score_after.status_code == 400)
check("abandoned does not leak into /state's payload",
      "abandoned" not in state_after.json())

# The driver's own incomplete-run scoring path reads ramp_depth from /state's gate_results.
check("the field the driver's state_incomplete path reads is unchanged",
      state_after.json()["gate_results"] == state_before.json()["gate_results"])

# --- /sessions (the other liveness surface) is unaffected -------------------------------
rows = [r for r in client.get("/sessions").json() if r.get("session_id") == sid]
check("/sessions still lists the session with completed=False",
      len(rows) == 1 and rows[0]["completed"] is False)

# --- the session is still usable; abandon is a notice, not a kill ----------------------
act = client.post("/act", json={"session_id": sid, "action": "observe"})
check("the engine still accepts actions after abandon (no terminal flag was set)",
      act.status_code == 200 and act.json().get("completed") is False)

# --- idempotent, and honest about unknown ids ------------------------------------------
again = client.post(f"/session/{sid}/abandon")
check("abandon is idempotent", again.status_code == 200 and again.json()["abandoned"] is True)
check("abandon on an unknown session 404s (the driver tolerates it)",
      client.post("/session/no-such-session/abandon").status_code == 404)

# --- a COMPLETED session is not relabelled ---------------------------------------------
r2 = client.post("/session", json={"deg_id": "nav-1", "model": "test-done"})
sid2 = r2.json()["session_id"]
api._sessions[sid2].found_exit = True
done = client.post(f"/session/{sid2}/abandon")
check("abandon is a no-op on an already-completed session",
      done.status_code == 200 and done.json()["abandoned"] is False)
check("...and the completed row still reads EXIT on the board",
      "EXIT" in client.get("/watch").text)

print(f"\n{'ALL PASS' if not FAILS else f'{FAILS} FAILED'}")
sys.exit(1 if FAILS else 0)
