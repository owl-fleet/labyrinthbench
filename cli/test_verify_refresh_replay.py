"""Prove cli/verify.py's Level-2 re-drive reproduces the harness's free observe-refresh
(labyrinthbench issue #26).

run_eval.py POSTs a free `observe` after every turn whose dispatched action was not
observe/pull and which did not end the run, whenever the arm refreshes the model's view of the
node. That observe is an engine event but NOT a model turn, so it appears in `events` and never
in `turns_log` — one extra event INTERLEAVED per turn, which the old prefix-offset tolerance
(offset = len(submitted) - len(regenerated), submitted[offset:] == regenerated) could not
absorb. Every wipe-curated / accumulate+refresh / +actions / +pad row therefore failed with
"submitted 2N, re-drive produced N" while control and no-refresh rows verified.

No network, no GPU, no results fixture: rows are built by driving the real engine through a
fixed action list, and the expected event counts below are hand-derived from that list rather
than from the code under test, so a re-drive that silently stopped refreshing would fail here.
"""
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
import cli.verify as verify  # noqa: E402
from engine.graph import load_deg  # noqa: E402
from engine.runner import new_session  # noqa: E402

DEG_PATH = Path(__file__).resolve().parent.parent / "degs" / "nav-1.yaml"
DEG = load_deg(str(DEG_PATH))

FAILS = 0


def check(d, ok):
    global FAILS
    FAILS += not ok
    print(f"  [{'PASS' if ok else 'FAIL'}] {d}")


# One turn per tuple: (what the model's action_parsed recorded, the turn's engine_text, and
# whether run_eval.py issues its free observe AFTER that turn). `north` is nav-1's open
# start->atrium corridor, so no gate answer is needed and the run stays well inside budget.
#   commit  -> refreshes          note -> refreshes (it is not observe/pull)
#   observe -> does NOT refresh   a [400->observe] turn -> does NOT (that branch `continue`s)
TURNS = [
    ({"action": "commit", "path_id": "north", "answer": ""}, "", True),
    ({"action": "note", "text": "G1=42"}, "", True),
    ({"action": "observe"}, "", False),
    ({"action": "commit", "path_id": "no_such_path", "answer": ""}, "[400→observe] obs", False),
    ({"action": "note", "text": "again"}, "", True),
    ({"action": "observe"}, "", False),
]

# Hand-derived from TURNS. Both counts include the harness's pre-loop bootstrap observe, which
# is what makes the submitted stream exactly one longer than a re-drive of the logged turns.
#   refresh:    1 + (1+1) + (1+1) + 1 + 1 + (1+1) + 1 == 10
#   no refresh: 1 +  1    +  1    + 1 + 1 +  1    + 1 ==  7
EXPECTED_REFRESH_EVENTS = 10
EXPECTED_PLAIN_EVENTS = 7
EXPECTED_REFRESH_ACTIONS = ["observe", "commit", "observe", "note", "observe",
                            "observe", "observe", "note", "observe", "observe"]
EXPECTED_PLAIN_ACTIONS = ["observe", "commit", "note", "observe", "observe", "note", "observe"]


def build_row(refresh, policy="wipe-curated", stateless=None):
    """Drive the real engine through TURNS under one harness configuration and return a row
    shaped like a results JSONL line."""
    session = new_session(load_deg(str(DEG_PATH)))
    session.observe()  # the harness's pre-loop bootstrap observe
    turns_log = []
    for i, (parsed, engine_text, refreshes_after) in enumerate(TURNS, 1):
        dispatched = {"action": "observe"} if engine_text.startswith("[400") else parsed
        kind = dispatched["action"]
        if kind == "commit":
            session.commit(dispatched.get("path_id", ""), dispatched.get("answer", ""))
        elif kind == "note":
            session.note_action(dispatched.get("text", ""))
        else:
            session.observe()
        turns_log.append({"turn": i, "action_parsed": parsed, "engine_text": engine_text})
        if refresh and refreshes_after:
            session.observe()
    row = dict(session.score())
    row["turns_log"] = turns_log
    row["context_policy"] = policy
    if stateless is not None:
        row["stateless"] = stateless
    return row


def redrives(row):
    """True if verify accepts the row's Level-2 re-drive."""
    try:
        verify.redrive_session(row, DEG)
        return True
    except verify.RowFailure:
        return False


def failure_of(row):
    try:
        verify.redrive_session(row, DEG)
        return None
    except verify.RowFailure as e:
        return str(e)


# --- the fixtures really do exhibit the shapes the defect described ---------------------
refresh_row = build_row(refresh=True)
plain_row = build_row(refresh=False, policy="accumulate")

check(f"refresh fixture has the interleaved shape ({EXPECTED_REFRESH_EVENTS} events)",
      len(refresh_row["events"]) == EXPECTED_REFRESH_EVENTS)
check("refresh fixture's event actions interleave the free observes",
      [e["action"] for e in refresh_row["events"]] == EXPECTED_REFRESH_ACTIONS)
check(f"no-refresh fixture is one event per turn plus bootstrap ({EXPECTED_PLAIN_EVENTS})",
      len(plain_row["events"]) == EXPECTED_PLAIN_EVENTS)
check("no-refresh fixture's event actions carry no extra observes",
      [e["action"] for e in plain_row["events"]] == EXPECTED_PLAIN_ACTIONS)
check("both fixtures replay the SAME number of model turns (the extra events are not turns)",
      len(refresh_row["turns_log"]) == len(plain_row["turns_log"]) == len(TURNS))

# --- THE DEFECT: a declared refresh arm must now re-drive ------------------------------
check("wipe-curated row with interleaved refreshes re-drives (issue #26)",
      redrives(refresh_row))
check("the same row also passes the Level-1 events walk",
      (lambda: verify.check_row_level1(refresh_row, DEG) or True)())

# --- the regression control: a no-refresh arm is untouched -----------------------------
check("accumulate row without refreshes still re-drives", redrives(plain_row))

# --- STRICTNESS: a declared policy's refresh setting is not optional -------------------
# This is what keeps the fix from being a blanket tolerance — the arm declares its behaviour,
# so a stream that disagrees with the declaration must still FAIL.
mislabelled_plain = build_row(refresh=True, policy="accumulate")
check("interleaved stream declared `accumulate` FAILS (declaration is binding)",
      not redrives(mislabelled_plain))
check("...and fails on the event count, naming both lengths",
      "event count" in (failure_of(mislabelled_plain) or ""))

mislabelled_refresh = build_row(refresh=False, policy="wipe-curated")
check("non-interleaved stream declared `wipe-curated` FAILS",
      not redrives(mislabelled_refresh))

check("wipe-curated-norefresh (the chunk-04 falsifier) is treated as NO refresh",
      redrives(build_row(refresh=False, policy="wipe-curated-norefresh"))
      and not redrives(build_row(refresh=True, policy="wipe-curated-norefresh")))
check("accumulate+refresh is treated as a refresh arm",
      redrives(build_row(refresh=True, policy="accumulate+refresh"))
      and not redrives(build_row(refresh=False, policy="accumulate+refresh")))
check("wipe-curated+actions and +pad are refresh arms (they inherit the flag)",
      redrives(build_row(refresh=True, policy="wipe-curated+actions"))
      and redrives(build_row(refresh=True, policy="wipe-curated+pad")))

# --- an undeclared policy is not re-drivable, loudly ----------------------------------
unknown = build_row(refresh=True, policy="not-a-real-policy")
check("a context_policy outside the registry FAILS rather than guessing",
      not redrives(unknown) and "not in the policy registry" in (failure_of(unknown) or ""))

# --- legacy rows: `overlay_only` was never recorded, so both candidates are admissible --
legacy_wiped = build_row(refresh=True, policy=None, stateless=True)
legacy_plain = build_row(refresh=False, policy=None, stateless=False)
check("legacy overlay-only row (stateless, interleaved) re-drives", redrives(legacy_wiped))
check("legacy non-stateless row (no refreshes) re-drives", redrives(legacy_plain))
check("legacy row is accepted under EITHER setting, since the record does not say which",
      redrives(build_row(refresh=True, policy=None, stateless=False))
      and redrives(build_row(refresh=False, policy=None, stateless=True)))

# --- a legacy row that matches NEITHER candidate still fails --------------------------
corrupt = build_row(refresh=True, policy=None, stateless=True)
corrupt["events"] = corrupt["events"][:-1]  # drop the last event: neither shape re-derives
check("legacy row matching neither candidate still FAILS", not redrives(corrupt))

# --- refresh_candidates' own contract -------------------------------------------------
check("refresh_candidates: a declared refresh policy yields exactly one candidate (True)",
      verify.refresh_candidates({"context_policy": "wipe-curated"}) == [True])
check("refresh_candidates: a declared non-refresh policy yields exactly one (False)",
      verify.refresh_candidates({"context_policy": "accumulate"}) == [False])
check("refresh_candidates: a legacy row yields both, likely setting first",
      verify.refresh_candidates({"context_policy": None, "stateless": True}) == [True, False]
      and verify.refresh_candidates({"context_policy": None}) == [False, True])

# --- the score fields the re-drive compares are unaffected by the refresh observes -----
# A free observe moves nothing and spends no step, so the two arms must score identically.
SCORE_KEYS = ("found_exit", "failure_reason", "ramp_depth", "lives_used", "gate_accuracy",
              "total_gates_encountered", "correct_gates", "chain_accuracy",
              "knowledge_state_consistency", "steps_to_exit")
check("the free refresh observes change no score field",
      {k: refresh_row[k] for k in SCORE_KEYS} == {k: plain_row[k] for k in SCORE_KEYS})

# --- the row stays JSON-serialisable (it is a results-JSONL line) ---------------------
check("fixture rows round-trip through JSON",
      json.loads(json.dumps(refresh_row))["events"] == refresh_row["events"])

print(f"\n{'ALL PASS' if not FAILS else f'{FAILS} FAILED'}")
sys.exit(1 if FAILS else 0)
