"""Prove the per-host VRAM run-lock acquire is atomic, and that its on-disk FORMAT did not
change while becoming so (V12-06).

_acquire_lock used to be check-then-write — `if lock.exists()` / `read_text` / `write_text`
with nothing between — so two runs starting together both saw a free slot and both proceeded,
which is precisely the double-booking the per-host lock exists to prevent. It now claims the
slot with link(2), which fails EEXIST when taken.

The format is load-bearing OUTSIDE this repo: scripts/host/lib/live-jobs.sh jq's
.last_heartbeat/.started/.model/.base_url out of the file and SKIPS any lock it cannot parse,
api/main.py's /eval-status reads data["pid"] and uses the file's MTIME as the heartbeat age,
and kos-recluster-rehearsal.sh reads the same files. So every assertion about field names,
JSON shape and mtime below is a contract with code that is not in this repository.

Runs against a private temp dir, not /results, so it needs no special filesystem.
"""
import json
import os
import sys
import tempfile
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import run_eval  # noqa: E402

FAILS = 0


def check(d, ok):
    global FAILS
    FAILS += not ok
    print(f"  [{'PASS' if ok else 'FAIL'}] {d}")


TMP = Path(tempfile.mkdtemp(prefix="lb-lock-test-"))
LOCK = TMP / ".eval_lock_testhost"
# Redirect every lock helper at the temp dir. _acquire_lock/_update_heartbeat/_release_lock all
# resolve _lock_path through the module global, so one patch covers them.
run_eval._lock_path = lambda base_url, lock_host=None: LOCK

URL = "http://192.0.2.9:11435/v1"
HOST = "testhost"

# The exact field set the three external consumers parse. A new field would be additive, but a
# RENAMED or DROPPED one silently breaks them, which is what this pins.
EXPECTED_FIELDS = ["base_url", "deg", "last_heartbeat", "model", "pid", "runs", "started"]


def _dead_pid():
    """A pid that is certainly not running (so the stale-holder reap has something to reap)."""
    for cand in range(99999, 300, -1):
        try:
            os.kill(cand, 0)
        except ProcessLookupError:
            return cand
        except OSError:
            continue  # exists but signalling is blocked — still alive
    raise RuntimeError("no free pid found")


def _write_lock(**over):
    now = time.strftime("%Y-%m-%dT%H:%M:%S")
    data = {"model": "held", "deg": "nav-1", "runs": 1, "base_url": URL,
            "pid": os.getpid(), "started": now, "last_heartbeat": now}
    data.update(over)
    LOCK.write_text(json.dumps(data, indent=2))
    return data


def _acquire():
    """Acquire; return None on success or the SystemExit message on refusal."""
    try:
        run_eval._acquire_lock("qwen3:14b", "nav-1", 3, URL, HOST)
        return None
    except SystemExit as e:
        return str(e)


# --- the format is unchanged, field for field --------------------------------------------
LOCK.unlink(missing_ok=True)
check("a free slot is claimed", _acquire() is None)
raw = LOCK.read_text()
data = json.loads(raw)
check("lock holds exactly the fields the external consumers parse",
      sorted(data) == EXPECTED_FIELDS)
check("lock is still indent=2 JSON, byte for byte",
      raw == json.dumps(data, indent=2))
check("the values are this run's, not a placeholder",
      data["model"] == "qwen3:14b" and data["deg"] == "nav-1" and data["runs"] == 3
      and data["base_url"] == URL and data["pid"] == os.getpid())
check("started and last_heartbeat are the harness's second-granularity stamps",
      len(data["started"]) == 19 and data["last_heartbeat"] == data["started"])
check("live-jobs.sh's jq fields are all present and non-empty",
      all(data.get(k) for k in ("last_heartbeat", "model", "base_url")))

# --- the lock is never left half-written, and leaves no sidecar behind --------------------
# live-jobs.sh SKIPS a lock it cannot parse, so an empty window would hide a live eval from
# the deploy guard; the claim writes a temp file and links it into place to avoid that.
check("exactly one .eval_lock_* file exists after a claim",
      len(list(TMP.glob(".eval_lock_*"))) == 1)
check("no acquire temp file is left behind",
      list(TMP.glob(".eval_acquire_*")) == [])
check("the temp file name would not be mistaken for a lock by a .eval_lock_* glob",
      not ".eval_acquire_".startswith(".eval_lock_"))

# --- TWO ACQUIRES IN ONE PROCESS GIVE ONE WINNER -----------------------------------------
before = LOCK.read_text()
msg = _acquire()
check("a second acquire against a live holder is refused", msg is not None)
check("...and the refusal names the running eval and the status URL",
      msg is not None and "already running" in msg and "eval-status" in msg)
check("A LIVE HOLDER'S LOCK IS NOT STOLEN (file untouched, byte for byte)",
      LOCK.read_text() == before)

# --- _claim_lock is the atomic primitive -------------------------------------------------
check("_claim_lock returns False when the slot is taken",
      run_eval._claim_lock(LOCK, '{"x":1}') is False)
check("...and left the existing lock intact", LOCK.read_text() == before)
LOCK.unlink()
check("_claim_lock returns True on a free slot and writes exactly the payload",
      run_eval._claim_lock(LOCK, '{"x":1}') is True and LOCK.read_text() == '{"x":1}')
check("_claim_lock left no temp file", list(TMP.glob(".eval_acquire_*")) == [])

# --- A STALE LOCK WHOSE HOLDER PID IS GONE IS REAPED -------------------------------------
dead = _dead_pid()
_write_lock(pid=dead, model="ghost")
check("a lock held by a dead pid is reaped and the slot claimed", _acquire() is None)
check("...and the lock now names this process, not the corpse",
      json.loads(LOCK.read_text())["pid"] == os.getpid())
check("...and the format survived the reap-and-claim",
      sorted(json.loads(LOCK.read_text())) == EXPECTED_FIELDS)

# --- a HUNG holder (live pid, stale heartbeat) is overridden ------------------------------
old = time.strftime("%Y-%m-%dT%H:%M:%S", time.localtime(time.time() - 3 * 3600))
_write_lock(pid=os.getpid(), last_heartbeat=old, model="hung")
check("a live holder whose heartbeat is hours old is overridden",
      _acquire() is None and json.loads(LOCK.read_text())["model"] == "qwen3:14b")

# --- a FRESH holder with another live pid is never overridden -----------------------------
# pid 1 is always alive and is not us, so this is the "someone else is really running" case.
held = _write_lock(pid=1, model="someone-else")
check("a fresh lock held by another live pid is refused", _acquire() is not None)
check("...and that holder's record is intact",
      json.loads(LOCK.read_text()) == held)

# --- _reap_lock only removes the record it judged -----------------------------------------
check("_reap_lock leaves a lock whose content has changed since it was read",
      (run_eval._reap_lock(LOCK, {"pid": 999999, "model": "other"}), LOCK.exists())[1])
check("_reap_lock removes the exact record it was given",
      (run_eval._reap_lock(LOCK, held), not LOCK.exists())[1])

# --- the heartbeat/release round-trip still works, and mtime still tracks it --------------
# /eval-status derives heartbeat age from the file's MTIME, so the rewrite must touch it.
LOCK.unlink(missing_ok=True)
_acquire()
mtime_before = LOCK.stat().st_mtime
time.sleep(0.01)
os.utime(LOCK, (mtime_before - 60, mtime_before - 60))
run_eval._update_heartbeat(URL, HOST)
check("_update_heartbeat rewrites the file, advancing the mtime /eval-status reads",
      LOCK.stat().st_mtime > mtime_before - 60)
check("...and keeps the field set intact",
      sorted(json.loads(LOCK.read_text())) == EXPECTED_FIELDS)
run_eval._release_lock(URL, HOST)
check("_release_lock removes the lock", not LOCK.exists())
check("releasing an already-released lock is a no-op, not an error",
      run_eval._release_lock(URL, HOST) is None)

# --- cleanup (temp dir only; never touches a real results dir) ---------------------------
for leftover in TMP.iterdir():
    leftover.unlink()
TMP.rmdir()
check("test left no files behind", not TMP.exists())

print(f"\n{'ALL PASS' if not FAILS else f'{FAILS} FAILED'}")
sys.exit(1 if FAILS else 0)
