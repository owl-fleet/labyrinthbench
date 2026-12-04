"""Prove engine/safe_eval.py is (a) a drop-in for the three eval() namespaces it replaced
and (b) actually closed to the escape those namespaces were open to.

No live server, no network: the DEG manifests in degs/ are the whole input.

(a) PARITY is the load-bearing half. `_legacy_eval` below is a verbatim copy of the old
    engine/graph.py namespace — `eval(expr, {"__builtins__": {}, int, float, abs, round,
    min, max}, namespace)` — kept here as the ORACLE. Every committed answer_fn is
    evaluated both ways and the results compared:
      1. expression-level: each distinct answer_fn string in degs/*.yaml, against a
         deterministic namespace synthesized from its own free names;
      2. corridor-level: every corridor DEG walked end to end by engine.mint.simulate_solve
         (real namespaces — the gate_results map and the sets_var ledger as they actually
         accumulate), once with the new evaluator and once with engine.graph.safe_eval
         monkeypatched back to the oracle, then the two gate_id→answer maps compared.
    A parity failure here means a map changed meaning, which is the one thing a manifest
    change must never do silently.

(b) REJECTION: the attribute walk those namespaces evaluated happily
    (`().__class__.__bases__[0].__subclasses__()`) and its pieces must now raise.

Also asserts no raw `eval(` survives at the three former call sites, so a future edit
cannot quietly reintroduce a fourth namespace.
"""
from __future__ import annotations

import ast
import sys
from pathlib import Path

import yaml

REPO_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO_ROOT))

import engine.graph as graph  # noqa: E402
from engine.graph import load_deg  # noqa: E402
from engine.mint import simulate_solve  # noqa: E402
from engine.safe_eval import FUNCS, SafeEvalError, safe_eval  # noqa: E402

DEGS_DIR = REPO_ROOT / "degs"

FAILS = 0


def check(desc, ok):
    global FAILS
    FAILS += not ok
    print(f"  [{'PASS' if ok else 'FAIL'}] {desc}")


# ---------------------------------------------------------------------------
# The oracle: the pre-safe_eval evaluator, verbatim. This is the ONLY eval() in
# the test tree and it exists so parity is measured against the real old behavior
# rather than against a second guess at it.
# ---------------------------------------------------------------------------
_LEGACY_SAFE = {"__builtins__": {}, "int": int, "float": float, "abs": abs,
                "round": round, "min": min, "max": max}


def _legacy_eval(expr, namespace=None):
    return eval(expr, _LEGACY_SAFE, dict(namespace or {}))   # noqa: S307 — the oracle, see above


# ---------------------------------------------------------------------------
# Collect every committed answer_fn straight out of the yaml (not via the engine,
# so a gate the engine happens not to reach is still covered).
# ---------------------------------------------------------------------------
def collect_answer_fns():
    """[(manifest_name, gate_id, answer_fn)] for every gate in degs/*.yaml that has one."""
    out = []
    for f in sorted(DEGS_DIR.glob("*.yaml")):
        doc = yaml.safe_load(f.read_text())
        for node in doc.get("nodes", []):
            for path in node.get("paths", []):
                gate = path.get("gate")
                if gate and gate.get("answer_fn"):
                    out.append((f.name, gate.get("gate_id"), gate["answer_fn"]))
    return out


def free_names(expr):
    """Bare Names in the expression that are not one of the allowed function names."""
    return sorted({node.id for node in ast.walk(ast.parse(expr, mode="eval"))
                   if isinstance(node, ast.Name) and node.id not in FUNCS})


_PRIMES = [3, 5, 7, 11, 13, 17, 19, 23, 29, 31, 37, 41, 43, 47, 53, 59, 61, 67, 71, 73]


def synth_namespaces(names):
    """[(label, namespace)] — four deterministic bindings per expression, because one is not
    enough to pin an expression's meaning:

      distinct-int    distinct primes as ints: pins + - * max min and operand ORDER (a-b
                      != b-a, max picks a real winner).
      distinct-str    the same values as strings, the shape the engine really passes for a
                      gate answer. Where that is a type error (`A * B` over two strings) BOTH
                      evaluators must raise the same error — that is parity too.
      equal           every name the same value, so `==` is True and `>` is False and the
                      OTHER branch of each conditional expression gets evaluated.
      equal-high      the same, above the literal thresholds in the corpus (`> 8`, `!= 3`).
    """
    return [
        ("distinct-int", {n: _PRIMES[i % len(_PRIMES)] for i, n in enumerate(names)}),
        ("distinct-str", {n: str(_PRIMES[i % len(_PRIMES)]) for i, n in enumerate(names)}),
        ("equal", {n: 3 for n in names}),
        ("equal-high", {n: 12 for n in names}),
    ]


def outcome(fn, expr, ns):
    """("ok", value) or ("raise", ExceptionType) — so matching FAILURES count as parity."""
    try:
        return ("ok", fn(expr, ns))
    except Exception as e:
        return ("raise", type(e).__name__)


# ---------------------------------------------------------------------------
# 1. Expression-level parity over every committed answer_fn.
# ---------------------------------------------------------------------------
print("== expression-level parity (every committed answer_fn) ==")
gates = collect_answer_fns()
distinct = sorted({expr for _, _, expr in gates})
check(f"degs/ yields answer_fn gates to check (found {len(gates)} gates, "
      f"{len(distinct)} distinct expressions)", len(gates) > 0 and len(distinct) > 0)

parity_mismatch = []
comparisons = 0
for expr in distinct:
    for label, ns in synth_namespaces(free_names(expr)):
        want = outcome(_legacy_eval, expr, ns)
        got = outcome(safe_eval, expr, ns)
        comparisons += 1
        # str() is the unit resolved_answer actually returns, so compare in that unit too.
        if got != want or str(got[1]) != str(want[1]):
            parity_mismatch.append((expr, label, want, got))

for expr, label, want, got in parity_mismatch:              # pragma: no cover - diagnostics
    print(f"      MISMATCH [{label}] {expr!r}: legacy={want} new={got}")
check(f"all {len(distinct)} distinct answer_fn expressions evaluate identically under the "
      f"legacy eval and safe_eval ({comparisons} comparisons)", not parity_mismatch)
check("every distinct expression was exercised under all four namespaces",
      comparisons == len(distinct) * 4)

# safe_eval refuses a namespace key that shadows a function name instead of silently
# honouring it (its one documented divergence from eval(), which looked names up
# locals-then-globals). That is only safe to do if no name the engine ever PUTS in a
# namespace collides — so check the corpus's own vocabulary, not the expressions.
ns_keys = {"prev_result"}
for _f in sorted(DEGS_DIR.glob("*.yaml")):
    _doc = yaml.safe_load(_f.read_text())
    for _node in _doc.get("nodes", []):
        for _path in _node.get("paths", []):
            _gate = _path.get("gate") or {}
            if _gate.get("gate_id"):
                ns_keys.add(_gate["gate_id"])
            if _gate.get("sets_var"):
                ns_keys.add(_gate["sets_var"])
            _dep = _gate.get("depends_on")
            if isinstance(_dep, str):
                ns_keys.add(_dep)
            elif isinstance(_dep, list):
                ns_keys.update(str(d) for d in _dep)
            ns_keys.update(str(k) for k in (_gate.get("seed") or {}))
collisions = sorted(ns_keys & set(FUNCS))
check(f"no gate_id/sets_var/depends_on/seed name in degs/ collides with the allowed "
      f"function names {sorted(FUNCS)} ({len(ns_keys)} names checked)", not collisions)

# ---------------------------------------------------------------------------
# 2. Corridor-level parity: real namespaces, full walk, old vs new.
# ---------------------------------------------------------------------------
print("\n== corridor-level parity (simulate_solve, real namespaces) ==")


def is_corridor(deg):
    """Single onward path at every non-terminal optimal_path node (simulate_solve's contract);
    same predicate cli/validate_degs.py uses."""
    for node_id in deg.optimal_path[:-1]:
        node = deg.nodes.get(node_id)
        if node is None or node.terminal or len(node.paths) != 1:
            return False
    return True


corridors = []
for f in sorted(DEGS_DIR.glob("*.yaml")):
    deg = load_deg(f)
    if is_corridor(deg):
        corridors.append((f.name, deg))

new_maps = {name: simulate_solve(deg) for name, deg in corridors}
_real_safe_eval = graph.safe_eval
try:
    graph.safe_eval = _legacy_eval              # the Gate methods resolve this at call time
    legacy_maps = {name: simulate_solve(deg) for name, deg in corridors}
finally:
    graph.safe_eval = _real_safe_eval           # restored before any later assertion runs

check("monkeypatch restored (graph.safe_eval is engine.safe_eval.safe_eval again)",
      graph.safe_eval is safe_eval)
check(f"corridor DEGs walked under both evaluators ({len(corridors)} manifests: "
      f"{', '.join(n for n, _ in corridors)})", len(corridors) > 0)

walk_mismatch = [(name, legacy_maps[name], new_maps[name])
                 for name in new_maps if legacy_maps[name] != new_maps[name]]
for name, want, got in walk_mismatch:                       # pragma: no cover - diagnostics
    diff = {k: (want.get(k), got.get(k)) for k in set(want) | set(got) if want.get(k) != got.get(k)}
    print(f"      MISMATCH {name}: {diff}")
total_resolved = sum(len(m) for m in new_maps.values())
check(f"every corridor gate resolves to the same answer under both evaluators "
      f"({total_resolved} gate answers)", not walk_mismatch)
check("the corridor walks actually resolved answers (not an empty map)", total_resolved > 0)

# A couple of hand-computed anchors, so a bug that broke BOTH evaluators identically
# (e.g. a bad synth namespace) still shows up as a failure rather than as parity.
check('anchor: safe_eval("int(c1a) + 5", {"c1a": "30"}) == 35',
      safe_eval("int(c1a) + 5", {"c1a": "30"}) == 35)
check('anchor: safe_eval("int(d4) - int(c1c)", {"d4": "30", "c1c": "18"}) == 12',
      safe_eval("int(d4) - int(c1c)", {"d4": "30", "c1c": "18"}) == 12)
check('anchor: safe_eval("max(int(C) + int(G), int(D) + int(H))", C=2 G=9 D=4 H=5) == 11',
      safe_eval("max(int(C) + int(G), int(D) + int(H))",
                {"C": "2", "G": "9", "D": "4", "H": "5"}) == 11)
check('anchor: safe_eval("int(F) if int(E) > int(C) else int(H)", E>C) == 6',
      safe_eval("int(F) if int(E) > int(C) else int(H)",
                {"E": "9", "C": "1", "F": "6", "H": "8"}) == 6)
check('anchor: safe_eval("1 if int(A) != 3 else 0", A=3) == 0',
      safe_eval("1 if int(A) != 3 else 0", {"A": "3"}) == 0)
check('anchor: safe_eval("A * B", A=4 B=6) == 24 (bare names, no int())',
      safe_eval("A * B", {"A": 4, "B": 6}) == 24)

# ---------------------------------------------------------------------------
# 3. The escape is closed. These all EVALUATED under the old namespaces.
# ---------------------------------------------------------------------------
print("\n== escape rejection ==")

ESCAPES = [
    "().__class__.__bases__[0].__subclasses__()",
    "().__class__",
    "().__class__.__bases__",
    "(1).__class__.__mro__[0]",
    "int.__subclasses__()",
    "A.__class__",
    "[].__len__()",
    "''.join(['a'])",
    "().__class__.__bases__[0].__subclasses__()[0].__init__.__globals__",
]
for expr in ESCAPES:
    try:
        got = safe_eval(expr, {"A": "1"})
        check(f"rejected: {expr}", False)
        print(f"      EVALUATED to {got!r}")
    except SafeEvalError:
        check(f"rejected (SafeEvalError): {expr}", True)
    except Exception as e:
        check(f"rejected but with the wrong error type: {expr} -> {type(e).__name__}", False)

# The oracle really did evaluate the headline one — the hole was not hypothetical.
try:
    subclasses = _legacy_eval("().__class__.__bases__[0].__subclasses__()", {})
    check("the OLD namespace did evaluate the attribute walk (hole was real, "
          f"{len(subclasses)} classes reachable)", True)
except Exception as e:                                      # pragma: no cover - diagnostics
    check(f"the old namespace evaluated the attribute walk (got {type(e).__name__})", False)

OTHER_REFUSALS = [
    ("__import__('os')", "builtins are unreachable by name"),
    ("open('/etc/passwd')", "builtins are unreachable by name"),
    ("2 ** 3", "** is refused (one-expression DoS)"),
    ("9 / 3", "/ is refused (not used by any manifest)"),
    ("9 % 3", "% is refused (not used by any manifest)"),
    ("[x for x in (1, 2)]", "comprehensions are refused"),
    ("(lambda: 1)()", "lambdas are refused"),
    ("{'a': 1}['a']", "subscripting is refused"),
    ("f'{1}'", "f-strings are refused"),
    ("(1, 2)", "tuple displays are refused"),
]
for expr, why in OTHER_REFUSALS:
    try:
        got = safe_eval(expr, {})
        check(f"{why}: {expr}", False)
        print(f"      EVALUATED to {got!r}")
    except SafeEvalError:
        check(f"{why}: {expr}", True)
    except Exception as e:
        check(f"{why}: {expr} -> wrong error {type(e).__name__}: {e}", False)

# Namespace-shadowing a function name is loud, not silent.
try:
    safe_eval("int(A)", {"A": "1", "int": lambda _x: "pwned"})
    check("a namespace key shadowing a function name raises", False)
except SafeEvalError:
    check("a namespace key shadowing a function name raises SafeEvalError", True)

# An undefined name still raises NameError — Gate.answer_given_prev catches exactly that.
try:
    safe_eval("int(nope) + 1", {})
    check("an undefined name raises NameError (as eval() did)", False)
except NameError:
    check("an undefined name raises NameError (as eval() did)", True)
except Exception as e:
    check(f"an undefined name raises NameError, got {type(e).__name__}", False)

# Bad syntax still raises SyntaxError, as eval() did.
try:
    safe_eval("1 +", {})
    check("malformed text raises SyntaxError (as eval() did)", False)
except SyntaxError:
    check("malformed text raises SyntaxError (as eval() did)", True)
except Exception as e:
    check(f"malformed text raises SyntaxError, got {type(e).__name__}", False)

# ---------------------------------------------------------------------------
# 4. No fourth namespace: the three former call sites hold no raw eval().
# ---------------------------------------------------------------------------
print("\n== one evaluator, not three ==")
for rel in ("engine/graph.py", "cli/mcv_probe.py", "cli/stress_mint.py"):
    src = (REPO_ROOT / rel).read_text()
    has_eval_call = any(
        isinstance(n, ast.Call) and isinstance(n.func, ast.Name) and n.func.id == "eval"
        for n in ast.walk(ast.parse(src))
    )
    check(f"{rel} contains no eval() call", not has_eval_call)
    check(f"{rel} imports safe_eval", "from engine.safe_eval import safe_eval" in src)

print(f"\n{'ALL PASS' if not FAILS else f'{FAILS} FAILED'}")
sys.exit(1 if FAILS else 0)
