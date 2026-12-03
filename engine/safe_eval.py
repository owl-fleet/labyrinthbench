"""safe_eval — the ONE expression evaluator for DEG answer_fn and census expressions.

WHY THIS EXISTS

    `answer_fn` strings in `degs/*.yaml` are arithmetic the engine must evaluate to get a
    gate's expected answer. Until this module landed, three call sites each did that with
    the builtin `eval()` under its own hand-rolled namespace:

        engine/graph.py      {"__builtins__": {}, int, float, abs, round, min, max}
        cli/mcv_probe.py     {"__builtins__": {}, int, abs}
        cli/stress_mint.py   {"__builtins__": {}, int}

    An empty `__builtins__` blocks bare names (`open`, `__import__`, `eval`) but it does
    NOT block attribute access, so each of those namespaces still evaluated

        ().__class__.__bases__[0].__subclasses__()

    to the list of every live class — the standard first move of an eval-sandbox escape,
    from which `__builtins__` is reachable again through a class's `__globals__`.

    Nothing in the repo feeds attacker-controlled text to these call sites: a manifest is a
    committed file, and only someone who could already land a yaml could land an expression.
    The reason to fix it anyway is that the blast radius is not bounded by that: the API
    lazy-loads manifests from `DEGS_DIR` at request time (`api/main.py:_resolve_deg`), the
    repo publishes a public container image, and `cli/mint_instances.py` writes manifests
    programmatically. "It is only an arithmetic expression" is precisely the assumption the
    trick above defeats, and three namespaces meant three different answers to the question
    "what can an answer_fn do?".

WHAT IT IS

    An ast-walk evaluator. The expression is parsed and walked; it is never compiled or
    handed to `eval`/`exec`. Every node is dispatched by exact type against a closed
    allowlist and anything else raises `SafeEvalError` naming the node type that was
    refused. There is no Attribute, Subscript, Lambda, comprehension, f-string, walrus or
    dunder path in the allowlist, so the escape above does not survive its first `.`.

WHAT THE COMMITTED CORPUS ACTUALLY USES

    Measured over every `answer_fn` in `degs/*.yaml` plus `cli/stress_mint.py`'s census
    expressions: int constants, bare names, `int`/`min`/`max` calls, `+ - *`, the
    comparisons `> == !=`, and the conditional expression `a if c else b`. The allowlist is
    that, plus the rest of each primitive's family (`float`/`abs`/`round` from graph.py's
    old namespace, `< <= >=`, `and`/`or`/`not`, unary `+`/`-`) — all pure value operations
    with no escape surface.

    Deliberately NOT allowed, though they are "arithmetic": `**` (a one-expression DoS:
    `9**9**9`), `/`, `//` and `%`. No committed expression uses any of them; a new manifest
    that needs one changes this allowlist in the same PR, with that reasoning on the record.

NAMESPACE RULES (where this differs from the `eval` it replaces)

    A name resolves from `namespace` only. The six callables are resolved from `FUNCS` by
    the call node's own name, never from the namespace, so a namespace key cannot supply a
    callable. Builtin `eval` looked names up locals-then-globals, which meant a namespace
    key named `int` would have shadowed the real `int`; here that collision raises
    `SafeEvalError` instead of silently changing what an expression means. No gate_id,
    variable or seed key in the corpus collides (asserted by cli/test_safe_eval.py).

    An undefined name raises `NameError`, exactly as `eval` did — `Gate.answer_given_prev`
    depends on catching that.
"""
from __future__ import annotations

import ast
import operator
from typing import Any, Mapping

__all__ = ["safe_eval", "SafeEvalError", "FUNCS"]


class SafeEvalError(ValueError):
    """An expression used something outside the allowlist (or is too large to be a gate)."""


# The union of the three namespaces this module replaces, so no call site loses a function
# it could previously reach. mcv_probe used {int, abs}; stress_mint used {int}; graph.py
# used all six.
FUNCS: dict[str, Any] = {
    "int": int,
    "float": float,
    "abs": abs,
    "round": round,
    "min": min,
    "max": max,
}

_BINOPS = {
    ast.Add: operator.add,
    ast.Sub: operator.sub,
    ast.Mult: operator.mul,
}

_UNARYOPS = {
    ast.UAdd: operator.pos,
    ast.USub: operator.neg,
    ast.Not: operator.not_,
}

_COMPARE = {
    ast.Eq: operator.eq,
    ast.NotEq: operator.ne,
    ast.Lt: operator.lt,
    ast.LtE: operator.le,
    ast.Gt: operator.gt,
    ast.GtE: operator.ge,
}

# A gate expression is one line of arithmetic. The widest committed one is 8 int() calls
# joined by +, at 59 characters and 25 nodes. These caps exist so a pathological manifest
# cannot turn parsing or walking into the slow part of a run; they are ~20x headroom.
MAX_EXPR_CHARS = 2000
MAX_NODES = 512

_ALLOWED_CONSTANTS = (int, float, bool, str, type(None))


def safe_eval(expr: str, namespace: Mapping[str, Any] | None = None) -> Any:
    """Evaluate one arithmetic/boolean expression against `namespace`.

    Raises SafeEvalError for anything outside the allowlist, SyntaxError for text that is
    not a single expression, and NameError for an undefined name (same as `eval`).
    """
    if not isinstance(expr, str):
        raise SafeEvalError(f"expression must be a str, got {type(expr).__name__}")
    if len(expr) > MAX_EXPR_CHARS:
        raise SafeEvalError(f"expression is {len(expr)} chars, over the {MAX_EXPR_CHARS} cap")

    ns: Mapping[str, Any] = namespace or {}
    shadowed = sorted(set(ns) & set(FUNCS))
    if shadowed:
        raise SafeEvalError(
            f"namespace key(s) {shadowed} collide with the allowed function names; "
            "rename the gate_id/variable rather than shadowing a function"
        )

    tree = ast.parse(expr, mode="eval")   # SyntaxError propagates, as with eval()
    nodes = sum(1 for _ in ast.walk(tree))
    if nodes > MAX_NODES:
        raise SafeEvalError(f"expression has {nodes} ast nodes, over the {MAX_NODES} cap")
    return _eval(tree.body, ns)


def _refuse(node: ast.AST) -> None:
    raise SafeEvalError(f"{type(node).__name__} is not allowed in an expression")


def _eval(node: ast.AST, ns: Mapping[str, Any]) -> Any:
    if isinstance(node, ast.Constant):
        if not isinstance(node.value, _ALLOWED_CONSTANTS):
            _refuse(node)
        return node.value

    if isinstance(node, ast.Name):
        if not isinstance(node.ctx, ast.Load):
            _refuse(node)
        try:
            return ns[node.id]
        except KeyError:
            # Same failure mode as eval() on an undefined name; answer_given_prev catches it.
            raise NameError(f"name {node.id!r} is not defined") from None

    if isinstance(node, ast.BinOp):
        op = _BINOPS.get(type(node.op))
        if op is None:
            raise SafeEvalError(f"operator {type(node.op).__name__} is not allowed")
        return op(_eval(node.left, ns), _eval(node.right, ns))

    if isinstance(node, ast.UnaryOp):
        op = _UNARYOPS.get(type(node.op))
        if op is None:
            raise SafeEvalError(f"operator {type(node.op).__name__} is not allowed")
        return op(_eval(node.operand, ns))

    if isinstance(node, ast.BoolOp):
        # Short-circuits, like the operators it stands for.
        if isinstance(node.op, ast.And):
            result: Any = True
            for value in node.values:
                result = _eval(value, ns)
                if not result:
                    return result
            return result
        if isinstance(node.op, ast.Or):
            result = False
            for value in node.values:
                result = _eval(value, ns)
                if result:
                    return result
            return result
        _refuse(node.op)

    if isinstance(node, ast.Compare):
        left = _eval(node.left, ns)
        for op_node, right_node in zip(node.ops, node.comparators):
            op = _COMPARE.get(type(op_node))
            if op is None:
                raise SafeEvalError(f"comparison {type(op_node).__name__} is not allowed")
            right = _eval(right_node, ns)
            if not op(left, right):
                return False
            left = right
        return True

    if isinstance(node, ast.IfExp):
        return _eval(node.body, ns) if _eval(node.test, ns) else _eval(node.orelse, ns)

    if isinstance(node, ast.Call):
        # The callable is chosen by the call's own NAME, from FUNCS. An Attribute callee
        # (`x.y()`) is not a Name and is refused here, which is where the __subclasses__
        # walk dies even before Attribute itself is refused.
        if not isinstance(node.func, ast.Name):
            raise SafeEvalError(
                f"only direct calls to {sorted(FUNCS)} are allowed, not "
                f"{type(node.func).__name__} calls"
            )
        fn = FUNCS.get(node.func.id)
        if fn is None:
            raise SafeEvalError(f"function {node.func.id!r} is not allowed")
        if node.keywords:
            raise SafeEvalError(f"keyword arguments are not allowed (in {node.func.id}())")
        for arg in node.args:
            if isinstance(arg, ast.Starred):
                raise SafeEvalError(f"*args is not allowed (in {node.func.id}())")
        return fn(*[_eval(a, ns) for a in node.args])

    _refuse(node)
