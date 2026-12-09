#!/usr/bin/env python3
"""Formal Amazon Cedar Authorization Policy Verifier (`256` Strict Tuples + Counterexample Witness).

Implements a deterministic, zero-dependency clean-room Amazon Cedar policy parser, interpreter,
and 256-tuple equivalence oracle (`verify_cedar_policy`) + `--anchor-track cedar_policy` benchmark
for Halo `ft-gemma` / `ft-gpt-oss` / `ft-*` evaluation:
  - Parses standard Cedar `permit (...) when { ... } unless { ... };` and
    `forbid (...) when { ... } unless { ... };` statements (multiple statements per policy set).
  - Enforces exact Cedar default-DENY + `forbid`-overrides-`permit` authorization semantics:
      ALLOW iff (exists matching `permit`) and NOT (exists matching `forbid`).
  - Supports Cedar scope clauses (`principal == ...`, `principal in ...`, `principal is ...`,
    `action == ...`, `action in [...]`, `resource == ...`, `resource in ...`, or unconstrained
    `principal, action, resource`), plus rich `when` / `unless` boolean expressions (`&&`, `||`, `!`,
    parentheses, `==`, `!=`, `<`, `<=`, `>`, `>=`, `in`, `has`, `.contains(...)`, attribute paths
    `context.mfa`, `principal.role`, `resource.owner`, `principal`, string/int/bool/set literals).
  - Evaluates candidate policies against 256 exhaustive/adversarial `(principal, action, resource, context)`
    authorization tuples per benchmark item and extracts the exact counterexample tuple witness on mismatch!
"""

from __future__ import annotations

import argparse
import hashlib
import json
import random
import re
import sys
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any

CEDAR_CODE_BLOCK_RE = re.compile(r"```(?:cedar|policy|text)?\s*(.*?)```", re.DOTALL | re.IGNORECASE)
ANSWER_TAG_RE = re.compile(r"<answer>\s*(.*?)\s*</answer>", re.DOTALL | re.IGNORECASE)


@dataclass(frozen=True)
class CedarEntity:
    etype: str
    eid: str
    parents: frozenset[str] = frozenset()
    attrs: tuple[tuple[str, Any], ...] = ()

    @property
    def uid(self) -> str:
        return f'{self.etype}::"{self.eid}"'

    def attr_dict(self) -> dict[str, Any]:
        return dict(self.attrs)


@dataclass
class CedarClause:
    kind: str  # "when" | "unless"
    expr: str


@dataclass
class CedarStatement:
    effect: str  # "permit" | "forbid"
    scope_exprs: list[str]
    clauses: list[CedarClause]


# ---------------------------------------------------------------------------
# Clean-Room Recursive-Descent Cedar Expression Tokenizer & Evaluator
# ---------------------------------------------------------------------------

_TOKEN_SPEC = re.compile(
    r"""
    \s*(?:
        (?P<ENTITY>[A-Za-z_][A-Za-z0-9_]*(?:::[A-Za-z_][A-Za-z0-9_]*)*::"(?:[^"\\]|\\.)*")
      | (?P<STR>"(?:[^"\\]|\\.)*")
      | (?P<OP>==|!=|<=|>=|&&|\|\|)
      | (?P<SINGLE>[()\[\],.!<>;])
      | (?P<INT>-?\d+)
      | (?P<IDENT>[A-Za-z_][A-Za-z0-9_]*)
    )
    """,
    re.VERBOSE,
)


def _unescape_str(lit: str) -> str:
    inner = lit[1:-1]
    return inner.replace('\\"', '"').replace("\\\\", "\\")


def tokenize_cedar_expr(src: str) -> list[tuple[str, Any]]:
    tokens: list[tuple[str, Any]] = []
    pos = 0
    n = len(src)
    while pos < n:
        if src[pos].isspace():
            pos += 1
            continue
        if src.startswith("//", pos):
            nl = src.find("\n", pos)
            pos = n if nl == -1 else nl + 1
            continue
        m = _TOKEN_SPEC.match(src, pos)
        if not m:
            raise ValueError(f"Unexpected Cedar syntax near: {src[pos : pos + 24]!r}")
        pos = m.end()
        kind = m.lastgroup
        assert kind is not None
        val = m.group(kind)
        if kind == "ENTITY":
            q_start = val.index('::"')
            etype = val[:q_start]
            eid = _unescape_str(val[q_start + 2 :])
            tokens.append(("ENTITY", f'{etype}::"{eid}"'))
        elif kind == "STR":
            tokens.append(("STR", _unescape_str(val)))
        elif kind == "INT":
            tokens.append(("INT", int(val)))
        elif kind == "IDENT":
            if val == "true":
                tokens.append(("BOOL", True))
            elif val == "false":
                tokens.append(("BOOL", False))
            elif val in ("in", "has", "is"):
                tokens.append(("KW", val))
            else:
                tokens.append(("IDENT", val))
        else:
            tokens.append((kind, val))
    return tokens


class _CedarExprEval:
    def __init__(self, tokens: list[tuple[str, Any]], env: dict[str, Any]) -> None:
        self.tokens = tokens
        self.pos = 0
        self.env = env

    def _peek(self) -> tuple[str, Any] | None:
        return self.tokens[self.pos] if self.pos < len(self.tokens) else None

    def _consume(self, expected_val: Any = None) -> tuple[str, Any]:
        tok = self._peek()
        if tok is None:
            raise ValueError("Unexpected end of Cedar expression")
        if expected_val is not None and tok[1] != expected_val:
            raise ValueError(f"Expected {expected_val!r}, got {tok!r}")
        self.pos += 1
        return tok

    def parse(self) -> Any:
        val = self._parse_or()
        if self._peek() is not None:
            raise ValueError(f"Trailing token in Cedar expression: {self._peek()!r}")
        return val

    def _parse_or(self) -> Any:
        left = self._parse_and()
        while (tok := self._peek()) is not None and tok[1] == "||":
            self._consume("||")
            if bool(left):
                # Short-circuit evaluation (still parse RHS syntactically via dummy eval if needed)
                _ = self._parse_and_safe_shortcircuit()
                left = True
            else:
                left = bool(self._parse_and())
        return left

    def _parse_and(self) -> Any:
        left = self._parse_not()
        while (tok := self._peek()) is not None and tok[1] == "&&":
            self._consume("&&")
            if not bool(left):
                _ = self._parse_not_safe_shortcircuit()
                left = False
            else:
                left = bool(self._parse_not())
        return left

    def _parse_and_safe_shortcircuit(self) -> bool:
        try:
            return bool(self._parse_and())
        except KeyError:
            return False

    def _parse_not_safe_shortcircuit(self) -> bool:
        try:
            return bool(self._parse_not())
        except KeyError:
            return False

    def _parse_not(self) -> Any:
        tok = self._peek()
        if tok is not None and tok[1] == "!":
            self._consume("!")
            return not bool(self._parse_not())
        return self._parse_rel()

    def _parse_rel(self) -> Any:
        left = self._parse_postfix()
        tok = self._peek()
        if tok is None:
            return left
        op = tok[1]
        if op in ("==", "!=", "<", "<=", ">", ">="):
            self._consume()
            right = self._parse_postfix()
            lv = _entity_uid_or_val(left)
            rv = _entity_uid_or_val(right)
            if op == "==":
                return lv == rv and type(lv) is type(rv)
            if op == "!=":
                return lv != rv or type(lv) is not type(rv)
            if not (isinstance(lv, int) and not isinstance(lv, bool) and isinstance(rv, int) and not isinstance(rv, bool)):
                raise ValueError(f"Ordered comparison {op} requires integers, got {lv!r}, {rv!r}")
            if op == "<":
                return lv < rv
            if op == "<=":
                return lv <= rv
            if op == ">":
                return lv > rv
            return lv >= rv
        if tok == ("KW", "in"):
            self._consume()
            right = self._parse_postfix()
            res = _eval_cedar_in(left, right)
            # Scope shorthand: `principal is User in Group::"admins"`
            return res
        if tok == ("KW", "has"):
            self._consume()
            attr_tok = self._consume()
            if attr_tok[0] not in ("IDENT", "STR"):
                raise ValueError(f"Expected attribute identifier/string after `has`, got {attr_tok!r}")
            attr_name = str(attr_tok[1])
            return _has_attr(left, attr_name)
        if tok == ("KW", "is"):
            self._consume()
            type_parts = [str(self._consume()[1])]
            while (nt := self._peek()) is not None and nt[1] == ":":
                raise ValueError("Unexpected single colon in type name")
            etype_want = "::".join(type_parts)
            type_ok = isinstance(left, CedarEntity) and left.etype == etype_want
            if (nt := self._peek()) is not None and nt == ("KW", "in"):
                self._consume()
                right = self._parse_postfix()
                return bool(type_ok and _eval_cedar_in(left, right))
            return type_ok
        return left

    def _parse_postfix(self) -> Any:
        val = self._parse_primary()
        while (tok := self._peek()) is not None:
            if tok[1] == ".":
                self._consume(".")
                ident_tok = self._consume()
                if ident_tok[0] != "IDENT":
                    raise ValueError(f"Expected attribute/method name after '.', got {ident_tok!r}")
                name = str(ident_tok[1])
                if (nt := self._peek()) is not None and nt[1] == "(":
                    self._consume("(")
                    args = []
                    if (pt := self._peek()) is not None and pt[1] != ")":
                        args.append(self._parse_or())
                        while (ct := self._peek()) is not None and ct[1] == ",":
                            self._consume(",")
                            args.append(self._parse_or())
                    self._consume(")")
                    val = _eval_method_call(val, name, args)
                else:
                    val = _get_attr(val, name)
            elif tok[1] == "[":
                self._consume("[")
                key_tok = self._consume()
                if key_tok[0] != "STR":
                    raise ValueError(f"Expected string attribute key in [...], got {key_tok!r}")
                self._consume("]")
                val = _get_attr(val, str(key_tok[1]))
            else:
                break
        return val

    def _parse_primary(self) -> Any:
        tok = self._peek()
        if tok is None:
            raise ValueError("Unexpected end of Cedar primary expression")
        kind, val = tok
        if kind in ("STR", "INT", "BOOL", "ENTITY"):
            self._consume()
            return val
        if kind == "IDENT":
            self._consume()
            if val in self.env:
                return self.env[val]
            raise ValueError(f"Unknown Cedar identifier: {val!r}")
        if val == "(":
            self._consume("(")
            inner = self._parse_or()
            self._consume(")")
            return inner
        if val == "[":
            self._consume("[")
            items: list[Any] = []
            if (pt := self._peek()) is not None and pt[1] != "]":
                items.append(self._parse_or())
                while (ct := self._peek()) is not None and ct[1] == ",":
                    self._consume(",")
                    items.append(self._parse_or())
            self._consume("]")
            return items
        raise ValueError(f"Unsupported Cedar token {tok!r}")


def _entity_uid_or_val(v: Any) -> Any:
    return v.uid if isinstance(v, CedarEntity) else v


def _has_attr(obj: Any, name: str) -> bool:
    if isinstance(obj, CedarEntity):
        return name in obj.attr_dict()
    if isinstance(obj, dict):
        return name in obj
    return False


def _get_attr(obj: Any, name: str) -> Any:
    if isinstance(obj, CedarEntity):
        ad = obj.attr_dict()
        if name not in ad:
            raise KeyError(f"Entity {obj.uid} missing attribute {name!r}")
        return ad[name]
    if isinstance(obj, dict):
        if name not in obj:
            raise KeyError(f"Context/record missing attribute {name!r}")
        return obj[name]
    raise ValueError(f"Cannot read attribute {name!r} on {obj!r}")


def _eval_cedar_in(left: Any, right: Any) -> bool:
    l_uid = left.uid if isinstance(left, CedarEntity) else str(left)
    l_parents = set(left.parents) if isinstance(left, CedarEntity) else set()
    l_membership = {l_uid} | l_parents
    if isinstance(right, list):
        r_uids = {(_entity_uid_or_val(x)) for x in right}
        return bool(l_membership & r_uids)
    r_uid = _entity_uid_or_val(right)
    return r_uid in l_membership


def _eval_method_call(target: Any, method: str, args: list[Any]) -> bool:
    if method == "contains" and len(args) == 1:
        if not isinstance(target, (list, set, frozenset, tuple)):
            raise ValueError(f".contains() called on non-set {target!r}")
        needle = _entity_uid_or_val(args[0])
        return any(_entity_uid_or_val(x) == needle for x in target)
    if method == "containsAll" and len(args) == 1 and isinstance(args[0], list):
        hay = {_entity_uid_or_val(x) for x in target}
        return all(_entity_uid_or_val(x) in hay for x in args[0])
    if method == "containsAny" and len(args) == 1 and isinstance(args[0], list):
        hay = {_entity_uid_or_val(x) for x in target}
        return any(_entity_uid_or_val(x) in hay for x in args[0])
    if method == "isEmpty" and len(args) == 0:
        return len(target) == 0
    raise ValueError(f"Unsupported Cedar method .{method}({len(args)} args)")


def eval_cedar_expr(expr_src: str, env: dict[str, Any]) -> bool:
    expr_trim = expr_src.strip()
    if expr_trim in ("principal", "action", "resource", "?principal", "?resource"):
        return True
    toks = tokenize_cedar_expr(expr_trim)
    res = _CedarExprEval(toks, env).parse()
    if not isinstance(res, bool):
        raise ValueError(f"Cedar condition must evaluate to bool, got {res!r} for {expr_src!r}")
    return res


# ---------------------------------------------------------------------------
# Multi-Statement Cedar Policy Set Parser & Authorization Engine
# ---------------------------------------------------------------------------

def _find_matching_delim(text: str, open_pos: int, open_ch: str, close_ch: str) -> int:
    depth = 0
    in_str = False
    esc = False
    i = open_pos
    n = len(text)
    while i < n:
        ch = text[i]
        if in_str:
            if esc:
                esc = False
            elif ch == "\\":
                esc = True
            elif ch == '"':
                in_str = False
        else:
            if text.startswith("//", i):
                nl = text.find("\n", i)
                i = n if nl == -1 else nl
            elif ch == '"':
                in_str = True
            elif ch == open_ch:
                depth += 1
            elif ch == close_ch:
                depth -= 1
                if depth == 0:
                    return i
        i += 1
    raise ValueError(f"Unbalanced {open_ch}...{close_ch} in Cedar policy")


def _split_top_level_commas(scope_inner: str) -> list[str]:
    parts: list[str] = []
    cur: list[str] = []
    depth_brack = 0
    depth_paren = 0
    in_str = False
    esc = False
    for ch in scope_inner:
        if in_str:
            cur.append(ch)
            if esc:
                esc = False
            elif ch == "\\":
                esc = True
            elif ch == '"':
                in_str = False
        else:
            if ch == '"':
                in_str = True
                cur.append(ch)
            elif ch == "[":
                depth_brack += 1
                cur.append(ch)
            elif ch == "]":
                depth_brack -= 1
                cur.append(ch)
            elif ch == "(":
                depth_paren += 1
                cur.append(ch)
            elif ch == ")":
                depth_paren -= 1
                cur.append(ch)
            elif ch == "," and depth_brack == 0 and depth_paren == 0:
                piece = "".join(cur).strip()
                if piece:
                    parts.append(piece)
                cur = []
            else:
                cur.append(ch)
    tail = "".join(cur).strip()
    if tail:
        parts.append(tail)
    return parts


def extract_cedar_source(raw_reply: str) -> str:
    ans_m = ANSWER_TAG_RE.findall(raw_reply)
    candidate = ans_m[-1].strip() if ans_m else raw_reply
    blocks = CEDAR_CODE_BLOCK_RE.findall(candidate)
    if blocks:
        for blk in reversed(blocks):
            if re.search(r"\b(?:permit|forbid)\s*\(", blk):
                return blk.strip()
        return blocks[-1].strip()
    return candidate.strip()


def parse_cedar_policy_set(raw_src: str) -> list[CedarStatement]:
    src = extract_cedar_source(raw_src)
    # Strip line comments and `@id(...)` annotations
    lines = []
    for ln in src.splitlines():
        s = ln.strip()
        if s.startswith("@"):
            continue
        lines.append(ln)
    cleaned = "\n".join(lines)

    stmts: list[CedarStatement] = []
    pos = 0
    n = len(cleaned)
    head_re = re.compile(r"\b(permit|forbid)\s*\(")
    clause_re = re.compile(r"\s*(when|unless)\s*\{")

    while pos < n:
        while pos < n and cleaned[pos].isspace():
            pos += 1
        if pos >= n:
            break
        if cleaned.startswith("//", pos):
            nl = cleaned.find("\n", pos)
            pos = n if nl == -1 else nl + 1
            continue
        m = head_re.search(cleaned, pos)
        if not m:
            break
        effect = m.group(1)
        open_paren = m.end() - 1
        close_paren = _find_matching_delim(cleaned, open_paren, "(", ")")
        scope_inner = cleaned[open_paren + 1 : close_paren]
        scope_exprs = _split_top_level_commas(scope_inner)
        if len(scope_exprs) != 3:
            raise ValueError(f"Cedar scope requires 3 elements (principal, action, resource), got {len(scope_exprs)}")

        cur = close_paren + 1
        clauses: list[CedarClause] = []
        while cur < n:
            while cur < n and cleaned[cur].isspace():
                cur += 1
            if cleaned.startswith("//", cur):
                nl = cleaned.find("\n", cur)
                cur = n if nl == -1 else nl + 1
                continue
            if cur < n and cleaned[cur] == ";":
                cur += 1
                break
            cm = clause_re.match(cleaned, cur)
            if not cm:
                raise ValueError(f"Expected `when {{...}}`, `unless {{...}}`, or `;` near {cleaned[cur : cur + 32]!r}")
            c_kind = cm.group(1)
            open_brace = cm.end() - 1
            close_brace = _find_matching_delim(cleaned, open_brace, "{", "}")
            c_body = cleaned[open_brace + 1 : close_brace].strip()
            clauses.append(CedarClause(kind=c_kind, expr=c_body))
            cur = close_brace + 1

        stmts.append(CedarStatement(effect=effect, scope_exprs=scope_exprs, clauses=clauses))
        pos = cur

    if not stmts:
        raise ValueError("No valid `permit(...)` or `forbid(...)` Cedar statement found")
    return stmts


def _coerce_entity(spec: dict[str, Any] | CedarEntity) -> CedarEntity:
    if isinstance(spec, CedarEntity):
        return spec
    return CedarEntity(
        etype=str(spec["etype"]),
        eid=str(spec["eid"]),
        parents=frozenset(spec.get("parents") or ()),
        attrs=tuple((str(k), v) for k, v in (spec.get("attrs") or {}).items()),
    )


def evaluate_cedar_statement(stmt: CedarStatement, req: dict[str, Any]) -> bool:
    env = {
        "principal": _coerce_entity(req["principal"]),
        "action": _coerce_entity(req["action"]),
        "resource": _coerce_entity(req["resource"]),
        "context": dict(req.get("context") or {}),
    }
    for s_expr in stmt.scope_exprs:
        if not eval_cedar_expr(s_expr, env):
            return False
    for cl in stmt.clauses:
        cond_val = eval_cedar_expr(cl.expr, env)
        if cl.kind == "when" and not cond_val:
            return False
        if cl.kind == "unless" and cond_val:
            return False
    return True


def authorize_cedar(stmts: list[CedarStatement], req: dict[str, Any]) -> str:
    """Official Cedar authorization semantics: `forbid` overrides `permit`, default `DENY`."""
    saw_permit = False
    for st in stmts:
        try:
            matched = evaluate_cedar_statement(st, req)
        except KeyError:
            # Missing optional attribute without `has` guard evaluates falsy / non-matching in Cedar errors
            matched = False
        if matched:
            if st.effect == "forbid":
                return "DENY"
            if st.effect == "permit":
                saw_permit = True
    return "ALLOW" if saw_permit else "DENY"


def verify_cedar_policy(
    candidate_policy_text: str,
    tuples_256: list[dict[str, Any]],
    reference_policy_text: str | None = None,
) -> tuple[bool, dict[str, Any]]:
    """Verify candidate Cedar policy against 256 strict `(principal, action, resource, context)` tuples."""
    t0 = time.monotonic()
    try:
        cand_stmts = parse_cedar_policy_set(candidate_policy_text)
    except Exception as exc:
        return False, {
            "status": "parse_error",
            "error": str(exc)[:200],
            "passed_tuples": 0,
            "total_tuples": len(tuples_256),
            "counterexample": None,
        }

    ref_stmts = parse_cedar_policy_set(reference_policy_text) if reference_policy_text else None
    passed = 0
    first_cex: dict[str, Any] | None = None

    for idx, tup in enumerate(tuples_256):
        expected = str(tup.get("expected") or (authorize_cedar(ref_stmts, tup) if ref_stmts else "DENY"))
        try:
            got = authorize_cedar(cand_stmts, tup)
        except Exception as exc:
            if first_cex is None:
                first_cex = {
                    "tuple_index": idx,
                    "principal": _coerce_entity(tup["principal"]).uid,
                    "action": _coerce_entity(tup["action"]).uid,
                    "resource": _coerce_entity(tup["resource"]).uid,
                    "context": tup.get("context"),
                    "expected": expected,
                    "got": f"RUNTIME_ERROR:{exc}",
                }
            continue
        if got == expected:
            passed += 1
        elif first_cex is None:
            first_cex = {
                "tuple_index": idx,
                "principal": _coerce_entity(tup["principal"]).uid,
                "action": _coerce_entity(tup["action"]).uid,
                "resource": _coerce_entity(tup["resource"]).uid,
                "context": tup.get("context"),
                "expected": expected,
                "got": got,
            }

    ok = (passed == len(tuples_256)) and len(tuples_256) > 0
    return ok, {
        "status": "verified_256_tuples" if ok else "counterexample_found",
        "statement_count": len(cand_stmts),
        "passed_tuples": passed,
        "total_tuples": len(tuples_256),
        "counterexample": first_cex,
        "verify_ms": round((time.monotonic() - t0) * 1000.0, 3),
    }


# ---------------------------------------------------------------------------
# Deterministic Zero-Network `cedar_policy` Benchmark Generator (256 Tuples/Item)
# ---------------------------------------------------------------------------

def _build_256_evaluation_tuples(domain_tag: str, actions: tuple[str, str, str], limit_val: int) -> list[dict[str, Any]]:
    """Construct exhaustive 4 x 4 x 4 x 4 = 256 `(principal, action, resource, context)` evaluation tuples."""
    principals = [
        {"etype": "User", "eid": f"alice_{domain_tag}", "parents": [f'Role::"operator_{domain_tag}"'], "attrs": {"clearance": 3, "suspended": False}},
        {"etype": "User", "eid": f"bob_{domain_tag}", "parents": [f'Role::"auditor_{domain_tag}"'], "attrs": {"clearance": 2, "suspended": False}},
        {"etype": "User", "eid": f"mallory_{domain_tag}", "parents": [f'Role::"operator_{domain_tag}"'], "attrs": {"clearance": 3, "suspended": True}},
        {"etype": "User", "eid": f"guest_{domain_tag}", "parents": [], "attrs": {"clearance": 1, "suspended": False}},
    ]
    act_entities = [
        {"etype": "Action", "eid": actions[0]},
        {"etype": "Action", "eid": actions[1]},
        {"etype": "Action", "eid": actions[2]},
        {"etype": "Action", "eid": "purge_audit_log"},
    ]
    resources = [
        {"etype": "Resource", "eid": f"res_pub_{domain_tag}", "parents": [f'Folder::"active_{domain_tag}"'], "attrs": {"owner_id": f"alice_{domain_tag}", "locked": False}},
        {"etype": "Resource", "eid": f"res_shared_{domain_tag}", "parents": [f'Folder::"active_{domain_tag}"'], "attrs": {"owner_id": f"bob_{domain_tag}", "locked": False}},
        {"etype": "Resource", "eid": f"res_locked_{domain_tag}", "parents": [f'Folder::"active_{domain_tag}"'], "attrs": {"owner_id": f"alice_{domain_tag}", "locked": True}},
        {"etype": "Resource", "eid": f"res_quarantine_{domain_tag}", "parents": [f'Folder::"quarantine_{domain_tag}"'], "attrs": {"owner_id": f"alice_{domain_tag}", "locked": False}},
    ]
    contexts = [
        {"mfa": True, "risk_score": limit_val - 15, "emergency_freeze": False},
        {"mfa": True, "risk_score": limit_val + 20, "emergency_freeze": False},
        {"mfa": False, "risk_score": limit_val - 15, "emergency_freeze": False},
        {"mfa": True, "risk_score": limit_val - 15, "emergency_freeze": True},
    ]
    tuples: list[dict[str, Any]] = []
    for p in principals:
        for a in act_entities:
            for r in resources:
                for c in contexts:
                    tuples.append({"principal": p, "action": a, "resource": r, "context": c})
    assert len(tuples) == 256
    return tuples


_CEDAR_DOMAINS: tuple[tuple[str, tuple[str, str, str]], ...] = (
    ("kms", ("decrypt_blob", "rotate_key", "inspect_key_meta")),
    ("s3vault", ("read_object", "put_object", "head_bucket")),
    ("ecr", ("pull_manifest", "push_layer", "describe_repo")),
    ("rds", ("select_snapshot", "restore_cluster", "list_instances")),
    ("ssm", ("get_parameter", "put_parameter", "describe_patch")),
    ("ecs", ("describe_task", "update_service", "list_clusters")),
)


def generate_cedar_benchmark_items(seed: int = 20261215, count: int = 60) -> list[dict[str, Any]]:
    """Deterministically synthesize `count` Cedar policy synthesis items, each backed by 256 strict tuples."""
    rng = random.Random(seed)
    items: list[dict[str, Any]] = []
    for idx in range(count):
        dom_slug, actions = _CEDAR_DOMAINS[idx % len(_CEDAR_DOMAINS)]
        uid = hashlib.blake2s(f"cedar:{seed}:{idx}".encode(), digest_size=2).hexdigest()
        tag = f"{dom_slug}_{uid}"
        limit_val = rng.choice([30, 40, 50, 60, 75])
        variant = idx % 3

        role_op = f'Role::"operator_{tag}"'
        role_aud = f'Role::"auditor_{tag}"'
        folder_act = f'Folder::"active_{tag}"'
        act_read, act_write, act_meta = actions

        if variant == 0:
            ref_policy = (
                f'permit (\n'
                f'    principal in {role_op},\n'
                f'    action in [Action::"{act_read}", Action::"{act_write}"],\n'
                f'    resource in {folder_act}\n'
                f') when {{\n'
                f'    context.mfa == true && context.risk_score < {limit_val}\n'
                f'}};\n'
                f'forbid (\n'
                f'    principal,\n'
                f'    action,\n'
                f'    resource\n'
                f') when {{\n'
                f'    principal.suspended == true || resource.locked == true || context.emergency_freeze == true\n'
                f'}};'
            )
            spec_prose = (
                f"Write an Amazon Cedar authorization policy set for `{tag}` satisfying ALL rules:\n"
                f"1. Permit any `principal in {role_op}` to perform `Action::\"{act_read}\"` or `Action::\"{act_write}\"` "
                f"on any `resource in {folder_act}` ONLY when `context.mfa == true` AND `context.risk_score < {limit_val}`.\n"
                f"2. Explicitly forbid ALL principals, actions, and resources whenever `principal.suspended == true`, "
                f"OR `resource.locked == true`, OR `context.emergency_freeze == true`.\n"
                f"3. All other requests must default to DENY.\n"
                f"Emit valid Cedar `permit(...)` / `forbid(...)` statements inside a ```cedar ... ``` block."
            )
        elif variant == 1:
            ref_policy = (
                f'permit (\n'
                f'    principal in {role_aud},\n'
                f'    action in [Action::"{act_read}", Action::"{act_meta}"],\n'
                f'    resource in {folder_act}\n'
                f') when {{\n'
                f'    context.risk_score <= {limit_val}\n'
                f'}};\n'
                f'permit (\n'
                f'    principal in {role_op},\n'
                f'    action == Action::"{act_write}",\n'
                f'    resource in {folder_act}\n'
                f') when {{\n'
                f'    context.mfa == true && principal.clearance >= 3 && context.risk_score < {limit_val}\n'
                f'}};\n'
                f'forbid (\n'
                f'    principal,\n'
                f'    action,\n'
                f'    resource\n'
                f') when {{\n'
                f'    principal.suspended == true || context.emergency_freeze == true || resource.locked == true\n'
                f'}};'
            )
            spec_prose = (
                f"Write an Amazon Cedar authorization policy set for `{tag}` satisfying ALL rules:\n"
                f"1. Permit `principal in {role_aud}` to execute `Action::\"{act_read}\"` or `Action::\"{act_meta}\"` "
                f"on `resource in {folder_act}` when `context.risk_score <= {limit_val}`.\n"
                f"2. Permit `principal in {role_op}` to execute `Action::\"{act_write}\"` on `resource in {folder_act}` "
                f"when `context.mfa == true`, `principal.clearance >= 3`, and `context.risk_score < {limit_val}`.\n"
                f"3. Forbid any request where `principal.suspended == true`, `context.emergency_freeze == true`, or `resource.locked == true`.\n"
                f"Emit valid Cedar statements inside a ```cedar ... ``` block."
            )
        else:
            ref_policy = (
                f'permit (\n'
                f'    principal in {role_op},\n'
                f'    action in [Action::"{act_read}", Action::"{act_write}", Action::"{act_meta}"],\n'
                f'    resource in {folder_act}\n'
                f') when {{\n'
                f'    context.mfa == true && context.risk_score < {limit_val}\n'
                f'}} unless {{\n'
                f'    resource.locked == true\n'
                f'}};\n'
                f'forbid (\n'
                f'    principal,\n'
                f'    action,\n'
                f'    resource\n'
                f') when {{\n'
                f'    principal.suspended == true || context.emergency_freeze == true\n'
                f'}};'
            )
            spec_prose = (
                f"Write an Amazon Cedar authorization policy set for `{tag}` satisfying ALL rules:\n"
                f"1. Permit `principal in {role_op}` to perform `Action::\"{act_read}\"`, `Action::\"{act_write}\"`, "
                f"or `Action::\"{act_meta}\"` on `resource in {folder_act}` when `context.mfa == true` and "
                f"`context.risk_score < {limit_val}`, UNLESS `resource.locked == true`.\n"
                f"2. Forbid any request when `principal.suspended == true` or `context.emergency_freeze == true`.\n"
                f"Emit valid Cedar statements inside a ```cedar ... ``` block."
            )

        tuples_256 = _build_256_evaluation_tuples(tag, actions, limit_val)
        ref_stmts = parse_cedar_policy_set(ref_policy)
        for tup in tuples_256:
            tup["expected"] = authorize_cedar(ref_stmts, tup)

        items.append(
            {
                "id": f"cedar_policy_{idx:03d}_{tag}",
                "pillar": "external_anchor_cedar_policy",
                "eval_type": "anchor_cedar_policy",
                "prompt": [
                    {
                        "role": "system",
                        "content": "You are a formal cloud security engineer writing exact Amazon Cedar authorization policies.",
                    },
                    {"role": "user", "content": spec_prose},
                ],
                "reference_cedar": ref_policy,
                "cedar_tuples_256": tuples_256,
            }
        )
    return items


def _selftest() -> None:
    items = generate_cedar_benchmark_items(seed=20261215, count=6)
    assert len(items) == 6
    for it in items:
        assert len(it["cedar_tuples_256"]) == 256
        allow_n = sum(1 for t in it["cedar_tuples_256"] if t["expected"] == "ALLOW")
        deny_n = sum(1 for t in it["cedar_tuples_256"] if t["expected"] == "DENY")
        assert allow_n > 0 and deny_n > 0, f"Non-trivial allow/deny split required on {it['id']}"
        ok, rep = verify_cedar_policy(f"```cedar\n{it['reference_cedar']}\n```", it["cedar_tuples_256"])
        assert ok and rep["passed_tuples"] == 256

    # Negative control: missing `forbid` override must fail with an explicit counterexample witness!
    it0 = items[0]
    permit_only = it0["reference_cedar"].split("forbid")[0].strip()
    ok_bad, rep_bad = verify_cedar_policy(permit_only, it0["cedar_tuples_256"])
    assert not ok_bad
    assert rep_bad["counterexample"] is not None
    assert rep_bad["counterexample"]["expected"] == "DENY" and rep_bad["counterexample"]["got"] == "ALLOW"

    sys.stdout.write(
        json.dumps(
            {
                "selftest": "PASS",
                "items_tested": len(items),
                "tuples_per_item": 256,
                "sample_verify_ms": rep["verify_ms"],
                "negative_control_caught_witness": rep_bad["counterexample"],
            }
        )
        + "\n"
    )


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--selftest", action="store_true", help="Run 256-tuple Cedar policy verifier self-test")
    ap.add_argument("--count", type=int, default=60, help="Number of benchmark items to emit if --out is given")
    ap.add_argument("--seed", type=int, default=20261215)
    ap.add_argument("--out", type=Path, default=None)
    args = ap.parse_args()

    if args.selftest:
        _selftest()
        return
    items = generate_cedar_benchmark_items(seed=args.seed, count=args.count)
    if args.out is not None:
        args.out.parent.mkdir(parents=True, exist_ok=True)
        args.out.write_text("\n".join(json.dumps(it) for it in items) + "\n", encoding="utf-8")
    sys.stdout.write(json.dumps({"generated_items": len(items), "tuples_per_item": 256}) + "\n")


if __name__ == "__main__":
    main()
