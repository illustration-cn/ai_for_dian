"""Restricted contract predicates and expected values. No Python eval or I/O."""
from __future__ import annotations

from copy import deepcopy
import base64
import json
import math
import re
import hashlib

MISSING = object()
TYPES = {"string", "integer", "float", "boolean", "null", "object", "array", "missing"}


def kind(value):
    if value is MISSING:
        return "missing"
    return {str: "string", int: "integer", float: "float", bool: "boolean", type(None): "null",
            dict: "object", list: "array"}.get(type(value), "unsupported")


def lookup(fixture, path):
    if not isinstance(fixture, dict):
        raise ValueError("夹具事实根必须为对象")
    if not isinstance(path, str) or not path or any(not p for p in path.split(".")):
        raise ValueError("事实路径必须为非空点分路径")
    # Flat aliases describe the same tree, not independent facts. Reject
    # explicit ancestor/descendant aliases rather than hiding contradictions.
    if any("." in key for key in fixture if isinstance(key, str)):
        keys = list(fixture)
        for key in keys:
            if not isinstance(key, str) or any(not part for part in key.split(".")):
                raise ValueError("夹具事实路径无效")
            if any(key.startswith(other + ".") for other in keys if other != key):
                raise ValueError("夹具父子路径存在歧义，不能混合独立事实")
        tree = {}
        for key, item in fixture.items():
            parts = key.split(".")
            target = tree
            for part in parts[:-1]:
                target = target.setdefault(part, {})
            target[parts[-1]] = item
        fixture = tree
    value = fixture
    for part in path.split("."):
        if not isinstance(value, dict) or part not in value:
            value = MISSING
            break
        value = value[part]
    if path in fixture:
        flat = fixture[path]
        if "." in path and value is not MISSING:
            raise ValueError("夹具同时提供平铺与嵌套的同一路径，存在歧义")
        return flat
    return value


def _key(value):
    return json.dumps(value, sort_keys=True, allow_nan=False, separators=(",", ":"))


def _predicate(predicate, depth=0):
    if depth > 12:
        raise ValueError("谓词嵌套超过12层")
    if isinstance(predicate, dict) and any(not isinstance(k, str) for k in predicate):
        raise ValueError("谓词键必须为字符串")
    if not isinstance(predicate, dict) or not any(k.startswith("$") or k == "const" for k in predicate):
        if isinstance(predicate, dict) and set(predicate) & {"type", "present", "not", "and", "or", "eq", "ne", "in", "convertible", "int_range", "keys_subset"}:
            raise ValueError("谓词疑似漏写$前缀；字面对象必须使用$eq或const包装")
        _key(predicate)
        return
    allowed = {"$type", "$present", "$not", "$and", "$or", "$eq", "$ne", "$in", "const", "$convertible", "$int_range", "$keys_subset"}
    if set(predicate) - allowed or ("const" in predicate and "$eq" in predicate):
        raise ValueError("未知或重复谓词操作；字面对象含保留键时使用$eq包装")
    for op, value in predicate.items():
        if op == "$type":
            values = value if isinstance(value, list) else [value]
            if not values or any(not isinstance(v, str) or v not in TYPES | {"number"} for v in values):
                raise ValueError("未知$type条件；允许值：" + ",".join(sorted(TYPES | {"number"})) +
                                 "；布尔类型写boolean，不写bool")
        elif op == "$convertible":
            if value != "integer":
                raise ValueError("$convertible只支持integer；与int表达式共用同一转换函数")
        elif op == "$int_range":
            if (not isinstance(value, dict) or not value or set(value) - {"min", "max"}
                or any(type(v) is not int for v in value.values())
                or ("min" in value and "max" in value and value["min"] > value["max"])):
                raise ValueError("$int_range只接受整数min/max且min<=max")
        elif op == "$present":
            if type(value) is not bool:
                raise ValueError("$present必须为布尔")
        elif op == "$keys_subset":
            if (not isinstance(value, list) or len(value) > 128
                    or any(not isinstance(key, str) for key in value)
                    or len(value) != len(set(value))):
                raise ValueError('$keys_subset须为不超过128项的唯一字符串键列表，例如{"$keys_subset":["host","port"]}；不要再套keys对象')
        elif op == "$not":
            _predicate(value, depth + 1)
        elif op in ("$and", "$or"):
            if not isinstance(value, list) or not value or len(value) > 32:
                raise ValueError("$and/$or必须为1至32个谓词")
            for child in value:
                _predicate(child, depth + 1)
        elif op == "$in":
            if not isinstance(value, list) or not value or len(value) > 128:
                raise ValueError("$in必须为1至128个精确值")
            _key(value)
        else:
            _key(value)


def _match(value, predicate):
    if not isinstance(predicate, dict) or not any(k.startswith("$") or k == "const" for k in predicate):
        return value is not MISSING and _key(value) == _key(predicate)
    for op, expected in predicate.items():
        if op == "$type":
            values = expected if isinstance(expected, list) else [expected]
            ok = kind(value) in values or ("number" in values and kind(value) in ("integer", "float"))
        elif op == "$present":
            ok = (value is not MISSING) == expected
        elif op == "$keys_subset":
            ok = isinstance(value, dict) and value.keys() <= set(expected)
        elif op == "$not":
            ok = not _match(value, expected)
        elif op == "$and":
            ok = all(_match(value, p) for p in expected)
        elif op == "$or":
            ok = any(_match(value, p) for p in expected)
        elif op == "$in":
            ok = any(value is not MISSING and _key(value) == _key(p) for p in expected)
        elif op in ("$convertible", "$int_range"):
            try:
                converted = parse_integer(value)
                ok = op == "$convertible" or (("min" not in expected or converted >= expected["min"]) and
                                               ("max" not in expected or converted <= expected["max"]))
            except (ValueError, TypeError):
                ok = False
        else:
            equal = value is not MISSING and _key(value) == _key(expected)
            ok = not equal if op == "$ne" else equal
        if not ok:
            return False
    return True


def _representatives(*predicates, required_keys=(), absent_keys=()):
    """Finite truth partition for type/equality and integer-conversion predicates.

    Every explicit equality constant plus one other value per infinite type
    covers type/equality classes. Integer cutpoints and fresh numeric strings
    below also cover conversion/range classes. This is not random sampling.
    """
    constants = []
    key_sets = []
    cuts = {0}
    def visit(p):
        _predicate(p)
        if not isinstance(p, dict) or not any(k.startswith("$") or k == "const" for k in p):
            constants.append(p)
            return
        for op, value in p.items():
            if op in ("const", "$eq", "$ne"):
                constants.append(value)
            elif op == "$in":
                constants.extend(value)
            elif op == "$not":
                visit(value)
            elif op in ("$and", "$or"):
                for child in value:
                    visit(child)
            elif op == "$int_range":
                cuts.update(value.values())
            elif op == "$keys_subset":
                keys = frozenset(value)
                if keys not in key_sets:
                    key_sets.append(keys)
    for p in predicates:
        visit(p)
    if len(constants) > 512:
        raise ValueError("谓词精确常量超过512个")
    keys = {_key(v) for v in constants}
    for value in constants:
        try:
            cuts.add(parse_integer(value))
        except (ValueError, TypeError):
            pass
    candidates = [MISSING, None, True, False, *constants]
    # Integer range endpoints and equality exceptions partition Z exactly.
    # Every such region also has a fresh decimal-string representation;
    # arbitrary nonnumeric strings form a separate truth class.
    for point in sorted(cuts):
        for number in (point - 1, point, point + 1):
            candidates.append(number)
            text = str(number)
            while _key(text) in keys:
                text = " " + text
            candidates.append(text)
    for factory in (lambda n: n, lambda n: n + .5, lambda n: "__other_" + str(n),
                    lambda n: {"__other_": n}, lambda n: ["__other_", n]):
        n = 0
        while _key(factory(n)) in keys:
            n += 1
        candidates.append(factory(n))
    if key_sets:
        if len(key_sets) > 8:
            raise ValueError("同一路径的比较最多支持8种不同的键集合")
        # A present key invalidates exactly the subsets that omit it. OR-ing
        # these masks yields every possible truth class without enumerating
        # all concrete key combinations.
        known = set().union(*key_sets, required_keys, absent_keys)
        outside = "__other_key__"
        while outside in known:
            outside += "_"
        representatives = {}
        for key in sorted((known | {outside}) - set(absent_keys)):
            mask = sum(1 << index for index, allowed in enumerate(key_sets) if key not in allowed)
            representatives.setdefault(mask, key)
        required = tuple(sorted(required_keys))
        initial = sum(1 << i for i, allowed in enumerate(key_sets) if set(required) - allowed)
        shapes = {initial: required}
        for mask, key in representatives.items():
            for prior, names in list(shapes.items()):
                shapes.setdefault(prior | mask, (*names, key))
        witnesses = list(shapes.values())
        if not required and 0 in representatives:
            witnesses.append((representatives[0],))
        for names in witnesses:
            witness = dict.fromkeys(names, 0)
            for name in names:
                while _key(witness) in keys:
                    witness[name] += 1
            # The empty object is already represented by an equal constant
            # when present, since it has no alternative value with that shape.
            candidates.append(witness)
    return candidates


def domain(predicate):
    types = {kind(v) for v in _representatives(predicate) if _match(v, predicate)}
    if not types:
        raise ValueError("谓词条件不可满足")
    return types


def matches(value, predicate):
    _predicate(predicate)
    return _match(value, predicate)


def overlap(left, right):
    return any(_match(v, left) and _match(v, right) for v in _representatives(left, right))


def implies(child, parent):
    return all(not _match(v, child) or _match(v, parent) for v in _representatives(child, parent))


def parse_integer(value):
    if type(value) is int:
        return value
    if isinstance(value, str) and re.fullmatch(r"[+-]?[0-9]+", value.strip(), re.ASCII):
        return int(value.strip())
    raise ValueError("整数转换拒绝布尔、非整数或不可解析字符串")


def conjoin(*predicates):
    terms = []
    for pred in predicates:
        terms.extend(pred["$and"] if isinstance(pred, dict) and set(pred) == {"$and"} else [pred])
    terms = list({_key(p): p for p in terms}.values())
    if len(terms) == 1:
        return terms[0]
    if len(terms) > 32:
        return {"$and": [{"$and": terms[i:i+32]} for i in range(0, len(terms), 32)]}
    return {"$and": terms}


def _finite_domain(predicate):
    values = [v for v in _representatives(predicate) if _match(v, predicate)]
    present = list({_key(v): v for v in values if v is not MISSING}.values())
    alternatives = ([{"$in": present}] if present else []) + ([{"$present": False}] if any(v is MISSING for v in values) else [])
    exact = alternatives[0] if len(alternatives) == 1 else {"$or": alternatives}
    return values if alternatives and implies(predicate, exact) else None


def enrich_conditions(conditions):
    """Add only necessary consequences of JSON ancestor/child semantics."""
    result = dict(conditions)
    for path, pred in list(conditions.items()):
        lookup({}, path)
        if not matches(MISSING, pred):
            parts = path.split(".")
            for end in range(1, len(parts)):
                ancestor = ".".join(parts[:end])
                result[ancestor] = conjoin(result[ancestor], {"$type": "object"}) if ancestor in result else {"$type": "object"}
    for path, pred in list(result.items()):
        finite = _finite_domain(pred)
        if finite is None:
            continue
        descendants = [child for child in result if child.startswith(path + ".")]
        def child_value(value, child):
            for part in child[len(path) + 1:].split("."):
                value = value.get(part, MISSING) if isinstance(value, dict) else MISSING
            return value
        finite = [v for v in finite if all(matches(child_value(v, child), result[child]) for child in descendants)]
        if not finite:
            result[path] = {"$and": [{"$present": True}, {"$present": False}]}
            continue
        ordinary_parent = list({_key(v): v for v in finite if v is not MISSING}.values())
        parent_choices = ([{"$in": ordinary_parent}] if ordinary_parent else []) + ([{"$present": False}] if any(v is MISSING for v in finite) else [])
        result[path] = conjoin(result[path], parent_choices[0] if len(parent_choices) == 1 else {"$or": parent_choices})
        for child in list(result):
            if not child.startswith(path + "."):
                continue
            values = []
            for value in finite:
                current = value
                for part in child[len(path) + 1:].split("."):
                    current = current.get(part, MISSING) if isinstance(current, dict) else MISSING
                values.append(current)
            ordinary = list({_key(v): v for v in values if v is not MISSING}.values())
            choices = ([{"$in": ordinary}] if ordinary else []) + ([{"$present": False}] if any(v is MISSING for v in values) else [])
            projected = choices[0] if len(choices) == 1 else {"$or": choices}
            result[child] = conjoin(result[child], projected)
    return result


def conditions_possible(conditions):
    enriched = enrich_conditions(conditions)
    for path, pred in enriched.items():
        if '"$keys_subset"' not in _key(pred):
            if not any(_match(v, pred) for v in _representatives(pred)):
                return False
            continue
        children = {
            child[len(path) + 1:]: condition
            for child, condition in enriched.items()
            if child.startswith(path + ".") and "." not in child[len(path) + 1:]
        }
        required = {name for name, condition in children.items() if not _match(MISSING, condition)}
        absent = {
            name for name, condition in children.items()
            if not any(value is not MISSING and _match(value, condition) for value in _representatives(condition))
        }
        if not any(
            _match(value, pred) and (
                (not required and not isinstance(value, dict))
                or (isinstance(value, dict) and required <= value.keys() and not absent & value.keys())
            )
            for value in _representatives(pred, required_keys=required, absent_keys=absent)
        ):
            return False
    return True


def conditions_overlap(left, right):
    merged = dict(left)
    for path, pred in right.items():
        merged[path] = conjoin(merged[path], pred) if path in merged else pred
    return conditions_possible(merged)


def condition_witness(conditions):
    """Find a concrete matching fixture when the representative choices suffice."""
    children = {}
    for path in sorted(conditions):
        parts = path.split(".")
        for index, name in enumerate(parts):
            children.setdefault(".".join(parts[:index]), set()).add(name)

    def choose(path):
        pred = conditions.get(path, {"$present": True})
        selected = {name: choose(f"{path}.{name}") for name in sorted(children.get(path, ()))}
        present = {key: value for key, value in selected.items() if value is not MISSING}
        missing = selected.keys() - present.keys()
        candidates = [MISSING, present, *_representatives(pred, required_keys=present, absent_keys=missing)]
        for value in candidates:
            variants = (value,)
            if isinstance(value, dict):
                combined = {**{k: v for k, v in value.items() if k not in missing}, **present}
                variants += (combined,)
            for candidate in variants:
                if not _match(candidate, pred):
                    continue
                wrapped = {"value": candidate} if candidate is not MISSING else {}
                if all(_match(lookup(wrapped, "value" + other[len(path):]), rule)
                       for other, rule in conditions.items() if other.startswith(path + ".")):
                    return candidate
        raise LookupError(path)

    try:
        fixture = {key: choose(key) for key in sorted(children.get("", ()))}
        fixture = {key: value for key, value in fixture.items() if value is not MISSING}
        return fixture if all(matches(lookup(fixture, path), pred) for path, pred in conditions.items()) else None
    except (LookupError, ValueError, TypeError):
        return None


def conditions_imply(child, parent):
    enriched = enrich_conditions(child)
    if not conditions_possible(child):
        return True
    universe = {"$type": sorted(TYPES)}
    return all(implies(enriched.get(path, universe), pred) for path, pred in parent.items())


OPS = {"copy", "int", "divide", "default", "preserve_unknown", "literal", "object"}


def _reserved_nested(value):
    if isinstance(value, dict):
        return (set(value) == {"literal"}) or any(isinstance(k, str) and k.startswith("$") for k in value) or any(
            _reserved_nested(v) for v in value.values())
    return isinstance(value, list) and any(_reserved_nested(v) for v in value)


def validate_fact_paths(paths):
    """Validate output assignment paths, including the operator boundary."""
    rows = list(paths)
    for path in rows:
        lookup({}, path)
        if path.startswith("$"):
            raise ValueError(f"结果路径不能以DSL保留键开头：{path}。then应为结果路径到表达式的对象")
    rows.sort()
    for i, path in enumerate(rows):
        for other in rows[i + 1:]:
            if path.startswith(other + ".") or other.startswith(path + "."):
                raise ValueError(f"父子输出路径重叠：{path} / {other}；请统一字段赋值或使用object构造完整对象")


def validate_expression(expr, depth=0):
    if depth > 12:
        raise ValueError("表达式嵌套过深")
    if not isinstance(expr, dict) or "$op" not in expr:
        if _reserved_nested(expr):
            raise ValueError("未知表达式保留键；字面对象须使用literal")
        json.dumps(expr, allow_nan=False)
        return
    op = expr["$op"]
    if not isinstance(op, str) or op not in OPS:
        raise ValueError("不支持的规则操作")
    fields = {"copy": {"$op", "path"}, "int": {"$op", "path"},
              "default": {"$op", "path", "value"}, "divide": {"$op", "value", "divisor"},
              "preserve_unknown": {"$op", "path", "known"}, "literal": {"$op", "value"},
              "object": {"$op", "fields"}}[op]
    if set(expr) != fields:
        raise ValueError(f"{op}表达式字段必须为{sorted(fields)}")
    if "path" in expr:
        lookup({}, expr["path"])
    if op == "object":
        if not isinstance(expr["fields"], dict) or any(not isinstance(k, str) or not k for k in expr["fields"]):
            raise ValueError("object.fields必须为字段名到表达式的对象")
        for item in expr["fields"].values():
            validate_expression(item, depth + 1)
    if op == "preserve_unknown" and (not isinstance(expr["known"], list) or any(not isinstance(k, str) for k in expr["known"])):
        raise ValueError("known必须是字段名数组")
    if op == "divide":
        d = expr["divisor"]
        if type(d) not in (int, float) or d == 0 or (type(d) is float and not math.isfinite(d)):
            raise ValueError("divisor必须为有限非零数")
        validate_expression(expr["value"], depth + 1)
        child = expr["value"]
        if not isinstance(child, dict) or "$op" not in child:
            if type(child) not in (int, float):
                raise ValueError("divide的字面输入必须是数值，不能是布尔、字符串或对象")
        elif child["$op"] in ("object", "preserve_unknown") or (
                child["$op"] == "literal" and type(child["value"]) not in (int, float)):
            raise ValueError("divide的输入操作确定返回非数值")
        literal = child.get("value") if isinstance(child, dict) and child.get("$op") == "literal" else child
        if type(literal) in (int, float):
            try:
                if not math.isfinite(literal / d):
                    raise ValueError("divide字面计算确定溢出")
            except OverflowError as exc:
                raise ValueError("divide字面计算确定溢出") from exc
    if op in ("literal", "default"):
        json.dumps(expr["value"], allow_nan=False)


def explicit_object_expression(expr):
    """Wrap object construction only when its nested operations are explicit and valid."""
    if not isinstance(expr, dict) or any(not isinstance(key, str) or key.startswith("$") for key in expr):
        return expr
    fields = {key: explicit_object_expression(value) for key, value in expr.items()}
    if not any(isinstance(value, dict) and "$op" in value for value in fields.values()):
        return expr
    candidate = {"$op": "object", "fields": fields}
    try:
        validate_expression(candidate)
    except (ValueError, TypeError):
        return expr
    return candidate


def evaluate(expr, fixture):
    validate_expression(expr)
    if not isinstance(expr, dict) or "$op" not in expr:
        return deepcopy(expr)
    op = expr["$op"]
    if op == "literal":
        return deepcopy(expr["value"])
    if op == "object":
        return {k: evaluate(v, fixture) for k, v in expr["fields"].items()}
    if op == "divide":
        value = evaluate(expr["value"], fixture)
        if type(value) not in (int, float):
            raise ValueError("单位换算的输入不是数值")
        try:
            result = value / expr["divisor"]
        except (OverflowError, ZeroDivisionError) as exc:
            raise ValueError("单位换算溢出或除零") from exc
        if not math.isfinite(result):
            raise ValueError("单位换算结果非有限数")
        return result
    value = lookup(fixture, expr["path"])
    if op == "default":
        return deepcopy(expr["value"] if value is MISSING else value)
    if value is MISSING:
        raise ValueError(f"夹具缺少表达式输入{expr['path']}")
    if op == "copy":
        return deepcopy(value)
    if op == "int":
        return parse_integer(value)
    if not isinstance(value, dict):
        raise ValueError("未知字段保留的输入必须是对象")
    return {k: deepcopy(v) for k, v in value.items() if k not in expr["known"]}


def operation_preconditions(expr):
    """Requirements follow executable operators, not invented boolean flags."""
    validate_expression(expr)
    result = {}
    def add(path, pred):
        result[path] = conjoin(result[path], pred) if path in result else pred
    def visit(value):
        if not isinstance(value, dict) or "$op" not in value:
            return
        op = value["$op"]
        if op == "int":
            add(value["path"], {"$convertible": "integer"})
        elif op == "copy":
            add(value["path"], {"$present": True})
        elif op == "preserve_unknown":
            add(value["path"], {"$type": "object"})
        elif op == "object":
            for child in value["fields"].values():
                visit(child)
        elif op == "divide":
            child = value["value"]
            visit(child)
            if isinstance(child, dict) and child.get("$op") == "copy":
                add(child["path"], {"$type": "number"})
            if isinstance(child, dict) and child.get("$op") == "default":
                pred = {"$type": "number"}
                if type(child["value"]) in (int, float):
                    pred = {"$or": [pred, {"$present": False}]}
                add(child["path"], pred)
    visit(expr)
    return result


def effective_assignments(rules, fixture):
    applicable = [r for r in rules if all(matches(lookup(fixture, k), v) for k, v in r["when"].items())]
    if not applicable:
        raise ValueError("夹具未命中所引用规则")
    validate_fact_paths(set(k for r in applicable for k in r["then"]))
    ancestors = {r["id"]: set(r.get("overrides", [])) for r in rules}
    for _ in rules:
        for rid in ancestors:
            ancestors[rid] |= set().union(*(ancestors.get(p, set()) for p in tuple(ancestors[rid]))) if ancestors[rid] else set()
    definitions = {}
    for rule in applicable:
        for key, expr in rule["then"].items():
            definitions.setdefault(key, []).append((rule["id"], expr))
    for path, rows in definitions.items():
        definitions[path] = [(rid, expr) for rid, expr in rows if not any(
            other != rid and rid in ancestors[other] for other, _ in rows)]
        if not definitions[path]:
            raise ValueError("覆盖循环导致输出无有效定义")
    return definitions


def evaluate_case(rules, fixture):
    result = {}
    for path, rows in effective_assignments(rules, fixture).items():
        values = [evaluate(expr, fixture) for _, expr in rows]
        if any(_key(v) != _key(values[0]) for v in values[1:]):
            raise ValueError("适用规则结果冲突且无显式优先级")
        result[path] = values[0]
    return result


def expression_relation(left, right, conditions):
    """Prove equality/difference for constants or inputs fixed by predicates.

    Unknown is explicit: finite fixture agreement never proves general equality.
    """
    validate_expression(left)
    validate_expression(right)
    if _key(left) == _key(right):
        return "equal"
    conditions = enrich_conditions(conditions)

    def simplify(expr):
        if not isinstance(expr, dict):
            return expr
        op = expr.get("$op")
        if op == "default" and expr["path"] in conditions:
            if not matches(MISSING, conditions[expr["path"]]):
                return {"$op": "copy", "path": expr["path"]}
        if op == "object":
            return {**expr, "fields": {key: simplify(value) for key, value in expr["fields"].items()}}
        if op == "divide":
            return {**expr, "value": simplify(expr["value"])}
        return expr

    left, right = simplify(left), simplify(right)
    if _key(left) == _key(right):
        return "equal"
    unknown = object()
    def resolve(expr):
        paths = set()
        def visit(value):
            if not isinstance(value, dict) or "$op" not in value:
                return
            if "path" in value:
                paths.add(value["path"])
            if value["$op"] == "divide":
                visit(value["value"])
            if value["$op"] == "object":
                for child in value["fields"].values():
                    visit(child)
        visit(expr)
        fixture = {}
        for path in paths:
            if path not in conditions:
                return unknown
            pred = conditions[path]
            fixed = False
            for value in _representatives(pred):
                exact = {"$present": False} if value is MISSING else {"const": value}
                if _match(value, pred) and implies(pred, exact):
                    if value is not MISSING:
                        fixture[path] = value
                    fixed = True
                    break
            if not fixed:
                return unknown
        try:
            fixture = {p: v for p, v in fixture.items() if not any(p.startswith(a + ".") for a in fixture if a != p)}
            return evaluate(expr, fixture)
        except (ValueError, TypeError, OverflowError):
            return unknown
    a, b = resolve(left), resolve(right)
    if a is unknown or b is unknown:
        return "unknown"
    return "equal" if _key(a) == _key(b) else "different"


def expression_kinds(expr, conditions):
    validate_expression(expr)
    if not isinstance(expr, dict) or "$op" not in expr:
        return {kind(expr)}
    op = expr["$op"]
    if op == "literal":
        return {kind(expr["value"])}
    if op in ("int", "divide", "object", "preserve_unknown"):
        return {{"int": "integer", "divide": "float", "object": "object", "preserve_unknown": "object"}[op]}
    predicate = enrich_conditions(conditions).get(expr["path"], {"$type": sorted(TYPES)})
    kinds = domain(predicate)
    if op == "default" and "missing" in kinds:
        kinds = (kinds - {"missing"}) | {kind(expr["value"])}
    return kinds


def strict_json_loads(value):
    def pairs(items):
        result = {}
        for key, item in items:
            if key in result:
                raise ValueError(f"JSON重复键：{key}")
            result[key] = item
        return result
    def bad_constant(constant):
        raise ValueError(f"JSON非有限常量：{constant}")
    result = json.loads(value, object_pairs_hook=pairs, parse_constant=bad_constant)
    _key(result)  # Also reject overflowed exponents such as 1e999.
    return result


def verify_checks(checks, snapshots):
    """Compare actual captured bytes, never metadata flags in a report."""
    for check in checks:
        before, after = snapshots.get(check["before"]), snapshots.get(check["after"])
        if not isinstance(before, bytes) or not isinstance(after, bytes):
            raise ValueError("文件比较必须提供前后真实bytes快照")
        if check["op"] == "same_bytes":
            equal = before == after
        elif check["op"] == "same_sha256":
            equal = hashlib.sha256(before).digest() == hashlib.sha256(after).digest()
        elif check["op"] == "json_equal":
            equal = _key(strict_json_loads(before)) == _key(strict_json_loads(after))
        else:
            raise ValueError("未知文件比较操作")
        if not equal:
            raise ValueError(f"真实文件比较失败：{check['op']} {check['before']} {check['after']}")


def verify_acceptance_observations(case, observations):
    """Match the frozen facts and checks against observations from the tool."""
    expected = case.get("expected_facts") or {}
    checks = case.get("checks") or ()
    if not expected and not checks:
        return
    if not observations:
        raise ValueError("缺少实际入口的结构化业务观测")
    def matches(item):
        for path, value in expected.items():
            actual = lookup(item["facts"], path)
            if actual is MISSING or _key(actual) != _key(value):
                return False
        return True

    if expected and not any(matches(item) for item in observations):
        raise ValueError("业务返回值或实际输出与冻结预期不匹配")
    snapshots = {}
    for item in observations:
        for name, encoded in item.get("snapshots", {}).items():
            content = base64.b64decode(encoded, validate=True)
            if name in snapshots and snapshots[name] != content:
                raise ValueError(f"验收快照标识绑定了不同内容：{name}")
            snapshots[name] = content
    verify_checks(checks, snapshots)
