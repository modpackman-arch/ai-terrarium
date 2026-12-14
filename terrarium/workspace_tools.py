"""Evaluate workspace expressions with explicitly supported data operations."""

import ast
import json
import math
import operator

BYTE_LIMIT = 8192
NODE_LIMIT = 96
DEPTH_LIMIT = 32
STEP_LIMIT = 4
ENGINE = "bounded-json-v1"

BINARY = {
    ast.Add: operator.add, ast.Sub: operator.sub, ast.Mult: operator.mul,
    ast.Div: operator.truediv, ast.FloorDiv: operator.floordiv, ast.Mod: operator.mod,
}
UNARY = {ast.UAdd: operator.pos, ast.USub: operator.neg, ast.Not: operator.not_}
COMPARE = {
    ast.Eq: operator.eq, ast.NotEq: operator.ne, ast.Lt: operator.lt, ast.LtE: operator.le,
    ast.Gt: operator.gt, ast.GtE: operator.ge, ast.In: lambda x, y: x in y, ast.NotIn: lambda x, y: x not in y,
}
FUNCTIONS = {
    "abs": abs, "len": len, "sum": sum, "min": min, "max": max, "round": round,
    "sorted": sorted, "lower": str.lower, "upper": str.upper, "strip": str.strip, "split": str.split,
}
NODES = {
    ast.Expression, ast.Constant, ast.Name, ast.Load, ast.List, ast.Dict, ast.Subscript, ast.Slice,
    ast.BinOp, ast.UnaryOp, ast.Compare, ast.IfExp, ast.Call,
} | BINARY.keys() | UNARY.keys() | COMPARE.keys()

HELP = (
    'Create a .tool file with a single expression, e.g. sum(data["values"]) or upper(data). '
    "Run it with JSON as text. Expressions can use data, indexing, arithmetic, comparisons, "
    "conditionals, lists, dictionaries, and " + ", ".join(FUNCTIONS) + "."
)


def parse_expression(source):
    if len(source.encode()) > BYTE_LIMIT:
        raise ValueError("The tool expression is too large.")
    try:
        return ast.parse(source.strip(), mode="eval")
    except (SyntaxError, RecursionError, ValueError):
        raise ValueError("Write a single expression using the workspace tool syntax.") from None


def compile_expression(source, *, strict=True):
    return validate_expression(parse_expression(source), strict=strict)


def validate_expression(tree, *, strict=True):
    nodes = list(ast.walk(tree))
    if len(nodes) > NODE_LIMIT or any(type(node) not in NODES for node in nodes):
        raise ValueError("The tool contains unsupported or too many operations.")
    functions = {id(node.func) for node in nodes if isinstance(node, ast.Call)}
    for node in nodes:
        if strict and isinstance(node, ast.Constant):
            if type(node.value) not in (str, int, float, bool, type(None)):
                raise ValueError("Use JSON-compatible literals.")
            bounded(node.value)
        if isinstance(node, ast.Call) and not (isinstance(node.func, ast.Name) and node.func.id in FUNCTIONS):
            raise ValueError("Use one of the listed workspace tool functions.")
        if isinstance(node, ast.Name) and id(node) not in functions and node.id != "data":
            raise ValueError("Use data to access the tool input.")
    return tree.body


def plan(name, source, snapshot, records):
    """Resolve a top-level pipe once, using only published heads in the decision snapshot."""
    tree = parse_expression(source)
    root = tree.body
    if not (isinstance(root, ast.Call) and isinstance(root.func, ast.Name) and root.func.id == "pipe"):
        validate_expression(tree)
        return {}
    if root.keywords or not 2 <= len(root.args) <= STEP_LIMIT:
        raise ValueError("A pipe takes two to four quoted tool names.")
    components, steps = [], []
    for arg in root.args:
        if not isinstance(arg, ast.Constant) or type(arg.value) is not str or arg.value == name:
            raise ValueError("Use quoted names of other tools in a pipe.")
        ref = snapshot.get(arg.value)
        program = records.get(ref)
        if not program or program["file"] != arg.value or not program.get("tool") or program.get("draft"):
            raise ValueError("A pipe component is unavailable.")
        components.append(ref)
        steps.extend(program.get("steps", [ref]))
        if len(steps) > STEP_LIMIT:
            raise ValueError("A pipe may contain at most four expression steps, including nested pipes.")
    return {"components": components, "steps": steps}


def check_number(value):
    if type(value) is int and value.bit_length() > 128 or type(value) is float and not math.isfinite(value):
        raise ValueError("The tool produced an out-of-range number.")


def check_value(value, depth=0):
    if depth > DEPTH_LIMIT:
        raise ValueError("Tool data is nested too deeply.")
    check_number(value)
    if isinstance(value, str):
        value.encode("utf-8")
    elif isinstance(value, list):
        for item in value:
            check_value(item, depth + 1)
    elif isinstance(value, dict):
        for key, item in value.items():
            if not isinstance(key, str):
                raise ValueError("JSON object keys must be strings.")
            check_value(key, depth + 1)
            check_value(item, depth + 1)


def bounded(value, *, strict=True):
    if type(value) is slice:
        return value
    if strict:
        check_value(value)
    else:
        # Original single expressions allow numeric dictionary keys and deeper JSON.
        check_number(value)
    if len(json.dumps(value, ensure_ascii=True, allow_nan=False)) > BYTE_LIMIT:
        raise ValueError("The tool produced too much data.")
    return value


def evaluate(node, data, *, strict=True):
    def value(child):
        return bounded(evaluate(child, data, strict=strict), strict=strict)

    match node:
        case ast.Constant(value=literal):
            return literal
        case ast.Name(id="data"):
            return data
        case ast.List(elts=items):
            return [value(item) for item in items]
        case ast.Dict(keys=keys, values=values):
            return {value(key): value(item) for key, item in zip(keys, values)}
        case ast.Subscript(value=base, slice=index):
            return value(base)[value(index)]
        case ast.Slice(lower=start, upper=end, step=step):
            return slice(*(value(part) if part is not None else None for part in (start, end, step)))
        case ast.BinOp(left=left, op=op, right=right):
            a, b = value(left), value(right)
            if isinstance(op, ast.Add) and type(a) is type(b) and type(a) in (str, list):
                return a + b
            if type(a) not in (int, float) or type(b) not in (int, float):
                raise ValueError("Use numbers for arithmetic.")
            return BINARY[type(op)](a, b)
        case ast.UnaryOp(op=op, operand=operand):
            return UNARY[type(op)](value(operand))
        case ast.Compare(left=left, ops=ops, comparators=comparators):
            previous = value(left)
            for op, comparator in zip(ops, comparators):
                following = value(comparator)
                if not COMPARE[type(op)](previous, following):
                    return False
                previous = following
            return True
        case ast.IfExp(test=test, body=body, orelse=other):
            return value(body if value(test) else other)
        case ast.Call(func=ast.Name(id=name), args=args):
            return FUNCTIONS[name](*(value(arg) for arg in args))
        case _:
            raise ValueError("Unsupported tool expression.")


def load_data(raw_input, *, strict=True):
    if len(raw_input.encode()) > BYTE_LIMIT:
        raise ValueError("The tool input is too large.")
    try:
        return bounded(json.loads(raw_input), strict=strict)
    except (ValueError, RecursionError):
        raise ValueError("Enter bounded JSON text as tool input.") from None


def run(source, raw_input, *, strict=True):
    expression = compile_expression(source, strict=strict)
    data = load_data(raw_input, strict=strict)
    try:
        return bounded(evaluate(expression, data, strict=strict), strict=strict)
    except (ArithmeticError, TypeError, LookupError, RecursionError):
        raise ValueError("The tool could not use this input. Check the types, keys, and indexes.") from None


def execute(records, revision, raw_input):
    """Only immutable expression revisions receive values, never the workspace or agent."""
    program = records.get(revision)
    if not program or not program.get("tool"):
        raise ValueError("Tool unavailable.")
    steps = program.get("steps", [revision])
    if not 1 <= len(steps) <= STEP_LIMIT:
        raise ValueError("Invalid pipe length.")
    trace = []
    raw = raw_input
    for ref in steps:
        step = records.get(ref)
        if not step or not step.get("tool") or "steps" in step:
            raise ValueError("Tool revision unavailable.")
        try:
            raw = json.dumps(run(step["text"], raw), ensure_ascii=False, allow_nan=False)
        except ValueError as exc:
            if len(steps) == 1:
                raise
            raise ValueError(f"Step {len(trace) + 1} ({step['file']}): {exc}") from None
        trace.append({"file": step["file"], "revision": ref})
    return raw, trace
