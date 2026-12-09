"""Evaluate workspace expressions with explicitly supported data operations."""

import ast
import json
import math
import operator

BYTE_LIMIT = 8192
NODE_LIMIT = 96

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


def compile_expression(source):
    if len(source.encode()) > BYTE_LIMIT:
        raise ValueError("The tool expression is too large.")
    try:
        tree = ast.parse(source.strip(), mode="eval")
    except (SyntaxError, RecursionError, ValueError):
        raise ValueError("Write a single expression using the workspace tool syntax.") from None
    nodes = list(ast.walk(tree))
    if len(nodes) > NODE_LIMIT or any(type(node) not in NODES for node in nodes):
        raise ValueError("The tool contains unsupported or too many operations.")
    functions = {id(node.func) for node in nodes if isinstance(node, ast.Call)}
    for node in nodes:
        if isinstance(node, ast.Call) and not (isinstance(node.func, ast.Name) and node.func.id in FUNCTIONS):
            raise ValueError("Use one of the listed workspace tool functions.")
        if isinstance(node, ast.Name) and id(node) not in functions and node.id != "data":
            raise ValueError("Use data to access the tool input.")
    return tree.body


def bounded(value):
    if type(value) is int and value.bit_length() > 128 or type(value) is float and not math.isfinite(value):
        raise ValueError("The tool produced an out-of-range number.")
    if type(value) is slice:
        return value
    if len(json.dumps(value, ensure_ascii=True, allow_nan=False)) > BYTE_LIMIT:
        raise ValueError("The tool produced too much data.")
    return value


def evaluate(node, data):
    def value(child):
        return bounded(evaluate(child, data))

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


def run(source, raw_input):
    if len(raw_input.encode()) > BYTE_LIMIT:
        raise ValueError("The tool input is too large.")
    expression = compile_expression(source)
    try:
        data = bounded(json.loads(raw_input))
    except (ValueError, RecursionError):
        raise ValueError("Enter bounded JSON text as tool input.") from None
    try:
        return bounded(evaluate(expression, data))
    except (ArithmeticError, TypeError, LookupError, RecursionError):
        raise ValueError("The tool could not use this input. Check the types, keys, and indexes.") from None
