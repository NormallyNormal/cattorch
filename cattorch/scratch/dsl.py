"""Small, typed builder for the subset of Scratch used by cattorch kernels.

The JSON exported by Scratch is deliberately treated as a lowering target,
not as source code.  Kernel implementations can be written with the objects
in this module and rendered as readable pseudocode for review.
"""

from __future__ import annotations

import json
from dataclasses import dataclass
from collections import Counter
from contextlib import contextmanager
from contextvars import ContextVar
from typing import Callable, Iterable, Mapping, Sequence


# Expressions -----------------------------------------------------------------


class Expr:
    pass


@dataclass(frozen=True)
class Literal(Expr):
    value: int | float | str


@dataclass(frozen=True)
class Variable(Expr):
    name: str


@dataclass(frozen=True)
class ListItem(Expr):
    name: str
    index: Expr


@dataclass(frozen=True)
class ListLength(Expr):
    name: str


@dataclass(frozen=True)
class ListIndex(Expr):
    name: str
    value: Expr
    contains: bool = False


@dataclass(frozen=True)
class StringItem(Expr):
    string: Expr
    index: Expr


@dataclass(frozen=True)
class StringLength(Expr):
    string: Expr


@dataclass(frozen=True)
class Join(Expr):
    left: Expr
    right: Expr


@dataclass(frozen=True)
class Binary(Expr):
    opcode: str
    left: Expr
    right: Expr


@dataclass(frozen=True)
class Not(Expr):
    value: Expr


@dataclass(frozen=True)
class MathOp(Expr):
    operator: str
    value: Expr


@dataclass(frozen=True)
class Round(Expr):
    value: Expr


@dataclass(frozen=True)
class Random(Expr):
    low: Expr
    high: Expr


@dataclass(frozen=True)
class Answer(Expr):
    """The text typed into the last ``ask and wait``."""


@dataclass(frozen=True)
class CostumeNumber(Expr):
    """The current costume's one-based index.

    This reporter is useful for the case-sensitive costume-name lookup quirk
    in vanilla Scratch.  Ordinary Scratch string comparisons remain
    case-insensitive.
    """


@dataclass(frozen=True)
class Argument(Expr):
    """The value a procedure was called with for its argument ``name``."""

    name: str


@dataclass(frozen=True)
class Timer(Expr):
    """Seconds since the timer was last reset."""


@dataclass(frozen=True)
class DaysSince2000(Expr):
    """Days since 2000-01-01, with sub-millisecond resolution."""


def argument(name: str) -> Argument:
    return Argument(name)


def argument_id(name: str) -> str:
    """The ID that a procedure's prototype and calls give argument ``name``."""
    return f"cattorch_argument_{name}"


def value(expr: Expr | int | float | str) -> Expr:
    return expr if isinstance(expr, Expr) else Literal(expr)


def var(name: str) -> Variable:
    return Variable(name)


def item(name: str, index: Expr | int | float) -> ListItem:
    return ListItem(name, value(index))


def length(name: str) -> ListLength:
    return ListLength(name)


def contains(name: str, expr) -> ListIndex:
    return ListIndex(name, value(expr), contains=True)


def index_of(name: str, expr) -> ListIndex:
    return ListIndex(name, value(expr))


def letter(expr, index) -> StringItem:
    return StringItem(value(expr), value(index))


def string_length(expr) -> StringLength:
    return StringLength(value(expr))


def _binary(opcode: str, left, right) -> Binary:
    return Binary(opcode, value(left), value(right))


def add(left, right) -> Binary:
    return _binary("operator_add", left, right)


def sub(left, right) -> Binary:
    return _binary("operator_subtract", left, right)


def mul(left, right) -> Binary:
    return _binary("operator_multiply", left, right)


def div(left, right) -> Binary:
    return _binary("operator_divide", left, right)


def mod(left, right) -> Binary:
    return _binary("operator_mod", left, right)


def eq(left, right) -> Binary:
    return _binary("operator_equals", left, right)


def lt(left, right) -> Binary:
    return _binary("operator_lt", left, right)


def gt(left, right) -> Binary:
    return _binary("operator_gt", left, right)


def not_(expr) -> Not:
    return Not(value(expr))


# Statements ------------------------------------------------------------------


class Statement:
    pass


_UNROLL_FACTOR_LIMIT: ContextVar[int] = ContextVar(
    "cattorch_unroll_factor_limit", default=8,
)


@dataclass(frozen=True)
class SetVariable(Statement):
    name: str
    value: Expr


@dataclass(frozen=True)
class ChangeVariable(Statement):
    name: str
    value: Expr


@dataclass(frozen=True)
class ClearList(Statement):
    name: str


@dataclass(frozen=True)
class AppendList(Statement):
    name: str
    value: Expr


@dataclass(frozen=True)
class ReplaceListItem(Statement):
    name: str
    index: Expr
    value: Expr


@dataclass(frozen=True)
class DeleteListItem(Statement):
    name: str
    index: Expr


@dataclass(frozen=True)
class Repeat(Statement):
    times: Expr
    body: tuple[Statement, ...]


@dataclass(frozen=True)
class StaticUnrolledRepeat(Statement):
    """A compile-time loop whose unroll factor is selected during lowering."""

    count: int
    step: tuple[Statement, ...]
    max_factor: int = 4
    final_step: tuple[Statement, ...] | None = None
    priority: int = 1


@dataclass(frozen=True)
class RepeatUntil(Statement):
    condition: Expr
    body: tuple[Statement, ...]


@dataclass(frozen=True)
class ForEach(Statement):
    """Scratch's supported, but palette-hidden, one-based index loop."""

    variable: str
    times: Expr
    body: tuple[Statement, ...]


@dataclass(frozen=True)
class If(Statement):
    condition: Expr
    body: tuple[Statement, ...]


@dataclass(frozen=True)
class IfElse(Statement):
    condition: Expr
    then_body: tuple[Statement, ...]
    else_body: tuple[Statement, ...]


@dataclass(frozen=True)
class ProcedureCall(Statement):
    name: str
    # (argument name, value) pairs, in the order of the procedure's prototype.
    arguments: tuple[tuple[str, Expr], ...] = ()


@dataclass(frozen=True)
class SwitchCostume(Statement):
    value: Expr


@dataclass(frozen=True)
class BroadcastAndWait(Statement):
    message: str


@dataclass(frozen=True)
class ResetTimer(Statement):
    pass


@dataclass(frozen=True)
class Ask(Statement):
    question: Expr


@dataclass(frozen=True)
class Say(Statement):
    message: Expr


def set_var(name: str, expr) -> SetVariable:
    return SetVariable(name, value(expr))


def change_var(name: str, expr) -> ChangeVariable:
    return ChangeVariable(name, value(expr))


def clear(name: str) -> ClearList:
    return ClearList(name)


def append(name: str, expr) -> AppendList:
    return AppendList(name, value(expr))


def replace(name: str, index, expr) -> ReplaceListItem:
    return ReplaceListItem(name, value(index), value(expr))


def delete(name: str, index) -> DeleteListItem:
    return DeleteListItem(name, value(index))


def repeat(times, body: Iterable[Statement]) -> Repeat:
    return Repeat(value(times), tuple(body))


def static_unrolled_repeat(
    count: int,
    step: Iterable[Statement],
    *,
    max_factor: int = 4,
    final_step: Iterable[Statement] | None = None,
    priority: int = 1,
) -> StaticUnrolledRepeat:
    if count < 1:
        raise ValueError("static unrolled repeat count must be positive")
    if max_factor < 1:
        raise ValueError("static unroll factor must be positive")
    return StaticUnrolledRepeat(
        count,
        tuple(step),
        max_factor,
        None if final_step is None else tuple(final_step),
        priority,
    )


def current_unroll_limit() -> int:
    """Return the active symbolic loop unroll cap from ``unroll_factor_limit``."""
    return _UNROLL_FACTOR_LIMIT.get()


@contextmanager
def unroll_factor_limit(factor: int):
    """Temporarily cap all symbolic DSL loops compiled in this context."""
    if factor not in {1, 2, 4, 8}:
        raise ValueError("unroll factor limit must be 1, 2, 4, or 8")
    token = _UNROLL_FACTOR_LIMIT.set(factor)
    try:
        yield
    finally:
        _UNROLL_FACTOR_LIMIT.reset(token)


def repeat_until(condition, body: Iterable[Statement]) -> RepeatUntil:
    return RepeatUntil(value(condition), tuple(body))


def for_each(variable: str, times, body: Iterable[Statement]) -> ForEach:
    return ForEach(variable, value(times), tuple(body))


def copy_list(
    source: str, target: str, index: str, *, clear_first: bool = True,
) -> tuple[Statement, ...]:
    """Statements that copy list ``source`` to ``target``, item by item.

    ``index`` names the loop variable, which the program must declare. With
    ``clear_first=False`` the items are appended to what ``target`` holds.
    """
    loop = for_each(index, length(source), (append(target, item(source, var(index))),))
    return (clear(target), loop) if clear_first else (loop,)


def if_(condition, body: Iterable[Statement]) -> If:
    return If(value(condition), tuple(body))


def if_else(condition, then_body: Iterable[Statement], else_body: Iterable[Statement]) -> IfElse:
    return IfElse(value(condition), tuple(then_body), tuple(else_body))


def call(name: str, **arguments) -> ProcedureCall:
    return ProcedureCall(
        name, tuple((key, value(expr)) for key, expr in arguments.items()),
    )


def switch_costume(expr) -> SwitchCostume:
    return SwitchCostume(value(expr))


def broadcast_and_wait(message: str) -> BroadcastAndWait:
    if not isinstance(message, str) or not message:
        raise ValueError("broadcast message must be a non-empty string")
    return BroadcastAndWait(message)


def reset_timer() -> ResetTimer:
    return ResetTimer()


def timer() -> Timer:
    return Timer()


def days_since_2000() -> DaysSince2000:
    return DaysSince2000()


def ask(question) -> Ask:
    """Show ``question`` and wait for the user to type an answer."""
    return Ask(value(question))


def answer() -> Answer:
    return Answer()


def say(message) -> Say:
    return Say(value(message))


def costume_number() -> CostumeNumber:
    return CostumeNumber()


def mathop(operator: str, expr) -> MathOp:
    return MathOp(operator, value(expr))


def round_(expr) -> Round:
    return Round(value(expr))


def random(low, high) -> Random:
    return Random(value(low), value(high))


def join(left, right) -> Join:
    return Join(value(left), value(right))


# Program lowering -------------------------------------------------------------


_BINARY_INPUTS = {
    "operator_add": ("NUM1", "NUM2"),
    "operator_subtract": ("NUM1", "NUM2"),
    "operator_multiply": ("NUM1", "NUM2"),
    "operator_divide": ("NUM1", "NUM2"),
    "operator_mod": ("NUM1", "NUM2"),
    "operator_equals": ("OPERAND1", "OPERAND2"),
    "operator_lt": ("OPERAND1", "OPERAND2"),
    "operator_gt": ("OPERAND1", "OPERAND2"),
}


class Program:
    """A single top-level Scratch stack with declared variables and lists."""

    def __init__(
        self,
        name: str,
        *,
        variables: Iterable[str] = (),
        lists: Iterable[str] = (),
        list_values: Mapping[str, Sequence[int | float | str]] | None = None,
        variable_values: Mapping[str, int | float | str] | None = None,
        body: Iterable[Statement] = (),
        optimize_loops: bool = True,
        when_flag_clicked: bool = False,
    ):
        self.name = name
        # Start the stack with a green-flag hat instead of leaving it loose.
        self.when_flag_clicked = when_flag_clicked
        self.variables = tuple(variables)
        self.lists = tuple(lists)
        self.list_values = {
            name: list(items) for name, items in (list_values or {}).items()
        }
        self.variable_values = dict(variable_values or {})
        unknown_variables = self.variable_values.keys() - set(self.variables)
        if unknown_variables:
            names = ", ".join(sorted(unknown_variables))
            raise ValueError(f"initial values provided for undeclared variables: {names}")
        unknown_lists = self.list_values.keys() - set(self.lists)
        if unknown_lists:
            names = ", ".join(sorted(unknown_lists))
            raise ValueError(f"initial values provided for undeclared lists: {names}")
        self.body = tuple(body)
        self.optimize_loops = optimize_loops

    def compile(self) -> dict:
        lowerer = _Lowerer(self)
        return lowerer.compile()

    def pseudocode(self) -> str:
        lines: list[str] = []
        _render_statements(self.body, lines, 0)
        return "\n".join(lines)

    def opcode_counts(self) -> dict[str, int]:
        """Return static opcode counts for the lowered program."""
        blocks = self.compile()["blocks"]
        return dict(Counter(block["opcode"] for block in blocks.values()))


class _Lowerer:
    def __init__(self, program: Program):
        self.program = program
        self.blocks: dict[str, dict] = {}
        self.counter = 0
        self.var_ids = {name: f"cattorch_dsl_var_{name}" for name in program.variables}
        self.list_ids = {name: f"cattorch_dsl_list_{name}" for name in program.lists}
        self.broadcast_ids: dict[str, str] = {}

    def _id(self) -> str:
        self.counter += 1
        return f"cattorch_dsl_block_{self.counter}"

    def compile(self) -> dict:
        if not self.program.body:
            raise ValueError("Scratch DSL programs must contain at least one statement")
        statements = self.program.body
        statements = _resolve_static_unrolling(
            statements, _UNROLL_FACTOR_LIMIT.get(),
        )
        if self.program.optimize_loops:
            statements = _optimize_index_loops(statements)
        root, _ = self._statements(statements, None)
        if self.program.when_flag_clicked:
            hat = self._id()
            self.blocks[hat] = {**self._base("event_whenflagclicked", None), "next": root}
            self.blocks[root]["parent"] = hat
            root = hat
        self.blocks[root]["topLevel"] = True
        self.blocks[root]["x"] = 0
        self.blocks[root]["y"] = 0
        return {
            "isStage": False,
            "name": self.program.name,
            "variables": {
                sid: [name, self.program.variable_values.get(name, 0)]
                for name, sid in self.var_ids.items()
            },
            "lists": {
                sid: [name, self.program.list_values.get(name, [])]
                for name, sid in self.list_ids.items()
            },
            "broadcasts": {
                identifier: message
                for message, identifier in self.broadcast_ids.items()
            },
            "blocks": self.blocks,
        }

    def _statements(self, statements: tuple[Statement, ...], parent: str | None):
        first = previous = None
        for statement in statements:
            block_id = self._statement(statement, parent if previous is None else previous)
            if previous is not None:
                self.blocks[previous]["next"] = block_id
            else:
                first = block_id
            previous = block_id
        return first, previous

    def _base(self, opcode: str, parent: str | None) -> dict:
        return {
            "opcode": opcode,
            "next": None,
            "parent": parent,
            "inputs": {},
            "fields": {},
            "shadow": False,
            "topLevel": False,
        }

    def _statement(self, statement: Statement, parent: str | None) -> str:
        block_id = self._id()

        if isinstance(statement, SetVariable):
            block = self._base("data_setvariableto", parent)
            block["fields"]["VARIABLE"] = [statement.name, self.var_ids[statement.name]]
            self.blocks[block_id] = block
            block["inputs"]["VALUE"] = self._expr(statement.value, block_id)
        elif isinstance(statement, ChangeVariable):
            block = self._base("data_changevariableby", parent)
            block["fields"]["VARIABLE"] = [statement.name, self.var_ids[statement.name]]
            self.blocks[block_id] = block
            block["inputs"]["VALUE"] = self._expr(statement.value, block_id)
        elif isinstance(statement, ClearList):
            block = self._base("data_deletealloflist", parent)
            block["fields"]["LIST"] = [statement.name, self.list_ids[statement.name]]
            self.blocks[block_id] = block
        elif isinstance(statement, AppendList):
            block = self._base("data_addtolist", parent)
            block["fields"]["LIST"] = [statement.name, self.list_ids[statement.name]]
            self.blocks[block_id] = block
            block["inputs"]["ITEM"] = self._expr(statement.value, block_id)
        elif isinstance(statement, ReplaceListItem):
            block = self._base("data_replaceitemoflist", parent)
            block["fields"]["LIST"] = [statement.name, self.list_ids[statement.name]]
            self.blocks[block_id] = block
            block["inputs"]["INDEX"] = self._expr(statement.index, block_id)
            block["inputs"]["ITEM"] = self._expr(statement.value, block_id)
        elif isinstance(statement, DeleteListItem):
            block = self._base("data_deleteoflist", parent)
            block["fields"]["LIST"] = [statement.name, self.list_ids[statement.name]]
            self.blocks[block_id] = block
            block["inputs"]["INDEX"] = self._expr(statement.index, block_id)
        elif isinstance(statement, Repeat):
            block = self._base("control_repeat", parent)
            self.blocks[block_id] = block
            block["inputs"]["TIMES"] = self._expr(statement.times, block_id)
            substack, _ = self._statements(statement.body, block_id)
            block["inputs"]["SUBSTACK"] = [2, substack]
        elif isinstance(statement, RepeatUntil):
            block = self._base("control_repeat_until", parent)
            self.blocks[block_id] = block
            block["inputs"]["CONDITION"] = self._expr(statement.condition, block_id)
            substack, _ = self._statements(statement.body, block_id)
            block["inputs"]["SUBSTACK"] = [2, substack]
        elif isinstance(statement, ForEach):
            block = self._base("control_for_each", parent)
            self.blocks[block_id] = block
            block["fields"]["VARIABLE"] = [
                statement.variable,
                self.var_ids[statement.variable],
            ]
            block["inputs"]["VALUE"] = self._expr(statement.times, block_id)
            substack, _ = self._statements(statement.body, block_id)
            block["inputs"]["SUBSTACK"] = [2, substack]
        elif isinstance(statement, If):
            block = self._base("control_if", parent)
            self.blocks[block_id] = block
            block["inputs"]["CONDITION"] = self._expr(statement.condition, block_id)
            substack, _ = self._statements(statement.body, block_id)
            block["inputs"]["SUBSTACK"] = [2, substack]
        elif isinstance(statement, IfElse):
            block = self._base("control_if_else", parent)
            self.blocks[block_id] = block
            block["inputs"]["CONDITION"] = self._expr(statement.condition, block_id)
            then_stack, _ = self._statements(statement.then_body, block_id)
            else_stack, _ = self._statements(statement.else_body, block_id)
            block["inputs"]["SUBSTACK"] = [2, then_stack]
            block["inputs"]["SUBSTACK2"] = [2, else_stack]
        elif isinstance(statement, ProcedureCall):
            block = self._base("procedures_call", parent)
            block["mutation"] = {
                "tagName": "mutation", "children": [],
                "proccode": statement.name,
                "argumentids": json.dumps(
                    [argument_id(name) for name, _ in statement.arguments],
                    separators=(",", ":"),
                ),
            }
            self.blocks[block_id] = block
            for name, expr in statement.arguments:
                block["inputs"][argument_id(name)] = self._expr(expr, block_id, text=True)
        elif isinstance(statement, BroadcastAndWait):
            broadcast_id = self.broadcast_ids.setdefault(
                statement.message,
                f"cattorch_dsl_broadcast_{len(self.broadcast_ids) + 1}",
            )
            block = self._base("event_broadcastandwait", parent)
            block["inputs"]["BROADCAST_INPUT"] = [
                1, [11, statement.message, broadcast_id],
            ]
            self.blocks[block_id] = block
        elif isinstance(statement, ResetTimer):
            self.blocks[block_id] = self._base("sensing_resettimer", parent)
        elif isinstance(statement, Ask):
            block = self._base("sensing_askandwait", parent)
            self.blocks[block_id] = block
            block["inputs"]["QUESTION"] = self._expr(statement.question, block_id, text=True)
        elif isinstance(statement, Say):
            block = self._base("looks_say", parent)
            self.blocks[block_id] = block
            block["inputs"]["MESSAGE"] = self._expr(statement.message, block_id, text=True)
        elif isinstance(statement, SwitchCostume):
            block = self._base("looks_switchcostumeto", parent)
            self.blocks[block_id] = block
            # Scratch's costume input is a dynamic menu, not a plain string
            # or number socket. The VM will execute a generic primitive shadow
            # here, but scratch-blocks expects an actual ``looks_costume``
            # shadow while constructing the editor workspace. Without it the
            # costume menu dereferences an absent shadow block and the toolbox
            # disappears when the sprite is selected.
            shadow_id = self._id()
            default_costume = (
                str(statement.value.value)
                if isinstance(statement.value, Literal)
                else "!"
            )
            self.blocks[shadow_id] = {
                **self._base("looks_costume", block_id),
                "fields": {"COSTUME": [default_costume, None]},
                "shadow": True,
            }
            if isinstance(statement.value, Literal):
                block["inputs"]["COSTUME"] = [1, shadow_id]
            else:
                value_input = self._expr(statement.value, block_id)
                block["inputs"]["COSTUME"] = [
                    3,
                    value_input[1],
                    shadow_id,
                ]
        else:
            raise TypeError(f"unsupported Scratch DSL statement: {type(statement).__name__}")

        return block_id

    def _expr(self, expr: Expr, parent: str, *, text: bool = False) -> list:
        if isinstance(expr, Literal):
            type_code = 10 if isinstance(expr.value, str) or text else 4
            return [1, [type_code, expr.value]]
        if isinstance(expr, Variable):
            return [3, [12, expr.name, self.var_ids[expr.name]], [10, ""]]

        block_id = self._id()
        if isinstance(expr, ListItem):
            block = self._base("data_itemoflist", parent)
            block["fields"]["LIST"] = [expr.name, self.list_ids[expr.name]]
            self.blocks[block_id] = block
            block["inputs"]["INDEX"] = self._expr(expr.index, block_id)
        elif isinstance(expr, ListLength):
            block = self._base("data_lengthoflist", parent)
            block["fields"]["LIST"] = [expr.name, self.list_ids[expr.name]]
            self.blocks[block_id] = block
        elif isinstance(expr, ListIndex):
            block = self._base("data_listcontainsitem" if expr.contains else "data_itemnumoflist", parent)
            block["fields"]["LIST"] = [expr.name, self.list_ids[expr.name]]
            self.blocks[block_id] = block
            block["inputs"]["ITEM"] = self._expr(expr.value, block_id)
        elif isinstance(expr, StringItem):
            block = self._base("operator_letter_of", parent)
            self.blocks[block_id] = block
            block["inputs"]["STRING"] = self._expr(expr.string, block_id)
            block["inputs"]["LETTER"] = self._expr(expr.index, block_id)
        elif isinstance(expr, StringLength):
            block = self._base("operator_length", parent)
            self.blocks[block_id] = block
            block["inputs"]["STRING"] = self._expr(expr.string, block_id)
        elif isinstance(expr, Join):
            block = self._base("operator_join", parent)
            self.blocks[block_id] = block
            block["inputs"]["STRING1"] = self._expr(expr.left, block_id)
            block["inputs"]["STRING2"] = self._expr(expr.right, block_id)
        elif isinstance(expr, Binary):
            block = self._base(expr.opcode, parent)
            self.blocks[block_id] = block
            left_name, right_name = _BINARY_INPUTS[expr.opcode]
            block["inputs"][left_name] = self._expr(expr.left, block_id)
            block["inputs"][right_name] = self._expr(expr.right, block_id)
        elif isinstance(expr, Not):
            block = self._base("operator_not", parent)
            self.blocks[block_id] = block
            block["inputs"]["OPERAND"] = self._expr(expr.value, block_id)
        elif isinstance(expr, MathOp):
            block = self._base("operator_mathop", parent)
            block["fields"]["OPERATOR"] = [expr.operator, None]
            self.blocks[block_id] = block
            block["inputs"]["NUM"] = self._expr(expr.value, block_id)
        elif isinstance(expr, Round):
            block = self._base("operator_round", parent)
            self.blocks[block_id] = block
            block["inputs"]["NUM"] = self._expr(expr.value, block_id)
        elif isinstance(expr, Random):
            block = self._base("operator_random", parent)
            self.blocks[block_id] = block
            block["inputs"]["FROM"] = self._expr(expr.low, block_id)
            block["inputs"]["TO"] = self._expr(expr.high, block_id)
        elif isinstance(expr, Answer):
            self.blocks[block_id] = self._base("sensing_answer", parent)
        elif isinstance(expr, Timer):
            self.blocks[block_id] = self._base("sensing_timer", parent)
        elif isinstance(expr, DaysSince2000):
            self.blocks[block_id] = self._base("sensing_dayssince2000", parent)
        elif isinstance(expr, Argument):
            block = self._base("argument_reporter_string_number", parent)
            block["fields"]["VALUE"] = [expr.name, None]
            self.blocks[block_id] = block
        elif isinstance(expr, CostumeNumber):
            block = self._base("looks_costumenumbername", parent)
            block["fields"]["NUMBER_NAME"] = ["number", None]
            self.blocks[block_id] = block
        else:
            raise TypeError(f"unsupported Scratch DSL expression: {type(expr).__name__}")
        # Reporter blocks never participate in command chains.
        self.blocks[block_id]["next"] = None
        return [3, block_id, [4, 0]]


def _expand_static_unrolled_repeat(
    statement: StaticUnrolledRepeat,
    factor_limit: int,
) -> tuple[Statement, ...]:
    factor = min(statement.max_factor, factor_limit, statement.count)
    # Factors are deliberately powers of two; choose the largest supported
    # value at or below both caps.
    factor = max(candidate for candidate in (1, 2, 4, 8) if candidate <= factor)
    count = statement.count
    step = statement.step
    final = statement.final_step
    result: list[Statement] = []
    if final is None:
        chunks, remainder = divmod(count, factor)
        if chunks:
            result.append(Repeat(Literal(chunks), step * factor))
        result.extend(step * remainder)
        return tuple(result)

    # The final iteration may omit index mutations that are dead after the
    # loop. Keep it outside the repeated chunks for exact prior semantics.
    advancing = count - 1
    chunks, remainder = divmod(advancing, factor)
    if chunks:
        result.append(Repeat(Literal(chunks), step * factor))
    result.extend(step * remainder)
    result.extend(final)
    return tuple(result)


def _resolve_static_unrolling(
    statements: tuple[Statement, ...],
    factor_limit: int,
) -> tuple[Statement, ...]:
    resolved: list[Statement] = []
    for statement in statements:
        if isinstance(statement, StaticUnrolledRepeat):
            expanded = _expand_static_unrolled_repeat(statement, factor_limit)
            resolved.extend(_resolve_static_unrolling(expanded, factor_limit))
        elif isinstance(statement, Repeat):
            resolved.append(Repeat(
                statement.times,
                _resolve_static_unrolling(statement.body, factor_limit),
            ))
        elif isinstance(statement, RepeatUntil):
            resolved.append(RepeatUntil(
                statement.condition,
                _resolve_static_unrolling(statement.body, factor_limit),
            ))
        elif isinstance(statement, ForEach):
            resolved.append(ForEach(
                statement.variable,
                statement.times,
                _resolve_static_unrolling(statement.body, factor_limit),
            ))
        elif isinstance(statement, If):
            resolved.append(If(
                statement.condition,
                _resolve_static_unrolling(statement.body, factor_limit),
            ))
        elif isinstance(statement, IfElse):
            resolved.append(IfElse(
                statement.condition,
                _resolve_static_unrolling(statement.then_body, factor_limit),
                _resolve_static_unrolling(statement.else_body, factor_limit),
            ))
        else:
            resolved.append(statement)
    return tuple(resolved)


def _expr_uses_variable(expr: Expr, name: str) -> bool:
    if isinstance(expr, Variable):
        return expr.name == name
    if isinstance(expr, (Literal, ListLength, CostumeNumber, Answer, Argument, Timer, DaysSince2000)):
        return False
    if isinstance(expr, ListItem):
        return _expr_uses_variable(expr.index, name)
    if isinstance(expr, ListIndex):
        return _expr_uses_variable(expr.value, name)
    if isinstance(expr, StringItem):
        return _expr_uses_variable(expr.string, name) or _expr_uses_variable(
            expr.index, name,
        )
    if isinstance(expr, StringLength):
        return _expr_uses_variable(expr.string, name)
    if isinstance(expr, Join):
        return _expr_uses_variable(expr.left, name) or _expr_uses_variable(
            expr.right, name,
        )
    if isinstance(expr, Binary):
        return _expr_uses_variable(expr.left, name) or _expr_uses_variable(
            expr.right, name,
        )
    if isinstance(expr, Not):
        return _expr_uses_variable(expr.value, name)
    if isinstance(expr, (MathOp, Round)):
        return _expr_uses_variable(expr.value, name)
    if isinstance(expr, Random):
        return _expr_uses_variable(expr.low, name) or _expr_uses_variable(
            expr.high, name,
        )
    raise TypeError(type(expr).__name__)


def _statement_reads_variable(statement: Statement, name: str) -> bool:
    if isinstance(statement, SetVariable):
        return _expr_uses_variable(statement.value, name)
    if isinstance(statement, ChangeVariable):
        return statement.name == name or _expr_uses_variable(statement.value, name)
    if isinstance(statement, (ProcedureCall, BroadcastAndWait, Ask)):
        # The called stack may read any sprite variable.
        return True
    if isinstance(statement, (ClearList, ResetTimer)):
        return False
    if isinstance(statement, SwitchCostume):
        return _expr_uses_variable(statement.value, name)
    if isinstance(statement, Say):
        return _expr_uses_variable(statement.message, name)
    if isinstance(statement, AppendList):
        return _expr_uses_variable(statement.value, name)
    if isinstance(statement, ReplaceListItem):
        return _expr_uses_variable(statement.index, name) or _expr_uses_variable(
            statement.value, name,
        )
    if isinstance(statement, DeleteListItem):
        return _expr_uses_variable(statement.index, name)
    if isinstance(statement, (Repeat, ForEach)):
        if _expr_uses_variable(statement.times, name):
            return True
        if isinstance(statement, ForEach) and statement.variable == name:
            return False  # Each iteration assigns the index before the body.
        return not _variable_dead_after(statement.body, 0, name)
    if isinstance(statement, (RepeatUntil, If)):
        return _expr_uses_variable(statement.condition, name) or not _variable_dead_after(
            statement.body, 0, name,
        )
    if isinstance(statement, IfElse):
        return (
            _expr_uses_variable(statement.condition, name)
            or not _variable_dead_after(statement.then_body, 0, name)
            or not _variable_dead_after(statement.else_body, 0, name)
        )
    raise TypeError(type(statement).__name__)


def _collect_count_inputs(expr: Expr, variables: set[str], lists: set[str]) -> bool:
    """Collect dependencies of a known integer count, rejecting volatile reporters."""
    if isinstance(expr, Literal):
        return isinstance(expr.value, int)
    if isinstance(expr, ListLength):
        lists.add(expr.name)
        return True
    if isinstance(expr, StringLength) and isinstance(expr.string, Variable):
        variables.add(expr.string.name)
        return True
    if isinstance(expr, Binary) and expr.opcode in {
        "operator_add", "operator_subtract", "operator_multiply",
    }:
        return _collect_count_inputs(expr.left, variables, lists) and _collect_count_inputs(
            expr.right, variables, lists,
        )
    return False


def _changes_loop_state(statement: Statement, variables: set[str], lists: set[str]) -> bool:
    """Can the body change the index or any input to the count?"""
    if isinstance(statement, (ProcedureCall, BroadcastAndWait, Ask)):
        return True
    if isinstance(statement, (SetVariable, ChangeVariable)):
        return statement.name in variables
    if isinstance(statement, (ClearList, AppendList, DeleteListItem)):
        return statement.name in lists
    if isinstance(statement, (Repeat, ForEach, If, RepeatUntil)):
        return (
            isinstance(statement, ForEach) and statement.variable in variables
        ) or any(_changes_loop_state(item, variables, lists) for item in statement.body)
    if isinstance(statement, IfElse):
        return any(
            _changes_loop_state(item, variables, lists)
            for item in (*statement.then_body, *statement.else_body)
        )
    return False


def _can_use_for_each(times: Expr, index: str, body: tuple[Statement, ...]) -> bool:
    # repeat rounds its count and captures it once. for each compares against
    # the current count on every iteration.
    variables: set[str] = set()
    lists: set[str] = set()
    if not _collect_count_inputs(times, variables, lists) or index in variables:
        return False
    variables.add(index)
    return not any(_changes_loop_state(item, variables, lists) for item in body)


def _variable_dead_after(
    statements: tuple[Statement, ...], start: int, name: str,
    dead_at_end: Callable[[str], bool] | None = None,
) -> bool:
    for statement in statements[start:]:
        if isinstance(statement, SetVariable) and statement.name == name:
            return not _expr_uses_variable(statement.value, name)
        if _statement_reads_variable(statement, name):
            return False
    return dead_at_end is None or dead_at_end(name)


def _optimize_nested(
    statement: Statement, dead_after: Callable[[str], bool],
) -> Statement:
    if isinstance(statement, (Repeat, RepeatUntil, ForEach)):
        # The last index can escape into the loop test, the next iteration,
        # or the statements after the enclosing loop.
        def dead_at_end(name: str) -> bool:
            if isinstance(statement, RepeatUntil) and _expr_uses_variable(statement.condition, name):
                return False
            if isinstance(statement, ForEach) and _expr_uses_variable(statement.times, name):
                return False
            return _variable_dead_after(statement.body, 0, name) and dead_after(name)

        body = _optimize_index_loops(statement.body, dead_at_end)
        if isinstance(statement, Repeat):
            return Repeat(statement.times, body)
        if isinstance(statement, RepeatUntil):
            return RepeatUntil(statement.condition, body)
        return ForEach(statement.variable, statement.times, body)
    if isinstance(statement, If):
        return If(statement.condition, _optimize_index_loops(statement.body, dead_after))
    if isinstance(statement, IfElse):
        return IfElse(
            statement.condition,
            _optimize_index_loops(statement.then_body, dead_after),
            _optimize_index_loops(statement.else_body, dead_after),
        )
    return statement


def _optimize_index_loops(
    statements: tuple[Statement, ...],
    dead_at_end: Callable[[str], bool] | None = None,
) -> tuple[Statement, ...]:
    """Use Scratch's official one-based loop when it removes index mutation."""
    def nested(index: int, statement: Statement) -> Statement:
        return _optimize_nested(
            statement, lambda name: _variable_dead_after(statements, index + 1, name, dead_at_end),
        )

    result: list[Statement] = []
    index = 0
    while index < len(statements):
        initial = statements[index]
        loop = statements[index + 1] if index + 1 < len(statements) else None
        if isinstance(initial, SetVariable) and isinstance(loop, Repeat) and loop.body:
            increment = ChangeVariable(initial.name, Literal(1))
            pre = initial.value == Literal(0) and loop.body[0] == increment
            post = initial.value == Literal(1) and loop.body[-1] == increment
            if pre or post:
                body = loop.body[1:] if pre else loop.body[:-1]
                if _can_use_for_each(loop.times, initial.name, body) and (
                    # A postincrement ends one past the final index. An empty
                    # for each doesn't initialize the variable at all.
                    (pre and isinstance(loop.times, Literal) and int(loop.times.value) > 0)
                    or _variable_dead_after(statements, index + 2, initial.name, dead_at_end)
                ):
                    result.append(nested(index + 1, ForEach(initial.name, loop.times, body)))
                    index += 2
                    continue
        result.append(nested(index, initial))
        index += 1
    return tuple(result)


def _render_expr(expr: Expr) -> str:
    if isinstance(expr, Literal):
        return repr(expr.value)
    if isinstance(expr, Variable):
        return expr.name
    if isinstance(expr, ListItem):
        return f"{expr.name}[{_render_expr(expr.index)}]"
    if isinstance(expr, ListLength):
        return f"length({expr.name})"
    if isinstance(expr, ListIndex):
        op = "contains" if expr.contains else "index_of"
        return f"{op}({_render_expr(expr.value)}, {expr.name})"
    if isinstance(expr, StringItem):
        return f"letter({_render_expr(expr.index)}, {_render_expr(expr.string)})"
    if isinstance(expr, StringLength):
        return f"length({_render_expr(expr.string)})"
    if isinstance(expr, Join):
        return f"join({_render_expr(expr.left)}, {_render_expr(expr.right)})"
    if isinstance(expr, Binary):
        symbol = {
            "operator_add": "+", "operator_subtract": "-",
            "operator_multiply": "*", "operator_divide": "/",
            "operator_mod": "%",
            "operator_equals": "==", "operator_lt": "<", "operator_gt": ">",
        }[expr.opcode]
        return f"({_render_expr(expr.left)} {symbol} {_render_expr(expr.right)})"
    if isinstance(expr, Not):
        return f"not({_render_expr(expr.value)})"
    if isinstance(expr, MathOp):
        return f"{expr.operator}({_render_expr(expr.value)})"
    if isinstance(expr, Round):
        return f"round({_render_expr(expr.value)})"
    if isinstance(expr, Random):
        return f"random({_render_expr(expr.low)}, {_render_expr(expr.high)})"
    if isinstance(expr, Argument):
        return f"argument({expr.name!r})"
    if isinstance(expr, CostumeNumber):
        return "costume_number()"
    if isinstance(expr, Answer):
        return "answer()"
    if isinstance(expr, Timer):
        return "timer()"
    if isinstance(expr, DaysSince2000):
        return "days_since_2000()"
    raise TypeError(type(expr).__name__)


def _render_statements(statements: Iterable[Statement], lines: list[str], depth: int) -> None:
    indent = "  " * depth
    for statement in statements:
        if isinstance(statement, StaticUnrolledRepeat):
            lines.append(
                f"{indent}repeat {statement.count} "
                f"[unroll <= {statement.max_factor}]:"
            )
            _render_statements(statement.step, lines, depth + 1)
        elif isinstance(statement, SetVariable):
            lines.append(f"{indent}{statement.name} = {_render_expr(statement.value)}")
        elif isinstance(statement, ChangeVariable):
            lines.append(f"{indent}{statement.name} += {_render_expr(statement.value)}")
        elif isinstance(statement, ClearList):
            lines.append(f"{indent}clear {statement.name}")
        elif isinstance(statement, AppendList):
            lines.append(f"{indent}{statement.name}.append({_render_expr(statement.value)})")
        elif isinstance(statement, ReplaceListItem):
            lines.append(
                f"{indent}{statement.name}[{_render_expr(statement.index)}] = "
                f"{_render_expr(statement.value)}"
            )
        elif isinstance(statement, DeleteListItem):
            lines.append(
                f"{indent}delete {statement.name}[{_render_expr(statement.index)}]"
            )
        elif isinstance(statement, Repeat):
            lines.append(f"{indent}repeat {_render_expr(statement.times)}:")
            _render_statements(statement.body, lines, depth + 1)
        elif isinstance(statement, RepeatUntil):
            lines.append(f"{indent}repeat until {_render_expr(statement.condition)}:")
            _render_statements(statement.body, lines, depth + 1)
        elif isinstance(statement, ForEach):
            lines.append(
                f"{indent}for each {statement.variable} in {_render_expr(statement.times)}:"
            )
            _render_statements(statement.body, lines, depth + 1)
        elif isinstance(statement, If):
            lines.append(f"{indent}if {_render_expr(statement.condition)}:")
            _render_statements(statement.body, lines, depth + 1)
        elif isinstance(statement, IfElse):
            lines.append(f"{indent}if {_render_expr(statement.condition)}:")
            _render_statements(statement.then_body, lines, depth + 1)
            lines.append(f"{indent}else:")
            _render_statements(statement.else_body, lines, depth + 1)
        elif isinstance(statement, ProcedureCall):
            arguments = ", ".join(
                f"{name}={_render_expr(expr)}" for name, expr in statement.arguments
            )
            lines.append(f"{indent}call {statement.name}" + (f"({arguments})" if arguments else ""))
        elif isinstance(statement, BroadcastAndWait):
            lines.append(f"{indent}broadcast and wait {statement.message}")
        elif isinstance(statement, SwitchCostume):
            lines.append(f"{indent}switch costume to {_render_expr(statement.value)}")
        elif isinstance(statement, Ask):
            lines.append(f"{indent}ask {_render_expr(statement.question)} and wait")
        elif isinstance(statement, Say):
            lines.append(f"{indent}say {_render_expr(statement.message)}")
        elif isinstance(statement, ResetTimer):
            lines.append(f"{indent}reset timer")
