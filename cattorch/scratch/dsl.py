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
    "operator_or": ("OPERAND1", "OPERAND2"),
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
            if expr.opcode == "operator_or":
                left = self._expr(expr.left, block_id)
                right = self._expr(expr.right, block_id)
                block["inputs"][left_name] = [2, left[1]] if isinstance(left[1], str) else left
                block["inputs"][right_name] = [2, right[1]] if isinstance(right[1], str) else right
            else:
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


def _expr_block_cost(expr: Expr) -> int:
    """Estimate the number of Scratch reporter blocks for ``expr``."""
    if isinstance(expr, (Literal, Variable)):
        return 0
    if isinstance(expr, (ListLength, CostumeNumber, Answer, Argument, Timer, DaysSince2000)):
        return 1
    if isinstance(expr, ListItem):
        return 1 + _expr_block_cost(expr.index)
    if isinstance(expr, ListIndex):
        return 1 + _expr_block_cost(expr.value)
    if isinstance(expr, StringItem):
        return 1 + _expr_block_cost(expr.string) + _expr_block_cost(expr.index)
    if isinstance(expr, StringLength):
        return 1 + _expr_block_cost(expr.string)
    if isinstance(expr, Join):
        return 1 + _expr_block_cost(expr.left) + _expr_block_cost(expr.right)
    if isinstance(expr, Binary):
        return 1 + _expr_block_cost(expr.left) + _expr_block_cost(expr.right)
    if isinstance(expr, Not):
        return 1 + _expr_block_cost(expr.value)
    if isinstance(expr, (MathOp, Round)):
        return 1 + _expr_block_cost(expr.value)
    if isinstance(expr, Random):
        return 1 + _expr_block_cost(expr.low) + _expr_block_cost(expr.high)
    raise TypeError(type(expr).__name__)


def _statements_block_cost(statements: Iterable[Statement]) -> int:
    """Estimate the number of Scratch blocks for ``statements``."""
    total = 0
    for statement in statements:
        if isinstance(statement, StaticUnrolledRepeat):
            total += _statements_block_cost(_expand_static_unrolled_repeat(statement, 1))
        elif isinstance(statement, SetVariable):
            total += 1 + _expr_block_cost(statement.value)
        elif isinstance(statement, ChangeVariable):
            total += 1 + _expr_block_cost(statement.value)
        elif isinstance(statement, (ClearList, ResetTimer)):
            total += 1
        elif isinstance(statement, (AppendList, DeleteListItem)):
            expr = statement.value if isinstance(statement, AppendList) else statement.index
            total += 1 + _expr_block_cost(expr)
        elif isinstance(statement, ReplaceListItem):
            total += 1 + _expr_block_cost(statement.index) + _expr_block_cost(statement.value)
        elif isinstance(statement, (Repeat, ForEach)):
            total += 1 + _expr_block_cost(statement.times) + _statements_block_cost(statement.body)
        elif isinstance(statement, RepeatUntil):
            total += (
                1 + _expr_block_cost(statement.condition) + _statements_block_cost(statement.body)
            )
        elif isinstance(statement, If):
            total += (
                1 + _expr_block_cost(statement.condition) + _statements_block_cost(statement.body)
            )
        elif isinstance(statement, IfElse):
            total += (
                1 + _expr_block_cost(statement.condition)
                + _statements_block_cost(statement.then_body)
                + _statements_block_cost(statement.else_body)
            )
        elif isinstance(statement, ProcedureCall):
            total += 1 + sum(_expr_block_cost(value) for _, value in statement.arguments)
        elif isinstance(statement, SwitchCostume):
            total += 1 + _expr_block_cost(statement.value)
        elif isinstance(statement, Ask):
            total += 1 + _expr_block_cost(statement.question)
        elif isinstance(statement, Say):
            total += 1 + _expr_block_cost(statement.message)
        elif isinstance(statement, BroadcastAndWait):
            total += 1
        else:
            raise TypeError(type(statement).__name__)
    return total


def select_unroll_factors(
    bodies: Iterable[tuple[Statement, ...]],
    *,
    budget_blocks: int,
    factor_limit: int = 8,
) -> tuple[tuple[Statement, ...], ...]:
    """Choose per-node unroll factors for ``StaticUnrolledRepeat`` under a block budget.

    Ranks candidate power-of-two factor upgrades (``1 -> 2 -> 4 -> 8``) by
    ``priority * saved_dispatches / delta_blocks`` so hot inner loops receive
    unrolling budget ahead of cold or large-body loops. Free upgrades
    (``delta_blocks <= 0``) are always applied. Returns the rewritten bodies
    with every ``StaticUnrolledRepeat`` expanded to its chosen factor.
    """
    body_list = tuple(bodies)
    # (node_id, statement) in deterministic traversal order.
    nodes: list[StaticUnrolledRepeat] = []

    def collect(statements: tuple[Statement, ...]) -> None:
        for statement in statements:
            if isinstance(statement, StaticUnrolledRepeat):
                nodes.append(statement)
            elif isinstance(statement, (Repeat, RepeatUntil, ForEach, If)):
                collect(statement.body)
            elif isinstance(statement, IfElse):
                collect(statement.then_body)
                collect(statement.else_body)

    for body in body_list:
        collect(body)

    if not nodes:
        return body_list

    baseline_total = sum(_statements_block_cost(body) for body in body_list)
    extra_budget = max(0, budget_blocks - baseline_total)
    chosen = [1] * len(nodes)
    # Per-node upgrade chains: list of (target_factor, delta_blocks, saved_dispatches).
    upgrades: list[list[tuple[int, int, float]]] = []
    for node_id, node in enumerate(nodes):
        cap = min(node.max_factor, factor_limit, node.count)
        factors = [f for f in (1, 2, 4, 8) if f <= cap]
        if len(factors) <= 1:
            upgrades.append([])
            continue
        chain: list[tuple[int, int, float]] = []
        prev_factor = 1
        prev_cost = _statements_block_cost(_expand_static_unrolled_repeat(node, 1))
        for factor in factors[1:]:
            expanded = _expand_static_unrolled_repeat(node, factor)
            cost = _statements_block_cost(expanded)
            delta = cost - prev_cost
            saved = node.priority * (node.count / prev_factor - node.count / factor)
            chain.append((factor, delta, saved))
            prev_factor = factor
            prev_cost = cost
        upgrades.append(chain)

    # Apply any non-positive-cost upgrades first.
    used_extra = 0
    cursor = [0] * len(nodes)
    for node_id, chain in enumerate(upgrades):
        while cursor[node_id] < len(chain) and chain[cursor[node_id]][1] <= 0:
            factor, delta, _saved = chain[cursor[node_id]]
            chosen[node_id] = factor
            used_extra += delta
            cursor[node_id] += 1

    # Greedily pick the highest benefit/block next step per node.
    while True:
        best_choice: tuple[float, int, int, int, int] | None = None
        for node_id, chain in enumerate(upgrades):
            idx = cursor[node_id]
            if idx >= len(chain):
                continue
            factor, delta, saved = chain[idx]
            if saved <= 0 or used_extra + delta > extra_budget:
                continue
            score = saved / delta
            # Negative node_id breaks ties toward earlier emission order
            # (layer 0 before later layers).
            candidate = (score, -node_id, node_id, factor, delta)
            if best_choice is None or candidate > best_choice:
                best_choice = candidate
        if best_choice is None:
            break
        _score, _tie, node_id, factor, delta = best_choice
        chosen[node_id] = factor
        used_extra += delta
        cursor[node_id] += 1

    next_id = 0

    def rewrite(statements: tuple[Statement, ...]) -> tuple[Statement, ...]:
        nonlocal next_id
        resolved: list[Statement] = []
        for statement in statements:
            if isinstance(statement, StaticUnrolledRepeat):
                factor = chosen[next_id]
                next_id += 1
                expanded = _expand_static_unrolled_repeat(statement, factor)
                # Keep nested unbudgeted StaticUnrolledRepeat at factor 1 so
                # an outer factor never overflows the block budget.
                resolved.extend(_resolve_static_unrolling(expanded, 1))
            elif isinstance(statement, Repeat):
                resolved.append(Repeat(statement.times, rewrite(statement.body)))
            elif isinstance(statement, RepeatUntil):
                resolved.append(RepeatUntil(statement.condition, rewrite(statement.body)))
            elif isinstance(statement, ForEach):
                resolved.append(ForEach(statement.variable, statement.times, rewrite(statement.body)))
            elif isinstance(statement, If):
                resolved.append(If(statement.condition, rewrite(statement.body)))
            elif isinstance(statement, IfElse):
                resolved.append(IfElse(
                    statement.condition,
                    rewrite(statement.then_body),
                    rewrite(statement.else_body),
                ))
            else:
                resolved.append(statement)
        return tuple(resolved)

    return tuple(rewrite(body) for body in body_list)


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


def _shard_offsets(shards: Sequence[tuple[str, int]]) -> tuple[tuple[str, int, int], ...]:
    offset = 0
    result = []
    for name, capacity in shards:
        result.append((name, offset, capacity))
        offset += capacity
    return tuple(result)


def _find_shard(
    shards: Sequence[tuple[str, int, int]], pos0: int,
) -> tuple[str, int, int]:
    for shard in shards:
        if pos0 < shard[1] + shard[2]:
            return shard
    return shards[-1]


def _sum_exprs(opcode: str, exprs: Sequence[Expr]) -> Expr:
    result = exprs[-1]
    for expr in reversed(exprs[:-1]):
        result = Join(expr, result) if opcode == "operator_join" else Binary(opcode, expr, result)
    return result


def _shift_expr(expr: Expr, offset: int) -> Expr:
    if offset == 0:
        return expr
    if isinstance(expr, Literal) and isinstance(expr.value, (int, float)) and not isinstance(expr.value, bool):
        return Literal(expr.value - offset)
    return sub(expr, offset)


def _has_side_effect_call(statements: Sequence[Statement]) -> bool:
    for statement in statements:
        if isinstance(statement, (ProcedureCall, BroadcastAndWait, Ask)):
            return True
        if isinstance(statement, (Repeat, RepeatUntil, ForEach, If)):
            if _has_side_effect_call(statement.body):
                return True
        elif isinstance(statement, IfElse):
            if _has_side_effect_call(statement.then_body) or _has_side_effect_call(statement.else_body):
                return True
    return False


def _mutates_var(statements: Sequence[Statement], name: str) -> bool:
    for statement in statements:
        if isinstance(statement, (SetVariable, ChangeVariable)) and statement.name == name:
            return True
        if isinstance(statement, ForEach) and statement.variable == name:
            return True
        if isinstance(statement, (Repeat, RepeatUntil, ForEach, If)):
            if _mutates_var(statement.body, name):
                return True
        elif isinstance(statement, IfElse):
            if _mutates_var(statement.then_body, name) or _mutates_var(statement.else_body, name):
                return True
    return False


def _collect_var_sharded_lists(
    statements: Sequence[Statement],
    var_name: str,
    shard_map: Mapping[str, tuple[tuple[str, int, int], ...]],
) -> set[str]:
    """Return sharded lists accessed directly via ``Variable(var_name)``."""
    found: set[str] = set()

    def walk_expr(expr: Expr) -> None:
        if isinstance(expr, ListItem):
            if expr.name in shard_map and expr.index == Variable(var_name):
                found.add(expr.name)
            else:
                walk_expr(expr.index)
        elif isinstance(expr, (StringItem, Join, Binary)):
            for attr in ("string", "index", "left", "right"):
                if hasattr(expr, attr):
                    walk_expr(getattr(expr, attr))
        elif isinstance(expr, (ListIndex, StringLength, Not, MathOp, Round)):
            walk_expr(expr.value if hasattr(expr, "value") else expr.string)
        elif isinstance(expr, Random):
            walk_expr(expr.low)
            walk_expr(expr.high)

    def walk_stmts(stmts: Sequence[Statement]) -> None:
        for statement in stmts:
            if isinstance(statement, (SetVariable, ChangeVariable, AppendList)):
                walk_expr(statement.value)
            elif isinstance(statement, ReplaceListItem):
                if statement.name in shard_map and statement.index == Variable(var_name):
                    found.add(statement.name)
                else:
                    walk_expr(statement.index)
                walk_expr(statement.value)
            elif isinstance(statement, DeleteListItem):
                walk_expr(statement.index)
            elif isinstance(statement, (Repeat, ForEach)):
                walk_expr(statement.times)
                walk_stmts(statement.body)
            elif isinstance(statement, RepeatUntil):
                walk_expr(statement.condition)
                walk_stmts(statement.body)
            elif isinstance(statement, If):
                walk_expr(statement.condition)
                walk_stmts(statement.body)
            elif isinstance(statement, IfElse):
                walk_expr(statement.condition)
                walk_stmts(statement.then_body)
                walk_stmts(statement.else_body)
            elif isinstance(statement, SwitchCostume):
                walk_expr(statement.value)
            elif isinstance(statement, Ask):
                walk_expr(statement.question)
            elif isinstance(statement, Say):
                walk_expr(statement.message)

    walk_stmts(statements)
    return found


def _var_only_indexes_sharded(
    statements: Sequence[Statement],
    var_name: str,
    target_lists: set[str],
) -> bool:
    """True when every read of ``Variable(var_name)`` is a direct index into ``target_lists``."""

    def walk_expr(expr: Expr) -> bool:
        if isinstance(expr, Variable):
            return expr.name != var_name
        if isinstance(expr, ListItem):
            if expr.name in target_lists and expr.index == Variable(var_name):
                return True
            return walk_expr(expr.index)
        if isinstance(expr, (StringItem, Join, Binary)):
            return all(
                walk_expr(getattr(expr, attr))
                for attr in ("string", "index", "left", "right")
                if hasattr(expr, attr)
            )
        if isinstance(expr, (ListIndex, StringLength, Not, MathOp, Round)):
            return walk_expr(expr.value if hasattr(expr, "value") else expr.string)
        if isinstance(expr, Random):
            return walk_expr(expr.low) and walk_expr(expr.high)
        return True

    def walk_stmts(stmts: Sequence[Statement]) -> bool:
        for statement in stmts:
            if isinstance(statement, (SetVariable, ChangeVariable, AppendList)):
                if not walk_expr(statement.value):
                    return False
            elif isinstance(statement, ReplaceListItem):
                if not (statement.name in target_lists and statement.index == Variable(var_name)):
                    if not walk_expr(statement.index):
                        return False
                if not walk_expr(statement.value):
                    return False
            elif isinstance(statement, DeleteListItem):
                if not walk_expr(statement.index):
                    return False
            elif isinstance(statement, (Repeat, ForEach)):
                if not walk_expr(statement.times) or not walk_stmts(statement.body):
                    return False
            elif isinstance(statement, RepeatUntil):
                if not walk_expr(statement.condition) or not walk_stmts(statement.body):
                    return False
            elif isinstance(statement, If):
                if not walk_expr(statement.condition) or not walk_stmts(statement.body):
                    return False
            elif isinstance(statement, IfElse):
                if (
                    not walk_expr(statement.condition)
                    or not walk_stmts(statement.then_body)
                    or not walk_stmts(statement.else_body)
                ):
                    return False
            elif isinstance(statement, SwitchCostume):
                if not walk_expr(statement.value):
                    return False
            elif isinstance(statement, Ask):
                if not walk_expr(statement.question):
                    return False
            elif isinstance(statement, Say):
                if not walk_expr(statement.message):
                    return False
        return True

    return walk_stmts(statements)


def _rewrite_tiled_expr(
    expr: Expr,
    var_name: str,
    active: Mapping[str, tuple[str, int]],
    other_shift: int,
) -> Expr:
    if isinstance(expr, Variable):
        if expr.name == var_name and other_shift:
            return add(expr, other_shift)
        return expr
    if isinstance(expr, ListItem):
        if expr.name in active and expr.index == Variable(var_name):
            shard_name, delta = active[expr.name]
            idx_expr = Variable(var_name) if delta == 0 else add(Variable(var_name), delta)
            return ListItem(shard_name, idx_expr)
        return ListItem(expr.name, _rewrite_tiled_expr(expr.index, var_name, active, other_shift))
    if isinstance(expr, ListIndex):
        return ListIndex(
            expr.name,
            _rewrite_tiled_expr(expr.value, var_name, active, other_shift),
            contains=expr.contains,
        )
    if isinstance(expr, StringItem):
        return StringItem(
            _rewrite_tiled_expr(expr.string, var_name, active, other_shift),
            _rewrite_tiled_expr(expr.index, var_name, active, other_shift),
        )
    if isinstance(expr, StringLength):
        return StringLength(_rewrite_tiled_expr(expr.string, var_name, active, other_shift))
    if isinstance(expr, Join):
        return Join(
            _rewrite_tiled_expr(expr.left, var_name, active, other_shift),
            _rewrite_tiled_expr(expr.right, var_name, active, other_shift),
        )
    if isinstance(expr, Binary):
        return Binary(
            expr.opcode,
            _rewrite_tiled_expr(expr.left, var_name, active, other_shift),
            _rewrite_tiled_expr(expr.right, var_name, active, other_shift),
        )
    if isinstance(expr, Not):
        return Not(_rewrite_tiled_expr(expr.value, var_name, active, other_shift))
    if isinstance(expr, MathOp):
        return MathOp(expr.operator, _rewrite_tiled_expr(expr.value, var_name, active, other_shift))
    if isinstance(expr, Round):
        return Round(_rewrite_tiled_expr(expr.value, var_name, active, other_shift))
    if isinstance(expr, Random):
        return Random(
            _rewrite_tiled_expr(expr.low, var_name, active, other_shift),
            _rewrite_tiled_expr(expr.high, var_name, active, other_shift),
        )
    return expr


def _rewrite_tiled_stmts(
    statements: Sequence[Statement],
    var_name: str,
    active: Mapping[str, tuple[str, int]],
    other_shift: int,
) -> tuple[Statement, ...]:
    out: list[Statement] = []
    for statement in statements:
        if isinstance(statement, SetVariable):
            out.append(SetVariable(
                statement.name,
                _rewrite_tiled_expr(statement.value, var_name, active, other_shift),
            ))
        elif isinstance(statement, ChangeVariable):
            out.append(ChangeVariable(
                statement.name,
                _rewrite_tiled_expr(statement.value, var_name, active, other_shift),
            ))
        elif isinstance(statement, AppendList):
            out.append(AppendList(
                statement.name,
                _rewrite_tiled_expr(statement.value, var_name, active, other_shift),
            ))
        elif isinstance(statement, ReplaceListItem):
            if statement.name in active and statement.index == Variable(var_name):
                shard_name, delta = active[statement.name]
                idx_expr = Variable(var_name) if delta == 0 else add(Variable(var_name), delta)
                out.append(ReplaceListItem(
                    shard_name,
                    idx_expr,
                    _rewrite_tiled_expr(statement.value, var_name, active, other_shift),
                ))
            else:
                out.append(ReplaceListItem(
                    statement.name,
                    _rewrite_tiled_expr(statement.index, var_name, active, other_shift),
                    _rewrite_tiled_expr(statement.value, var_name, active, other_shift),
                ))
        elif isinstance(statement, DeleteListItem):
            out.append(DeleteListItem(
                statement.name,
                _rewrite_tiled_expr(statement.index, var_name, active, other_shift),
            ))
        elif isinstance(statement, Repeat):
            out.append(Repeat(
                _rewrite_tiled_expr(statement.times, var_name, active, other_shift),
                _rewrite_tiled_stmts(statement.body, var_name, active, other_shift),
            ))
        elif isinstance(statement, ForEach):
            out.append(ForEach(
                statement.variable,
                _rewrite_tiled_expr(statement.times, var_name, active, other_shift),
                _rewrite_tiled_stmts(statement.body, var_name, active, other_shift),
            ))
        elif isinstance(statement, RepeatUntil):
            out.append(RepeatUntil(
                _rewrite_tiled_expr(statement.condition, var_name, active, other_shift),
                _rewrite_tiled_stmts(statement.body, var_name, active, other_shift),
            ))
        elif isinstance(statement, If):
            out.append(If(
                _rewrite_tiled_expr(statement.condition, var_name, active, other_shift),
                _rewrite_tiled_stmts(statement.body, var_name, active, other_shift),
            ))
        elif isinstance(statement, IfElse):
            out.append(IfElse(
                _rewrite_tiled_expr(statement.condition, var_name, active, other_shift),
                _rewrite_tiled_stmts(statement.then_body, var_name, active, other_shift),
                _rewrite_tiled_stmts(statement.else_body, var_name, active, other_shift),
            ))
        elif isinstance(statement, SwitchCostume):
            out.append(SwitchCostume(
                _rewrite_tiled_expr(statement.value, var_name, active, other_shift),
            ))
        elif isinstance(statement, Ask):
            out.append(Ask(_rewrite_tiled_expr(statement.question, var_name, active, other_shift)))
        elif isinstance(statement, Say):
            out.append(Say(_rewrite_tiled_expr(statement.message, var_name, active, other_shift)))
        else:
            out.append(statement)
    return tuple(out)


def _split_intervals(
    start: int,
    count: int,
    target_lists: set[str],
    shard_map: Mapping[str, tuple[tuple[str, int, int], ...]],
) -> list[tuple[int, int]]:
    end = start + count
    points = {start, end}
    for name in target_lists:
        for _shard_name, offset, _cap in shard_map[name]:
            if start < offset < end:
                points.add(offset)
    ordered = sorted(points)
    return [(ordered[i], ordered[i + 1]) for i in range(len(ordered) - 1)]


def shard_program(
    program: Program,
    list_shards: Mapping[str, Sequence[tuple[str, int]]],
    *,
    text_lists: Iterable[str] = (),
) -> Program:
    """Lower sharded lists on the typed DSL tree before JSON serialization.

    Exploits loop structure that block JSON has already discarded:
    - Splits static-count ``ForEach(i, N, body)`` loops whose accesses to a
      sharded list index by ``Variable(i)`` at static shard boundaries,
      turning each shard access into a direct ``ListItem``/``ReplaceListItem``.
    - Splits ``SetVariable(i, start) + Repeat(N, [..., ChangeVariable(i, 1)])``
      affine index loops at static shard boundaries with zero per-item dispatch.
    - Hoists non-trivial shard index expressions into temporary variables once
      before the enclosing statement so fallback S-way sums never clone or
      re-evaluate reporter trees ``S`` times.
    - Lowers remaining sharded list operations as typed DSL AST nodes.
    """
    shard_map = {
        name: _shard_offsets(shards)
        for name, shards in list_shards.items()
        if len(shards) > 1
    }
    if not shard_map:
        return program
    text_set = frozenset(text_lists)
    extra_vars: list[str] = []
    existing_vars = set(program.variables)
    temp_counter = 0

    def fresh_var(prefix: str = "_cattorch shard idx") -> str:
        nonlocal temp_counter
        while True:
            temp_counter += 1
            candidate = f"{prefix} {temp_counter}"
            if candidate not in existing_vars:
                existing_vars.add(candidate)
                extra_vars.append(candidate)
                return candidate

    def lower_expr(expr: Expr, hoist: list[Statement]) -> Expr:
        if isinstance(expr, ListLength) and expr.name in shard_map:
            return _sum_exprs(
                "operator_add",
                [ListLength(shard_name) for shard_name, _off, _cap in shard_map[expr.name]],
            )
        if isinstance(expr, ListItem):
            inner = lower_expr(expr.index, hoist)
            if expr.name not in shard_map:
                return ListItem(expr.name, inner)
            if not isinstance(inner, (Literal, Variable)):
                tmp = fresh_var()
                hoist.append(SetVariable(tmp, inner))
                inner = Variable(tmp)
            opcode = "operator_join" if expr.name in text_set else "operator_add"
            return _sum_exprs(
                opcode,
                [
                    ListItem(shard_name, _shift_expr(inner, offset))
                    for shard_name, offset, _cap in shard_map[expr.name]
                ],
            )
        if isinstance(expr, ListIndex):
            inner = lower_expr(expr.value, hoist)
            if expr.name not in shard_map:
                return ListIndex(expr.name, inner, contains=expr.contains)
            if not expr.contains or not isinstance(inner, Literal):
                raise NotImplementedError("sharded membership needs a literal search value")
            return _sum_exprs(
                "operator_or",
                [
                    ListIndex(shard_name, inner, contains=True)
                    for shard_name, _off, _cap in shard_map[expr.name]
                ],
            )
        if isinstance(expr, StringItem):
            return StringItem(lower_expr(expr.string, hoist), lower_expr(expr.index, hoist))
        if isinstance(expr, StringLength):
            return StringLength(lower_expr(expr.string, hoist))
        if isinstance(expr, Join):
            return Join(lower_expr(expr.left, hoist), lower_expr(expr.right, hoist))
        if isinstance(expr, Binary):
            return Binary(expr.opcode, lower_expr(expr.left, hoist), lower_expr(expr.right, hoist))
        if isinstance(expr, Not):
            return Not(lower_expr(expr.value, hoist))
        if isinstance(expr, MathOp):
            return MathOp(expr.operator, lower_expr(expr.value, hoist))
        if isinstance(expr, Round):
            return Round(lower_expr(expr.value, hoist))
        if isinstance(expr, Random):
            return Random(lower_expr(expr.low, hoist), lower_expr(expr.high, hoist))
        return expr

    def lower_append(list_name: str, val: Expr) -> Statement:
        shards = shard_map[list_name]

        def build(position: int) -> Statement:
            shard_name, _off, cap = shards[position]
            if position == len(shards) - 1:
                return AppendList(shard_name, val)
            return IfElse(
                lt(ListLength(shard_name), cap),
                (AppendList(shard_name, val),),
                (build(position + 1),),
            )

        return build(0)

    def try_tile_foreach(stmt: ForEach) -> tuple[Statement, ...] | None:
        if not (
            isinstance(stmt.times, Literal)
            and isinstance(stmt.times.value, int)
            and not isinstance(stmt.times.value, bool)
            and stmt.times.value > 0
        ):
            return None
        if _mutates_var(stmt.body, stmt.variable) or _has_side_effect_call(stmt.body):
            return None
        targets = _collect_var_sharded_lists(stmt.body, stmt.variable, shard_map)
        if not targets:
            return None
        count = stmt.times.value
        intervals = _split_intervals(0, count, targets, shard_map)
        only_sharded = _var_only_indexes_sharded(stmt.body, stmt.variable, targets)
        result: list[Statement] = []
        for start, end in intervals:
            active: dict[str, tuple[str, int]] = {}
            for name in targets:
                shard_name, offset, _cap = _find_shard(shard_map[name], start)
                active[name] = (shard_name, start - offset)
            other_shift = 0 if only_sharded else start
            tiled_body = _rewrite_tiled_stmts(stmt.body, stmt.variable, active, other_shift)
            result.append(ForEach(stmt.variable, Literal(end - start), lower_stmts(tiled_body)))
        if len(intervals) > 1:
            result.append(SetVariable(stmt.variable, Literal(count)))
        return tuple(result)

    def try_tile_repeat(
        init_stmt: SetVariable, loop: Repeat,
    ) -> tuple[Statement, ...] | None:
        if not (
            isinstance(init_stmt.value, Literal)
            and isinstance(init_stmt.value.value, int)
            and not isinstance(init_stmt.value.value, bool)
            and init_stmt.value.value >= 1
            and isinstance(loop.times, Literal)
            and isinstance(loop.times.value, int)
            and not isinstance(loop.times.value, bool)
            and loop.times.value > 0
            and loop.body
            and loop.body[-1] == ChangeVariable(init_stmt.name, Literal(1))
        ):
            return None
        inner_body = loop.body[:-1]
        if _mutates_var(inner_body, init_stmt.name) or _has_side_effect_call(inner_body):
            return None
        targets = _collect_var_sharded_lists(inner_body, init_stmt.name, shard_map)
        if not targets:
            return None
        start0 = init_stmt.value.value - 1
        count = loop.times.value
        intervals = _split_intervals(start0, count, targets, shard_map)
        only_sharded = _var_only_indexes_sharded(inner_body, init_stmt.name, targets)
        result: list[Statement] = []
        for s0, e0 in intervals:
            offsets = {name: _find_shard(shard_map[name], s0) for name in targets}
            unique_offsets = {off for _sname, off, _cap in offsets.values()}
            if only_sharded and len(unique_offsets) == 1:
                base_off = next(iter(unique_offsets))
                active = {name: (sname, 0) for name, (sname, _off, _cap) in offsets.items()}
                result.append(SetVariable(init_stmt.name, Literal(s0 - base_off + 1)))
                tiled_body = _rewrite_tiled_stmts(inner_body, init_stmt.name, active, 0)
            else:
                active = {name: (sname, -off) for name, (sname, off, _cap) in offsets.items()}
                result.append(SetVariable(init_stmt.name, Literal(s0 + 1)))
                tiled_body = _rewrite_tiled_stmts(inner_body, init_stmt.name, active, 0)
            result.append(Repeat(
                Literal(e0 - s0),
                (*lower_stmts(tiled_body), ChangeVariable(init_stmt.name, Literal(1))),
            ))
        result.append(SetVariable(init_stmt.name, Literal(start0 + count + 1)))
        return tuple(result)

    def lower_stmts(statements: Sequence[Statement]) -> tuple[Statement, ...]:
        result: list[Statement] = []
        index = 0
        while index < len(statements):
            stmt = statements[index]
            nxt = statements[index + 1] if index + 1 < len(statements) else None
            if isinstance(stmt, SetVariable) and isinstance(nxt, Repeat):
                tiled = try_tile_repeat(stmt, nxt)
                if tiled is not None:
                    result.extend(tiled)
                    index += 2
                    continue
            if isinstance(stmt, ForEach):
                tiled = try_tile_foreach(stmt)
                if tiled is not None:
                    result.extend(tiled)
                    index += 1
                    continue
            hoist: list[Statement] = []
            if isinstance(stmt, SetVariable):
                val = lower_expr(stmt.value, hoist)
                result.extend((*hoist, SetVariable(stmt.name, val)))
            elif isinstance(stmt, ChangeVariable):
                val = lower_expr(stmt.value, hoist)
                result.extend((*hoist, ChangeVariable(stmt.name, val)))
            elif isinstance(stmt, ClearList):
                if stmt.name in shard_map:
                    result.extend(ClearList(sn) for sn, _off, _cap in shard_map[stmt.name])
                else:
                    result.append(stmt)
            elif isinstance(stmt, AppendList):
                val = lower_expr(stmt.value, hoist)
                if stmt.name in shard_map:
                    result.extend((*hoist, lower_append(stmt.name, val)))
                else:
                    result.extend((*hoist, AppendList(stmt.name, val)))
            elif isinstance(stmt, ReplaceListItem):
                idx = lower_expr(stmt.index, hoist)
                if stmt.name in shard_map:
                    if not isinstance(idx, (Literal, Variable)):
                        tmp = fresh_var()
                        hoist.append(SetVariable(tmp, idx))
                        idx = Variable(tmp)
                    val = lower_expr(stmt.value, hoist)
                    if not isinstance(val, (Literal, Variable)):
                        tmp_val = fresh_var("_cattorch shard val")
                        hoist.append(SetVariable(tmp_val, val))
                        val = Variable(tmp_val)
                    result.extend(hoist)
                    result.extend(
                        ReplaceListItem(sn, _shift_expr(idx, off), val)
                        for sn, off, _cap in shard_map[stmt.name]
                    )
                else:
                    val = lower_expr(stmt.value, hoist)
                    result.extend((*hoist, ReplaceListItem(stmt.name, idx, val)))
            elif isinstance(stmt, DeleteListItem):
                if stmt.name in shard_map:
                    if not (isinstance(stmt.index, ListLength) and stmt.index.name == stmt.name):
                        raise NotImplementedError("sharded tensor lists only support tail deletion")
                    total_len = lower_expr(stmt.index, hoist)
                    tmp = fresh_var()
                    result.extend(hoist)
                    result.append(SetVariable(tmp, total_len))
                    result.extend(
                        DeleteListItem(sn, _shift_expr(Variable(tmp), off))
                        for sn, off, _cap in shard_map[stmt.name]
                    )
                else:
                    idx = lower_expr(stmt.index, hoist)
                    result.extend((*hoist, DeleteListItem(stmt.name, idx)))
            elif isinstance(stmt, Repeat):
                times = lower_expr(stmt.times, hoist)
                result.extend((*hoist, Repeat(times, lower_stmts(stmt.body))))
            elif isinstance(stmt, RepeatUntil):
                cond_hoist: list[Statement] = []
                cond = lower_expr(stmt.condition, cond_hoist)
                body = (*lower_stmts(stmt.body), *cond_hoist)
                result.extend((*cond_hoist, RepeatUntil(cond, body)))
            elif isinstance(stmt, ForEach):
                times = lower_expr(stmt.times, hoist)
                result.extend((*hoist, ForEach(stmt.variable, times, lower_stmts(stmt.body))))
            elif isinstance(stmt, If):
                cond = lower_expr(stmt.condition, hoist)
                result.extend((*hoist, If(cond, lower_stmts(stmt.body))))
            elif isinstance(stmt, IfElse):
                cond = lower_expr(stmt.condition, hoist)
                result.extend((*hoist, IfElse(cond, lower_stmts(stmt.then_body), lower_stmts(stmt.else_body))))
            elif isinstance(stmt, ProcedureCall):
                args = tuple((k, lower_expr(v, hoist)) for k, v in stmt.arguments)
                result.extend((*hoist, ProcedureCall(stmt.name, args)))
            elif isinstance(stmt, SwitchCostume):
                val = lower_expr(stmt.value, hoist)
                result.extend((*hoist, SwitchCostume(val)))
            elif isinstance(stmt, Ask):
                q = lower_expr(stmt.question, hoist)
                result.extend((*hoist, Ask(q)))
            elif isinstance(stmt, Say):
                msg = lower_expr(stmt.message, hoist)
                result.extend((*hoist, Say(msg)))
            else:
                result.append(stmt)
            index += 1
        return tuple(result)

    new_body = lower_stmts(program.body)
    new_lists: list[str] = []
    new_list_values: dict[str, list[int | float | str]] = {}
    for list_name in program.lists:
        if list_name in shard_map:
            contents = program.list_values.get(list_name)
            for shard_name, offset, cap in shard_map[list_name]:
                new_lists.append(shard_name)
                if contents is not None:
                    new_list_values[shard_name] = list(contents[offset:offset + cap])
        else:
            new_lists.append(list_name)
            if list_name in program.list_values:
                new_list_values[list_name] = list(program.list_values[list_name])

    return Program(
        program.name,
        variables=(*program.variables, *extra_vars),
        lists=new_lists,
        list_values=new_list_values,
        variable_values=program.variable_values,
        body=new_body,
        optimize_loops=program.optimize_loops,
        when_flag_clicked=program.when_flag_clicked,
    )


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
            "operator_or": "or",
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
