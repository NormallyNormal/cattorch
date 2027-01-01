"""Index-loop rewrites must preserve the repeat count and observable index."""

import pytest

from cattorch.scratch import dsl
from cattorch.scratch.emulator import ScratchEmulator


def _program(*body):
    return dsl.Program(
        "loop", variables=("i", "n"), lists=("buf", "out"),
        variable_values={"i": 9, "n": 2}, list_values={"buf": [2, 2]}, body=body,
    )


def _preincrement(times, *body):
    return dsl.set_var("i", 0), dsl.repeat(times, (dsl.change_var("i", 1), *body))


_POSTINCREMENT = (
    dsl.set_var("i", 1),
    dsl.repeat(2, (dsl.append("out", dsl.var("i")), dsl.change_var("i", 1))),
)


@pytest.mark.parametrize(("times", "mutation"), [
    (dsl.length("buf"), dsl.append("buf", dsl.var("i"))),
    (dsl.sub(dsl.length("buf"), 1), dsl.delete("buf", 1)),
    (dsl.string_length(dsl.var("n")), dsl.set_var("n", "longer")),
    (dsl.var("n"), dsl.change_var("n", 1)),
    (dsl.add(dsl.var("n"), 1), dsl.set_var("n", 0)),
    (dsl.item("buf", 1), dsl.replace("buf", 1, 0)),
])
def test_repeat_keeps_initial_count_when_body_mutates_bound(times, mutation):
    program = _program(*_preincrement(times, dsl.if_(dsl.eq(1, 1), (mutation,))))
    # Executing a miscompiled growing bound would never terminate.
    assert "control_repeat" in program.opcode_counts()


@pytest.mark.parametrize("opaque", [dsl.call("other"), dsl.broadcast_and_wait("other"), dsl.ask("wait")])
def test_unknown_code_can_read_or_write_index(opaque):
    assert "control_repeat" in _program(*_preincrement(3, opaque)).opcode_counts()
    assert "control_repeat" in _program(*_POSTINCREMENT, opaque).opcode_counts()


@pytest.mark.parametrize("times", [dsl.timer(), dsl.days_since_2000(), dsl.random(1, 3)])
def test_volatile_bound_is_not_reused(times):
    assert "control_repeat" in _program(*_preincrement(times)).opcode_counts()


def test_clock_operations_after_loop_allow_dead_index():
    program = _program(
        *_POSTINCREMENT, dsl.reset_timer(), dsl.append("out", dsl.timer()),
        dsl.append("out", dsl.days_since_2000()),
    )
    assert "control_for_each" in program.opcode_counts()


def test_nested_postincrement_visible_to_repeat_until_condition():
    program = _program(dsl.repeat_until(dsl.eq(dsl.var("i"), 3), (
        dsl.if_(dsl.eq(1, 1), _POSTINCREMENT),
    )))
    assert "control_repeat" in program.opcode_counts()


def test_nested_postincrement_visible_to_next_iteration_and_after_loop():
    program = _program(
        dsl.repeat(2, (dsl.append("out", dsl.var("i")), *_POSTINCREMENT)),
        dsl.append("out", dsl.var("i")),
    )
    emulator = ScratchEmulator(program.compile())
    emulator.run()
    assert emulator.lists["out"] == [9, 1, 2, 3, 1, 2, 3]


def test_postincrement_visible_after_conditional():
    program = _program(
        dsl.if_(dsl.eq(1, 1), _POSTINCREMENT),
        dsl.append("out", dsl.var("i")),
    )
    emulator = ScratchEmulator(program.compile())
    emulator.run()
    assert emulator.lists["out"] == [1, 2, 3]


def test_nested_loop_reinitializes_index_before_reading_it():
    program = _program(*_POSTINCREMENT, dsl.repeat(2, _POSTINCREMENT))
    assert program.opcode_counts()["control_for_each"] == 2
    emulator = ScratchEmulator(program.compile())
    emulator.run()
    assert emulator.lists["out"] == [1, 2] * 3


@pytest.mark.parametrize(("times", "expected"), [(1.2, [1]), (0, [0]), (dsl.length("out"), [0])])
def test_repeat_rounds_count_and_initializes_index_even_when_empty(times, expected):
    program = _program(*_preincrement(times), dsl.append("out", dsl.var("i")))
    emulator = ScratchEmulator(program.compile())
    emulator.run()
    assert emulator.lists["out"] == expected


def test_stable_length_preserves_fast_path():
    program = _program(*_preincrement(dsl.length("buf"), dsl.append("out", dsl.var("i"))))
    assert "control_for_each" in program.opcode_counts()
    emulator = ScratchEmulator(program.compile())
    emulator.run()
    assert emulator.lists["out"] == [1, 2]
