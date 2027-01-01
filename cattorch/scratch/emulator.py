"""
emulator.py
-----------
Minimal Scratch block emulator for testing transpiled sprites.

Supports the subset of Scratch emitted by cattorch:
  - Variables: set, change by
  - Lists: delete all, add, replace item, item of
  - Control: repeat, if/else
  - Operators: add, multiply, mod, gt

Usage
-----
    from cattorch.scratch.emulator import ScratchEmulator

    emu = ScratchEmulator(sprite_dict)
    emu.lists["input"] = [1.0, 2.0, 3.0]
    emu.run()
    result = emu.lists["output"]
"""

import json
import math
import sys
import time
from collections import Counter
from contextlib import contextmanager

from cattorch.scratch.references import BROADCASTS, VARIABLES, iter_references
from cattorch.scratch import semantics as _sem
from cattorch.scratch.semantics import (
    DAYS_EPOCH_UNIX as _DAYS_EPOCH_UNIX,
    EXACT_INTEGER as _EXACT_INTEGER,
    JS_WHITESPACE as _JS_WHITESPACE,
    SECONDS_PER_DAY as _SECONDS_PER_DAY,
    js_boolean as _js_boolean,
    js_is_int as _js_is_int,  # noqa: F401 - kept for emulator unit tests
    js_join as _js_join,
    js_string as _js_string,
    js_value as _js_value,
    list_index as _sem_list_index,
    list_item_num as _list_item_num,
    scratch_compare as _sem_compare,
    scratch_divide as _scratch_divide,
    scratch_letter_of as _scratch_letter_of,
    scratch_mathop as _scratch_mathop,
    scratch_mod as _scratch_mod,
    scratch_number as _sem_number,
    scratch_numeric as _sem_numeric,
    scratch_random as _scratch_random,
    scratch_round as _sem_round,
    to_number as _sem_to_number,
    utf16_length as _utf16_length,
    wrap_costume_index as _wrap_costume_index,
)
from cattorch.scratch.sharding import SCRATCH_LIST_LIMIT
from cattorch.sprite.procedures import root_blocks
from cattorch.scratch.symbols import read_logical_list, write_logical_list


_ARITHMETIC = frozenset({
    "operator_add", "operator_subtract", "operator_multiply", "operator_mod",
    "operator_divide",
})
_MISSING = object()
_SIMPLE_ARITHMETIC = {
    "operator_add": "+", "operator_subtract": "-", "operator_multiply": "*",
}
_ARITHMETIC_FACTORIES: dict = {}
# Maximum blocks inlined into one compiled Python procedure function before
# falling back to closure-per-block compilation (keeps Python compile() fast
# on huge unrolled sprites).
_MAX_COMPILED_PROCEDURE_BLOCKS = 25_000


def _arithmetic_factory(symbol: str, left_kind: str, right_kind: str):
    """Build ``factory(left, right, numeric) -> closure`` for one operand mix."""
    lines = ["def factory(left, right, numeric):", "    def run():"]
    names = []
    for name, kind in (("a", left_kind), ("b", right_kind)):
        source = "left" if name == "a" else "right"
        if kind == "const":
            names.append(source)
            continue
        lines.append(f"        {name} = {source}()")
        if kind == "raw":
            lines.append(
                f"        if {name}.__class__ is not float and {name}.__class__ is not int:"
            )
            lines.append(f"            {name} = numeric({name})")
        # Scratch's Cast.toNumber turns NaN into 0.
        lines.append(f"        if {name} != {name}:")
        lines.append(f"            {name} = 0")
        names.append(name)
    # Round each operation as JavaScript would, including intermediate
    # results that a later operation brings back into the exact range.
    lines.append(f"        result = {names[0]} {symbol} {names[1]}")
    if symbol == "*":
        lines.append(f"        if result.__class__ is int and result == 0 and ({names[0]} < 0 or {names[1]} < 0):")
        lines.append("            return -0.0")
    lines.append(
        "        if result.__class__ is int and not "
        f"-{_EXACT_INTEGER} <= result <= {_EXACT_INTEGER}:"
    )
    lines.append("            return float(result)")
    lines.append("        return result")
    lines.append("    return run")
    namespace: dict = {}
    exec("\n".join(lines), namespace)  # noqa: S102 - generated from fixed templates
    return namespace["factory"]


def _zero():
    return 0


def _nothing():
    return None


def _constant(value):
    def constant():
        return value
    constant.constant = value
    return constant


# A read of a list sharded hundreds of ways is a sum that many reporters deep,
# and the emulator compiles and runs each reporter as a nested call.
_RECURSION_LIMIT = 100_000


@contextmanager
def _deep_reporters():
    limit = sys.getrecursionlimit()
    sys.setrecursionlimit(max(limit, _RECURSION_LIMIT))
    try:
        yield
    finally:
        sys.setrecursionlimit(limit)


class _ProcedureCompiler:
    """Compile one Scratch block chain into a single Python function.

    All Scratch variables read or written inside the chain become Python
    locals (synced back to ``emulator._vars`` before calls/broadcasts/asks,
    on returns, on exit, and on exceptions). Reporters are flattened to
    temporary assignments so evaluation order and ``opcode_counts`` match
    the closure emulator exactly without per-block closure dispatch or deep
    Python expression nesting (safe even for 200+ shard sum trees).
    """

    def __init__(self, emulator: "ScratchEmulator"):
        self.emu = emulator
        self.blocks = emulator.blocks
        self.env: dict = {
            "_vars": emulator._vars,
            "_lists": emulator._lists,
            "_counts": emulator.opcode_counts,
            "_procs": emulator._procedures,
            "_frames": emulator._arguments,
            "_broadcasts": emulator.broadcasts,
            "_said": emulator.said,
            "_answer": emulator._answer,
            "_timer_start": emulator._timer_start,
            "_emu": emulator,
            "_js_value": _js_value,
            "_js_bool": _js_boolean,
            "_js_str": _js_string,
            "_js_join": _js_join,
            "_utf16_len": _utf16_length,
            "_num": _sem_numeric,
            "_snum": _sem_number,
            "_sround": _sem_round,
            "_cmp": _sem_compare,
            "_to_index": _sem_list_index,
            "_item_num": _list_item_num,
            "_mod": _scratch_mod,
            "_div": _scratch_divide,
            "_rand": _scratch_random,
            "_letter": _scratch_letter_of,
            "_mathop": _scratch_mathop,
            "_round": _sem.jsmath.round,
            "_time_pc": time.perf_counter,
            "_time_wall": time.time,
            "_StopScript": _StopScript,
        }
        self._const_ids: dict[tuple[type, object], str] = {}
        self._const_seq = 0
        self._var_locals: dict[str, str] = {}
        self._written_vars: set[str] = set()
        self._sync_on_write = False
        self._temp_seq = 0
        self._loop_seq = 0
        self._block_count = 0
        self._overflow = False

    def _const(self, value) -> str:
        if value.__class__ is int and -_EXACT_INTEGER <= value <= _EXACT_INTEGER:
            return repr(value)
        if value is True or value is False or value is None:
            return repr(value)
        if value.__class__ is float and math.isfinite(value) and not (value == 0 and math.copysign(1.0, value) < 0):
            return repr(value)
        key = (value.__class__, value if value == value else "NaN")
        if value.__class__ is float and value == 0 and math.copysign(1.0, value) < 0:
            key = (float, "-0.0")
        name = self._const_ids.get(key)
        if name is None:
            name = f"_c{self._const_seq}"
            self._const_seq += 1
            self.env[name] = value
            self._const_ids[key] = name
        return name

    def _local_var(self, var_id: str, *, write: bool = False) -> str:
        local = self._var_locals.get(var_id)
        if local is None:
            local = f"v{len(self._var_locals)}"
            self._var_locals[var_id] = local
        if write:
            self._written_vars.add(var_id)
        return local

    def _temp(self) -> str:
        name = f"_t{self._temp_seq}"
        self._temp_seq += 1
        return name

    def _scan_vars(self, start_id: str | None) -> None:
        stack = [start_id] if start_id is not None else []
        seen: set[str] = set()
        chains = self.emu._chains
        while stack:
            bid = stack.pop()
            if bid is None or bid in seen or bid not in self.blocks:
                continue
            seen.add(bid)
            self._block_count += 1
            if self._block_count > _MAX_COMPILED_PROCEDURE_BLOCKS:
                self._overflow = True
                return
            block = self.blocks[bid]
            opcode = block.get("opcode")
            fields = block.get("fields", {})
            if opcode in {"data_setvariableto", "data_changevariableby", "control_for_each"}:
                self._local_var(fields["VARIABLE"][1], write=True)
            if opcode in {
                "procedures_call", "event_broadcast", "event_broadcastandwait",
                "sensing_askandwait",
            }:
                self._sync_on_write = True
            inputs = block.get("inputs", {})
            for key, spec in inputs.items():
                if key in {"SUBSTACK", "SUBSTACK2"} and isinstance(spec, list) and len(spec) >= 2:
                    sub_id = spec[1]
                    if isinstance(sub_id, str) and sub_id in chains:
                        # A hook (e.g., overlap_harness) owns this substack.
                        # Do not inline it, and sync writes immediately so an
                        # interrupted script never overwrites another script's
                        # variables with stale locals.
                        self._sync_on_write = True
                        continue
                self._scan_input_vars(spec, stack)
            nxt = block.get("next")
            if nxt is not None:
                stack.append(nxt)

    def _scan_input_vars(self, spec, stack: list[str | None]) -> None:
        if spec is None:
            return
        type_code = spec[0]
        if type_code == 1:
            if isinstance(spec[1], str) and spec[1] in self.blocks:
                stack.append(spec[1])
            elif isinstance(spec[1], list) and spec[1][0] == 12:
                self._local_var(spec[1][2])
        elif type_code == 2:
            if isinstance(spec[1], str):
                stack.append(spec[1])
        elif type_code == 3:
            ref = spec[1]
            if isinstance(ref, str):
                stack.append(ref)
            elif isinstance(ref, list) and ref[0] == 12:
                self._local_var(ref[2])
            elif len(spec) > 2 and isinstance(spec[2], list) and spec[2][0] == 12:
                self._local_var(spec[2][2])

    def _flush_lines(self, indent: str) -> list[str]:
        if self._sync_on_write:
            # Every write already updated _vars immediately; never flush stale
            # locals that another interleaved script may have overwritten.
            return []
        return [
            f"{indent}_vars[{self._const(vid)}] = {self._var_locals[vid]}"
            for vid in self._written_vars
        ]

    def _emit_write(self, var_id: str, local: str, lines: list[str], indent: str) -> None:
        if self._sync_on_write:
            lines.append(f"{indent}_vars[{self._const(var_id)}] = {local}")

    def _emit_substack(self, sub_id: str | None, lines: list[str], indent: str) -> None:
        if sub_id is not None and sub_id in self.emu._chains:
            sub_const = self._const(sub_id)
            lines.append(f"{indent}_emu._chains[{sub_const}]()")
            lines.extend(self._reload_lines(indent))
            return
        self._emit_chain(sub_id, lines, indent)

    def _reload_lines(self, indent: str) -> list[str]:
        return [
            f"{indent}{local} = _vars.get({self._const(vid)}, 0)"
            for vid, local in self._var_locals.items()
        ]

    def _emit_input(self, spec, lines: list[str], indent: str) -> tuple[str, bool, bool, object]:
        """Emit statements evaluating ``spec``.

        Returns ``(expr_code, is_numeric, is_const, const_value)``.
        """
        if spec is None:
            return "0", True, True, 0
        type_code = spec[0]
        if type_code == 1:
            if isinstance(spec[1], str) and spec[1] in self.blocks:
                return self._emit_reporter(spec[1], lines, indent)
            return self._emit_literal(spec[1])
        if type_code == 2:
            return self._emit_reporter(spec[1], lines, indent)
        if type_code == 3:
            ref = spec[1]
            if isinstance(ref, str):
                return self._emit_reporter(ref, lines, indent)
            if isinstance(ref, list):
                return self._emit_literal(ref)
            if len(spec) > 2:
                return self._emit_literal(spec[2])
            return "0", True, True, 0
        return "0", True, True, 0

    def _emit_literal(self, spec) -> tuple[str, bool, bool, object]:
        if not isinstance(spec, list):
            value = _sem_to_number(spec)
            return self._const(value), False, True, value
        lit_type = spec[0]
        if lit_type in (4, 5, 6, 7, 8):
            value = _sem_to_number(spec[1])
            return self._const(value), False, True, value
        if lit_type in (10, 11):
            value = spec[1]
            return self._const(value), False, True, value
        if lit_type == 12:
            return self._local_var(spec[2]), False, False, None
        if lit_type == 13:
            lid = self._const(spec[2])
            return f"_lists.get({lid}, [])", False, False, None
        value = _sem_to_number(spec[1]) if len(spec) > 1 else 0
        return self._const(value), False, True, value

    def _emit_numeric(self, spec, lines: list[str], indent: str) -> str:
        expr, is_numeric, is_const, const_val = self._emit_input(spec, lines, indent)
        if is_const:
            return self._const(_sem_numeric(const_val))
        tmp = self._temp()
        lines.append(f"{indent}{tmp} = {expr}")
        if not is_numeric:
            lines.append(
                f"{indent}if {tmp}.__class__ is not float and {tmp}.__class__ is not int: {tmp} = _num({tmp})"
            )
        lines.append(f"{indent}if {tmp} != {tmp}: {tmp} = 0")
        return tmp

    def _emit_reporter(self, block_id: str, lines: list[str], indent: str) -> tuple[str, bool, bool, object]:
        block = self.blocks[block_id]
        opcode = block["opcode"]
        inputs = block.get("inputs", {})
        fields = block.get("fields", {})
        op_const = self._const(opcode)

        if opcode in _SIMPLE_ARITHMETIC:
            symbol = _SIMPLE_ARITHMETIC[opcode]
            left_expr = self._emit_numeric(inputs["NUM1"], lines, indent)
            right_expr = self._emit_numeric(inputs["NUM2"], lines, indent)
            lines.append(f"{indent}_counts[{op_const}] += 1")
            tmp = self._temp()
            lines.append(f"{indent}{tmp} = {left_expr} {symbol} {right_expr}")
            if symbol == "*":
                lines.append(
                    f"{indent}if {tmp}.__class__ is int and {tmp} == 0 and ({left_expr} < 0 or {right_expr} < 0): {tmp} = -0.0"
                )
            lines.append(
                f"{indent}if {tmp}.__class__ is int and not -{_EXACT_INTEGER} <= {tmp} <= {_EXACT_INTEGER}: {tmp} = float({tmp})"
            )
            return tmp, True, False, None

        if opcode == "operator_mod":
            left_expr = self._emit_numeric(inputs["NUM1"], lines, indent)
            right_expr = self._emit_numeric(inputs["NUM2"], lines, indent)
            lines.append(f"{indent}_counts[{op_const}] += 1")
            tmp = self._temp()
            lines.append(f"{indent}{tmp} = _mod({left_expr}, {right_expr})")
            return tmp, True, False, None

        if opcode == "operator_divide":
            left_expr = self._emit_numeric(inputs["NUM1"], lines, indent)
            right_expr = self._emit_numeric(inputs["NUM2"], lines, indent)
            lines.append(f"{indent}_counts[{op_const}] += 1")
            tmp = self._temp()
            lines.append(f"{indent}{tmp} = _div({left_expr}, {right_expr})")
            return tmp, True, False, None

        if opcode in {"operator_equals", "operator_gt", "operator_lt"}:
            left_expr, _, _, _ = self._emit_input(inputs["OPERAND1"], lines, indent)
            right_expr, _, _, _ = self._emit_input(inputs["OPERAND2"], lines, indent)
            lines.append(f"{indent}_counts[{op_const}] += 1")
            tmp = self._temp()
            op_sym = {"operator_equals": "==", "operator_gt": ">", "operator_lt": "<"}[opcode]
            lines.append(f"{indent}{tmp} = _cmp({left_expr}, {right_expr}) {op_sym} 0")
            return tmp, False, False, None

        if opcode in {"operator_and", "operator_or"}:
            left_expr, _, _, _ = self._emit_input(inputs["OPERAND1"], lines, indent)
            right_expr, _, _, _ = self._emit_input(inputs["OPERAND2"], lines, indent)
            lines.append(f"{indent}_counts[{op_const}] += 1")
            tmp = self._temp()
            comb = "and" if opcode == "operator_and" else "or"
            lines.append(f"{indent}{tmp} = _js_bool({left_expr}) {comb} _js_bool({right_expr})")
            return tmp, False, False, None

        if opcode == "operator_not":
            operand, _, _, _ = self._emit_input(inputs["OPERAND"], lines, indent)
            lines.append(f"{indent}_counts[{op_const}] += 1")
            tmp = self._temp()
            lines.append(f"{indent}{tmp} = not _js_bool({operand})")
            return tmp, False, False, None

        if opcode == "operator_mathop":
            val_expr = self._emit_numeric(inputs["NUM"], lines, indent)
            op_name = self._const(fields["OPERATOR"][0])
            lines.append(f"{indent}_counts[{op_const}] += 1")
            tmp = self._temp()
            lines.append(f"{indent}{tmp} = _mathop({op_name}, {val_expr})")
            return tmp, True, False, None

        if opcode == "operator_round":
            val_expr = self._emit_numeric(inputs["NUM"], lines, indent)
            lines.append(f"{indent}_counts[{op_const}] += 1")
            tmp = self._temp()
            lines.append(f"{indent}{tmp} = _round({val_expr})")
            return tmp, True, False, None

        if opcode == "data_itemoflist":
            lid = self._const(fields["LIST"][1])
            idx_expr, is_num, is_const, const_val = self._emit_input(inputs["INDEX"], lines, indent)
            lines.append(f"{indent}_counts[{op_const}] += 1")
            lst_tmp = self._temp()
            idx_tmp = self._temp()
            out_tmp = self._temp()
            lines.append(f"{indent}{lst_tmp} = _lists.get({lid}, ())")
            if is_const and const_val.__class__ is int:
                c_idx = const_val
                lines.append(
                    f"{indent}{out_tmp} = {lst_tmp}[{c_idx - 1}] if 1 <= {c_idx} <= len({lst_tmp}) else ''"
                )
            elif is_num:
                lines.append(f"{indent}{idx_tmp} = {idx_expr}")
                lines.append(
                    f"{indent}if {idx_tmp}.__class__ is int: {out_tmp} = {lst_tmp}[{idx_tmp} - 1] if 1 <= {idx_tmp} <= len({lst_tmp}) else ''"
                )
                lines.append(f"{indent}else:")
                lines.append(f"{indent}    {idx_tmp} = _to_index({idx_tmp}, len({lst_tmp}))")
                lines.append(f"{indent}    {out_tmp} = {lst_tmp}[{idx_tmp} - 1] if {idx_tmp} else ''")
            else:
                lines.append(f"{indent}{idx_tmp} = _to_index({idx_expr}, len({lst_tmp}))")
                lines.append(f"{indent}{out_tmp} = {lst_tmp}[{idx_tmp} - 1] if {idx_tmp} else ''")
            return out_tmp, False, False, None

        if opcode == "data_lengthoflist":
            lid = self._const(fields["LIST"][1])
            lines.append(f"{indent}_counts[{op_const}] += 1")
            tmp = self._temp()
            lines.append(f"{indent}{tmp} = len(_lists.get({lid}, ()))")
            return tmp, False, False, None

        if opcode in ("data_itemnumoflist", "data_listcontainsitem"):
            lid = self._const(fields["LIST"][1])
            item_expr, _, _, _ = self._emit_input(inputs["ITEM"], lines, indent)
            lines.append(f"{indent}_counts[{op_const}] += 1")
            tmp = self._temp()
            if opcode == "data_listcontainsitem":
                lines.append(f"{indent}{tmp} = bool(_item_num(_lists.get({lid}, ()), {item_expr}))")
            else:
                lines.append(f"{indent}{tmp} = _item_num(_lists.get({lid}, ()), {item_expr})")
            return tmp, False, False, None

        if opcode == "operator_length":
            text_expr, _, _, _ = self._emit_input(inputs["STRING"], lines, indent)
            lines.append(f"{indent}_counts[{op_const}] += 1")
            tmp = self._temp()
            lines.append(f"{indent}{tmp} = _utf16_len(_js_str({text_expr}))")
            return tmp, False, False, None

        if opcode == "operator_letter_of":
            idx_expr = self._emit_numeric(inputs["LETTER"], lines, indent)
            text_expr, _, _, _ = self._emit_input(inputs["STRING"], lines, indent)
            lines.append(f"{indent}_counts[{op_const}] += 1")
            tmp = self._temp()
            lines.append(f"{indent}{tmp} = _letter({idx_expr}, {text_expr})")
            return tmp, False, False, None

        if opcode == "operator_join":
            first_expr, _, _, _ = self._emit_input(inputs["STRING1"], lines, indent)
            second_expr, _, _, _ = self._emit_input(inputs["STRING2"], lines, indent)
            lines.append(f"{indent}_counts[{op_const}] += 1")
            tmp = self._temp()
            lines.append(f"{indent}{tmp} = _js_join(_js_str({first_expr}), _js_str({second_expr}))")
            return tmp, False, False, None

        if opcode == "operator_random":
            low_expr, _, _, _ = self._emit_input(inputs["FROM"], lines, indent)
            high_expr, _, _, _ = self._emit_input(inputs["TO"], lines, indent)
            lines.append(f"{indent}_counts[{op_const}] += 1")
            tmp = self._temp()
            lines.append(f"{indent}{tmp} = _rand({low_expr}, {high_expr})")
            return tmp, False, False, None

        if opcode == "sensing_answer":
            lines.append(f"{indent}_counts[{op_const}] += 1")
            return "_answer[0]", False, False, None

        if opcode == "sensing_timer":
            lines.append(f"{indent}_counts[{op_const}] += 1")
            tmp = self._temp()
            lines.append(f"{indent}{tmp} = _time_pc() - _timer_start[0]")
            return tmp, False, False, None

        if opcode == "sensing_dayssince2000":
            lines.append(f"{indent}_counts[{op_const}] += 1")
            tmp = self._temp()
            lines.append(f"{indent}{tmp} = (_time_wall() - {_DAYS_EPOCH_UNIX}) / {_SECONDS_PER_DAY}")
            return tmp, False, False, None

        if opcode == "argument_reporter_string_number":
            name = self._const(fields["VALUE"][0])
            lines.append(f"{indent}_counts[{op_const}] += 1")
            tmp = self._temp()
            lines.append(f"{indent}{tmp} = _frames[-1].get({name}, 0) if _frames else 0")
            return tmp, False, False, None

        if opcode == "looks_costumenumbername":
            lines.append(f"{indent}_counts[{op_const}] += 1")
            tmp = self._temp()
            lines.append(f"{indent}{tmp} = _emu._current_costume + 1")
            return tmp, False, False, None

        if opcode == "looks_costume":
            lines.append(f"{indent}_counts[{op_const}] += 1")
            return self._const(fields["COSTUME"][0]), False, False, None

        lines.append(f"{indent}_counts[{op_const}] += 1")
        lines.append(f"{indent}raise NotImplementedError({self._const(f'unknown reporter opcode: {opcode}')})")
        return "0", False, False, None

    def _emit_chain(self, block_id: str | None, lines: list[str], indent: str) -> None:
        emitted = False
        while block_id is not None:
            emitted = True
            self._emit_block(self.blocks[block_id], lines, indent)
            block_id = self.blocks[block_id].get("next")
        if not emitted:
            lines.append(f"{indent}pass")

    def _emit_block(self, block: dict, lines: list[str], indent: str) -> None:
        opcode = block["opcode"]
        inputs = block.get("inputs", {})
        fields = block.get("fields", {})
        op_const = self._const(opcode)

        if opcode == "data_setvariableto":
            var_id = fields["VARIABLE"][1]
            local = self._local_var(var_id, write=True)
            val_expr, _, _, _ = self._emit_input(inputs["VALUE"], lines, indent)
            lines.append(f"{indent}_counts[{op_const}] += 1")
            lines.append(f"{indent}{local} = {val_expr}")
            self._emit_write(var_id, local, lines, indent)
            return

        if opcode == "data_changevariableby":
            var_id = fields["VARIABLE"][1]
            local = self._local_var(var_id, write=True)
            val_expr, _, _, _ = self._emit_input(inputs["VALUE"], lines, indent)
            lines.append(f"{indent}_counts[{op_const}] += 1")
            if self._sync_on_write:
                vid_const = self._const(var_id)
                lines.append(f"{indent}{local} = _js_value(_num(_vars.get({vid_const}, 0)) + _num({val_expr}))")
                lines.append(f"{indent}_vars[{vid_const}] = {local}")
            else:
                lines.append(f"{indent}{local} = _js_value(_num({local}) + _num({val_expr}))")
            return

        if opcode == "data_deletealloflist":
            lid = self._const(fields["LIST"][1])
            lines.append(f"{indent}_counts[{op_const}] += 1")
            lines.append(f"{indent}_lists[{lid}] = []")
            return

        if opcode == "data_addtolist":
            lid = self._const(fields["LIST"][1])
            val_expr, _, _, _ = self._emit_input(inputs["ITEM"], lines, indent)
            lines.append(f"{indent}_counts[{op_const}] += 1")
            tmp = self._temp()
            lines.append(f"{indent}{tmp} = _lists[{lid}]")
            lines.append(f"{indent}if len({tmp}) < {SCRATCH_LIST_LIMIT}: {tmp}.append({val_expr})")
            return

        if opcode == "data_replaceitemoflist":
            lid = self._const(fields["LIST"][1])
            lines.append(f"{indent}_counts[{op_const}] += 1")
            idx_expr, _, _, _ = self._emit_input(inputs["INDEX"], lines, indent)
            lst_tmp = self._temp()
            idx_tmp = self._temp()
            lines.append(f"{indent}{lst_tmp} = _lists[{lid}]")
            lines.append(f"{indent}{idx_tmp} = _to_index({idx_expr}, len({lst_tmp}))")
            val_expr, _, _, _ = self._emit_input(inputs["ITEM"], lines, indent)
            val_tmp = self._temp()
            lines.append(f"{indent}{val_tmp} = {val_expr}")
            lines.append(f"{indent}if {idx_tmp}: {lst_tmp}[{idx_tmp} - 1] = {val_tmp}")
            return

        if opcode == "data_deleteoflist":
            lid = self._const(fields["LIST"][1])
            idx_expr, _, _, _ = self._emit_input(inputs["INDEX"], lines, indent)
            lines.append(f"{indent}_counts[{op_const}] += 1")
            lst_tmp = self._temp()
            idx_tmp = self._temp()
            lines.append(f"{indent}{lst_tmp} = _lists[{lid}]")
            lines.append(f"{indent}{idx_tmp} = _to_index({idx_expr}, len({lst_tmp}), accept_all=True)")
            lines.append(f"{indent}if {idx_tmp} == 'all': _lists[{lid}] = []")
            lines.append(f"{indent}elif {idx_tmp}: {lst_tmp}.pop({idx_tmp} - 1)")
            return

        if opcode == "control_repeat":
            times_expr, _, _, _ = self._emit_input(inputs["TIMES"], lines, indent)
            lines.append(f"{indent}_counts[{op_const}] += 1")
            loop_var = f"_r{self._loop_seq}"
            self._loop_seq += 1
            lines.append(f"{indent}for {loop_var} in range(_sround({times_expr})):")
            self._emit_substack(self.emu._get_substack(inputs.get("SUBSTACK")), lines, indent + "    ")
            return

        if opcode == "control_for_each":
            var_id = fields["VARIABLE"][1]
            local = self._local_var(var_id, write=True)
            lines.append(f"{indent}_counts[{op_const}] += 1")
            fi = f"_fi{self._loop_seq}"
            ft = f"_ft{self._loop_seq}"
            self._loop_seq += 1
            lines.append(f"{indent}{fi} = 0")
            lines.append(f"{indent}while True:")
            times_expr, _, _, _ = self._emit_input(inputs["VALUE"], lines, indent + "    ")
            lines.append(f"{indent}    {ft} = {times_expr}")
            lines.append(f"{indent}    if {ft}.__class__ is not int and {ft}.__class__ is not float:")
            lines.append(f"{indent}        {ft} = _snum({ft})")
            lines.append(f"{indent}        if {ft} is None: break")
            lines.append(f"{indent}    if not {fi} < {ft}: break")
            lines.append(f"{indent}    {fi} += 1")
            lines.append(f"{indent}    {local} = {fi}")
            self._emit_write(var_id, local, lines, indent + "    ")
            self._emit_substack(self.emu._get_substack(inputs.get("SUBSTACK")), lines, indent + "    ")
            return

        if opcode == "control_repeat_until":
            lines.append(f"{indent}_counts[{op_const}] += 1")
            lines.append(f"{indent}while True:")
            cond_expr, _, _, _ = self._emit_input(inputs["CONDITION"], lines, indent + "    ")
            lines.append(f"{indent}    if _js_bool({cond_expr}): break")
            self._emit_substack(self.emu._get_substack(inputs.get("SUBSTACK")), lines, indent + "    ")
            return

        if opcode == "control_if":
            cond_expr, _, _, _ = self._emit_input(inputs["CONDITION"], lines, indent)
            lines.append(f"{indent}_counts[{op_const}] += 1")
            lines.append(f"{indent}if _js_bool({cond_expr}):")
            self._emit_substack(self.emu._get_substack(inputs.get("SUBSTACK")), lines, indent + "    ")
            return

        if opcode == "control_if_else":
            cond_expr, _, _, _ = self._emit_input(inputs["CONDITION"], lines, indent)
            lines.append(f"{indent}_counts[{op_const}] += 1")
            lines.append(f"{indent}if _js_bool({cond_expr}):")
            self._emit_substack(self.emu._get_substack(inputs.get("SUBSTACK")), lines, indent + "    ")
            lines.append(f"{indent}else:")
            self._emit_substack(self.emu._get_substack(inputs.get("SUBSTACK2")), lines, indent + "    ")
            return

        if opcode == "procedures_call":
            mutation = block.get("mutation", {})
            proccode = mutation.get("proccode")
            pc_const = self._const(proccode)
            argument_ids = json.loads(mutation.get("argumentids") or "[]")
            lines.append(f"{indent}_counts[{op_const}] += 1")
            lines.append(f"{indent}if {pc_const} not in _procs: raise ValueError({self._const(f'procedure not found: {proccode}')})")
            names = self.emu._argument_names(proccode) if argument_ids else {}
            arg_pairs = []
            for identifier in argument_ids:
                if identifier in inputs:
                    val_expr, _, _, _ = self._emit_input(inputs[identifier], lines, indent)
                    arg_pairs.append(f"{self._const(names.get(identifier))}: {val_expr}")
            lines.extend(self._flush_lines(indent))
            lines.append(f"{indent}_frames.append({{{', '.join(arg_pairs)}}})")
            lines.append(f"{indent}try:")
            lines.append(f"{indent}    _emu._exec_chain(_procs[{pc_const}])")
            lines.append(f"{indent}except _StopScript:")
            lines.append(f"{indent}    pass")
            lines.append(f"{indent}finally:")
            lines.append(f"{indent}    _frames.pop()")
            lines.extend(self._reload_lines(indent))
            return

        if opcode == "control_stop":
            option = fields["STOP_OPTION"][0]
            if option != "this script":
                raise NotImplementedError(f"stop {option} is not supported")
            lines.append(f"{indent}_counts[{op_const}] += 1")
            lines.extend(self._flush_lines(indent))
            # A hooked substack is called from its enclosing loop/branch, so
            # returning would only exit the substack instead of the procedure.
            lines.append(f"{indent}raise _StopScript" if self._is_substack else f"{indent}return")
            return

        if opcode == "looks_switchcostumeto":
            req_expr, _, _, _ = self._emit_input(inputs["COSTUME"], lines, indent)
            lines.append(f"{indent}_counts[{op_const}] += 1")
            lines.append(f"{indent}_emu._switch_costume({req_expr})")
            return

        if opcode in {"event_broadcast", "event_broadcastandwait"}:
            msg_expr, _, _, _ = self._emit_input(inputs["BROADCAST_INPUT"], lines, indent)
            lines.append(f"{indent}_counts[{op_const}] += 1")
            tmp = self._temp()
            lines.append(f"{indent}{tmp} = {msg_expr}")
            lines.append(f"{indent}_broadcasts.append({tmp})")
            lines.extend(self._flush_lines(indent))
            lines.append(
                f"{indent}if _emu.on_broadcast is not None: _emu.on_broadcast(str({tmp}))"
            )
            lines.append(f"{indent}else: _emu.broadcast(str({tmp}))")
            lines.extend(self._reload_lines(indent))
            return

        if opcode == "sensing_askandwait":
            q_expr, _, _, _ = self._emit_input(inputs["QUESTION"], lines, indent)
            lines.append(f"{indent}_counts[{op_const}] += 1")
            tmp = self._temp()
            lines.append(f"{indent}{tmp} = {q_expr}")
            lines.append(f"{indent}if _emu.on_ask is None: raise RuntimeError(f'ask and wait without an answer: {{{tmp}}}')")
            lines.extend(self._flush_lines(indent))
            lines.append(f"{indent}_answer[0] = _emu.on_ask({tmp})")
            lines.extend(self._reload_lines(indent))
            return

        if opcode == "sensing_resettimer":
            lines.append(f"{indent}_counts[{op_const}] += 1")
            lines.append(f"{indent}_timer_start[0] = _time_pc()")
            return

        if opcode in {"looks_say", "looks_think"}:
            msg_expr, _, _, _ = self._emit_input(inputs["MESSAGE"], lines, indent)
            lines.append(f"{indent}_counts[{op_const}] += 1")
            lines.append(f"{indent}_said.append({msg_expr})")
            return

        if opcode in {
            "procedures_definition", "procedures_prototype", "event_whenflagclicked",
            "event_whenbroadcastreceived", "event_whenkeypressed", "event_whenthisspriteclicked",
            "event_whenstageclicked",
        }:
            lines.append(f"{indent}_counts[{op_const}] += 1")
            return

        lines.append(f"{indent}_counts[{op_const}] += 1")
        lines.append(f"{indent}raise NotImplementedError({self._const(f'unknown opcode: {opcode}')})")

    def compile(self, start_id: str):
        parent_id = self.blocks[start_id].get("parent") if start_id in self.blocks else None
        parent_opcode = self.blocks.get(parent_id, {}).get("opcode") if isinstance(parent_id, str) else None
        if parent_id is not None:
            self._is_substack = parent_opcode != "procedures_definition"
        else:
            targets = getattr(self.emu, "_substack_targets", None)
            if targets is None:
                targets = {
                    spec[1]
                    for block in self.blocks.values()
                    if isinstance(block, dict)
                    for key in ("SUBSTACK", "SUBSTACK2")
                    for spec in (block.get("inputs", {}).get(key),)
                    if isinstance(spec, list) and len(spec) >= 2 and isinstance(spec[1], str)
                }
                self.emu._substack_targets = targets
            self._is_substack = start_id in targets
        self._scan_vars(start_id)
        if self._overflow:
            return None
        lines = ["def _run():"]
        lines.extend(self._reload_lines("    "))
        if self._written_vars and not self._sync_on_write:
            lines.append("    try:")
            self._emit_chain(start_id, lines, "        ")
            lines.extend(self._flush_lines("        "))
            lines.append("    except BaseException:")
            lines.extend(self._flush_lines("        "))
            lines.append("        raise")
        else:
            self._emit_chain(start_id, lines, "    ")
        try:
            exec("\n".join(lines), self.env)  # noqa: S102 - generated from fixed templates
        except IndentationError:
            # Deeply nested procedures past CPython's 100-level limit fall back cleanly.
            return None
        return self.env["_run"]


class _StopScript(Exception):
    """``stop this script``: ends the procedure running it, or the script."""


class _NameView:
    """Dict-like view that maps display names to underlying ID-keyed storage.

    Allows ``emu.lists["input"] = [...]`` while internally everything is
    stored by Scratch ID so that duplicate display names (e.g. two local
    ``_index_map`` lists) are kept separate.
    """

    def __init__(self, by_id: dict, name_to_ids: dict):
        self._by_id = by_id
        self._name_to_ids = name_to_ids

    def __getitem__(self, name):
        ids = self._name_to_ids.get(name, [])
        if not ids:
            raise KeyError(name)
        return self._by_id[ids[0]]

    def __setitem__(self, name, value):
        ids = self._name_to_ids.get(name, [])
        if not ids:
            raise KeyError(name)
        self._by_id[ids[0]] = value

    def get(self, name, default=None):
        try:
            return self[name]
        except KeyError:
            return default

    def __contains__(self, name):
        return name in self._name_to_ids


class ScratchEmulator:
    """Run one sprite's blocks.

    With ``stage``, the sprite also sees the stage's variables and lists, as
    in a Scratch project; :class:`ProjectEmulator` builds those for a whole
    ``.sb3``. ``on_broadcast`` is called with each broadcast message after it
    is recorded, ``on_ask`` with each ``ask and wait`` question to return the
    answer, and ``said`` records what ``say`` blocks showed.
    """

    def __init__(self, sprite: dict, *, stage: "ScratchEmulator | None" = None):
        self.name = sprite.get("name", "")
        self.blocks = sprite["blocks"]
        self._procedures = self._find_procedures()
        # The argument values of the procedure calls running, innermost last.
        self._arguments: list[dict] = []
        self.opcode_counts = Counter()
        self._costume_names = [
            costume.get("name", "") for costume in sprite.get("costumes", [])
        ]
        self._current_costume = int(sprite.get("currentCostume", 0))
        self.broadcasts = []
        self.on_broadcast = None
        self.on_ask = None
        self.said: list = []
        self._answer = stage._answer if stage is not None else [""]
        # One timer per project, as in Scratch: when it was last reset.
        self._timer_start = stage._timer_start if stage is not None else [time.perf_counter()]
        self._chains: dict = {}

        # Variables stored by ID; a sprite shares the stage's dictionaries,
        # since data IDs are unique across a project.
        self._vars = stage._vars if stage is not None else {}
        self._var_name_to_ids = {}
        for sid, entry in sprite.get("variables", {}).items():
            name, value = entry[0], _js_value(entry[1])
            self._vars[sid] = value
            self._var_name_to_ids.setdefault(name, []).append(sid)
        # The sprite's own data shadows stage data with the same name.
        for name, ids in (stage._var_name_to_ids if stage else {}).items():
            self._var_name_to_ids.setdefault(name, []).extend(ids)

        # Lists stored by ID
        self._lists = stage._lists if stage is not None else {}
        self._list_name_to_ids = {}
        for sid, entry in sprite.get("lists", {}).items():
            name, data = entry[0], [_js_value(value) for value in entry[1]]
            self._lists[sid] = data
            self._list_name_to_ids.setdefault(name, []).append(sid)
        for name, ids in (stage._list_name_to_ids if stage else {}).items():
            self._list_name_to_ids.setdefault(name, []).extend(ids)

        if not sprite.get("isStage"):
            self._add_unresolved_globals(stage)

        # Public name-based views for test convenience
        self.variables = _NameView(self._vars, self._var_name_to_ids)
        self.lists = _NameView(self._lists, self._list_name_to_ids)

    def _add_unresolved_globals(self, stage=None) -> None:
        """Create the variables and lists the blocks use without defining, as globals.

        A sprite loaded on its own is like one uploaded into an empty project:
        scratch-vm creates on the stage each variable or list its blocks
        refer to that neither it nor the stage defines (by its ID and name, a
        variable holding 0 and a list empty), and binds other references of
        the same name and type to it.
        """
        created: dict[tuple[str, str], str] = {}
        remap: dict[str, str] = {}
        for kind, holder, at, block in iter_references(self.blocks):
            name, identifier = holder[at], holder[at + 1]
            if kind == BROADCASTS or (at == 0 and identifier is None):
                continue
            if identifier in (self._vars if kind == VARIABLES else self._lists):
                continue
            if stage is not None:
                names = stage._var_name_to_ids if kind == VARIABLES else stage._list_name_to_ids
                if name in names:
                    remap[identifier] = names[name][0]
                    continue
                names[name] = [identifier]
            winner = created.setdefault((kind, name), identifier)
            if winner != identifier:
                remap[identifier] = winner
                continue
            if kind == VARIABLES:
                self._vars[identifier] = 0
                self._var_name_to_ids.setdefault(name, []).append(identifier)
            else:
                self._lists[identifier] = []
                self._list_name_to_ids.setdefault(name, []).append(identifier)
        if remap:
            from cattorch.scratch.remap import remap_ids

            self.blocks = remap_ids(self.blocks, remap)

    # ── The interface of an exported sprite ──────────────────────────────

    def public(self, name: str, *, is_list: bool = True) -> str:
        """The name a project uses for this exported sprite's ``name``, as built.

        A public list (``input``, ``cattorch token ids``) and a run-time
        variable (``cattorch status``) are globals, ``NAME input``,
        ``NAME status``; an internal name (``_...``), a constant
        (``cattorch max context``), and a name already global are as given.
        """
        from cattorch import interface

        if name.startswith((interface.INTERNAL_PREFIX, f"{self.name} ")):
            return name
        if is_list or name in interface.RUNTIME_VARIABLES:
            return interface.global_name(self.name, name)
        return name

    def write_public_list(self, name: str, values: list) -> None:
        """Fill an exported sprite's public list ``name`` (as built), shard by shard."""
        write_logical_list(self.lists, self.public(name), values)

    def read_public_list(self, name: str) -> list:
        """An exported sprite's public list ``name`` (as built), its shards joined."""
        return read_logical_list(self.lists, self.public(name))

    def status(self) -> str:
        """How the exported sprite's last call ended: its ``NAME status``."""
        from cattorch import interface

        return str(self.variables.get(
            self.public(interface.STATUS_VARIABLE, is_list=False), "missing runtime status",
        ))

    def call(self, block: str) -> None:
        """Run an exported sprite's ``block`` (``cattorch forward``) as a project does.

        It broadcasts ``NAME forward`` and waits: the ``when I receive``
        scripts run to their end.
        """
        from cattorch import interface

        message = interface.message(self.name, block)
        if not self._receivers(message):
            raise ValueError(f"nothing in sprite {self.name!r} receives {message!r}")
        self.broadcast(message)

    def _receivers(self, message: str) -> list[dict]:
        key = message.lower()
        return [
            block for block in self.blocks.values()
            if block.get("opcode") == "event_whenbroadcastreceived" and block.get("topLevel")
            and str(block["fields"]["BROADCAST_OPTION"][0]).lower() == key
        ]

    def broadcast(self, message: str) -> None:
        """Run this sprite's ``when I receive [message]`` scripts, one after another, to their end."""
        for hat in self._receivers(str(message)):
            with _deep_reporters():
                self._exec_script(hat.get("next"))

    def run(self, root_index: int = 0):
        """Run a top-level block stack.

        Parameters
        ----------
        root_index : int
            Which top-level stack to run (0-based). Default runs the first.
        """
        roots = self._find_roots()
        if root_index >= len(roots):
            raise ValueError(f"root_index {root_index} out of range, found {len(roots)} roots")
        with _deep_reporters():
            self._exec_script(roots[root_index])

    def run_procedure(self, name: str) -> None:
        """Run a named custom block without relying on top-level stack order."""
        if name not in self._procedures:
            available = ", ".join(sorted(self._procedures)) or "none"
            raise ValueError(f"procedure {name!r} not found; available: {available}")
        with _deep_reporters():
            self._exec_script(self._procedures[name])

    def _find_roots(self) -> list[str]:
        roots = [
            bid for bid in root_blocks(self.blocks)
            if self.blocks[bid].get("opcode") != "procedures_definition"
        ]
        if not roots:
            raise ValueError("no topLevel roots found")
        return roots

    def _argument_names(self, proccode: str) -> dict[str, str]:
        """Map the argument IDs of ``proccode``'s prototype to the argument names."""
        for block in self.blocks.values():
            mutation = block.get("mutation", {})
            if block.get("opcode") == "procedures_prototype" and mutation.get("proccode") == proccode:
                return dict(zip(
                    json.loads(mutation.get("argumentids") or "[]"),
                    json.loads(mutation.get("argumentnames") or "[]"),
                ))
        return {}

    def _find_procedures(self) -> dict[str, str | None]:
        procedures = {}
        for block in self.blocks.values():
            if block.get("opcode") != "procedures_definition":
                continue
            custom_input = block.get("inputs", {}).get("custom_block")
            if not custom_input or len(custom_input) < 2:
                continue
            prototype = self.blocks.get(custom_input[1])
            if prototype is None:
                continue
            proccode = prototype.get("mutation", {}).get("proccode")
            if proccode:
                procedures[proccode] = block.get("next")
        return procedures

    # ── Execution ────────────────────────────────────────────────────────
    #
    # Blocks are compiled once into Python closures, so a loop body runs as
    # direct calls instead of re-reading the block JSON on every iteration.
    # A chain is compiled the first time it runs and cached by its first
    # block; reporters evaluated through ``_eval_reporter`` compile afresh,
    # since tests may edit those blocks between calls.

    def _exec_script(self, block_id: str | None):
        """Run a script, or a procedure as a call to it does, to its end or ``stop``."""
        try:
            self._exec_chain(block_id)
        except _StopScript:
            pass

    def _exec_chain(self, block_id: str | None):
        if block_id is None:
            return
        chain = self._chains.get(block_id)
        if chain is None:
            chain = self._chains[block_id] = self._compile_chain(block_id)
        chain()

    def _compile_chain(self, block_id: str | None):
        if block_id is None:
            return _nothing
        compiled = _ProcedureCompiler(self).compile(block_id)
        if compiled is not None:
            return compiled
        statements = []
        while block_id is not None:
            block = self.blocks[block_id]
            statements.append(self._compile_block(block))
            block_id = block.get("next")
        statements = tuple(statements)
        if len(statements) == 1:
            return statements[0]

        def run():
            for statement in statements:
                statement()
        return run

    def _chain_runner(self, block_id: str | None):
        """The compiled chain at ``block_id``, a loop or branch body.

        Bodies nest as a tree, so they compile with their parent block;
        only procedure calls look their chain up when they run.
        """
        if block_id is None:
            return _nothing
        chain = self._chains.get(block_id)
        if chain is None:
            chain = self._chains[block_id] = self._compile_chain(block_id)
        return chain

    def _compile_block(self, block: dict):
        opcode = block["opcode"]
        inputs = block.get("inputs", {})
        fields = block.get("fields", {})
        counts = self.opcode_counts
        variables = self._vars
        lists = self._lists
        value_of = self._compile_input

        if opcode == "data_setvariableto":
            var_id = fields["VARIABLE"][1]
            value = value_of(inputs["VALUE"])

            def run():
                counts[opcode] += 1
                variables[var_id] = value()

        elif opcode == "data_changevariableby":
            var_id = fields["VARIABLE"][1]
            value = value_of(inputs["VALUE"])

            numeric = self._scratch_numeric

            def run():
                counts[opcode] += 1
                variables[var_id] = _js_value(numeric(variables[var_id]) + numeric(value()))

        elif opcode == "data_deletealloflist":
            list_id = fields["LIST"][1]

            def run():
                counts[opcode] += 1
                lists[list_id] = []

        elif opcode == "data_addtolist":
            list_id = fields["LIST"][1]
            value = value_of(inputs["ITEM"])

            def run():
                counts[opcode] += 1
                item = value()
                target = lists[list_id]
                if len(target) < SCRATCH_LIST_LIMIT:
                    target.append(item)

        elif opcode == "data_replaceitemoflist":
            list_id = fields["LIST"][1]
            index_of = value_of(inputs["INDEX"])
            value = value_of(inputs["ITEM"])
            to_index = self._list_index

            def run():
                counts[opcode] += 1
                target = lists[list_id]
                index = to_index(index_of(), len(target))
                item = value()
                if index:
                    target[index - 1] = item

        elif opcode == "data_deleteoflist":
            list_id = fields["LIST"][1]
            index_of = value_of(inputs["INDEX"])
            to_index = self._list_index

            def run():
                counts[opcode] += 1
                target = lists[list_id]
                index = to_index(index_of(), len(target), accept_all=True)
                if index == "all":
                    lists[list_id] = []
                elif index:
                    target.pop(index - 1)

        elif opcode == "control_repeat":
            times_of = value_of(inputs["TIMES"])
            body = self._chain_runner(self._get_substack(inputs.get("SUBSTACK")))
            scratch_round = self._scratch_round

            def run():
                counts[opcode] += 1
                for _ in range(scratch_round(times_of())):
                    body()

        elif opcode == "control_for_each":
            times_of = value_of(inputs["VALUE"])
            var_id = fields["VARIABLE"][1]
            body = self._chain_runner(self._get_substack(inputs.get("SUBSTACK")))

            number = self._scratch_number

            def run():
                # scratch-vm compares the count with Number(VALUE), evaluated
                # again before each iteration.
                counts[opcode] += 1
                index = 0
                while True:
                    times = times_of()
                    if times.__class__ is not int and times.__class__ is not float:
                        times = number(times)
                        if times is None:
                            break
                    if not index < times:
                        break
                    index += 1
                    variables[var_id] = index
                    body()

        elif opcode == "control_repeat_until":
            condition = value_of(inputs["CONDITION"])
            body = self._chain_runner(self._get_substack(inputs.get("SUBSTACK")))

            def run():
                counts[opcode] += 1
                while not _js_boolean(condition()):
                    body()

        elif opcode == "control_if":
            condition = value_of(inputs["CONDITION"])
            body = self._chain_runner(self._get_substack(inputs.get("SUBSTACK")))

            def run():
                counts[opcode] += 1
                if _js_boolean(condition()):
                    body()

        elif opcode == "control_if_else":
            condition = value_of(inputs["CONDITION"])
            body = self._chain_runner(self._get_substack(inputs.get("SUBSTACK")))
            other = self._chain_runner(self._get_substack(inputs.get("SUBSTACK2")))

            def run():
                counts[opcode] += 1
                if _js_boolean(condition()):
                    body()
                else:
                    other()

        elif opcode == "procedures_call":
            mutation = block.get("mutation", {})
            proccode = mutation.get("proccode")
            procedures = self._procedures
            exec_chain = self._exec_chain
            argument_ids = json.loads(mutation.get("argumentids") or "[]")
            names = self._argument_names(proccode) if argument_ids else {}
            arguments = [
                (names.get(identifier), value_of(inputs[identifier]))
                for identifier in argument_ids if identifier in inputs
            ]
            frames = self._arguments

            def run():
                counts[opcode] += 1
                if proccode not in procedures:
                    raise ValueError(f"procedure not found: {proccode}")
                frames.append({name: value() for name, value in arguments})
                try:
                    exec_chain(procedures[proccode])
                except _StopScript:
                    pass
                finally:
                    frames.pop()
        elif opcode == "control_stop":
            option = fields["STOP_OPTION"][0]
            if option != "this script":
                raise NotImplementedError(f"stop {option} is not supported")

            def run():
                counts[opcode] += 1
                raise _StopScript

        elif opcode == "looks_switchcostumeto":
            requested_of = value_of(inputs["COSTUME"])

            def run():
                counts[opcode] += 1
                self._switch_costume(requested_of())

        elif opcode in {"event_broadcast", "event_broadcastandwait"}:
            message = value_of(inputs["BROADCAST_INPUT"])
            broadcasts = self.broadcasts

            def run():
                counts[opcode] += 1
                sent = message()
                broadcasts.append(sent)
                # Receivers run to completion, as ``broadcast and wait`` does.
                if self.on_broadcast is not None:
                    self.on_broadcast(str(sent))
                else:
                    self.broadcast(str(sent))

        elif opcode == "sensing_askandwait":
            question = value_of(inputs["QUESTION"])
            answer = self._answer

            def run():
                counts[opcode] += 1
                asked = question()
                if self.on_ask is None:
                    raise RuntimeError(f"ask and wait without an answer: {asked}")
                answer[0] = self.on_ask(asked)

        elif opcode == "sensing_resettimer":
            started = self._timer_start

            def run():
                counts[opcode] += 1
                started[0] = time.perf_counter()

        elif opcode in {"looks_say", "looks_think"}:
            message = value_of(inputs["MESSAGE"])
            said = self.said

            def run():
                counts[opcode] += 1
                said.append(message())

        elif opcode in {
            "procedures_definition", "procedures_prototype", "event_whenflagclicked",
            "event_whenbroadcastreceived", "event_whenkeypressed", "event_whenthisspriteclicked",
            "event_whenstageclicked",
        }:
            # Definitions are metadata/entry points rather than executable
            # commands when encountered outside a procedure call.
            def run():
                counts[opcode] += 1

        else:
            def run():
                counts[opcode] += 1
                raise NotImplementedError(f"unknown opcode: {opcode}")
        return run

    def _switch_costume(self, requested) -> None:
        """scratch-vm's ``_setCostume``: a number is a position; text is a name
        (matched exactly), ``next costume``, ``previous costume``, or a number."""
        names = self._costume_names
        if requested.__class__ in (int, float) and requested is not True and (
            requested is not False
        ):
            self._set_costume(requested - 1)
            return
        text = _js_string(requested)
        if text in names:
            self._current_costume = names.index(text)
        elif text == "next costume":
            self._set_costume(self._current_costume + 1)
        elif text == "previous costume":
            self._set_costume(self._current_costume - 1)
        else:
            number = self._scratch_number(requested)
            whitespace = isinstance(requested, str) and requested.strip(_JS_WHITESPACE) == ""
            if number is not None and number == number and not whitespace:
                self._set_costume(number - 1)

    def _set_costume(self, index) -> None:
        """``RenderedTarget.setCostume``: rounded, wrapped into the costumes."""
        self._current_costume = _wrap_costume_index(index, len(self._costume_names))

    def _eval_reporter(self, block_id: str):
        """Evaluate a reporter block (one that returns a value)."""
        return self._compile_reporter(block_id)()

    def _compile_input(self, input_spec):
        """A closure returning the value of a Scratch input specification."""
        if input_spec is None:
            return _zero
        type_code = input_spec[0]
        if type_code == 1:
            # [1, literal] or [1, [type, value]], or [1, shadow_id] for a menu
            # such as a costume menu.
            if isinstance(input_spec[1], str) and input_spec[1] in self.blocks:
                return self._compile_reporter(input_spec[1])
            return self._compile_literal(input_spec[1])
        if type_code == 2:
            # [2, block_id] — block reference (used for SUBSTACK)
            return self._compile_reporter(input_spec[1])
        if type_code == 3:
            # [3, block_id_or_var_ref, fallback]
            ref = input_spec[1]
            if isinstance(ref, str):
                return self._compile_reporter(ref)
            if isinstance(ref, list):
                # Variable or list reference: [12, name, id] or [13, name, id]
                return self._compile_literal(ref)
            return self._compile_literal(input_spec[2]) if len(input_spec) > 2 else _zero
        return _zero

    def _compile_literal(self, spec):
        if not isinstance(spec, list):
            return _constant(self._to_number(spec))
        lit_type = spec[0]
        if lit_type in (4, 5, 6, 7, 8):
            return _constant(self._to_number(spec[1]))
        if lit_type in (10, 11):
            # String literal, or a broadcast menu [11, display_name, broadcast_id]
            return _constant(spec[1])
        if lit_type == 12:
            # Variable reference: [12, display_name, var_id]
            var_id = spec[2]
            get = self._vars.get
            return lambda: get(var_id, 0)
        if lit_type == 13:
            # List reference: [13, display_name, list_id]
            list_id = spec[2]
            get = self._lists.get
            return lambda: get(list_id, [])
        return _constant(self._to_number(spec[1]) if len(spec) > 1 else 0)

    def _compile_numeric(self, input_spec):
        """Like ``_compile_input``, cast with Scratch's numeric rules."""
        value = self._compile_input(input_spec)
        constant = getattr(value, "constant", _MISSING)
        if constant is not _MISSING:
            return _constant(self._scratch_numeric(constant))
        numeric = self._scratch_numeric

        # Scratch's Cast.toNumber turns NaN into 0, even for a number.
        def run():
            result = value()
            kind = result.__class__
            if kind is float or kind is int:
                return result if result == result else 0
            return numeric(result)
        return run

    def _compile_reporter(self, block_id: str):
        block = self.blocks[block_id]
        opcode = block["opcode"]
        reporter = self._build_reporter(block, opcode)
        counts = self.opcode_counts

        def counted():
            counts[opcode] += 1
            return reporter()

        if getattr(reporter, "numeric", False):
            counted.numeric = True
        if hasattr(reporter, "constant"):
            counted.constant = reporter.constant
        return counted

    def _build_reporter(self, block: dict, opcode: str):
        inputs = block.get("inputs", {})
        fields = block.get("fields", {})
        value_of = self._compile_input
        number_of = self._compile_numeric

        if opcode in _ARITHMETIC:
            if opcode in _SIMPLE_ARITHMETIC:
                return self._compile_arithmetic(
                    _SIMPLE_ARITHMETIC[opcode], inputs["NUM1"], inputs["NUM2"],
                )
            left = number_of(inputs["NUM1"])
            right = number_of(inputs["NUM2"])
            if opcode == "operator_mod":
                def mod():
                    return _scratch_mod(left(), right())
                mod.numeric = True
                return mod

            def divide():
                return _scratch_divide(left(), right())
            divide.numeric = True
            return divide

        if opcode in {"operator_equals", "operator_gt", "operator_lt"}:
            left = value_of(inputs["OPERAND1"])
            right = value_of(inputs["OPERAND2"])
            compare = self._scratch_compare
            if opcode == "operator_equals":
                return lambda: compare(left(), right()) == 0
            if opcode == "operator_gt":
                return lambda: compare(left(), right()) > 0
            return lambda: compare(left(), right()) < 0

        if opcode in {"operator_and", "operator_or"}:
            left = value_of(inputs["OPERAND1"])
            right = value_of(inputs["OPERAND2"])
            if opcode == "operator_and":
                def both():
                    a, b = left(), right()
                    return _js_boolean(a) and _js_boolean(b)
                return both

            def either():
                a, b = left(), right()
                return _js_boolean(a) or _js_boolean(b)
            return either

        if opcode == "operator_not":
            operand = value_of(inputs["OPERAND"])
            return lambda: not _js_boolean(operand())

        if opcode == "operator_mathop":
            result = self._compile_mathop(number_of(inputs["NUM"]), fields["OPERATOR"][0])
            result.numeric = True
            return result

        if opcode == "operator_round":
            value = number_of(inputs["NUM"])

            def round_half_up():
                return _sem.jsmath.round(value())
            round_half_up.numeric = True
            return round_half_up

        if opcode == "sensing_answer":
            answer = self._answer
            return lambda: answer[0]

        if opcode == "sensing_timer":
            started = self._timer_start
            return lambda: time.perf_counter() - started[0]

        if opcode == "sensing_dayssince2000":
            return lambda: (time.time() - _DAYS_EPOCH_UNIX) / _SECONDS_PER_DAY

        if opcode == "operator_random":
            low_of = value_of(inputs["FROM"])
            high_of = value_of(inputs["TO"])
            return lambda: _scratch_random(low_of(), high_of())

        if opcode == "argument_reporter_string_number":
            name = fields["VALUE"][0]
            frames = self._arguments

            def argument():
                # Scratch reports 0 for an argument outside its procedure.
                return frames[-1].get(name, 0) if frames else 0
            return argument

        if opcode == "data_itemoflist":
            list_id = fields["LIST"][1]
            index_of = value_of(inputs["INDEX"])
            lists = self._lists
            to_index = self._list_index

            def item():
                values = lists.get(list_id, ())
                index = to_index(index_of(), len(values))
                return values[index - 1] if index else ""
            return item

        if opcode == "data_lengthoflist":
            list_id = fields["LIST"][1]
            lists = self._lists
            return lambda: len(lists.get(list_id, ()))

        if opcode in ("data_itemnumoflist", "data_listcontainsitem"):
            list_id = fields["LIST"][1]
            item_of = value_of(inputs["ITEM"])
            lists = self._lists

            def item_number():
                return _list_item_num(lists.get(list_id, ()), item_of())
            return (lambda: bool(item_number())) if opcode == "data_listcontainsitem" else item_number

        if opcode == "operator_length":
            text = value_of(inputs["STRING"])
            return lambda: _utf16_length(_js_string(text()))

        if opcode == "operator_letter_of":
            letter_of = self._compile_numeric(inputs["LETTER"])
            text_of = value_of(inputs["STRING"])
            return lambda: _scratch_letter_of(letter_of(), text_of())

        if opcode == "operator_join":
            first = value_of(inputs["STRING1"])
            second = value_of(inputs["STRING2"])
            return lambda: _js_join(_js_string(first()), _js_string(second()))

        if opcode == "looks_costumenumbername":
            return lambda: self._current_costume + 1

        if opcode == "looks_costume":
            # The costume menu's shadow reports the chosen costume's name.
            return _constant(fields["COSTUME"][0])

        def unknown():
            raise NotImplementedError(f"unknown reporter opcode: {opcode}")
        return unknown

    def _compile_arithmetic(self, symbol: str, left_spec, right_spec):
        """``left symbol right`` with each operand cast only when it must be.

        Each operand is a constant, a closure that always returns a number,
        or one whose result needs Scratch's numeric cast; the closure for
        each combination is generated once and cached.
        """
        operands = []
        for spec in (left_spec, right_spec):
            value = self._compile_input(spec)
            constant = getattr(value, "constant", _MISSING)
            if constant is not _MISSING:
                operands.append(("const", self._scratch_numeric(constant)))
            elif getattr(value, "numeric", False):
                operands.append(("number", value))
            else:
                operands.append(("raw", value))
        key = (symbol, operands[0][0], operands[1][0])
        factory = _ARITHMETIC_FACTORIES.get(key)
        if factory is None:
            factory = _ARITHMETIC_FACTORIES[key] = _arithmetic_factory(*key)
        result = factory(operands[0][1], operands[1][1], self._scratch_numeric)
        result.numeric = True
        return result

    @staticmethod
    def _compile_mathop(value, op):
        return lambda: _scratch_mathop(op, value())

    def _get_substack(self, input_spec) -> str | None:
        """Extract a substack block ID from a SUBSTACK input."""
        if input_spec is None:
            return None
        # [2, block_id] or [3, block_id, null]
        if isinstance(input_spec[1], str):
            return input_spec[1]
        return None

    @classmethod
    def _list_index(cls, value, length: int, *, accept_all: bool = False):
        return _sem_list_index(value, length, accept_all=accept_all)

    @classmethod
    def _to_number(cls, value):
        return _sem_to_number(value)

    @staticmethod
    def _scratch_number(value):
        return _sem_number(value)

    @classmethod
    def _scratch_round(cls, value) -> int:
        return _sem_round(value)

    @classmethod
    def _scratch_compare(cls, left, right) -> float:
        return _sem_compare(left, right)

    @classmethod
    def _scratch_numeric(cls, value):
        return _sem_numeric(value)


class ProjectEmulator:
    """Run a whole Scratch project: the stage and its sprites, sharing stage data.

    Scripts run to completion one after another, so ``broadcast`` and
    ``broadcast and wait`` both behave like ``broadcast and wait``. ``answers``
    are returned in order to ``ask and wait`` blocks, whose questions collect
    in ``questions``.
    """

    def __init__(self, project, *, answers=()):
        if not isinstance(project, dict):
            import json
            import zipfile

            with zipfile.ZipFile(project) as archive:
                project = json.loads(archive.read("project.json"))
        targets = project["targets"]
        self.stage = ScratchEmulator(next(target for target in targets if target.get("isStage")))
        self.sprites = {
            target["name"]: ScratchEmulator(target, stage=self.stage)
            for target in targets if not target.get("isStage")
        }
        self.answers = list(answers)
        self.questions: list = []
        for emulator in self.targets:
            emulator.on_broadcast = self.broadcast
            emulator.on_ask = self._ask

    @property
    def targets(self) -> tuple[ScratchEmulator, ...]:
        return (self.stage, *self.sprites.values())

    def _run_hats(self, opcode, matches=lambda block: True) -> None:
        for emulator in self.targets:
            hats = [
                block for block in emulator.blocks.values()
                if block.get("opcode") == opcode and block.get("topLevel") and matches(block)
            ]
            for hat in hats:
                with _deep_reporters():
                    emulator._exec_script(hat.get("next"))

    def green_flag(self) -> None:
        self._run_hats("event_whenflagclicked")

    def broadcast(self, message: str) -> None:
        self._run_hats(
            "event_whenbroadcastreceived",
            lambda block: str(block["fields"]["BROADCAST_OPTION"][0]).lower() == message.lower(),
        )

    def press(self, key: str) -> None:
        self._run_hats(
            "event_whenkeypressed",
            lambda block: block["fields"]["KEY_OPTION"][0] in {key, "any"},
        )

    def _ask(self, question):
        self.questions.append(question)
        if not self.answers:
            raise RuntimeError(f"no answer left for {question!r}")
        return self.answers.pop(0)
