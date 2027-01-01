"""Canonical Scratch / JavaScript runtime semantics shared across cattorch.

Single source of truth for the numeric coercion, comparison, string, list
indexing, arithmetic, and math-op rules that ``scratch-vm`` implements, used
by both :mod:`cattorch.scratch.emulator` (interpretation and compiled
whole-procedure execution) and code generation helpers (such as
:mod:`cattorch.kernels.numerics` and :mod:`cattorch.projects.benchmark`).

Transcendental operations delegate to :mod:`cattorch.scratch.jsmath`, which
ports V8's ``fdlibm`` implementation bit-for-bit.
"""

from __future__ import annotations

import decimal
import math
import random
import re

from cattorch.scratch import jsmath

# Integers beyond this are IEEE-754 doubles in JavaScript, not exact.
EXACT_INTEGER = 2**53
# Upper bound for clamped non-finite repeat counts.
MAX_REPEAT_COUNT = 2**31
# Unix timestamp of 2000-01-01T00:00:00Z used by ``days since 2000``.
DAYS_EPOCH_UNIX = 946_684_800
SECONDS_PER_DAY = 86_400
# Scratch's ``log`` divides ``Math.log(n)`` by ``Math.LN10`` (not ``Math.log10``).
LN10 = 2.302585092994046
# ``scratch-vm`` rounds degree-based ``sin``/``cos``/``tan`` to 10 decimals.
TRIG_DECIMALS = 10

# Canonical text spellings Scratch produces for non-finite numbers.
NAN_TEXT = "NaN"
POS_INF_TEXT = "Infinity"
NEG_INF_TEXT = "-Infinity"

JS_RADIX_NUMBER = re.compile(r"0[xX][0-9a-fA-F]+|0[oO][0-7]+|0[bB][01]+")
# JavaScript's Number reads ASCII digits only (Python's \d matches any digit).
JS_DECIMAL_NUMBER = re.compile(
    r"[+-]?(?:Infinity|(?:[0-9]+\.?[0-9]*|\.[0-9]+)(?:[eE][+-]?[0-9]+)?)"
)
# What JavaScript's String.prototype.trim removes: WhiteSpace and
# LineTerminator. Python's str.strip differs (it strips \x1c-\x1f and \x85,
# and keeps \ufeff).
JS_WHITESPACE = (
    "\t\n\v\f\r \u00a0\u1680\u2000\u2001\u2002\u2003\u2004\u2005\u2006\u2007"
    "\u2008\u2009\u200a\u2028\u2029\u202f\u205f\u3000\ufeff"
)


def js_value(value):
    """A value loaded from a project as JavaScript holds it: a JSON integer
    past ``2**53`` is a double."""
    if value.__class__ is int and not -EXACT_INTEGER <= value <= EXACT_INTEGER:
        try:
            return float(value)
        except OverflowError:
            return math.inf if value > 0 else -math.inf
    return value


def js_number_string(number: float) -> str:
    """``String(number)`` in JavaScript (ECMAScript ``Number::toString``)."""
    if number != number:
        return NAN_TEXT
    if number in (math.inf, -math.inf):
        return POS_INF_TEXT if number > 0 else NEG_INF_TEXT
    if number == 0:
        return "0"
    sign = "-" if number < 0 else ""
    # repr gives the shortest digits that round-trip, as JavaScript uses.
    _, digit_tuple, exponent = decimal.Decimal(repr(abs(number))).as_tuple()
    digits = "".join(map(str, digit_tuple)).lstrip("0")
    stripped = digits.rstrip("0")
    exponent = int(exponent) + len(digits) - len(stripped)
    digits = stripped
    point = len(digits) + exponent
    k, n = len(digits), point
    if k <= n <= 21:
        text = digits + "0" * (n - k)
    elif 0 < n <= 21:
        text = f"{digits[:n]}.{digits[n:]}"
    elif -6 < n <= 0:
        text = "0." + "0" * -n + digits
    else:
        power = f"e{'+' if n - 1 >= 0 else '-'}{abs(n - 1)}"
        text = (digits if k == 1 else f"{digits[0]}.{digits[1:]}") + power
    return sign + text


def js_string(value) -> str:
    """``Cast.toString``: JavaScript's ``String(value)``."""
    kind = value.__class__
    if kind is str:
        return value
    if kind is bool:
        return "true" if value else "false"
    if kind is int:
        return str(value) if -EXACT_INTEGER <= value <= EXACT_INTEGER else (
            js_number_string(js_value(value))
        )
    if kind is float:
        if value.is_integer() and abs(value) <= EXACT_INTEGER:
            return str(int(value))
        return js_number_string(value)
    return str(value)


def js_boolean(value) -> bool:
    """``Cast.toBoolean``: the strings ``""``, ``"0"`` and ``"false"`` are false."""
    if value is True or value is False:
        return value
    if value.__class__ is str:
        return not (value == "" or value == "0" or value.lower() == "false")
    return bool(value) and value == value


def has_astral(text: str) -> bool:
    """Whether ``text`` has characters JavaScript stores as two UTF-16 units."""
    return not text.isascii() and max(text) > "\uffff"


def utf16_length(text: str) -> int:
    """JavaScript's ``text.length``: UTF-16 code units, not characters."""
    if not has_astral(text):
        return len(text)
    return len(text.encode("utf-16-le", "surrogatepass")) // 2


def utf16_unit(text: str, index: int) -> str:
    """JavaScript's ``text.charAt(index)``: one UTF-16 code unit."""
    if not has_astral(text):
        return text[index]
    units = text.encode("utf-16-le", "surrogatepass")
    return units[2 * index:2 * index + 2].decode("utf-16-le", "surrogatepass")


def js_join(left: str, right: str) -> str:
    """Concatenate as JavaScript does: two halves of a surrogate pair make one character."""
    if (
        left and right and "\ud800" <= left[-1] <= "\udbff" and "\udc00" <= right[0] <= "\udfff"
    ):
        pair = (left[-1] + right[0]).encode("utf-16-le", "surrogatepass").decode("utf-16-le")
        return left[:-1] + pair + right[1:]
    return left + right


def utf16_key(text: str) -> bytes:
    """A key ordering strings as JavaScript's ``<`` does, by UTF-16 code units."""
    return text.encode("utf-16-be", "surrogatepass")


def js_lower(text: str) -> str:
    """JavaScript's ``toLowerCase``."""
    return text.lower()


def js_is_int(value) -> bool:
    """``Cast.isInt``, which ``pick random`` reads its raw bounds with."""
    if value is True or value is False:
        return True
    if value.__class__ in (int, float):
        return value != value or (abs(value) < 1e21 and float(value).is_integer())
    if value.__class__ is str:
        return "." not in value
    return False


def scratch_number(value):
    """Convert to a number as JavaScript's ``Number`` does.

    Returns ``None`` if the value cannot be cast. Empty and whitespace-only
    strings are ``0``, and ``0x``, ``0o`` and ``0b`` prefixes and ``Infinity``
    are read; Python's ``inf``, ``nan``, non-ASCII digits and digit underscores
    are not. Integers past ``2**53`` are doubles, as in JavaScript.
    """
    kind = value.__class__
    if kind is float:
        return value
    if kind is int or kind is bool:
        value = int(value)
        if -EXACT_INTEGER <= value <= EXACT_INTEGER:
            return value
        return js_value(value)
    if kind is not str:
        return None
    stripped = value.strip(JS_WHITESPACE)
    if stripped == "":
        return 0
    if JS_RADIX_NUMBER.fullmatch(stripped):
        whole = int(stripped, 0)
        return float(js_value(whole))
    if JS_DECIMAL_NUMBER.fullmatch(stripped):
        return float(stripped)
    return None


def scratch_numeric(value):
    """``Cast.toNumber``: what can't be read as a number, and ``NaN``, is ``0``."""
    converted = scratch_number(value)
    return 0 if converted is None or converted != converted else converted


def to_number(value):
    """A literal as the number it spells, when that loses nothing.

    ``scratch-vm`` keeps a number field's text as it is and casts it where
    it's used. Reading it as a number once is faster, and only when the
    number turns back into the same text (``"10"``, not ``"1.0"`` or ``"1e3"``)
    does it make no difference anywhere.
    """
    if not isinstance(value, str):
        return js_value(value)
    number = scratch_number(value)
    if number is None or number != number or value.strip(JS_WHITESPACE) != value:
        return value
    if abs(number) >= 1e21 and math.isfinite(number):
        return value
    if math.isfinite(number) and number == int(number) and abs(number) <= EXACT_INTEGER:
        number = int(number)
    return number if js_string(number) == value else value


def scratch_round(value) -> int:
    """Round a loop count like ``Math.round(Cast.toNumber(value))``."""
    number = scratch_numeric(value)
    if not math.isfinite(number):
        return 0 if math.isnan(number) or number < 0 else MAX_REPEAT_COUNT
    return int(jsmath.round(number))


def scratch_compare(left, right) -> float:
    """Compare like the Scratch VM's ``Cast.compare``.

    Empty and whitespace-only strings are not numbers here, so ``""`` is not
    equal to ``0``. Non-numeric values compare as lowercase strings.
    """
    def is_whitespace(value):
        return isinstance(value, str) and value.strip(JS_WHITESPACE) == ""

    left_number = scratch_number(left)
    right_number = scratch_number(right)
    if left_number == 0 and is_whitespace(left):
        left_number = None
    elif right_number == 0 and is_whitespace(right):
        right_number = None
    if (
        left_number is None or right_number is None
        or math.isnan(left_number) or math.isnan(right_number)
    ):
        left_text = js_lower(js_string(left))
        right_text = js_lower(js_string(right))
        if has_astral(left_text) or has_astral(right_text):
            # JavaScript orders strings by UTF-16 code units.
            left_text, right_text = utf16_key(left_text), utf16_key(right_text)
        return (left_text > right_text) - (left_text < right_text)
    if left_number == right_number:
        return 0
    return left_number - right_number


def list_index(value, length: int, *, accept_all: bool = False):
    """``Cast.toListIndex``: a 1-based index into a list of ``length``, or ``0``
    when it is invalid; ``"all"`` when ``accept_all`` and it says so."""
    if value.__class__ is not int and value.__class__ is not float:
        if value == "all":
            return "all" if accept_all else 0
        if value == "last":
            return length
        if value in ("random", "any"):
            return random.randint(1, length) if length else 0
    number = scratch_numeric(value)
    if not math.isfinite(number):
        return 0
    index = math.floor(number)
    return index if 1 <= index <= length else 0


def scratch_mod(a, b):
    """``operator_mod``: truncated remainder adjusted to the sign of ``b``."""
    if (
        a.__class__ is int and b.__class__ is int and b != 0
        and -EXACT_INTEGER <= a <= EXACT_INTEGER
    ):
        remainder = a % b
        return -0.0 if remainder == 0 and a < 0 else remainder
    if b == 0 or not math.isfinite(a) or b != b:
        return math.nan
    result = math.fmod(a, b)
    return result + b if result / b < 0 else result


def scratch_divide(a, b):
    """``operator_divide``: IEEE-754 division returning ``NaN`` / signed ``inf``."""
    if b != 0:
        return a / b
    if a == 0 or a != a:
        return math.nan
    return math.copysign(math.inf, a * math.copysign(1, b))


def scratch_random(low_value, high_value):
    """``operator_random``: integer or float draw based on ``Cast.isInt`` of raw bounds."""
    low, high = scratch_numeric(low_value), scratch_numeric(high_value)
    low, high = min(low, high), max(low, high)
    if low == high:
        return low
    if js_is_int(low_value) and js_is_int(high_value):
        return low + math.floor(random.random() * (high + 1 - low))
    return random.random() * (high - low) + low


def scratch_letter_of(index_value, text_value) -> str:
    """``operator_letter_of``: 1-based UTF-16 code unit access."""
    index = index_value - 1
    string = js_string(text_value)
    if index < 0 or index >= utf16_length(string):
        return ""
    return utf16_unit(string, int(index))


def scratch_mathop(op: str, value):
    """``operator_mathop`` matching ``scratch-vm`` and V8's ``fdlibm`` bit-for-bit."""
    if op == "abs":
        return abs(value)
    if op == "floor":
        return jsmath.floor(value)
    if op == "ceiling":
        return jsmath.ceil(value)
    if op == "sqrt":
        return math.sqrt(value) if value >= 0 else math.nan
    if op == "ln":
        return jsmath.log(float(value))
    if op == "log":
        return jsmath.log(float(value)) / LN10
    if op == "e ^":
        return jsmath.exp(float(value))
    if op == "10 ^":
        return jsmath.pow(10.0, float(value))
    if op == "sin":
        return jsmath.to_fixed(jsmath.sin(math.pi * float(value) / 180), TRIG_DECIMALS)
    if op == "cos":
        return jsmath.to_fixed(jsmath.cos(math.pi * float(value) / 180), TRIG_DECIMALS)
    if op == "tan":
        number = float(value)
        if not math.isfinite(number):
            return math.nan
        angle = math.fmod(number, 360)
        if angle in {90, -270}:
            return math.inf
        if angle in {-90, 270}:
            return -math.inf
        return jsmath.to_fixed(jsmath.tan(math.pi * angle / 180), TRIG_DECIMALS)
    if op == "asin":
        return jsmath.asin(float(value)) * 180 / math.pi
    if op == "acos":
        return jsmath.acos(float(value)) * 180 / math.pi
    if op == "atan":
        return jsmath.atan(float(value)) * 180 / math.pi
    raise NotImplementedError(f"unknown mathop: {op}")


def wrap_costume_index(index, count: int):
    """``RenderedTarget.setCostume`` wrapping using double arithmetic."""
    if not math.isfinite(index):
        index = 0
    index = float(jsmath.round(index))
    if not count:
        return 0
    wrapped = index - float(math.floor(index / count)) * count
    return int(wrapped) if abs(wrapped) <= EXACT_INTEGER else wrapped


def list_item_num(values, wanted) -> int:
    """``data_itemnumoflist``: 1-based match using ``Cast.compare``, or ``0``."""
    for index, value in enumerate(values):
        if scratch_compare(value, wanted) == 0:
            return index + 1
    return 0


__all__ = [
    "DAYS_EPOCH_UNIX", "EXACT_INTEGER", "JS_DECIMAL_NUMBER", "JS_RADIX_NUMBER",
    "JS_WHITESPACE", "LN10", "MAX_REPEAT_COUNT", "NAN_TEXT", "NEG_INF_TEXT",
    "POS_INF_TEXT", "SECONDS_PER_DAY", "TRIG_DECIMALS",
    "has_astral", "js_boolean", "js_is_int", "js_join", "js_lower",
    "js_number_string", "js_string", "js_value", "list_index", "list_item_num",
    "scratch_compare", "scratch_divide", "scratch_letter_of", "scratch_mathop",
    "scratch_mod", "scratch_number", "scratch_numeric", "scratch_random",
    "scratch_round", "to_number", "utf16_key", "utf16_length", "utf16_unit",
    "wrap_costume_index",
]
