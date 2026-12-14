# SPDX-License-Identifier: (Apache-2.0 OR MIT)
# Copyright Everysk (2026)

# COD-21562: dumps() reserves the output space once for each container, and a
# value of unbounded size (str, Fragment, nested container, NumPy array, big
# integer) must leave free what the open containers still need. Each test puts
# the write position just under the capacity of the output buffer and then
# writes values that make no reservation of their own. With PYTHONMALLOC=debug
# a write after the end of the buffer ends the process when the result is
# released.

import dataclasses
import json

import pytest

import orjson

try:
    import numpy
except ImportError:
    numpy = None  # type: ignore

# the first output buffer is 4096 bytes less the header of a bytes object;
# the capacity then doubles
FIRST_CAPACITY = 4096 - 33
CAPACITIES = [FIRST_CAPACITY * 2**exp for exp in range(4)]
GAPS = [66, 70, 80, 100, 128, 150, 200, 290, 300, 400]
MIN_INT = -(2**63)


def _filler(capacity, gap):
    return "x" * (capacity - gap)


@pytest.mark.parametrize("capacity", CAPACITIES)
@pytest.mark.parametrize("gap", GAPS)
class TestWriterBounds:
    def test_fragment_then_ints_in_list(self, capacity, gap):
        filler = _filler(capacity, gap)
        value = [orjson.Fragment(json.dumps(filler)), *([MIN_INT] * 40)]
        assert orjson.loads(orjson.dumps(value)) == [filler, *([MIN_INT] * 40)]

    def test_fragment_then_ints_in_dict(self, capacity, gap):
        filler = _filler(capacity, gap)
        value: dict[str, object] = {"f": orjson.Fragment(json.dumps(filler))}
        expected = {"f": filler}
        for idx in range(40):
            value[str(idx)] = MIN_INT
            expected[str(idx)] = MIN_INT
        assert orjson.loads(orjson.dumps(value)) == expected

    def test_fragment_then_closing_delimiters(self, capacity, gap):
        filler = _filler(capacity, gap)
        value: object = [orjson.Fragment(json.dumps(filler))]
        expected: object = [filler]
        for idx in range(250):
            if idx % 2:
                value, expected = [value], [expected]
            else:
                value, expected = {"k": value}, {"k": expected}
        assert orjson.loads(orjson.dumps(value)) == expected

    def test_fragment_then_deep_closing_delimiters(self, capacity, gap):
        # CVE-2026-120505: the Fragment ends just under the capacity, after the
        # opening delimiters of 250 nested containers, and the 250 closing
        # delimiters follow it; 3.13.0 writes them past the end of the buffer
        def nest(inner):
            value: object = [inner]
            for idx in range(250):
                value = [value] if idx % 2 else {"k": value}
            return value

        prefix = orjson.dumps(nest(orjson.Fragment(b'""'))).index(b'""')
        filler = "x" * (capacity - gap - prefix - 2)
        output = orjson.dumps(nest(orjson.Fragment(json.dumps(filler))))
        assert orjson.loads(output) == nest(filler)

    def test_fragment_then_fixed_size_values(self, capacity, gap):
        filler = _filler(capacity, gap)
        tail: list[object] = [
            None,
            True,
            False,
            -1.2345678901234567e-300,
            MIN_INT,
            [],
            {},
        ] * 8
        value = [orjson.Fragment(json.dumps(filler)), *tail]
        assert orjson.loads(orjson.dumps(value)) == [filler, *tail]

    def test_fragment_then_ints_indent(self, capacity, gap):
        filler = _filler(capacity, gap)
        value = [[[orjson.Fragment(json.dumps(filler)), *([MIN_INT] * 40)]]]
        assert orjson.loads(orjson.dumps(value, option=orjson.OPT_INDENT_2)) == [
            [[filler, *([MIN_INT] * 40)]]
        ]

    def test_str_then_ints(self, capacity, gap):
        # a str reserves 8 bytes for each byte, so the filler is an eighth
        filler = "x" * ((capacity - gap) // 8)
        value = [filler, *([MIN_INT] * 40)]
        assert orjson.loads(orjson.dumps(value)) == value

    def test_fragment_then_ints_in_tuple(self, capacity, gap):
        filler = _filler(capacity, gap)
        value = (orjson.Fragment(json.dumps(filler)), *([MIN_INT] * 40))
        assert orjson.loads(orjson.dumps(value)) == [filler, *([MIN_INT] * 40)]

    @pytest.mark.parametrize(
        "option",
        [orjson.OPT_SORT_KEYS, orjson.OPT_NON_STR_KEYS],
        ids=["sort_keys", "non_str_keys"],
    )
    def test_fragment_then_ints_in_dict_option(self, capacity, gap, option):
        filler = _filler(capacity, gap)
        # "!" sorts before the digits, so the filler is the first value
        value: dict[str, object] = {"!": orjson.Fragment(json.dumps(filler))}
        expected = {"!": filler}
        for idx in range(40):
            value[str(idx)] = MIN_INT
            expected[str(idx)] = MIN_INT
        assert orjson.loads(orjson.dumps(value, option=option)) == expected

    def test_fragment_then_ints_in_dataclass(self, capacity, gap):
        filler = _filler(capacity, gap)
        fields = [("f", object)] + [(f"i{idx}", int) for idx in range(40)]
        cls = dataclasses.make_dataclass("Bounds", fields)
        value = cls(orjson.Fragment(json.dumps(filler)), *([MIN_INT] * 40))
        expected = {"f": filler, **{f"i{idx}": MIN_INT for idx in range(40)}}
        assert orjson.loads(orjson.dumps(value)) == expected

    def test_big_integer_then_ints(self, capacity, gap):
        # the int to str conversion of CPython has a limit of 4300 digits
        big = 10 ** min(capacity - gap, 4000)
        value = [big, *([MIN_INT] * 40)]
        output = orjson.dumps(value, option=orjson.OPT_BIG_INTEGER)
        assert output == b"[" + str(big).encode() + (b",%d" % MIN_INT) * 40 + b"]"

    @pytest.mark.skipif(numpy is None, reason="numpy is not installed")
    def test_numpy_array_then_ints(self, capacity, gap):
        # 25 bytes for each item with its separator
        array = numpy.full((capacity - gap) // 25, -1.2345678901234567e-300)
        value = [array, *([MIN_INT] * 40)]
        assert orjson.loads(orjson.dumps(value, option=orjson.OPT_SERIALIZE_NUMPY)) == [
            array.tolist(),
            *([MIN_INT] * 40),
        ]

    def test_default_fragment_then_ints(self, capacity, gap):
        filler = _filler(capacity, gap)

        class Custom:
            pass

        def default(obj):
            return orjson.Fragment(json.dumps(filler))

        value = [Custom(), *([MIN_INT] * 40)]
        assert orjson.loads(orjson.dumps(value, default=default)) == [
            filler,
            *([MIN_INT] * 40),
        ]


def test_small_output_is_exact():
    """The output of a small dumps() has its exact size and a terminator."""
    assert orjson.dumps({"a": 1}) == b'{"a":1}'
    assert orjson.dumps([], option=orjson.OPT_APPEND_NEWLINE) == b"[]\n"


def test_large_output_is_exact():
    value = list(range(100_000))
    assert orjson.dumps(value) == json.dumps(value, separators=(",", ":")).encode()


@pytest.mark.parametrize("length", [50, 100, 300])
def test_escaped_strs_then_floats(length):
    """CVE-2026-111186: strings that escape to 6 bytes for each byte use the
    space the list reserved for its later items, and the floats after them
    are written past the end of the buffer. 3.13.0 aborts here with
    PYTHONMALLOC=debug."""
    for count in range(1, 400):
        value = ["\x00" * length] * count + [-1.7976931348623157e308] * 300
        assert json.loads(orjson.dumps(value)) == value
