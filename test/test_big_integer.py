# SPDX-License-Identifier: (Apache-2.0 OR MIT)


import dataclasses
import subprocess
import sys
import uuid
import zoneinfo
from datetime import datetime, timezone

import pytest

import orjson

from .util import numpy


class TestBigIntegerTests:
    def test_big_integer_dumps(self):
        """
        Big integers are serialized as strings
        """

        with pytest.raises(TypeError):
            orjson.dumps(100000000000000000001)

        with pytest.raises(TypeError):
            orjson.dumps(-100000000000000000001)

        assert (
            orjson.dumps(100000000000000000001, option=orjson.OPT_BIG_INTEGER)
            == b"100000000000000000001"
        )
        assert (
            orjson.dumps(-100000000000000000001, option=orjson.OPT_BIG_INTEGER)
            == b"-100000000000000000001"
        )

    def test_big_integer_loads(self):
        """
        Big integers are deserialized as integers
        """

        assert orjson.loads(b"10000000000000000000") == 10000000000000000000
        assert orjson.loads(b"-10000000000000000000") == -10000000000000000000

        assert (
            orjson.loads(b"100000000000000000001", option=orjson.OPT_BIG_INTEGER)
            == 100000000000000000001
        )
        assert (
            orjson.loads(b"-100000000000000000001", option=orjson.OPT_BIG_INTEGER)
            == -100000000000000000001
        )

    def test_big_integers_dict_key_dumps(self):
        """
        Big integers as dict keys are serialized as strings
        """

        with pytest.raises(TypeError):
            orjson.dumps({100000000000000000001: True}, option=orjson.OPT_NON_STR_KEYS)

        with pytest.raises(TypeError):
            orjson.dumps({-100000000000000000001: True}, option=orjson.OPT_NON_STR_KEYS)

        assert (
            orjson.dumps(
                {100000000000000000001: True},
                option=orjson.OPT_NON_STR_KEYS | orjson.OPT_BIG_INTEGER,
            )
            == b'{"100000000000000000001":true}'
        )
        assert (
            orjson.dumps(
                {-100000000000000000001: True},
                option=orjson.OPT_NON_STR_KEYS | orjson.OPT_BIG_INTEGER,
            )
            == b'{"-100000000000000000001":true}'
        )

    def test_big_integers_dict_key_loads(self):
        """
        Big integers as dict keys are deserialized as integers
        """
        assert orjson.loads(b'{"10000000000000000000":true}') == {
            "10000000000000000000": True,
        }
        assert orjson.loads(b'{"-10000000000000000000":true}') == {
            "-10000000000000000000": True,
        }

        assert orjson.loads(b'{"100000000000000000001":true}') == {
            "100000000000000000001": True,
        }
        assert orjson.loads(b'{"-100000000000000000001":true}') == {
            "-100000000000000000001": True,
        }

        with pytest.raises(orjson.JSONDecodeError):
            orjson.loads(b"{10000000000000000000:true}")

    def test_big_integer_flag_combination_1(self):
        """
        OPT_BIG_INTEGER can be combined with other options 1
        """

        # OPT_INDENT_2
        assert (
            orjson.dumps(
                100000000000000000001,
                option=orjson.OPT_BIG_INTEGER | orjson.OPT_INDENT_2,
            )
            == b"100000000000000000001"
        )
        assert (
            orjson.dumps(
                -100000000000000000001,
                option=orjson.OPT_BIG_INTEGER | orjson.OPT_INDENT_2,
            )
            == b"-100000000000000000001"
        )

        # OPT_INDENT_2 for dict
        assert (
            orjson.dumps(
                {"key": 100000000000000000001},
                option=orjson.OPT_BIG_INTEGER | orjson.OPT_INDENT_2,
            )
            == b'{\n  "key": 100000000000000000001\n}'
        )
        assert (
            orjson.dumps(
                {"key": -100000000000000000001},
                option=orjson.OPT_BIG_INTEGER | orjson.OPT_INDENT_2,
            )
            == b'{\n  "key": -100000000000000000001\n}'
        )

        # OPT_INDENT_2 for list
        assert (
            orjson.dumps(
                [100000000000000000001],
                option=orjson.OPT_BIG_INTEGER | orjson.OPT_INDENT_2,
            )
            == b"[\n  100000000000000000001\n]"
        )
        assert (
            orjson.dumps(
                [-100000000000000000001],
                option=orjson.OPT_BIG_INTEGER | orjson.OPT_INDENT_2,
            )
            == b"[\n  -100000000000000000001\n]"
        )

        # OPT_NON_STR_KEYS
        assert (
            orjson.dumps(
                1234567890123456789012345678901234567890,
                option=orjson.OPT_BIG_INTEGER | orjson.OPT_NON_STR_KEYS,
            )
            == b"1234567890123456789012345678901234567890"
        )
        assert (
            orjson.dumps(
                [1234567890123456789012345678901234567890],
                option=orjson.OPT_BIG_INTEGER | orjson.OPT_NON_STR_KEYS,
            )
            == b"[1234567890123456789012345678901234567890]"
        )
        assert (
            orjson.dumps(
                {100000000000000000001: True},
                option=orjson.OPT_BIG_INTEGER | orjson.OPT_NON_STR_KEYS,
            )
            == b'{"100000000000000000001":true}'
        )
        assert (
            orjson.dumps(
                {-100000000000000000001: True},
                option=orjson.OPT_BIG_INTEGER | orjson.OPT_NON_STR_KEYS,
            )
            == b'{"-100000000000000000001":true}'
        )
        assert (
            orjson.dumps(
                {100000000000000000001: True},
                option=orjson.OPT_BIG_INTEGER
                | orjson.OPT_INDENT_2
                | orjson.OPT_NON_STR_KEYS,
            )
            == b'{\n  "100000000000000000001": true\n}'
        )
        assert (
            orjson.dumps(
                {-100000000000000000001: True},
                option=orjson.OPT_BIG_INTEGER
                | orjson.OPT_INDENT_2
                | orjson.OPT_NON_STR_KEYS,
            )
            == b'{\n  "-100000000000000000001": true\n}'
        )

        # OPT_SORT_KEYS for dict with non-str keys
        assert (
            orjson.dumps(
                100000000000000000001,
                option=orjson.OPT_BIG_INTEGER | orjson.OPT_SORT_KEYS,
            )
            == b"100000000000000000001"
        )
        assert (
            orjson.dumps(
                -100000000000000000001,
                option=orjson.OPT_BIG_INTEGER | orjson.OPT_SORT_KEYS,
            )
            == b"-100000000000000000001"
        )
        assert (
            orjson.dumps(
                {100000000000000000001: True, -100000000000000000001: False},
                option=orjson.OPT_BIG_INTEGER
                | orjson.OPT_SORT_KEYS
                | orjson.OPT_NON_STR_KEYS,
            )
            == b'{"-100000000000000000001":false,"100000000000000000001":true}'
        )

        # OPT_APPEND_NEWLINE
        assert (
            orjson.dumps(
                100000000000000000001,
                option=orjson.OPT_BIG_INTEGER | orjson.OPT_APPEND_NEWLINE,
            )
            == b"100000000000000000001\n"
        )
        assert (
            orjson.dumps(
                -100000000000000000001,
                option=orjson.OPT_BIG_INTEGER | orjson.OPT_APPEND_NEWLINE,
            )
            == b"-100000000000000000001\n"
        )

        # OPT_APPEND_NEWLINE for dict
        assert (
            orjson.dumps(
                {"key": 100000000000000000001},
                option=orjson.OPT_BIG_INTEGER | orjson.OPT_APPEND_NEWLINE,
            )
            == b'{"key":100000000000000000001}\n'
        )
        assert (
            orjson.dumps(
                {"key": -100000000000000000001},
                option=orjson.OPT_BIG_INTEGER | orjson.OPT_APPEND_NEWLINE,
            )
            == b'{"key":-100000000000000000001}\n'
        )

        # OPT_APPEND_NEWLINE for list
        assert (
            orjson.dumps(
                [100000000000000000001],
                option=orjson.OPT_BIG_INTEGER | orjson.OPT_APPEND_NEWLINE,
            )
            == b"[100000000000000000001]\n"
        )
        assert (
            orjson.dumps(
                [-100000000000000000001],
                option=orjson.OPT_BIG_INTEGER | orjson.OPT_APPEND_NEWLINE,
            )
            == b"[-100000000000000000001]\n"
        )

    def test_big_integer_flag_combination_2(self):
        """
        OPT_BIG_INTEGER can be combined with other options 2
        """

        # OPT_NAIVE_UTC
        assert (
            orjson.dumps(
                100000000000000000001,
                option=orjson.OPT_BIG_INTEGER | orjson.OPT_NAIVE_UTC,
            )
            == b"100000000000000000001"
        )
        assert (
            orjson.dumps(
                -100000000000000000001,
                option=orjson.OPT_BIG_INTEGER | orjson.OPT_NAIVE_UTC,
            )
            == b"-100000000000000000001"
        )
        assert (
            orjson.dumps(
                datetime(2023, 1, 1, 12, 0, 0),
                option=orjson.OPT_BIG_INTEGER | orjson.OPT_NAIVE_UTC,
            )
            == b'"2023-01-01T12:00:00+00:00"'
        )

        # OPT_UTC_Z with datetime
        assert (
            orjson.dumps(
                datetime(2023, 1, 1, 12, 0, 0, tzinfo=timezone.utc),
                option=orjson.OPT_BIG_INTEGER | orjson.OPT_UTC_Z,
            )
            == b'"2023-01-01T12:00:00Z"'
        )

        # OPT_OMIT_MICROSECONDS
        assert (
            orjson.dumps(
                100000000000000000001,
                option=orjson.OPT_BIG_INTEGER | orjson.OPT_OMIT_MICROSECONDS,
            )
            == b"100000000000000000001"
        )
        assert (
            orjson.dumps(
                -100000000000000000001,
                option=orjson.OPT_BIG_INTEGER | orjson.OPT_OMIT_MICROSECONDS,
            )
            == b"-100000000000000000001"
        )
        assert (
            orjson.dumps(
                datetime(2023, 1, 1, 12, 0, 0, tzinfo=timezone.utc),
                option=orjson.OPT_BIG_INTEGER | orjson.OPT_OMIT_MICROSECONDS,
            )
            == b'"2023-01-01T12:00:00+00:00"'
        )

        # OPT_PASSTHROUGH_DATETIME
        assert (
            orjson.dumps(
                100000000000000000001,
                option=orjson.OPT_BIG_INTEGER | orjson.OPT_PASSTHROUGH_DATETIME,
            )
            == b"100000000000000000001"
        )
        assert (
            orjson.dumps(
                -100000000000000000001,
                option=orjson.OPT_BIG_INTEGER | orjson.OPT_PASSTHROUGH_DATETIME,
            )
            == b"-100000000000000000001"
        )

        with pytest.raises(TypeError):
            orjson.dumps(
                datetime(2023, 1, 1, 12, 0, 0, tzinfo=timezone.utc),
                option=orjson.OPT_BIG_INTEGER | orjson.OPT_PASSTHROUGH_DATETIME,
            )

        def default(obj):
            if isinstance(obj, datetime):
                return obj.strftime("%a, %d %b %Y %H:%M:%S GMT")
            raise TypeError

        assert (
            orjson.dumps(
                datetime(1970, 1, 1),
                option=orjson.OPT_BIG_INTEGER | orjson.OPT_PASSTHROUGH_DATETIME,
                default=default,
            )
            == b'"Thu, 01 Jan 1970 00:00:00 GMT"'
        )

    def test_big_integer_flag_combination_3(self):
        """
        OPT_BIG_INTEGER can be combined with other options 3
        """

        # OPT_UTC_Z
        assert (
            orjson.dumps(
                100000000000000000001,
                option=orjson.OPT_BIG_INTEGER | orjson.OPT_UTC_Z,
            )
            == b"100000000000000000001"
        )
        assert (
            orjson.dumps(
                -100000000000000000001,
                option=orjson.OPT_BIG_INTEGER | orjson.OPT_UTC_Z,
            )
            == b"-100000000000000000001"
        )
        assert (
            orjson.dumps(
                datetime(1970, 1, 1, 0, 0, 0, tzinfo=zoneinfo.ZoneInfo("UTC")),
                option=orjson.OPT_BIG_INTEGER | orjson.OPT_UTC_Z,
            )
            == b'"1970-01-01T00:00:00Z"'
        )

        # OPT_PASSTHROUGH_SUBCLASS
        assert (
            orjson.dumps(
                100000000000000000001,
                option=orjson.OPT_BIG_INTEGER | orjson.OPT_PASSTHROUGH_SUBCLASS,
            )
            == b"100000000000000000001"
        )
        assert (
            orjson.dumps(
                -100000000000000000001,
                option=orjson.OPT_BIG_INTEGER | orjson.OPT_PASSTHROUGH_SUBCLASS,
            )
            == b"-100000000000000000001"
        )

    def test_big_integer_flag_combination_4(self):
        class Secret(str):
            pass

        def default(obj):
            if isinstance(obj, Secret):
                return "******"
            raise TypeError

        assert (
            orjson.dumps(
                Secret("zxc"),
                option=orjson.OPT_BIG_INTEGER | orjson.OPT_PASSTHROUGH_SUBCLASS,
                default=default,
            )
            == b'"******"'
        )

        # OPT_PASSTHROUGH_DATACLASS
        assert (
            orjson.dumps(
                100000000000000000001,
                option=orjson.OPT_BIG_INTEGER | orjson.OPT_PASSTHROUGH_DATACLASS,
            )
            == b"100000000000000000001"
        )
        assert (
            orjson.dumps(
                -100000000000000000001,
                option=orjson.OPT_BIG_INTEGER | orjson.OPT_PASSTHROUGH_DATACLASS,
            )
            == b"-100000000000000000001"
        )

    def test_big_integer_flag_combination_5(self):
        @dataclasses.dataclass
        class User:
            id: str
            name: str
            password: str

        def default(obj):
            if isinstance(obj, User):
                return {"id": obj.id, "name": obj.name}
            raise TypeError

        assert (
            orjson.dumps(
                User("3b1", "asd", "zxc"),
                option=orjson.OPT_BIG_INTEGER | orjson.OPT_PASSTHROUGH_DATACLASS,
                default=default,
            )
            == b'{"id":"3b1","name":"asd"}'
        )

    def test_big_integer_flag_combination_6(self):
        """
        OPT_BIG_INTEGER can be combined with other options 4
        """

        # OPT_SERIALIZE_DATACLASS
        assert (
            orjson.dumps(
                100000000000000000001,
                option=orjson.OPT_BIG_INTEGER | orjson.OPT_SERIALIZE_DATACLASS,
            )
            == b"100000000000000000001"
        )
        assert (
            orjson.dumps(
                -100000000000000000001,
                option=orjson.OPT_BIG_INTEGER | orjson.OPT_SERIALIZE_DATACLASS,
            )
            == b"-100000000000000000001"
        )

        # OPT_SERIALIZE_NUMPY
        assert (
            orjson.dumps(
                100000000000000000001,
                option=orjson.OPT_BIG_INTEGER | orjson.OPT_SERIALIZE_NUMPY,
            )
            == b"100000000000000000001"
        )
        assert (
            orjson.dumps(
                -100000000000000000001,
                option=orjson.OPT_BIG_INTEGER | orjson.OPT_SERIALIZE_NUMPY,
            )
            == b"-100000000000000000001"
        )

        # OPT_SERIALIZE_UUID
        assert (
            orjson.dumps(
                100000000000000000001,
                option=orjson.OPT_BIG_INTEGER | orjson.OPT_SERIALIZE_UUID,
            )
            == b"100000000000000000001"
        )
        assert (
            orjson.dumps(
                -100000000000000000001,
                option=orjson.OPT_BIG_INTEGER | orjson.OPT_SERIALIZE_UUID,
            )
            == b"-100000000000000000001"
        )
        assert (
            orjson.dumps(
                uuid.UUID("12345678-1234-5678-1234-567812345678"),
                option=orjson.OPT_BIG_INTEGER | orjson.OPT_SERIALIZE_UUID,
            )
            == b'"12345678-1234-5678-1234-567812345678"'
        )

        # OPT_STRICT_INTEGER
        assert (
            orjson.dumps(
                100000000000000000001,
                option=orjson.OPT_BIG_INTEGER | orjson.OPT_STRICT_INTEGER,
            )
            == b"100000000000000000001"
        )

    @pytest.mark.skipif(numpy is None, reason="numpy is not installed")
    def test_big_integer_flag_combination_numpy(self):
        """
        OPT_BIG_INTEGER can be combined with numpy serialization options
        """
        # OPT_SERIALIZE_NUMPY with numpy.float64
        assert (
            orjson.dumps(
                numpy.float64(100000000000000000001),  # type: ignore
                option=orjson.OPT_BIG_INTEGER | orjson.OPT_SERIALIZE_NUMPY,
            )
            == b"1e+20"
        )
        assert (
            orjson.dumps(
                numpy.float64(-100000000000000000001),  # type: ignore
                option=orjson.OPT_BIG_INTEGER | orjson.OPT_SERIALIZE_NUMPY,
            )
            == b"-1e+20"
        )

        # OPT_SERIALIZE_NUMPY with numpy.ndarray
        assert (
            orjson.dumps(
                numpy.array([100000000000000000001, 123], dtype=numpy.float64),  # type: ignore
                option=orjson.OPT_BIG_INTEGER | orjson.OPT_SERIALIZE_NUMPY,
            )
            == b"[1e+20,123.0]"
        )
        assert (
            orjson.dumps(
                numpy.array([-100000000000000000001, 321], dtype=numpy.float64),  # type: ignore
                option=orjson.OPT_BIG_INTEGER | orjson.OPT_SERIALIZE_NUMPY,
            )
            == b"[-1e+20,321.0]"
        )

    def test_big_integer_loads_float_overflow(self):
        """
        OPT_BIG_INTEGER reads only integers as big integers, not a float
        that overflows a double
        """
        with pytest.raises(orjson.JSONDecodeError):
            orjson.loads(b"1e400", option=orjson.OPT_BIG_INTEGER)
        with pytest.raises(orjson.JSONDecodeError):
            orjson.loads(b"[1, -1e400]", option=orjson.OPT_BIG_INTEGER)
        assert orjson.loads(
            b"[1e400, 100000000000000000001]",
            option=orjson.OPT_BIG_INTEGER | orjson.OPT_NAN_AS_NULL,
        ) == [float("inf"), 100000000000000000001]

    @pytest.mark.parametrize(
        ("body", "expected", "expected_nan_as_null"),
        [
            (b'{"a":1e999}', "JSONDecodeError", "{'a': inf}"),
            (b'{"a":1.5e400}', "JSONDecodeError", "{'a': inf}"),
            (b'{"a":-1e999}', "JSONDecodeError", "{'a': -inf}"),
            (b"[1e999]", "JSONDecodeError", "[inf]"),
            (b'{"a":[1e999]}', "JSONDecodeError", "{'a': [inf]}"),
            (b"1e999", "JSONDecodeError", "inf"),
            (b'{"a":100000000000000000001e999}', "JSONDecodeError", "{'a': inf}"),
            (b'{"a":-100000000000000000001.5}', "{'a': -1e+20}", "{'a': -1e+20}"),
        ],
    )
    def test_big_integer_loads_float_overflow_subprocess(
        self, body, expected, expected_nan_as_null
    ):
        """
        COD-20117: a float that overflows a double with OPT_BIG_INTEGER
        does not kill the process. Each body runs in a child process
        because the bug was a segmentation fault.
        """
        code = (
            "import sys, orjson\n"
            "body, option = sys.argv[1].encode(), int(sys.argv[2])\n"
            "try:\n"
            "    print(repr(orjson.loads(body, option=option)))\n"
            "except orjson.JSONDecodeError:\n"
            "    print('JSONDecodeError')\n"
        )
        for option, want in (
            (orjson.OPT_BIG_INTEGER, expected),
            (orjson.OPT_BIG_INTEGER | orjson.OPT_NAN_AS_NULL, expected_nan_as_null),
        ):
            proc = subprocess.run(
                [sys.executable, "-c", code, body.decode(), str(option)],
                capture_output=True,
                text=True,
                timeout=60,
                check=False,
            )
            assert proc.returncode == 0, (option, proc.returncode, proc.stderr)
            assert proc.stderr == ""
            assert proc.stdout.strip() == want, option

    def test_big_integer_loads_exceeds_int_max_str_digits(self):
        """
        COD-20117: an integer longer than sys.get_int_max_str_digits()
        raises JSONDecodeError and is not read as None
        """
        limit = sys.get_int_max_str_digits()
        if limit == 0:
            pytest.skip("int max str digits limit is disabled")
        digits = b"1" * (limit + 1)
        with pytest.raises(orjson.JSONDecodeError):
            orjson.loads(digits, option=orjson.OPT_BIG_INTEGER)
        with pytest.raises(orjson.JSONDecodeError):
            orjson.loads(b"[" + digits + b"]", option=orjson.OPT_BIG_INTEGER)
        with pytest.raises(orjson.JSONDecodeError):
            orjson.loads(b'{"a":' + digits + b"}", option=orjson.OPT_BIG_INTEGER)
        with pytest.raises(orjson.JSONDecodeError):
            orjson.loads(
                b'{"a":[1,{"b":-' + digits + b"}]}",
                option=orjson.OPT_BIG_INTEGER,
            )
        at_limit = b"1" * limit
        assert orjson.loads(at_limit, option=orjson.OPT_BIG_INTEGER) == int(at_limit)

    def test_big_integer_loads_deeply_nested(self):
        """
        COD-21562: a big integer in deeply nested containers is read, in a
        list and in a dict
        """
        big = 123456789012345678901234567890
        value = orjson.loads(
            b"[" * 1000 + str(big).encode() + b"]" * 1000,
            option=orjson.OPT_BIG_INTEGER,
        )
        for _ in range(1000):
            value = value[0]
        assert value == big
        value = orjson.loads(
            b'{"k":' * 1000 + str(big).encode() + b"}" * 1000,
            option=orjson.OPT_BIG_INTEGER,
        )
        for _ in range(1000):
            value = value["k"]
        assert value == big

    def test_big_integer_loads_deeply_nested_too_long(self):
        """
        COD-21562: a big integer that is too long raises in deeply nested
        containers, in a list and in a dict
        """
        limit = sys.get_int_max_str_digits()
        if limit == 0:
            pytest.skip("int max str digits limit is disabled")
        digits = b"1" * (limit + 1)
        with pytest.raises(orjson.JSONDecodeError):
            orjson.loads(
                b"[" * 100 + b'[1, "x", ' + digits + b"]" + b"]" * 100,
                option=orjson.OPT_BIG_INTEGER,
            )
        with pytest.raises(orjson.JSONDecodeError):
            orjson.loads(
                b'{"k":' * 100 + b'{"a": [1], "b": ' + digits + b"}" + b"}" * 100,
                option=orjson.OPT_BIG_INTEGER,
            )

    def test_big_integer_loads_option_args(self):
        """
        loads() accepts option as a positional or keyword argument
        """
        data = b"[100000000000000000001]"
        expected = [100000000000000000001]
        assert orjson.loads(data, orjson.OPT_BIG_INTEGER) == expected
        assert orjson.loads(data, option=orjson.OPT_BIG_INTEGER) == expected
        assert orjson.loads(data, None) == [1e20]
        assert orjson.loads(data, option=None) == [1e20]
        with pytest.raises(orjson.JSONEncodeError):
            orjson.loads()  # type: ignore
        with pytest.raises(orjson.JSONEncodeError):
            orjson.loads(data, "1")  # type: ignore
        with pytest.raises(orjson.JSONEncodeError):
            orjson.loads(data, orjson.OPT_BIG_INTEGER, option=0)  # type: ignore
        with pytest.raises(orjson.JSONEncodeError):
            orjson.loads(data, foo=0)  # type: ignore
