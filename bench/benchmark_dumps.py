# SPDX-License-Identifier: (Apache-2.0 OR MIT)
# Copyright ijl (2020-2026), Aarni Koskela (2021)

import base64
from json import loads as json_loads

import pytest

from .data import FIXTURE_AS_OBJECTS, FIXTURE_NAMES, LIBRARIES


@pytest.mark.parametrize("library", LIBRARIES)
@pytest.mark.parametrize("fixture", FIXTURE_NAMES)
def test_dumps(benchmark, fixture, library):
    dumper, _ = LIBRARIES[library]
    benchmark.group = f"{fixture} serialization"
    benchmark.extra_info["lib"] = library
    data = FIXTURE_AS_OBJECTS[fixture]
    benchmark.extra_info["correct"] = json_loads(dumper(data)) == data  # type: ignore
    benchmark(dumper, data)


@pytest.mark.parametrize("size", [14_400_000, 57_600_000], ids=["14.4MB", "57.6MB"])
@pytest.mark.parametrize("escape", [False, True], ids=["base64", "trailing-escape"])
def test_dumps_large_media(benchmark, size, escape):
    dumper, _ = LIBRARIES["orjson"]
    image = base64.b64encode(b"x" * (size * 3 // 4)).decode("ascii")
    if escape:
        image = image[:-1] + "\n"
    data = {"token_ids": [101, 42, 109, 211] * 256, "features": {"image": image}}
    benchmark.group = "large media serialization"
    benchmark.extra_info["input_string_bytes"] = size
    assert json_loads(benchmark(dumper, data)) == data
