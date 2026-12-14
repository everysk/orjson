# SPDX-License-Identifier: MPL-2.0

import subprocess
import sys


def test_released_memoryview_is_rejected():
    code = """
import mmap
import orjson

mapping = mmap.mmap(-1, mmap.PAGESIZE)
mapping[:3] = b'[1]'
view = memoryview(mapping)[:3]
view.release()
mapping.close()
try:
    orjson.loads(view)
except orjson.JSONDecodeError as exc:
    assert 'released memoryview' in str(exc), str(exc)
else:
    raise AssertionError('released memoryview accepted')
"""
    result = subprocess.run([sys.executable, "-c", code], check=False)
    assert result.returncode == 0, result.returncode


if __name__ == "__main__":
    test_released_memoryview_is_rejected()
