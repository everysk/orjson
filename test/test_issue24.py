# SPDX-License-Identifier: MPL-2.0

import subprocess
import sys


def test_released_memoryview_is_rejected():
    code = """
import mmap
import sysconfig

import orjson

# a free-threaded build does not accept a memoryview at all
if sysconfig.get_config_var('Py_GIL_DISABLED'):
    expected = 'Input must be bytes or str'
else:
    expected = 'released memoryview'

mapping = mmap.mmap(-1, mmap.PAGESIZE)
mapping[:3] = b'[1]'
view = memoryview(mapping)[:3]
view.release()
mapping.close()
try:
    orjson.loads(view)
except orjson.JSONDecodeError as exc:
    assert expected in str(exc), str(exc)
else:
    raise AssertionError('released memoryview accepted')
"""
    result = subprocess.run([sys.executable, "-c", code], check=False)
    assert result.returncode == 0, result.returncode


if __name__ == "__main__":
    test_released_memoryview_is_rejected()
