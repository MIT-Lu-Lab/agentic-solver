# Copyright 2026 Haihao Lu, Zedong Peng, Jinwen Yang
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.

"""Results that depend on part of the problem data, kept for the next solve with other data (Instance.update)."""
import numpy as np


def _same(a, b):
    if isinstance(a, np.ndarray):
        return isinstance(b, np.ndarray) and a.shape == b.shape and a.dtype == b.dtype and np.array_equal(a, b)
    if isinstance(a, (list, tuple)):
        return type(a) is type(b) and len(a) == len(b) and all(_same(x, y) for x, y in zip(a, b))
    return a is b or (isinstance(a, (int, float, str)) and a == b)


def _copy(a):
    if isinstance(a, np.ndarray):
        return a.copy()
    return type(a)(_copy(x) for x in a) if isinstance(a, (list, tuple)) else a


class Memo:
    """memo(name, inputs, make): the value make() returned for these very inputs, if the last call under this name had the
    same ones (arrays compared entry by entry, other objects by identity); else make() is called.  A result is therefore
    reused only where recomputing it would give the same."""

    def __init__(self, keep=True):
        """keep=False: nothing is kept, every call makes its value"""
        self.keep, self.kept, self.hits, self.misses = keep, {}, [], []

    def __call__(self, name, inputs, make):
        if not self.keep:
            return make()
        e = self.kept.get(name)
        if e is not None and _same(e[0], inputs):
            self.hits.append(name)
            return e[1]
        self.misses.append(name)
        self.kept.pop(name, None)            # the old value may hold device memory
        value = make()
        self.kept[name] = (_copy(inputs), value)
        return value
