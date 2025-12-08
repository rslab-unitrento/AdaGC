import typing

import numpy as np

T = typing.TypeVar("T", bound=np.generic, covariant=True)

Vector = np.ndarray[tuple[int], np.dtype[T]]
Matrix = np.ndarray[tuple[int, int], np.dtype[T]]
