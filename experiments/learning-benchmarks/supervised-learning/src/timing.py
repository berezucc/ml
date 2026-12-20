from time import perf_counter


def time_call(func, *args, **kwargs):
    """Return (result, wall-clock seconds). For GPU work, synchronize inside func."""
    start = perf_counter()
    result = func(*args, **kwargs)
    seconds = perf_counter() - start
    return result, seconds
