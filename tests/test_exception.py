import asyncio
import gc
import sys
from collections.abc import Callable

import pytest

from async_lru import alru_cache


async def test_alru_exception(check_lru: Callable[..., None]) -> None:
    @alru_cache()
    async def coro(val: int) -> None:
        1 / 0

    inputs = [1, 1, 1]
    coros = [coro(v) for v in inputs]

    ret = await asyncio.gather(*coros, return_exceptions=True)

    check_lru(coro, hits=2, misses=1, cache=0, tasks=0)

    for item in ret:
        assert isinstance(item, ZeroDivisionError)

    with pytest.raises(ZeroDivisionError):
        await coro(1)

    check_lru(coro, hits=2, misses=2, cache=0, tasks=0)


@pytest.mark.parametrize("error", [ValueError, asyncio.CancelledError])
async def test_retry_after_eager_failure(
    error: type[BaseException], check_lru: Callable[..., None]
) -> None:
    if sys.version_info < (3, 12):
        pytest.skip("Eager task execution requires Python 3.12")

    calls = 0

    @alru_cache()
    async def coro() -> int:
        nonlocal calls
        calls += 1
        if calls == 1:
            raise error
        return calls

    loop = asyncio.get_running_loop()
    factory = loop.get_task_factory()
    loop.set_task_factory(asyncio.eager_task_factory)
    try:
        with pytest.raises(error):
            await coro()

        # Retry before the loop can run any scheduled done callbacks.
        assert await coro() == 2
        assert await coro() == 2
        check_lru(coro, hits=1, misses=2, cache=1, tasks=0)
    finally:
        loop.set_task_factory(factory)


@pytest.mark.xfail(
    reason="Memory leak is not fixed for PyPy",
    condition=sys.implementation.name == "pypy",
)
async def test_alru_exception_reference_cleanup(check_lru: Callable[..., None]) -> None:
    class CustomClass:
        ...

    @alru_cache()
    async def coro(val: int) -> None:
        _ = CustomClass()  # object we are verifying not to leak
        1 / 0

    coros = [coro(v) for v in range(1000)]

    await asyncio.gather(*coros, return_exceptions=True)

    check_lru(coro, hits=0, misses=1000, cache=0, tasks=0)

    await asyncio.sleep(0.00001)
    gc.collect()

    assert (
        len([obj for obj in gc.get_objects() if isinstance(obj, CustomClass)]) == 0
    ), "Only objects in the cache should be left in memory."
