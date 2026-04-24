"""
Retry service with configurable timeout and max retries.
Wraps any async callable with retry + timeout logic.
"""
import asyncio
import os
import logging
from typing import TypeVar, Callable, Any

logger = logging.getLogger("eduksha.retry")

T = TypeVar("T")

MAX_RETRIES = int(os.getenv("MAX_RETRIES", "2"))
RETRY_TIMEOUT = int(os.getenv("RETRY_TIMEOUT", "10"))


async def with_retry(
    fn: Callable[..., Any],
    *args,
    max_retries: int = MAX_RETRIES,
    timeout: int = RETRY_TIMEOUT,
    **kwargs,
) -> Any:
    """
    Execute `fn` with retry logic.
    - Retries up to `max_retries` times
    - Each attempt has a `timeout` second limit
    - Returns the result on success
    - Raises the last exception on all failures
    """
    last_exception = None

    for attempt in range(1, max_retries + 1):
        try:
            logger.info(f"Attempt {attempt}/{max_retries} — timeout {timeout}s")
            result = await asyncio.wait_for(fn(*args, **kwargs), timeout=timeout)
            logger.info(f"Success on attempt {attempt}")
            return result
        except asyncio.TimeoutError:
            last_exception = TimeoutError(f"Timeout after {timeout}s on attempt {attempt}")
            logger.warning(f"Timeout on attempt {attempt}")
        except Exception as e:
            last_exception = e
            logger.warning(f"Error on attempt {attempt}: {e}")

        # Brief delay before retry
        if attempt < max_retries:
            await asyncio.sleep(0.5 * attempt)

    raise last_exception or Exception("All retry attempts failed")
