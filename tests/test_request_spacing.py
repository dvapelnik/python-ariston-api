"""Unit tests for the request queue with a pause between requests."""

import asyncio
import time
import unittest
from typing import Any
from unittest.mock import MagicMock, patch

from ariston import Ariston
from ariston.ariston_api import AristonAPI, ConnectionException
from ariston.request_spacing import RequestSpacer

SPACING = 0.05
# Timers can return a little early; the tests only check lower bounds.
TOLERANCE = 0.005


class _FakeAiohttpResponse:
    def __init__(self, status: int = 200) -> None:
        self.status = status
        self.ok = status < 400
        self.content_length = 0
        self.headers: dict[str, str] = {}
        self.content = MagicMock()

        async def _read() -> bytes:
            return b"Requests are blocked"

        self.content.read = _read


def _recording_session_cls(events: list[tuple[str, float]], statuses: list[int]):
    """Return a fake aiohttp session that records when each request runs."""

    class _Session:
        def __init__(self, *args: Any, **kwargs: Any) -> None:
            pass

        async def __aenter__(self) -> "_Session":
            return self

        async def __aexit__(self, *exc: Any) -> bool:
            return False

        async def request(self, *args: Any, **kwargs: Any) -> _FakeAiohttpResponse:
            events.append(("start", time.monotonic()))
            await asyncio.sleep(0.01)
            events.append(("end", time.monotonic()))
            return _FakeAiohttpResponse(statuses.pop(0) if statuses else 200)

    return _Session


class RequestSpacerTests(unittest.TestCase):
    def test_default_spacing_is_zero(self):
        self.assertEqual(RequestSpacer().spacing_seconds, 0.0)

    def test_rejects_values_that_are_not_usable(self):
        for value in (-1, float("nan"), float("inf")):
            with self.subTest(value=value):
                with self.assertRaises(ValueError):
                    RequestSpacer(value)
        spacer = RequestSpacer()
        with self.assertRaises(ValueError):
            spacer.spacing_seconds = -0.5

    def test_zero_spacing_does_not_wait(self):
        spacer = RequestSpacer()
        with patch("ariston.request_spacing.time.sleep") as sleep:
            with spacer.slot():
                pass
            with spacer.slot():
                pass
        sleep.assert_not_called()

    def test_first_request_does_not_wait(self):
        spacer = RequestSpacer(30)
        with patch("ariston.request_spacing.time.sleep") as sleep:
            with spacer.slot():
                pass
        sleep.assert_not_called()

    def test_second_request_waits_for_the_rest_of_the_pause(self):
        spacer = RequestSpacer(10)
        clock = MagicMock()
        clock.monotonic.side_effect = [100.0, 104.0, 104.0]
        with patch("ariston.request_spacing.time", clock):
            with spacer.slot():
                pass  # finishes at 100.0
            with spacer.slot():
                pass  # starts at 104.0: 6 seconds of the pause are left
        clock.sleep.assert_called_once_with(6.0)

    def test_no_wait_when_the_pause_already_passed(self):
        spacer = RequestSpacer(10)
        clock = MagicMock()
        clock.monotonic.side_effect = [100.0, 150.0, 150.0]
        with patch("ariston.request_spacing.time", clock):
            with spacer.slot():
                pass
            with spacer.slot():
                pass
        clock.sleep.assert_not_called()

    def test_failed_request_also_starts_the_pause(self):
        spacer = RequestSpacer(10)
        clock = MagicMock()
        clock.monotonic.side_effect = [100.0, 101.0, 101.0]
        with patch("ariston.request_spacing.time", clock):
            with self.assertRaises(RuntimeError):
                with spacer.slot():
                    raise RuntimeError("request failed")
            with spacer.slot():
                pass
        clock.sleep.assert_called_once_with(9.0)

    def test_spacing_can_change_at_runtime(self):
        spacer = RequestSpacer(10)
        spacer.spacing_seconds = 2.5
        self.assertEqual(spacer.spacing_seconds, 2.5)


class AristonApiRequestSpacingTests(unittest.TestCase):
    def test_api_default_keeps_requests_unqueued(self):
        self.assertEqual(AristonAPI("user", "pass").request_spacing_seconds, 0.0)

    def test_api_spacing_is_configurable(self):
        api = AristonAPI("user", "pass", request_spacing_seconds=1.5)
        self.assertEqual(api.request_spacing_seconds, 1.5)
        api.request_spacing_seconds = 3
        self.assertEqual(api.request_spacing_seconds, 3.0)

    def test_ariston_connect_passes_the_spacing(self):
        async def run() -> float:
            ariston = Ariston()
            with patch.object(AristonAPI, "async_connect", return_value=True):
                await ariston.async_connect(
                    "user", "pass", request_spacing_seconds=2.0
                )
            return ariston.api.request_spacing_seconds

        self.assertEqual(asyncio.run(run()), 2.0)

    def test_sync_requests_are_spaced(self):
        api = AristonAPI("user", "pass", request_spacing_seconds=SPACING)
        starts: list[float] = []

        def http(*args: Any, **kwargs: Any) -> MagicMock:
            starts.append(time.monotonic())
            response = MagicMock()
            response.ok = True
            response.content = b""
            return response

        with patch("ariston.ariston_api.requests.request", http):
            api._get("https://example.invalid/a")
            api._get("https://example.invalid/b")

        self.assertEqual(len(starts), 2)
        self.assertGreaterEqual(starts[1] - starts[0], SPACING - TOLERANCE)

    def _run_parallel(self, spacing: float, statuses: list[int] | None = None):
        events: list[tuple[str, float]] = []
        results: list[Any] = []

        async def run() -> None:
            api = AristonAPI("user", "pass", request_spacing_seconds=spacing)
            with patch(
                "ariston.ariston_api.aiohttp.ClientSession",
                _recording_session_cls(events, list(statuses or [])),
            ):
                results.extend(
                    await asyncio.gather(
                        api._async_get("https://example.invalid/a"),
                        api._async_get("https://example.invalid/b"),
                        return_exceptions=True,
                    )
                )

        asyncio.run(run())
        return events, results

    def test_async_parallel_requests_run_one_by_one_with_a_pause(self):
        events, _ = self._run_parallel(SPACING)

        self.assertEqual([name for name, _ in events], ["start", "end", "start", "end"])
        first_end, second_start = events[1][1], events[2][1]
        self.assertGreaterEqual(second_start - first_end, SPACING - TOLERANCE)

    def test_async_zero_spacing_keeps_requests_parallel(self):
        events, _ = self._run_parallel(0)

        self.assertEqual([name for name, _ in events], ["start", "start", "end", "end"])

    def test_queued_request_is_not_sent_into_a_new_block(self):
        events, results = self._run_parallel(SPACING, statuses=[429])

        # The first request finds the block; the queued one must not go out.
        self.assertEqual([name for name, _ in events], ["start", "end"])
        self.assertEqual(len(results), 2)
        for result in results:
            self.assertIsInstance(result, ConnectionException)
            self.assertEqual(result.args[0], 429)


if __name__ == "__main__":
    unittest.main()
