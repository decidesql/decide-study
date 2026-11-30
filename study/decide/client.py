"""Client for the open decision models served by decide-server (`/v1/systemone`).

Each model sits behind a front on the GPU server. The pplx models take batches on `/v1/systemone/batch`;
elephant-1 runs on vLLM, takes one request per call and batches concurrent calls itself. Calls are retried
with backoff on connection errors and 5xx answers; a batch that keeps failing is split in half.
"""

from __future__ import annotations

import asyncio
import random
from dataclasses import dataclass

import aiohttp

HOST = "http://localhost"


@dataclass(frozen=True)
class ModelSpec:
    name: str
    port: int
    batch: bool          # whether the server has /v1/systemone/batch
    concurrency: int     # calls in flight
    chunk: int = 1       # requests per batch call


MODELS = {
    "pplx-decider-flash-v1.2": ModelSpec("pplx-decider-flash-v1.2", 18102, True, 2, 8),
    "pplx-decider-v1.2": ModelSpec("pplx-decider-v1.2", 18101, True, 3, 8),
    "elephant-1": ModelSpec("elephant-1", 18100, False, 8),
}


class DecideError(RuntimeError):
    pass


class DecideClient:
    def __init__(self, model: str, host: str = HOST, retries: int = 4, timeout: float = 600.0) -> None:
        self.spec = MODELS[model]
        self.base = f"{host}:{self.spec.port}"
        self.retries = retries
        self.timeout = aiohttp.ClientTimeout(total=timeout)
        self.sem = asyncio.Semaphore(self.spec.concurrency)
        self.session: aiohttp.ClientSession | None = None

    async def __aenter__(self) -> "DecideClient":
        self.session = aiohttp.ClientSession(timeout=self.timeout)
        return self

    async def __aexit__(self, *exc) -> None:
        assert self.session is not None
        await self.session.close()

    async def _post(self, path: str, body: dict) -> dict:
        assert self.session is not None
        last: Exception | None = None
        for attempt in range(self.retries + 1):
            try:
                async with self.sem:
                    async with self.session.post(self.base + path, json=body) as r:
                        data = await r.json(content_type=None)
                        if r.status == 200:
                            return data
                        if r.status in (400, 404, 413):  # not retryable
                            raise DecideError(f"HTTP {r.status}: {str(data)[:300]}")
                        last = DecideError(f"HTTP {r.status}: {str(data)[:300]}")
            except (aiohttp.ClientError, asyncio.TimeoutError) as e:
                last = e
            await asyncio.sleep(min(60.0, 2.0 ** attempt + random.random()))
        raise DecideError(f"failed after {self.retries + 1} attempts: {last}")

    async def _batch(self, requests: list[dict]) -> list[dict | Exception]:
        try:
            data = await self._post("/v1/systemone/batch", {"model": self.spec.name, "requests": requests})
            return list(data["responses"])
        except DecideError as e:
            if len(requests) == 1:
                return [e]
            mid = len(requests) // 2
            left, right = await asyncio.gather(self._batch(requests[:mid]), self._batch(requests[mid:]))
            return left + right

    async def _one(self, request: dict) -> dict | Exception:
        try:
            return await self._post("/v1/systemone", {"model": self.spec.name, **request})
        except DecideError as e:
            return e

    async def decide_many(self, requests: list[dict]) -> list[dict | Exception]:
        """Answer every request, in order. A failed request's slot holds its exception."""
        if self.spec.batch:
            n = self.spec.chunk
            parts = await asyncio.gather(*[self._batch(requests[i:i + n]) for i in range(0, len(requests), n)])
            return [x for part in parts for x in part]
        return list(await asyncio.gather(*[self._one(r) for r in requests]))
