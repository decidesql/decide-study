"""Frontier models through the LiteLLM proxy named in decide/.env (LITELLM_ENDPOINT, LITELLM_API_KEY).

Every call to that proxy goes through `Frontier.chat`, which gives
- a resumable response cache, one JSONL file per model in results/rev1/frontier/cache/, keyed by the hash of the
  model and the full request body (plus an optional salt for deliberate re-asks), so nothing is paid twice;
- retries with backoff on 429, 5xx, timeouts and connection errors (never on other 4xx);
- a concurrency cap per client;
- a spend ledger, results/rev1/frontier/spend.jsonl, one line per paid call with its tokens and cost: LiteLLM's
  x-litellm-response-cost header when present, otherwise usage times the model's prices (prices.json);
- a hard budget: every call first reserves its worst case (input tokens at the uncached price plus max_tokens at
  the output price); a call that would take the ledger past its allocation or past the total cap is refused with
  BudgetExceeded. `check_batch` refuses a batch whose projection would cross the cap before it starts.

The proxy's /key/info returns no spend for this key, so the ledger is the only record of spend.

    python -m decide.frontier --list            # models and prices -> results/rev1/frontier/models.json, prices.json
    python -m decide.frontier --spend           # ledger summary per allocation and model
    python -m decide.frontier --probe MODEL     # which reasoning settings the model accepts, and their token use
"""

from __future__ import annotations

import argparse
import asyncio
import hashlib
import json
import math
import random
import time
from dataclasses import dataclass, field
from pathlib import Path

import aiohttp

ROOT = Path(__file__).resolve().parents[1]
ENV_FILE = ROOT / ".env"
OUT = ROOT / "results" / "rev1" / "frontier"
CACHE = OUT / "cache"
SPEND = OUT / "spend.jsonl"
PRICES = OUT / "prices.json"

CAP_TOTAL = 130.0                       # the most this study may spend without asking
ALLOC = {"pilot": 5.0, "textref": 65.0, "deciders": 60.0, "sembench": 5.0}   # deciders: 50, raised for the GPT-4.1
#                                                                                logprob variant (approved 2026-11-09)

# Vendors, for leave-family-out analysis (the proxy prefixes name the serving cloud, not the model's maker).
VENDOR = {"gpt": "OpenAI", "o4": "OpenAI", "o3": "OpenAI", "gemini": "Google", "gemma": "Google",
          "claude": "Anthropic"}
OPEN_WEIGHT_VENDOR = {"gpt-oss": "OpenAI", "llama": "Meta", "mistral": "Mistral AI", "kimi": "Moonshot AI",
                      "qwen": "Alibaba"}


def vendor(model: str) -> str:
    """The model's maker (proxy prefixes such as azure/ or aws/ name the serving cloud; open-weight tape names
    such as gpt-oss-120b carry the serving platform first)."""
    base = model.split("/")[-1].lower()
    for k, v in VENDOR.items():
        if base.startswith(k):
            return v
    for k, v in OPEN_WEIGHT_VENDOR.items():
        if k in base:
            return v
    return "unknown"


def safe(model: str) -> str:
    """A model id as a file or directory name."""
    return model.replace("/", "_")


REFUSAL_MARKS = ("content_filter", "ResponsibleAIPolicyViolation", "ContentPolicyViolation", "content management policy", "'filtered': True", '"filtered": true')


def is_refusal(text: str | None) -> bool:
    """A provider-side content-filter refusal (Azure), as opposed to a transient or format error."""
    return bool(text) and any(m in text for m in REFUSAL_MARKS)


def env() -> dict:
    out = {}
    for line in ENV_FILE.read_text().splitlines():
        if "=" in line and not line.strip().startswith("#"):
            k, v = line.strip().split("=", 1)
            out[k.strip()] = v.strip().strip("\"'")
    return out


# ======================================================================================== prices and budget


def load_prices() -> dict:
    """model -> {"in", "out", "cache_read", "cache_write"} in USD per token (from --list; overrides in the file)."""
    return json.loads(PRICES.read_text()) if PRICES.exists() else {}


def price_of(model: str, prices: dict | None = None) -> dict:
    p = (prices if prices is not None else load_prices()).get(model)
    if not p or not p.get("in") or not p.get("out"):
        raise KeyError(f"no price for {model}; run `python -m decide.frontier --list` or add it to {PRICES}")
    return p


def usage_cost(model: str, usage: dict, prices: dict | None = None) -> float:
    """Cost of one response from its usage and the model's prices. prompt_tokens includes cached tokens in the
    proxy's OpenAI-format usage; cache writes are billed at the write price when reported."""
    p = price_of(model, prices)
    prompt = usage.get("prompt_tokens") or 0
    det = usage.get("prompt_tokens_details") or {}
    cached = det.get("cached_tokens") or usage.get("cache_read_input_tokens") or 0
    write = usage.get("cache_creation_input_tokens") or det.get("cache_creation_tokens") or 0
    plain = max(0, prompt - cached - write)
    out = usage.get("completion_tokens") or 0
    return (plain * p["in"] + cached * (p.get("cache_read") or p["in"])
            + write * (p.get("cache_write") or p["in"]) + out * p["out"])


class BudgetExceeded(RuntimeError):
    pass


class Budget:
    """Spent per allocation, read from the shared ledger (every process's calls, re-read before each reservation),
    plus this process's reservations for calls in flight; refuses what would cross an allocation or the total cap.
    Other processes' calls in flight are not visible, so concurrent runs can overshoot by at most their
    reservations; `check_batch` projections keep that small."""

    def __init__(self):
        self.spent = {a: 0.0 for a in ALLOC}
        self.reserved = {a: 0.0 for a in ALLOC}
        self.offset = 0
        self.refresh()

    def refresh(self) -> None:
        if not SPEND.exists():
            return
        with SPEND.open("rb") as f:
            f.seek(self.offset)
            data = f.read()
        end = data.rfind(b"\n") + 1                 # only whole lines; a line being written is read next time
        for line in data[:end].decode().splitlines():
            try:
                r = json.loads(line)
            except json.JSONDecodeError:
                continue
            self.spent[r["alloc"]] = self.spent.get(r["alloc"], 0.0) + float(r.get("cost") or 0.0)
        self.offset += end

    def total(self) -> float:
        return sum(self.spent.values()) + sum(self.reserved.values())

    def left(self, alloc: str) -> float:
        return min(ALLOC[alloc] - self.spent[alloc] - self.reserved[alloc], CAP_TOTAL - self.total())

    def reserve(self, alloc: str, amount: float) -> None:
        if alloc not in ALLOC:
            raise ValueError(f"unknown allocation {alloc}")
        self.refresh()
        if amount > self.left(alloc):
            raise BudgetExceeded(f"{alloc}: reserving ${amount:.4f} would cross the cap "
                                 f"(spent ${self.spent[alloc]:.2f} of ${ALLOC[alloc]:.2f}, "
                                 f"total ${self.total():.2f} of ${CAP_TOTAL:.2f})")
        self.reserved[alloc] += amount

    def settle(self, alloc: str, reserved: float, actual: float) -> None:
        """Release the reservation; the actual cost is already in the ledger and is read at the next refresh."""
        self.reserved[alloc] -= reserved


def check_batch(budget: Budget, alloc: str, projected: float, what: str = "") -> None:
    """Refuse to start a batch whose projected cost would cross its allocation or the total cap."""
    left = budget.left(alloc)
    print(f"  budget check {what}: projected ${projected:.2f}, {alloc} has ${left:.2f} left", flush=True)
    if projected > left:
        raise BudgetExceeded(f"{what}: projected ${projected:.2f} exceeds what is left of {alloc} (${left:.2f})")


# ======================================================================================== the client


@dataclass
class Spec:
    """A model and how it is called. `params` go into the request body as they are (reasoning settings,
    temperature); `anthropic_cache` marks the system prompt with cache_control (Claude models only)."""
    model: str
    params: dict = field(default_factory=dict)
    anthropic_cache: bool = False

    @property
    def vendor(self) -> str:
        return vendor(self.model)


def spec_for(model: str, reasoning: str = "low") -> Spec:
    """Default call settings per model family, chosen by `--probe` (see REPORT.md): reasoning as low as the model
    allows, temperature 0 where the model accepts it."""
    base = model.split("/")[-1].lower()
    if base.startswith("claude"):
        p = {"reasoning_effort": reasoning} if ("opus-5" in base or "fable" in base) else {}
        return Spec(model, p, anthropic_cache=True)
    if base.startswith("gemini-2.5-flash"):
        return Spec(model, {"temperature": 0, "reasoning_effort": "disable"})
    if base.startswith("gemini"):
        return Spec(model, {"temperature": 0, "reasoning_effort": reasoning})
    if base.startswith(("gpt-5", "gpt-6", "o4", "o3")):
        return Spec(model, {"reasoning_effort": "minimal" if base.startswith("gpt-5-mini") else reasoning})
    return Spec(model, {"temperature": 0})


def compact_logprobs(lp: dict | None) -> dict | None:
    """Keep the alternatives (top_logprobs) only where they are read: the first three tokens (the one-word logprob
    prompt) and the token after "FINAL:" (p_final of a zero-shot reply). Every token's text and log-probability stay."""
    toks = (lp or {}).get("content")
    if not toks:
        return lp
    out, seen = [], ""
    for k, t in enumerate(toks):
        keep = k < 3 or seen.rstrip().upper().endswith(("FINAL:", "FINAL: **", "FINAL:**"))
        out.append({"token": t.get("token", ""), "logprob": t.get("logprob"),
                    **({"top_logprobs": t.get("top_logprobs")} if keep else {})})
        seen += t.get("token", "")
    return {"content": out}


def _cache_key(body: dict, salt: str = "") -> str:
    return hashlib.sha256((json.dumps(body, sort_keys=True, ensure_ascii=False) + "\x00" + salt).encode()).hexdigest()


class Frontier:
    """`await fr.chat(spec, messages, max_tokens=..., alloc=..., tag=...)` returns a dict with `content`,
    `usage`, `cost`, `cached` (True when served from the cache), `finish`, `logprobs`, or `error`."""

    def __init__(self, concurrency: int = 8, timeout: float = 90, prices: dict | None = None):
        e = env()
        self.base = e["LITELLM_ENDPOINT"].rstrip("/")
        self.key = e["LITELLM_API_KEY"]
        self.sem = asyncio.Semaphore(concurrency)
        self.timeout = timeout
        self.prices = prices if prices is not None else load_prices()
        self.budget = Budget()
        self.caches: dict[str, dict] = {}
        self.pending: dict[str, asyncio.Future] = {}
        self.session: aiohttp.ClientSession | None = None
        self.stats = {"calls": 0, "hits": 0, "errors": 0, "cost": 0.0, "retries": 0}
        CACHE.mkdir(parents=True, exist_ok=True)

    async def __aenter__(self):
        self.session = aiohttp.ClientSession(timeout=aiohttp.ClientTimeout(total=self.timeout))
        return self

    async def __aexit__(self, *exc):
        await self.session.close()

    # ---- cache

    def _cache(self, model: str) -> dict:
        if model not in self.caches:
            c, f = {}, CACHE / f"{safe(model)}.jsonl"
            if f.exists():
                for line in f.read_text().splitlines():
                    try:
                        r = json.loads(line)
                    except json.JSONDecodeError:          # a line cut by an interrupted write
                        continue
                    if r.get("logprobs"):
                        r["logprobs"] = compact_logprobs(r["logprobs"])
                    c[r["key"]] = r
            self.caches[model] = c
        return self.caches[model]

    def _store(self, model: str, rec: dict) -> None:
        self._cache(model)[rec["key"]] = rec
        with (CACHE / f"{safe(model)}.jsonl").open("a") as f:
            f.write(json.dumps(rec, ensure_ascii=False) + "\n")

    def cached(self, spec: Spec, messages: list, max_tokens: int, extra: dict | None = None,
               salt: str = "") -> dict | None:
        body = self._body(spec, messages, max_tokens, extra)
        return self._cache(spec.model).get(_cache_key(body, salt))

    # ---- requests

    def _body(self, spec: Spec, messages: list, max_tokens: int, extra: dict | None) -> dict:
        msgs = messages
        if spec.anthropic_cache and msgs and msgs[0]["role"] == "system" and isinstance(msgs[0]["content"], str):
            msgs = [{"role": "system", "content": [{"type": "text", "text": msgs[0]["content"],
                                                    "cache_control": {"type": "ephemeral"}}]}] + msgs[1:]
        body = {"model": spec.model, "messages": msgs, "max_tokens": max_tokens, **spec.params}
        if extra:
            body.update(extra)
        return body

    def worst_case(self, spec: Spec, body: dict) -> float:
        p = price_of(spec.model, self.prices)
        chars = len(json.dumps(body["messages"], ensure_ascii=False))
        return math.ceil(chars / 2.5) * p["in"] + body["max_tokens"] * p["out"]

    def _log(self, rec: dict) -> None:
        with SPEND.open("a") as f:
            f.write(json.dumps(rec) + "\n")

    async def chat(self, spec: Spec, messages: list, max_tokens: int, alloc: str, tag: str,
                   extra: dict | None = None, salt: str = "") -> dict:
        body = self._body(spec, messages, max_tokens, extra)
        key = _cache_key(body, salt)
        hit = self._cache(spec.model).get(key)
        if hit is not None:
            self.stats["hits"] += 1
            return {**hit, "cached": True}
        if key not in self.pending:
            self.pending[key] = asyncio.ensure_future(self._call(spec, body, key, alloc, tag))
        try:
            return await self.pending[key]
        finally:
            self.pending.pop(key, None)

    async def _call(self, spec: Spec, body: dict, key: str, alloc: str, tag: str) -> dict:
        reserve = self.worst_case(spec, body)
        spent, out = 0.0, None
        async with self.sem:                         # only calls in flight hold a reservation
            self.budget.reserve(alloc, reserve)      # raises BudgetExceeded before anything is sent
            try:
                for attempt in range(6):
                    t0 = time.time()
                    status, data, hdr_cost, err = None, None, None, None
                    try:
                        async with self.session.post(self.base + "/v1/chat/completions", json=body,
                                                     headers={"Authorization": "Bearer " + self.key}) as r:
                            status = r.status
                            h = r.headers.get("x-litellm-response-cost")
                            hdr_cost = float(h) if h not in (None, "", "None") else None
                            retry_after = r.headers.get("retry-after")
                            text = await r.text()
                        data = json.loads(text) if text else None
                        if status != 200:
                            err = (data or {}).get("error", text[:300]) if isinstance(data, dict) else text[:300]
                    except (aiohttp.ClientError, asyncio.TimeoutError, json.JSONDecodeError) as e:
                        err, retry_after = f"{type(e).__name__}: {e}"[:300], None
                    usage = (data or {}).get("usage") or {} if isinstance(data, dict) else {}
                    comp = usage_cost(spec.model, usage, self.prices) if usage else 0.0
                    cost = hdr_cost if hdr_cost is not None else comp
                    spent += cost
                    det = usage.get("completion_tokens_details") or {}
                    pdet = usage.get("prompt_tokens_details") or {}
                    self._log({"ts": round(t0, 2), "alloc": alloc, "tag": tag, "model": spec.model,
                               "key": key[:16], "status": status, "attempt": attempt,
                               "prompt_tokens": usage.get("prompt_tokens"),
                               "cached_tokens": pdet.get("cached_tokens") or usage.get("cache_read_input_tokens"),
                               "cache_write_tokens": usage.get("cache_creation_input_tokens"),
                               "completion_tokens": usage.get("completion_tokens"),
                               "reasoning_tokens": det.get("reasoning_tokens"),
                               "cost_header": hdr_cost, "cost_usage": round(comp, 8), "cost": cost,
                               "ms": int(1000 * (time.time() - t0)), "error": str(err)[:200] if err else None})
                    if status == 200 and isinstance(data, dict) and data.get("choices"):
                        ch = data["choices"][0]
                        out = {"key": key, "model": spec.model, "tag": tag, "ts": round(t0, 2),
                               "content": (ch.get("message") or {}).get("content") or "",
                               "finish": ch.get("finish_reason"), "usage": usage, "cost": cost,
                               "logprobs": compact_logprobs(ch.get("logprobs"))}
                        self._store(spec.model, out)
                        self.stats["calls"] += 1
                        return {**out, "cached": False}
                    retryable = status is None or status == 429 or status >= 500
                    if not retryable:
                        break
                    self.stats["retries"] += 1
                    wait = float(retry_after) if retry_after and retry_after.replace(".", "").isdigit() else 0
                    await asyncio.sleep(max(wait, min(60, 2 ** attempt + random.random())))
                self.stats["errors"] += 1
                return {"key": key, "model": spec.model, "error": f"HTTP {status}: {err}", "cost": spent,
                        "cached": False, "content": None}
            finally:
                self.budget.settle(alloc, reserve, spent)
                self.stats["cost"] += spent

    # ---- proxy information

    async def get(self, path: str) -> tuple[int, object]:
        async with self.session.get(self.base + path, headers={"Authorization": "Bearer " + self.key}) as r:
            t = await r.text()
            try:
                return r.status, json.loads(t)
            except json.JSONDecodeError:
                return r.status, t[:500]


# ======================================================================================== CLI


async def _list() -> None:
    async with Frontier() as fr:
        s, models = await fr.get("/v1/models")
        ids = sorted(m["id"] for m in models.get("data", [])) if isinstance(models, dict) else []
        info = None
        for path in ("/v1/model/info", "/model/info"):
            s2, d = await fr.get(path)
            if s2 == 200 and isinstance(d, dict) and d.get("data"):
                info = d["data"]
                break
        s3, key = await fr.get("/key/info")
    prices, rows = load_prices(), []
    for m in info or []:
        name, mi = m.get("model_name"), m.get("model_info") or {}
        lp = m.get("litellm_params") or {}
        row = {"model": name, "vendor": vendor(name), "provider_model": lp.get("model"),
               "in": mi.get("input_cost_per_token"), "out": mi.get("output_cost_per_token"),
               "cache_read": mi.get("cache_read_input_token_cost"),
               "cache_write": mi.get("cache_creation_input_token_cost"),
               "out_reasoning": mi.get("output_cost_per_reasoning_token"),
               "max_input": mi.get("max_input_tokens"), "max_output": mi.get("max_output_tokens"),
               "supports_reasoning": mi.get("supports_reasoning"),
               "supported_params": mi.get("supported_openai_params")}
        rows.append(row)
        if row["in"] and row["out"] and name not in prices:
            prices[name] = {k: row[k] for k in ("in", "out", "cache_read", "cache_write")}
    OUT.mkdir(parents=True, exist_ok=True)
    (OUT / "models.json").write_text(json.dumps({"ids": ids, "info": rows,
                                                  "key_info_fields": sorted((key.get("info") or key).keys())
                                                  if isinstance(key, dict) else None}, indent=1))
    PRICES.write_text(json.dumps(prices, indent=1, sort_keys=True))
    print(f"{len(ids)} models; model info for {len(rows)}")
    for r in sorted(rows, key=lambda r: r["model"] or ""):
        f = lambda x: f"{1e6 * x:7.3f}" if x else "      -"   # noqa: E731
        print(f"  {r['model']:40s} {r['vendor']:9s} in {f(r['in'])} out {f(r['out'])} "
              f"cache_read {f(r['cache_read'])}  ({r['provider_model']})")


def _spend() -> None:
    rows = [json.loads(x) for x in SPEND.read_text().splitlines()] if SPEND.exists() else []
    tot = {}
    for r in rows:
        k = (r["alloc"], r["model"])
        t = tot.setdefault(k, [0, 0.0, 0, 0, 0])
        t[0] += 1
        t[1] += float(r.get("cost") or 0)
        t[2] += r.get("prompt_tokens") or 0
        t[3] += r.get("completion_tokens") or 0
        t[4] += r.get("error") is not None
    for (a, m), t in sorted(tot.items()):
        print(f"  {a:9s} {m:32s} calls {t[0]:6d} errors {t[4]:4d} in {t[2]:9d} out {t[3]:8d} ${t[1]:8.3f}")
    b = Budget()
    print("  per allocation:", {a: round(v, 3) for a, v in b.spent.items()}, f"total ${b.total():.3f}")


PROBE_SYS = ("You decide a yes/no question about a text. End your reply with exactly two lines:\n"
             "FINAL: YES or FINAL: NO\nCONFIDENCE: how sure you are of that answer, from 50 (a guess) to 100 (certain)")
PROBE_MSG = [{"role": "system", "content": PROBE_SYS},
             {"role": "user", "content": "Question: Answer yes if the critic's review of the movie is positive "
                                         "(fresh), and no otherwise.\n\nText:\nA tender, funny and finely acted "
                                         "film that earns every one of its tears."}]


async def _probe(model: str) -> None:
    """Try the reasoning settings a model may accept; print accepted ones with their token use and cost."""
    tries = [("none", {}), ("temperature 0", {"temperature": 0}),
             ("reasoning_effort disable", {"reasoning_effort": "disable"}),
             ("reasoning_effort none", {"reasoning_effort": "none"}),
             ("reasoning_effort minimal", {"reasoning_effort": "minimal"}),
             ("reasoning_effort low", {"reasoning_effort": "low"}),
             ("thinking disabled", {"thinking": {"type": "disabled"}}),
             ("logprobs", {"logprobs": True, "top_logprobs": 5})]
    async with Frontier(concurrency=1) as fr:
        for name, params in tries:
            r = await fr.chat(Spec(model, params, anthropic_cache=False), PROBE_MSG, max_tokens=600,
                              alloc="pilot", tag="probe")
            u = r.get("usage") or {}
            det = u.get("completion_tokens_details") or {}
            lp = r.get("logprobs")
            print(f"  {model:30s} {name:26s} " + (f"ERROR {str(r.get('error'))[:150]}" if r.get("error") else
                  f"in {u.get('prompt_tokens')} out {u.get('completion_tokens')} reasoning "
                  f"{det.get('reasoning_tokens')} ${r['cost']:.6f} logprobs={'yes' if lp else 'no'} "
                  f"reply={r['content'][-40:]!r}"), flush=True)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--list", action="store_true")
    ap.add_argument("--spend", action="store_true")
    ap.add_argument("--probe", nargs="*")
    a = ap.parse_args()
    if a.list:
        asyncio.run(_list())
    if a.spend:
        _spend()
    for m in a.probe or []:
        asyncio.run(_probe(m))
