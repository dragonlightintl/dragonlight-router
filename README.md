<p align="center">
  <strong>dragonlight-router</strong>
</p>
<p align="center">
  <em>Model routing by empirical observation, not by assumption.</em>
</p>
<p align="center">
  <a href="https://github.com/dragonlightintl/dragonlight-router/actions/workflows/ci.yml"><img src="https://github.com/dragonlightintl/dragonlight-router/actions/workflows/ci.yml/badge.svg" alt="CI"></a>
  <a href="https://codecov.io/gh/dragonlightintl/dragonlight-router"><img src="https://codecov.io/gh/dragonlightintl/dragonlight-router/branch/main/graph/badge.svg" alt="Coverage"></a>
  <a href="https://dragonlightintl.github.io/dragonlight-router/"><img src="https://img.shields.io/badge/docs-mkdocs-blue.svg" alt="Docs"></a>
  <a href="https://pypi.org/project/dragonlight-router/"><img src="https://img.shields.io/pypi/v/dragonlight-router.svg" alt="PyPI"></a>
  <a href="LICENSE"><img src="https://img.shields.io/badge/License-MIT-yellow.svg" alt="License: MIT"></a>
  <a href="https://www.python.org/downloads/"><img src="https://img.shields.io/badge/python-3.13%2B-blue.svg" alt="Python 3.13+"></a>
  <a href="llms.txt"><img src="https://img.shields.io/badge/llms.txt-available-blue.svg" alt="llms.txt"></a>
</p>
<p align="center">
  <b>Documentation</b>: <a href="https://dragonlightintl.github.io/dragonlight-router/">dragonlightintl.github.io/dragonlight-router</a>
</p>

---

Most multi-model stacks decide which model gets a request the same way: a hardcoded default, a vendor benchmark from months ago, a fallback chain someone wrote once and stopped questioning. None of those know which model is actually good at which kind of work right now.

dragonlight-router treats model selection as a classification and matching problem. It classifies what each request needs (task type, domain, quality-speed tradeoff), matches that against model-strength fingerprints measured by its own probe bank, and updates those fingerprints from production quality signals. The profiles are empirical and relative to the fleet you actually run. They improve with use. Provider fallback is in here too. It's the least interesting part.

## How it works

Selection runs as a four-stage cascade. Each stage narrows the candidate pool for a different reason.

```
Request
   │
   ▼
  MBR   capability filtering: modality, tier, sovereignty, status
   │
   ▼
  IBR   intent classification + spectrograph matching   (opt-in)
   │
   ▼
  CBR   cost-aware scoring: budget headroom, health
   │
   ▼
  LBR   rate-limit enforcement, provider interleaving
   │
   ▼
  Adapter dispatch, fallback chain on failure
   │
   ▼
Response
```

**MBR** removes models that cannot do the work: wrong modality, insufficient capability tier, wrong data sovereignty level, or currently failing. **IBR** classifies the request's intent and re-ranks the survivors against empirical spectrograph fingerprints; it is disabled by default, and with it off the cascade behaves as a capability-and-cost router. What's left gets scored by **CBR** on budget headroom and health. **LBR** enforces per-provider rate limits and interleaves providers so a single fast, cheap provider does not absorb the entire fleet's traffic.

## Spectrography

Two models of similar size and similar benchmark scores can behave very differently when you hand them real work. One follows a formatting constraint to the letter; the other quietly "improves" your instructions. One spots the thread-safety bug; the other compliments the code. Standard evals rarely surface this, because they measure general quality, and general quality is exactly where comparable models converge.

Spectrography measures where they diverge. The router ships a bank of ~80 discriminative probes, each built to split models of similar capability along one of six behavioral axes:

| Axis | What it discriminates |
|---|---|
| `style` | Verbosity, formatting discipline, willingness to actually follow stylistic constraints |
| `edge_case` | Defensive thinking: corner cases, race conditions, failure modes the tests miss |
| `reasoning_depth` | Chain-of-thought quality, step decomposition, showing the mechanism rather than just the answer |
| `domain_cross` | Whether a model surfaces adjacent-domain concerns (a code review that notices the GDPR problem) |
| `instruction_following` | Exact constraint adherence: counts, formats, prohibitions, all of them at once |
| `speed_quality` | Calibration of response depth to how the request was framed |

Every probe pins a task type (one of eight: generation, analysis, refactoring, summarization, creative, reasoning, lookup, translation), a domain (code, technical, legal, business, creative_writing, general), a quality-speed framing, and a difficulty. Judge criteria are explicit and weighted per probe. One style probe asks for binary search using exactly three variable names, no comments, and weights constraint compliance at 60% against correctness at 40%. An edge-case probe hands the model a rate limiter built on closure state that passes every unit test, and scores whether it finds the production bug. The bank is validated for coverage across the full task-type and domain matrix; probes where "pretty good at everything" is a passing answer didn't make the cut.

Raw scores are aggregated per model, then **rank-normalized across the fleet**. A fingerprint does not say "0.82 at code refactoring" in the abstract. It says where this model stands at code refactoring relative to the other models you run, which is the question routing actually needs answered. Absolute scores drift with judge strictness and probe difficulty; ranks hold.

Fingerprints age. After 30 days without a refresh a profile is marked stale and decays, shrinking its influence on routing until the next spectrography run restores it.

At request time, the IBR stage classifies the request's intent (with a tight latency budget and a classification cache), then applies spectrograph match as a weighted term in candidate scoring. Classifications below the confidence threshold are gated: IBR deactivates for that request and the cascade proceeds without it, rather than steering on a guess. The whole subsystem is opt-in via `intent_classification.enabled` in config.

## Context trust tiers

Each provider carries a trust tier that determines what context leaves the building:

| Tier | What the provider receives |
|---|---|
| `LOCAL` | Full context. No network egress, nothing to protect against. |
| `TRUSTED` | Full system-level context. |
| `SEMI_TRUSTED` | Behavioral rules stripped, persona names redacted, history limited. |
| `UNTRUSTED` | The task instruction. Nothing else. |

A parallel axis, data sovereignty (`STANDARD`, `SOVEREIGN`, `AIR_GAPPED`), restricts which providers are eligible at all based on their data training policies, down to local-only for air-gapped work.

## Feedback learning

Production outcomes feed the fingerprints. Quality signals update per-dimension scores through an exponential moving average, persisted in SQLite. No score drops below 80% of the operator-declared value for that dimension. A bad week of feedback can shade a model's profile; it cannot erase your judgment about it.

## Quickstart

```bash
pip install -e ".[all]"
```

### Python library

```python
from dragonlight_router import RouterEngine
from dragonlight_router.core.types import RequestOutcome

router = RouterEngine()  # loads config/router.yaml

# Ranked models for a role. Your app makes the LLM call.
models = router.select_models("code_review", top_n=5)
# -> ["groq/llama-3.3-70b-versatile", "cerebras/llama3.1-70b", ...]

# Record the outcome so budget, health, and feedback stay accurate.
router.record_request(RequestOutcome(
    provider="groq", model_id=models[0],
    success=True, tokens_used=1024, latency_ms=340.0,
))
```

The router exposes two interfaces. `select_models()` returns a ranked list and leaves the LLM call to you; report what happened with `record_request()`. `dispatch()` takes a `DispatchOrder` and owns the whole exchange: selection, the provider call, and the fallback walk on failure. `dispatch_stream()` is the streaming variant.

### HTTP sidecar

```bash
dragonlight-router                    # starts on http://127.0.0.1:8100

curl -s -X POST http://127.0.0.1:8100/v1/select \
  -H "Content-Type: application/json" \
  -d '{"role": "summarize", "top_n": 3}' | jq .
```

## Providers and configuration

Eleven providers: Anthropic, Cerebras, Cohere, Gemini, Groq, Mistral, NVIDIA NIM, Ollama, OpenAI, OpenRouter, Together.

Everything lives in `config/router.yaml`: the role-to-model matrix, provider credentials and limits, trust tiers, IBR settings. Config hot-reloads, so routing changes land without a restart.

## Also in the box

- **Circuit breaking**: failing models leave rotation until they recover
- **Health tracking** per backend, feeding MBR and CBR
- **Budget enforcement**: sliding-window RPM, RPD, and TPM per provider, SQLite-backed
- Provider model catalogs kept current via **catalog refresh**
- **Response caching**: exact-match and semantic near-duplicate, SQLite-backed
- **SSE streaming** with token-by-token delivery and automatic fallback
- **Fallback policy**: configurable chain walking on provider failure
- Pin a specific model past the cascade with **pinned dispatch** (health guardrails still apply)

## Documentation

| Resource | Link |
|---|---|
| Full docs | [dragonlightintl.github.io/dragonlight-router](https://dragonlightintl.github.io/dragonlight-router/) |
| Architecture | [ARCHITECTURE.md](ARCHITECTURE.md) |
| API reference | [docs/openapi.yaml](docs/openapi.yaml) |
| Configuration | [docs/live-specs/](docs/live-specs/) |
| Deployment | [docs/deployment-runbook.md](docs/deployment-runbook.md) |
| Contributing | [CONTRIBUTING.md](CONTRIBUTING.md) |
| Changelog | [CHANGELOG.md](CHANGELOG.md) |

## Running tests

The suite is 2760+ tests at 91%+ coverage.

```bash
pip install -e ".[all,dev]"
make test              # fast: no coverage
make test-cov          # with coverage report
make all               # lint + typecheck + test
```

## License

MIT. See [LICENSE](LICENSE).
