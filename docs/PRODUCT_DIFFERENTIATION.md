# Product Differentiation — Dragonlight Router vs. Market Alternatives

## What the Dragonlight router is

A Python library (~27k lines of source, ~45k lines of tests) that routes LLM requests across 11 providers via a four-stage cascade pipeline: **MBR** (capability/tier filtering) → **IBR** (intent-based spectrograph matching) → **CBR** (cost/health scoring) → **LBR** (rate-limit enforcement + provider interleaving). It runs as an embedded Python library or as an HTTP sidecar. MIT licensed.

## Genuine differentiators

| Feature | Dragonlight Router | Portkey Gateway | OpenRouter |
|---|---|---|---|
| **Spectrography** — empirical model profiling via ~80 discriminative probes, LLM-judged, producing per-model "flavor fingerprints" across task type, domain, and quality/speed dimensions | Yes — unique, not present in any competitor | No | No |
| **Intent-Based Routing (IBR)** — classifies each request's intent, then matches it against spectrograph profiles to bias selection toward the best-fit model for *that specific task type* | Yes — sits as a pipeline stage between capability filtering and cost scoring | No — Portkey routes by rules/fallback, not by content classification | No — OpenRouter exposes models; user picks manually |
| **Feedback learning loop** — production quality signals update spectrograph profiles via EMA, with operator-declared floor enforcement to prevent noise drift | Yes — SQLite-backed, persistent | No native analog | No |
| **Context trust-tier filtering** — strips or gates request context based on provider trust level before dispatch (data sovereignty control) | Yes — 4 trust tiers (LOCAL → UNTRUSTED) | No | No — all context goes to the selected provider |
| **Three-stage cascade with independent concerns** — MBR (capability), CBR (cost/health), LBR (rate limits) are separate, testable, tunable stages | Yes | Portkey has retry/fallback but not a scored multi-stage cascade | OpenRouter has no selection cascade — it's a proxy |
| **Cost governor** — dynamically reweights scoring when budget pressure is high | Yes — shifts CBR weights automatically | Portkey has budget limits but no dynamic reweighting | No |
| **Profile staleness decay** — spectrograph scores decay toward neutral after 30 days without refresh | Yes | N/A | N/A |

## Where alternatives are stronger

| Capability | Portkey | OpenRouter | Dragonlight Router |
|---|---|---|---|
| **Managed service / zero-ops** | Yes — hosted gateway, dashboard, logging | Yes — hosted proxy with unified billing | No — self-hosted library/sidecar |
| **Model breadth** | Hundreds of models, many providers | 200+ models, unified API | 11 providers, models from role matrix only |
| **Observability / analytics dashboard** | Built-in tracing, logging, cost tracking UI | Usage dashboard | Metrics collector exists but no hosted UI |
| **Prompt management / guardrails** | Prompt templates, guardrails, A/B testing | No | No |
| **Community & ecosystem** | Large OSS community, enterprise support | Large user base, marketplace | Single-operator system |
| **Caching sophistication** | Semantic caching with embeddings | None | N-gram Jaccard similarity (simpler, no embedding dependency) |

## The bottom line

The Dragonlight router's moat is the **spectrography + IBR pipeline**: empirically fingerprinting models on discriminative probes, then matching incoming requests to the best-fit model based on classified intent — improving over time via feedback learning. No public router does this. Portkey and OpenRouter route by rules, fallback chains, or user selection. They don't classify intent or maintain empirical model-strength profiles.

The tradeoff: the Dragonlight router is a self-hosted, single-operator-scale tool with 11 providers and no managed service layer. Portkey and OpenRouter are production-grade managed services with broader model coverage, dashboards, and enterprise features. They solve the "I need one API for many providers" problem. The Dragonlight router solves a different problem: **"I want the system to know which model is best for this specific request and get better at that over time."**
