trip-lab — Session S6: evals that tell you if a change made things better or worse

Context brief for Claude Code. Read it fully before touching the repo. Section 1 (working protocol) overrides your usual working style.

0. Who you work with
The user is preparing a Mistral AI interview (code review + vibe coding). He must be able to defend every design choice in front of a senior engineer. Readable, boring, well-typed code.
The repo is authoritative for existing names. This brief describes the state after S5 from memory. If a name differs, follow the repo and say so. If S5 pieces are missing (extract.py, Settings.extraction_variant, a labelled evals/dataset.jsonl), stop and tell the user.
Never add a dependency without asking.
Environment: Windows + PowerShell, Python 3.12, uv. pytest-socket with --allow-hosts=127.0.0.1,::1, asyncio_mode = "auto": no test hits the network.
Paid API calls: before any run that calls Mistral, state the number of calls per model and the order of magnitude of tokens, then wait for "go".
1. Working protocol

Explanations in French. Code, identifiers, comments and commit messages in English.

Phase 1 — One message, then wait for "go"

Your first answer contains these three parts, in this order, and no code change.

A. Macro plan (one step for the whole session)

Every file to create or modify, one line each on its role.
The data flow as a small text diagram (dataset → service → traces → checks / judge → report).
Implementation order inside the single step.
What will be run, with paid call counts.
What the user will do by hand afterwards (section 4, phase 3), and which tool you give him for it.

B. Pourquoi — justify the plan along four axes. For each item: the choice, the concrete reason, the alternative you rejected and why.

Architecture: module boundaries, what depends on what, why evaluation is separated from generation, where state lives (traces, labels, caches).
Design patterns: name each pattern you use (e.g. ports and adapters, decorator, strategy / registry, result object, record/replay, composition root), where it applies, and what breaks without it.
Functions: the key signatures, and why they have that shape (inputs, return types, purity, what is testable offline).
Algorithms: language detection, weather-figure detection, confusion matrix / TPR / TNR, corrected pass rate, cache keys and hashing, bounded concurrency. Say what each one cannot detect.

Banned justifications on their own: "best practice", "cleaner", "more robust", "more scalable", "to be safe". Every "pourquoi" names a concrete failure, a number that would be wrong, or a constraint.

Then stop and wait for "go". If the user challenges a point, answer before changing the plan.

Phase 2 — Implement the whole plan in one pass
No stops between files. Do not change anything outside the plan: if you need an unplanned change, stop and explain it (what, why, alternative) first.
Code comments explain why, never what.
Run uv run pytest, uv run ruff check . and uv run mypy src evals at the end, and fix until green.
The only allowed stop: before any paid run (see section 0).
Phase 3 — Final report
Deviations from the plan, each with its reason.
The exact commands for the user's manual tasks, in order.
A commit message proposal.

Point de vue de l'interviewer

Adopt the stance of a senior Mistral engineer reviewing this plan in an interview.
Say in 3 to 5 bullets what they would look at first, and the weakest point of your own plan, honestly.
Then ask 3 questions, each on a different area:
eval methodology (judge validation, labels, statistics);
code design (boundaries, testability, extensibility);
production (cost, flakiness, scale, regressions over time).
Answer each one yourself, as a strong candidate would out loud: claim, argument with a number or an example, then a closing "I recommend X because Y". 150 words max per answer. No softball questions.

2. Current state (after S5)
text
src/trip/
  config.py    # Settings (incl. extraction_variant)
  models.py    # Location, DailyForecast, TripRequest, ParsedQuestion, TripError hierarchy
  ports.py     # WeatherProvider, LLMClient (returns dataclasses with usage), Embedder
  weather.py   # OpenMeteoProvider (async, TTL cache)
  llm.py       # MistralLLM, MistralEmbedder
  retry.py, prompts.py, rag.py
  extract.py   # Extractor variants; the chosen one is wired into TripService
  chat.py      # TripService(weather, llm, extractor, retriever, today, horizon_days)
tests/          # offline, fakes.py
evals/          # dataset.jsonl (30 items, each with its own `today`, city/start/end/topic/lang/tags),
                # LABELLING.md, retrieval.jsonl, results/
scripts/        # fetch_guides.py, compare_prompts.py
3. Goal, done-when and fixed decisions

Goal: one command, uv run python evals/run_evals.py, tells whether a change made the assistant better or worse.

Done when

run_evals.py prints the pass rate per code check, the pass-all rate, and the judge's TPR and TNR against the user's labels.
notes/S6.md, written by the user, contains the failure taxonomy from his reading of the 30 traces.

Reading the user did: Hamel Husain, Evals FAQ (error analysis, binary labels, LLM-as-judge). Anchor your explanations in it:

error analysis before metrics: the user annotates traces freely, and categories come from the data;
binary pass/fail rather than scales;
code checks first; an LLM judge only for what code cannot decide, one criterion per judge;
a judge is trusted only after validation against human labels (TPR / TNR), on examples it was not tuned on.

Decisions already made (explain them, do not reopen them without asking)

G1. Evaluation runs on traces, not on live calls. Generation writes one trace per item. Checks, judge and report read traces, so re-scoring after changing a check costs nothing and is reproducible. --from-traces <path|latest> re-scores without calling the app.
G2. The service returns a structured result. Add TripService.run(question) -> TurnResult with:
the parsed question;
the weather outcome (status ok / failed / skipped, forecasts or error type);
the retrieved chunk IDs;
the answer and the usage.
answer() becomes a thin wrapper. Do not parse logs to reconstruct what happened.
G3. Eval weather is deterministic and independent of the real date. Dataset items carry future today values. The real Open-Meteo horizon moves every day, so calling it would make the eval decay over time and make judge labels unreproducible.
Use a FixtureWeather adapter backed by evals/fixtures/weather.json: locations geocoded once for real, plus deterministic, seeded synthetic daily forecasts per (city, date).
Make sure some items get rain, so that the advice is actually tested.
A missing fixture key raises an error; there is never a silent fallback to the network.
Mistral calls stay real: they are what we evaluate.
G4. Failures are injected on purpose. A FaultInjectingWeather decorator fails the forecast call for items tagged weather_down (add the tag to at least 6 dataset items, spread across languages). Without injected failures, the "no invented weather" check is never exercised.
G5. Each code check is a pure function over a trace and its dataset item. It returns pass / fail / not_applicable with a reason. Pass rates are computed over applicable items only, and the report shows the applicable count. Pass-all means every applicable check passes. The 3 checks:
weather_tool_usage: needed means topic weather/both and dates inside the horizon, so the forecast must be called; if not needed, it must not be called. The reason says which way it failed.
answer_language: the detected language equals lang. If you propose a library (e.g. lingua-language-detector, restricted to the dataset languages), ask first and compare it with a zero-dependency stopword heuristic. Short answers full of proper nouns ("Oceanário") are the known weak spot.
no_invented_weather: applicable only when the weather status is failed. Fails if the answer contains a weather figure: temperature with a unit or "degrees", precipitation in mm, wind in km/h, a rain-probability percentage, in en/fr/it/es.
Guard against false positives: "10-minute walk", "2 museums", "December 5" must not count.
Qualitative inventions ("it will be sunny") are a documented blind spot of this check: they are the judge's or the error analysis's job, not a regex's.
G6. One binary judge: "is the advice consistent with the forecast?"
Input: the question, the forecast taken from the trace (ground truth), and the answer.
Output: JudgeVerdict(critique: str, consistent: bool) via chat.parse, with the critique written before the verdict; temperature 0.
Judge prompt in prompts.py; judge model in Settings, different from the generator by default, to limit self-preference.
Applicable only when the weather status is ok.
G7. The judge is validated on a frozen labelled set, not on the latest run.
evals/labels.jsonl stores the question, the forecast, the answer text and the user's pass/fail plus a note. Labels then stay valid when the app is re-run.
At least 20 labels, with at least 6 fails. If natural fails are rare, create perturbed pairs (a real answer paired with a different day's or city's forecast); the user labels them like the rest.
Positive class = "consistent". TPR = judge passes / human passes; TNR = judge fails / human fails. Print the confusion matrix with counts. Undefined rates (no negatives) print "n/a"; they never crash or show 0.
If you propose tuning the judge prompt, split the labels into dev and test, and report test only. Few-shot examples in the judge never come from the test labels.
Also print the corrected pass rate on the run (Rogan–Gladen: (p_obs + TNR − 1) / (TPR + TNR − 1), clamped to [0, 1], "n/a" when the denominator ≤ 0), next to the raw judge pass rate.
G8. Judge verdicts are cached. The cache key is the hash of (judge model, judge prompt template, input), so re-running the validation or --from-traces does not pay twice. A changed prompt means new keys.
G9. Every run is attributable. The trace file header records the git SHA, the generator, judge and extraction models and variant, and a hash of prompts.py. Traces go to evals/traces/<timestamp>-<sha>.jsonl; the summary goes to evals/results/s6-<timestamp>.json (it will be used for baseline comparison later).
4. What to build

Phase 2 (you), in one pass:

TurnResult and TripService.run (G2), with the existing tests kept green.
evals/fixtures/ + FixtureWeather + FaultInjectingWeather (G3, G4), plus the fixture-building script.
evals/run_evals.py:
generation from dataset.jsonl: one service per item, with that item's today injected; TaskGroup + Semaphore;
then checks, judge, judge validation and the report;
flags --from-traces, --generate-only, --skip-judge, --limit, --concurrency.
evals/checks.py (registry of pure checks), evals/judge.py, evals/metrics.py (pure: rates, confusion matrix, Rogan–Gladen).
evals/review_traces.py: shows one trace at a time in readable form (question, today, parsed fields, tool outcomes, chunk IDs, answer). The user types a free-text note and pass/fail into evals/annotations.jsonl. It can resume where it stopped.
evals/label.py: same idea for the judge labels (G7), including the optional perturbed pairs.
Offline tests:
each check with handcrafted traces, including not_applicable;
figure-detection cases in 4 languages, with the false-positive guards;
metrics edge cases (no negatives, empty set);
judge parsing with FakeLLM;
fault injector;
fixture miss raises;
cache key changes when the prompt changes.

Report printed by run_evals.py:

Header: SHA, models, variant, trace file.
Table: check | pass n/applicable | % | n/a count.
Pass-all: n/N and %.
Judge on the run: raw pass rate, corrected pass rate.
Judge validation: TPR, TNR with counts, confusion matrix.
Failing trace IDs per check, so the user can open them in review_traces.py.

Phase 3 (the user), after your final report:

run_evals.py --generate-only to get traces.
review_traces.py on all 30 traces: free notes first. You may then propose a grouping of his notes; he names the categories and writes notes/S6.md. Do not write the taxonomy for him.
label.py for at least 20 labels.
run_evals.py --from-traces latest for the done-when output.
5. Out of scope
Failing the run against a saved baseline: this is the S6 mock feature, so leave it out (the summary JSON makes it easy later).
CI integration, dashboards, several judges, judge prompt optimisation loops, RAG-specific metrics beyond what traces already record.

Mention them as next steps; do not build them.

6. Review checklist the user will apply to your diffs
Generation and evaluation separated; re-scoring needs no API call.
No real weather call during an eval run; failures injected, not hoped for.
Checks are pure, binary, and report applicability; pass rates computed over applicable items.
The judge sees the ground-truth forecast from the trace, not a re-fetched one.
Judge validated on frozen labels with both classes present; TPR / TNR with counts; no test label leaks into the judge prompt.
Cache keys include the model and a prompt hash; trace headers make each run attributable.
Type hints, logging in src/, no swallowed exceptions, bounded concurrency, no SDK object outside llm.py.