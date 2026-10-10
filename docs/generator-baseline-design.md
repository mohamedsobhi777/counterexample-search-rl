# Published-generator validation baseline

This extends the approved conventional-baseline study to the exact 112-candidate validation cohort. It does not replace hand-authored random/boundary baselines or the learned methods.

## Choice and limits

Use published CodeContests+ generator programs and command settings, with fresh explicit random seeds. This provides task-specific generator access unavailable to the statement-and-code model. Report it as a privileged published-generator stress baseline, not equal-information random testing. Alternatives are new hand-authored grammars (more engineering and tuning risk) and model-written generators (a separate learned baseline). Existing construction witnesses/private tests must not become baseline proposals.

The cohort was selected partly using published generator settings. Fresh seeds do not eliminate this selection bias or guarantee novel inputs: deterministic edge cases may repeat. Preserve duplicates and charge their slots. Do not filter commands or select smaller inputs after observing discovery outcomes.

## Frozen generation

Read only the original initial-round requests for candidate identities, the split manifest for record hashes, and each problem's generator source/command text. Do not read construction witnesses or private test inputs when creating proposals. Parse direct argv commands with the existing shell-free parser, deduplicate identical settings preserving first occurrence, and shuffle complete cycles using a problem-specific SHA-256-derived seed. Freeze 32 command slots per problem and retain the four-slot prefix. Each slot receives a distinct explicit seed derived from the experiment seed, problem, and slot. Every problem uses the same list for all candidates.

All 19 inspected generators call `registerGen(argc, argv, 1)` once. Instrument exactly that call with `rnd.setSeed(opt<long long>("cex_seed"));`, and append the consumed named seed argument. Freeze original and instrumented source hashes; reject ambiguous registration or an existing reserved option. This changes randomness explicitly, not input-generation logic. Compile and execute only in the existing sandbox with pinned testlib and image identity.

Each proposal has a 2.5-second generator timeout and an 8,193-byte output cap. Only normal-exit output with at most 8,192 raw UTF-8 bytes can reach the judge. Failure, invalidity, oversized output, and duplicates consume slots. Compile or infrastructure failures are reported and never silently drop a problem or candidate.

## Artifacts and evaluation

The committed manifest precedes generation and binds cohort requests, problem records, split manifest, testlib, image, command order, explicit seeds, source instrumentation, and limits. Save raw execution events, source copies, every usable input, timing, and hashes in ignored outputs. The generation runner refuses overwrite, checks all identities, and writes per-problem files before a final summary. Runtime observations must not mutate the frozen manifest.

Then evaluate the common proposal stream independently for every candidate with the fixed validator, two references, and checker. Stop each candidate on its first normal-exit wrong answer or infrastructure/reference failure. Keep all 112 in coverage reports. Report four- and 32-slot endpoints, per-problem discovery, invalid/failure statuses, actual validator/reference/checker/candidate executions, and generator runtime separately. Shared input-generation cost is amortized across candidates and must be identified as such. No language-model token-cost equivalence is implied. Positive findings require independent semantic and repeat audits before manuscript claims.

## Verification

Check deterministic command/seed scheduling, deduplication without outcome filtering, exact source instrumentation, and rejection of ambiguous source patterns. Run a sandbox smoke test showing same-seed reproducibility, different-seed variability for a random setting, and validator acceptance. Run the frozen full input bank only after these pass. Never execute final-test programs in this study.
