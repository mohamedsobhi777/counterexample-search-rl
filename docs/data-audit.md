# Data audit, 2026-10-10

Machine-readable measurements: `reports/data-audit.json`. Per-submission hash manifests are stored under ignored `data/manifests/` and can be regenerated; contestant source is not committed.

The pinned first CodeContests training shard contains 342 problems. Twelve have no supplied correct programs and 70 have no supplied incorrect programs. These are overlapping marginal counts, not a final eligibility estimate. No normalized statement duplicates were found within this shard; this is neither a full-corpus duplicate audit nor a contamination guarantee. File-I/O metadata is empty throughout this shard, which does not prove all programs use standard input correctly.

UOJ-Bench was inspected at commit `ce1c006d9f6cf57670d15e62c3e63a08ea669adb`. It contains 1,046 hack records across 331 problems and a 672-problem statement file. The native evaluation scripts require `UOJ_API_KEY`. No root license file was present. It remains a candidate external benchmark; no claims of local oracle equivalence or redistribution permission are made. No judge submissions have been sent.

CodeContests' dataset card declares CC BY 4.0; its acknowledged components include MIT- and Apache-2.0-licensed sources. The final artifact release must retain upstream attribution and check applicable rights for source-platform content. The current repository stores only audit metadata and independently authored pilot specifications, not bulk source redistribution.

## Pilot input validity

The three explicitly validated tasks contain 435 supplied inputs. All public and private inputs passed the implemented grammar/constraint checks; 53 generated inputs failed them (23 Phone Numbers, 30 Elections). Examples include a digit string whose length differs from the declared count and zero votes where the constraint requires at least one. The 382 retained inputs matched the independent oracles. This is a local audit of three tasks, not a dataset-wide invalidity estimate. See `reports/input-validity-audit.json`.
