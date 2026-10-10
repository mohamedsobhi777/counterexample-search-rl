# Episode comparison reporting

The approved study compares independent samples with feedback and trained with untrained policies. Report an entire terminal episode, each attempt prefix, and conservative per-candidate generated-token caps. A success counts only once its full action fits the cap; outputs cannot be truncated into cheaper successes. Prompt tokens and executions are separate costs, not interchangeable with generated tokens. Keep every eligible candidate in the denominator, including context and infrastructure failures.

Alternative summaries are a final success count alone (hides costs), pooled candidate bootstrap (understates problem dependence), or paired whole-problem comparison across attempt and token prefixes. Use the third, reusing the existing descriptive cluster bootstrap. These are exploratory curves, not multiple confirmatory tests.

The comparison CLI verifies content-addressed states and exact candidate coverage, initial prompts, split, source pool, statement-export manifest, stability audit, seed, episode protocol, and generation settings. Require either the checkpoint or feedback mode to differ, never both. Reject unfinished episodes. Save per-condition costs, status counts, by-attempt curves, generated-token curves, and input manifest hashes. Require retained-success semantic/repeat audits separately before claiming benchmark validity.

Check with hand-constructed trajectories: delayed success, success exceeding a token cap, early stopping, unsuccessful attempts, unequal problem sizes, candidate mismatch, changed prompts, changed budgets, and unfinished runs. No cloud work is required for these metric checks.
