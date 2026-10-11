# First semantic correction review

Twenty-five additional training problems now have a focused statement/validator review in the two static-review reports. Together with 260B, this reaches 26 of the 75 training problems; 49 remain. Reviewing source is not a proof of arbitrary-input correctness or resource safety. Some recursive graph validators and the expensive modular-shift validator retain resource concerns.

## Reproduced gaps

- **1506F:** its supplied validator accepts two distinct points in the same layer, although one downward path cannot visit both. The [official statement](https://codeforces.com/problemset/problem/1506/F) guarantees traversability. Sort targets by row, starting at `(1,1)`. Each adjacent pair must satisfy `0 <= delta_column <= delta_row`. This is necessary because each move increments row by one and column by zero or one. It is sufficient because that many diagonal and vertical steps connect the pair, and each edge can be activated at finite cost. An independent enumeration of all paths through five layers agrees for every target subset of size one through three. All six stored human witnesses pass; there are no stored mutation witnesses for this task.
- **331D2:** the supplied validator uses D3 limits of 100,000 for arrow count and campus size. The [D2 statement](https://codeforces.com/problemset/problem/331/D2) assigns limits of 1,000 to this subproblem. A zero-arrow input with campus size 1,001 is accepted by the supplied validator and rejected by the supplemental bound check. All four human and six mutation witnesses satisfy the D2 bounds. The original geometric validator remains necessary.
- **147B:** the existing content-addressed statement repair restores `n <= 300` from the [official formula image](https://espresso.codeforces.com/0d16348eee67d88f6667edf93a293fdb8b30603c.png). The supplied validator permits 100,000 rooms; a 301-room, zero-door input reproduces the gap. All six human and one mutation witness satisfy the official header bounds. The supplement does not replace edge/format checks.

The first two omissions were reproduced before the 147B extension. Exact original helper bytes are retained at `outputs/semantic-guard-first-helper-v1.py` and archived with the first report, preserving its source hash. The current helper adds the 147B check. Fifteen targeted tests pass in total, including the existing calendar tests.

## A cap-dependent guarantee

1311C's supplied validator omits its stated bound of two billion presses per letter. For this harness's 8,192-byte inputs, a valid string of length `n` and a list of `m` integers imply `n <= 8192` and `m <= 8192`. Total presses are at most `n*(m+1) <= 67,117,056`, so the guarantee holds within this domain. A future larger input budget must revisit that argument; the supplied validator is not sufficient on the full stated domain.

## Staged correction

The verified 260B witness repair is stored in a source-hash-bound overlay. Separate candidate exports contain 440 human and 223 mutation rows before token filtering/matching. Exactly one human target and its witness hash change; prompts, source identities and all mutation rows remain unchanged. Implemented supplements check 22 human and 13 mutation rows. Both candidate manifests explicitly set `training_ready=false` and use a role distinct from training exports. Broader review, corrected source matching, token-budget auditing and a new execution protocol remain required. Historical inputs, judges and checkpoints are untouched.
