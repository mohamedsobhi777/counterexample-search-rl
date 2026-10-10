# Independent large-input check for 167_C

The official statement (https://codeforces.com/problemset/problem/167/C) permits subtracting a **power** of the smaller positive number, or taking the larger modulo the smaller. A zero coordinate is losing. The dataset's flattened `ak` spelling is ambiguous; frozen model prompts are retained and the ambiguity is disclosed.

Our existing small oracle enumerates every legal move with memoized minimax. The generator baseline produces much larger integers. Its new checker uses the following mathematical characterization, cross-checked against exhaustive minimax on all 3,721 ordered pairs in 0..60. This is a proof-based large-input check, not exhaustive search over 10^18 states. It is a standard game characterization, not a research contribution or evidence of a new algorithm.

Sort a <= b and write b = q*a+r, with q >= 1 and 0 <= r < a. Let C be the winning status of (r,a). The modulo move always reaches C. If C is losing, the original position wins immediately.

Otherwise C is winning. Subtracting a^k preserves r and reduces q by a^(k-1). At q=0, the game reaches C, so its boundary value is winning. This reduces the remaining choice to a subtraction game on q with moves 1,a,a^2,... and a winning boundary at zero.

If a is odd, every allowed subtraction is odd. Odd q is losing: every move reaches an even, winning quotient. Positive even q wins by subtracting one, reaching odd q. This is induction on q, with the winning zero boundary.

If a is even, put d=a+1. Every power of a is congruent to +1 or -1 modulo d. The losing residues are precisely 1,3,...,a-1. From one of these residues, subtracting either +1 or -1 reaches an even residue in 0..a; there is no wrap at these interior odd residues. Conversely, from positive even residue 2..a, subtract one to reach a losing residue. From residue zero with q>0, q>=a+1, so subtracting a is legal and reaches residue one. The q=0 boundary remains winning. Induction on q proves the classification.

Recursing to (r,a) strictly decreases the larger coordinate, so the Euclidean recursion terminates. The implementation checks every input constraint before applying this characterization. Small inputs continue to use explicit move enumeration; the characterization and exhaustive implementation are compared separately in tests. Zero states, equal coordinates, and maximum legal values receive additional checks.

This argument certifies expected outputs for the targeted inputs. It does not certify all benchmark validators, pretraining independence, or contestant-program determinism. Positive candidate findings still require the same 20 normal-exit wrong-answer repeats.
