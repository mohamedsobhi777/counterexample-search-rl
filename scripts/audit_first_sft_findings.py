"""Independent small-input oracles and repeat checks for selected model findings.

These bounded oracles implement the statement directly. They do not establish
general validator correctness and must not be used as benchmark-wide oracles.
"""
import argparse
import itertools
import json
import math
from pathlib import Path
from cexsearch.provenance import sha256_file, write_json
from cexsearch.sandbox import Sandbox


def boxes(test):
    lines = test.splitlines()
    n, q = map(int, lines[0].split())
    assert 1 <= n <= 200_000 and 1 <= q <= 200_000
    a = list(map(int, lines[1].split())); w = list(map(int, lines[2].split()))
    assert len(a) == len(w) == n and len(lines) == q+3
    assert all(1 <= x <= 10**9 for x in a+w)
    assert all(x < y for x, y in zip(a, a[1:]))
    answers = []
    for line in lines[3:]:
        x, y = map(int, line.split())
        if x < 0:
            assert 1 <= -x <= n and 1 <= y <= 10**9
            w[-x-1] = y
        else:
            assert 1 <= x <= y <= n
            # Preserve box order; moving to consecutive positions minimizes
            # sum w_i*abs((a_i-i)-start). Enumerate every integer start between
            # the smallest and largest shifted positions for this tiny input.
            positions = [a[i]-i for i in range(x-1, y)]
            assert max(positions)-min(positions) <= 100 and n <= 100
            cost = min(sum(w[i]*abs(a[i]-i-start) for i in range(x-1, y))
                       for start in range(min(positions), max(positions)+1))
            answers.append(str(cost % 1_000_000_007))
    return answers


def compression(test):
    lines = test.splitlines(); n = int(lines[0])
    assert 4 <= n <= 5200 and n % 4 == 0 and len(lines) == n+1
    assert all(len(line) == n//4 and all(c in '0123456789ABCDEF' for c in line) for line in lines[1:])
    assert n <= 64  # This exhaustive audit is intentionally bounded.
    bits = [''.join(format(int(c, 16), '04b') for c in line) for line in lines[1:]]
    valid = []
    for size in range(1, n+1):
        if n % size == 0 and all(bits[i][j] == bits[(i//size)*size][(j//size)*size]
                                for i in range(n) for j in range(n)):
            valid.append(size)
    return [str(max(valid))]


def segments(test):
    values = list(map(int, test.split())); t = values[0]; offset = 1; total = 0; answers = []
    assert 1 <= t <= 100
    for _ in range(t):
        n = values[offset]; offset += 1; total += n
        assert 1 <= n <= 100_000
        pairs = []
        for _ in range(n):
            l, r = values[offset:offset+2]; offset += 2
            assert 1 <= l <= r <= 10**9
            pairs.append((l, r))
        # An optimal interval can have endpoints among input endpoints.
        endpoints = sorted({v for pair in pairs for v in pair})
        assert len(endpoints) <= 100 and n <= 100
        answers.append(str(min(b-a for a in endpoints for b in endpoints if a <= b
                               and all(a <= r and b >= l for l, r in pairs))))
    assert offset == len(values) and total <= 100_000
    return answers


def lexicographic_euler_walk(n):
    # Hierholzer traversal consumes outgoing edges in label order, and splices
    # exhausted walks in reverse finishing order. This yields the least Euler
    # walk from vertex 1, without using the task-specific sequence formula.
    assert 2 <= n <= 100
    next_neighbor = [1]*(n+1); stack = [1]; finished = []
    while stack:
        node = stack[-1]
        if next_neighbor[node] == node: next_neighbor[node] += 1
        if next_neighbor[node] > n:
            finished.append(stack.pop())
        else:
            target = next_neighbor[node]; next_neighbor[node] += 1
            stack.append(target)
    path = finished[::-1]
    assert len(path) == n*(n-1)+1 and path[0] == path[-1] == 1
    assert len(set(zip(path,path[1:]))) == n*(n-1)
    return path


def cycles(test):
    lines = test.splitlines(); t = int(lines[0]); assert 1 <= t <= 100 and len(lines) == t+1
    answers = []; total_n = total_length = 0
    for line in lines[1:]:
        n, l, r = map(int, line.split()); total_n += n; total_length += r-l+1
        assert 2 <= n <= 100_000 and 1 <= l <= r <= n*(n-1)+1 and r-l+1 <= 100_000
        assert n <= 100  # Bound complete graph materialization.
        if n > 4:
            path = lexicographic_euler_walk(n)
            answers.extend(map(str,path[l-1:r]))
            continue
        # Exhaustive lexicographic DFS remains the tiny-graph cross-check.
        path = [1]; used = set()
        def visit():
            if len(used) == n*(n-1): return path[-1] == 1
            u = path[-1]
            for v in range(1, n+1):
                if u == v or (u, v) in used: continue
                used.add((u, v)); path.append(v)
                if visit(): return True
                path.pop(); used.remove((u, v))
            return False
        assert visit()
        answers.extend(map(str, path[l-1:r]))
    assert total_n <= 100_000 and total_length <= 100_000
    return answers


def candles(test):
    a, b = map(int, test.split()); assert 1 <= a <= 1000 and 2 <= b <= 1000
    fresh = a; remains = hours = 0
    while fresh:
        fresh -= 1; hours += 1; remains += 1
        if remains == b: remains = 0; fresh += 1
    return [str(hours)]


def multiplication(test):
    values = list(map(int, test.split())); assert len(values) == 1
    k = values[0]; assert 2 <= k <= 10
    def base(value):
        digits = []
        while value:
            value, digit = divmod(value, k); digits.append(str(digit))
        return ''.join(reversed(digits))
    return [base(i*j) for i in range(1, k) for j in range(1, k)]


def squares(test):
    lines = test.splitlines(); n = int(lines[0]); assert 1 <= n <= 100_000 and len(lines) == n+1
    points = {tuple(map(int, line.split())) for line in lines[1:]}
    assert len(points) == n and all(len(p) == 2 and all(0 <= v <= 100_000 for v in p) for p in points)
    assert n <= 100
    count = 0
    for x, y in points:
        for right, top in points:
            if right > x and top-y == right-x:
                count += (right, y) in points and (x, top) in points
    return [str(count)]


def centroid_cut_enumeration(n, edges):
    # Root independently at every proposed centroid. A single edit can help
    # only by cutting a piece out of its unique oversized component. Enumerate
    # every possible such cut, then attach the piece directly to the root.
    assert 2 <= n <= 2000 and len(edges)==n-1
    adjacency=[[] for _ in range(n)]
    for u,v in edges: adjacency[u].append(v);adjacency[v].append(u)
    answers=[];half=n//2
    for root in range(n):
        parent=[-2]*n;parent[root]=-1;order=[root];branch=[-1]*n
        for u in order:
            for v in adjacency[u]:
                if v==parent[u]:continue
                assert parent[v]==-2  # Reject cycles, even if disconnected.
                parent[v]=u;branch[v]=v if u==root else branch[u];order.append(v)
        assert len(order)==n
        size=[1]*n
        for u in reversed(order[1:]):size[parent[u]]+=size[u]
        big=[v for v in adjacency[root] if size[v]>half]
        if not big:answers.append(1);continue
        assert len(big)==1
        b=big[0]
        answers.append(int(any(branch[v]==b and size[b]-half<=size[v]<=half for v in order[1:])))
    return answers


def centroids(test):
    # The missing formula in the archived statement is n/2, independently
    # inspected in the original Codeforces formula image:
    # https://espresso.codeforces.com/a64c1b2df604f8cfa9acf6716a3cc1424488361e.png
    lines = test.splitlines(); n = int(lines[0]); assert 2 <= n <= 400_000 and len(lines) == n
    edges = set()
    for line in lines[1:]:
        u, v = map(int, line.split()); assert 1 <= u <= n and 1 <= v <= n and u != v
        edges.add(tuple(sorted((u-1, v-1))))
    assert len(edges) == n-1
    if n > 12: return list(map(str,centroid_cut_enumeration(n,edges)))
    def components(es, removed=None):
        remaining = set(range(n))-{removed}; sizes = []
        while remaining:
            start = remaining.pop(); group = {start}; pending = [start]
            while pending:
                u = pending.pop()
                for x, y in es:
                    v = y if x == u else x if y == u else None
                    if v in remaining:
                        remaining.remove(v); group.add(v); pending.append(v)
            sizes.append(len(group))
        return sizes
    assert components(edges) == [n]
    answers = [0]*n
    def observe(es):
        for v in range(n):
            if max(components(es, v)) * 2 <= n: answers[v] = 1
    observe(edges)
    # Enumerate every possible edge removal/insertion; retain only trees.
    for old in edges:
        rest = edges-{old}
        for u in range(n):
            for v in range(u+1, n):
                new = rest | {(u, v)}
                if len(new) == n-1 and components(new) == [n]: observe(new)
    return list(map(str, answers))


def reading(test):
    c, v0, v1, acceleration, overlap = map(int, test.split())
    assert 1 <= c <= 1000 and 0 <= overlap < v0 <= v1 <= 1000 and 0 <= acceleration <= 1000
    last_page = days = 0
    while last_page < c:
        speed = min(v1, v0+days*acceleration)
        if days: last_page -= overlap
        # Simulate individual pages rather than use the candidate's formula.
        for _ in range(speed):
            last_page += 1
            if last_page == c: break
        days += 1
    return [str(days)]


def lamps(test):
    lines = test.splitlines(); assert len(lines) == 3
    n, m, k = map(int, lines[0].split())
    blocked = list(map(int, lines[1].split())); costs = list(map(int, lines[2].split()))
    assert 1 <= k <= n <= 10**6 and 0 <= m <= n and len(blocked) == m and len(costs) == k
    assert all(0 <= x < n for x in blocked) and all(x < y for x, y in zip(blocked, blocked[1:]))
    assert all(1 <= c <= 10**6 for c in costs)
    if not blocked:
        # Fixed power p covers at most p distance per lamp. Placing at
        # 0,p,2p,... attains that lower bound when every position is allowed.
        return [str(min(((n+power-1)//power)*cost for power,cost in enumerate(costs,1)))]
    assert n <= 500 and k <= 100
    if n > 14:
        return lamps_dynamic(n, set(blocked), costs)
    allowed = [x for x in range(n) if x not in blocked]; best = None
    for power, cost in enumerate(costs, 1):
        for mask in range(1, 1 << len(allowed)):
            covered = 0; count = 0
            for i, position in enumerate(allowed):
                if mask & (1 << i):
                    if position > covered: break
                    covered = max(covered, position+power); count += 1
            if covered >= n:
                value = cost*count
                best = value if best is None else min(best, value)
    return [str(-1 if best is None else best)]


def lamps_dynamic(n, blocked, costs):
    # Exact shortest-path DP over contiguous coverage endpoints. Explore every
    # usable next placement, independently of any greedy contestant algorithm.
    best = None
    for power, cost in enumerate(costs, 1):
        dp = [n+1]*(n+1); dp[0] = 0
        for covered in range(n):
            if dp[covered] == n+1: continue
            for position in range(covered+1):
                if position in blocked: continue
                end = min(n, position+power)
                if end > covered: dp[end] = min(dp[end], dp[covered]+1)
        if dp[n] <= n:
            value = dp[n]*cost
            best = value if best is None else min(best, value)
    return [str(-1 if best is None else best)]


def bit_count_dp(counts):
    # Any two bit vectors with the same weight differ only by a column
    # permutation. Adding a row of c set bits with overlap j changes XOR
    # weight x to x+c-2*j. All overlaps 0..min(x,c) are realizable: leading
    # zero positions are unbounded in the statement. Keep every reachable
    # weight, rather than using the contest solution's parity/max formula.
    assert 1 <= len(counts) <= 12 and all(1 <= c <= 60 for c in counts)
    answer = 0
    for start in range(len(counts)):
        reachable = {0}
        for count in counts[start:]:
            reachable = {weight+count-2*overlap for weight in reachable
                         for overlap in range(min(weight,count)+1)}
            answer += 0 in reachable
    return answer


def bit_rearrangements(test):
    values = list(map(int, test.split())); n = values[0]; a = values[1:]
    assert 1 <= n <= 300_000 and len(a) == n and all(1 <= x <= 10**18 for x in a)
    # A single positive integer cannot become zero by permuting its bits:
    # the positive number of set bits is invariant. No enumeration is needed.
    if n == 1: return ['0']
    counts = [x.bit_count() for x in a]
    if n > 8 or sum(counts) > 12:
        return [str(bit_count_dp(counts))]
    # Explicit bit-mask enumeration for the original tiny-input audit.
    answer = 0
    for start in range(n):
        for end in range(start+1, n+1):
            row_counts = counts[start:end]; total = sum(row_counts)
            if total % 2: continue
            # A zero-XOR arrangement uses at least two set bits per occupied
            # column, hence at most total/2 columns. Relabel occupied columns
            # into this finite width, then enumerate all bit permutations.
            width = total//2; reachable = {0}
            for count in row_counts:
                masks = [sum(1 << bit for bit in positions)
                         for positions in itertools.combinations(range(width), count)]
                reachable = {old ^ mask for old in reachable for mask in masks}
            answer += 0 in reachable
    return [str(answer)]


def shuffle_digits(x, y):
    low_to_high = []
    for b, a in itertools.zip_longest(str(y)[::-1], str(x)[::-1], fillvalue=''):
        low_to_high.extend([b, a])
    return int(''.join(low_to_high)[::-1])


def submarine(test):
    values = list(map(int, test.split())); n = values[0]; a = values[1:]
    assert 1 <= n <= 100_000 and len(a) == n and all(1 <= x <= 10**9 for x in a)
    assert n <= 1000  # At most one million directly enumerated ordered pairs.
    return [str(sum(shuffle_digits(x, y) for x in a for y in a) % 998_244_353)]


def table_flips(test):
    lines = test.splitlines(); n, m = map(int, lines[0].split()); rows = lines[1:]
    assert 1 <= n <= 20 and 1 <= m <= 100_000 and len(rows) == n
    assert all(len(row) == m and set(row) <= {'0', '1'} for row in rows)
    if n == 1 or m == 1: return ['0']  # Flip each one-bit row/column independently.
    assert n+m <= 16 and n*m <= 64  # Enumerate every row/column flip subset.
    return [str(min(sum(int(rows[i][j]) ^ ((r >> i) & 1) ^ ((c >> j) & 1)
                        for i in range(n) for j in range(m))
                    for r in range(1 << n) for c in range(1 << m)))]


def garden(test):
    values = list(map(int, test.split())); n, length = values[:2]; buckets = values[2:]
    assert 1 <= n <= 100 and 1 <= length <= 100 and len(buckets) == n
    assert all(1 <= size <= 100 for size in buckets)
    # Enumerate hours directly: using one fixed bucket must cover exactly the
    # garden, with neither overlaps nor watering outside its endpoints.
    possible = [hours for hours in range(1, length+1)
                if any(hours*size == length for size in buckets)]
    assert possible  # The statement guarantees a feasible bucket.
    return [str(min(possible))]


def toy_train(test):
    lines = test.splitlines(); n, m = map(int, lines[0].split())
    assert 2 <= n <= 5000 and 1 <= m <= 20000 and len(lines) == m+1
    waiting = {}
    for line in lines[1:]:
        a, b = map(int, line.split())
        assert 1 <= a <= n and 1 <= b <= n and a != b
        waiting.setdefault(a-1, []).append(b-1)
    # Exhaust all loading orders and literally move the train one station per
    # second. Skipping a load cannot help: capacity is infinite, deliveries are
    # free, and the path/speed are fixed. This bounded simulator uses no contest
    # formula or reference implementation.
    assert n <= 1000 and m <= 12
    permutations = math.prod(math.factorial(len(v)) for v in waiting.values())
    assert n*n*(m+1)*permutations <= 3_000_000
    origins = sorted(waiting)
    schedules = list(itertools.product(*(sorted(set(itertools.permutations(waiting[a]))) for a in origins)))
    answers = []
    for start in range(n):
        best = n*(m+1)
        for orders in schedules:
            queues = dict(zip(origins, orders)); loaded = {a:0 for a in origins}
            aboard = []; delivered = 0
            for time in range(best+1):
                station = (start+time) % n
                delivered += aboard.count(station)
                aboard = [b for b in aboard if b != station]
                if delivered == m:
                    best = time
                    break
                if station in queues and loaded[station] < len(queues[station]):
                    aboard.append(queues[station][loaded[station]])
                    loaded[station] += 1
        answers.append(str(best))
    return answers


def prize_split_scan(positions):
    # Crossed assignments can be uncrossed: replacing left->y,right->x for
    # x<y by left->x,right->y never increases either runner's distance.
    # Thus some optimum has a prefix for the left runner and suffix for right.
    return min(max(positions[k-1]-1 if k else 0,
                   1000000-positions[k] if k<len(positions) else 0)
               for k in range(len(positions)+1))


def prizes(test):
    values = list(map(int, test.split())); n = values[0]; positions = values[1:]
    assert 1 <= n <= 100000 and len(positions) == n
    assert all(2 <= x <= 999999 for x in positions)
    assert all(a < b for a,b in zip(positions, positions[1:]))
    if n > 18: return [str(prize_split_scan(positions))]
    # Enumerate every assignment for small inputs as an independent check.
    best = 1000000
    for mask in range(1 << n):
        left = max((x-1 for i,x in enumerate(positions) if mask & (1 << i)), default=0)
        right = max((1000000-x for i,x in enumerate(positions) if not mask & (1 << i)), default=0)
        best = min(best, max(left,right))
    return [str(best)]


def wizard_quotient_game(a,b):
    # See docs/wizard-game-audit-proof.md. The modulo move reaches the next
    # Euclidean state. If that state wins, legal power subtractions induce a
    # subtraction game on the quotient, with proved odd/even residue classes.
    if a==0 or b==0:return False
    a,b=sorted((a,b));q,r=divmod(b,a)
    if not wizard_quotient_game(r,a):return True
    if a%2:return q%2==0
    return (q%(a+1))%2==0


def wizard_game(test):
    # Enumerate actual legal moves; the first spell subtracts a**k, not a*k.
    # Primary statement: https://codeforces.com/problemset/problem/167/C
    from functools import lru_cache
    values = list(map(int, test.split())); t = values[0]
    assert 1 <= t <= 10000 and len(values) == 1+2*t
    pairs = list(zip(values[1::2], values[2::2]))
    assert all(0 <= a <= 10**18 and 0 <= b <= 10**18 for a,b in pairs)
    assert t <= 100
    if any(max(a,b)>100 for a,b in pairs):
        return ['First' if wizard_quotient_game(a,b) else 'Second' for a,b in pairs]
    @lru_cache(None)
    def wins(a,b):
        a,b = sorted((a,b))
        if a == 0: return False
        moves = {(a,b % a)}
        power = a
        while power <= b:
            moves.add((a,b-power))
            if a == 1: break
            power *= a
        return any(not wins(*sorted(move)) for move in moves)
    return ['First' if wins(*sorted(pair)) else 'Second' for pair in pairs]


def remembering_certificates(test):
    # Direct certificate: already-distinguishable strings require no edits.
    # With nonnegative costs, an achievable cost zero is globally optimal.
    lines = test.splitlines(); n,m = map(int,lines[0].split())
    assert 1 <= n <= 20 and 1 <= m <= 20 and len(lines) == 1+2*n
    strings = lines[1:1+n]
    costs = [list(map(int,line.split())) for line in lines[1+n:]]
    assert all(len(s)==m and all('a' <= c <= 'z' for c in s) for s in strings)
    assert all(len(row)==m and all(0 <= c <= 10**6 for c in row) for row in costs)
    if all(any(sum(s[column]==strings[row][column] for s in strings)==1
               for column in range(m)) for row in range(n)):
        return ['0']
    if m == 1:
        # Each equal-letter group can retain at most one unchanged row.
        # Keep its most expensive row; assign distinct new letters to others.
        groups = {}
        for word,row in zip(strings,costs): groups.setdefault(word,[]).append(row[0])
        return [str(sum(sum(group)-max(group) for group in groups.values()))]
    if len(set(strings)) == 1:
        # Either every row changes somewhere (sum of row minima), or a row
        # remains unchanged and all others must change a common column to
        # make that remaining row unique there. Enumerate that column/row.
        all_changed = sum(min(row) for row in costs)
        leave_one = min(sum(row[c] for row in costs)-max(row[c] for row in costs) for c in range(m))
        return [str(min(all_changed,leave_one))]
    raise AssertionError('Outside independently certified string cases')


def deja_vu_walks(test):
    # Literal walk/vision concatenation. E2 lengths count traversed edges,
    # as verified by the official sample (unlike E1's printed shop count).
    lines=test.splitlines();n,m=map(int,lines[0].split())
    assert 1<=n<=50 and 0<=m<=n*(n-1)//2 and len(lines)==m+1
    graph=[[] for _ in range(n+1)];pairs=set();total=0
    for line in lines[1:]:
        values=list(map(int,line.split()));assert len(values)>=3
        u,v,k=values[:3];vision=tuple(values[3:])
        assert 1<=u<=n and 1<=v<=n and u!=v and 0<=k<=n and len(vision)==k
        assert all(1<=x<=n for x in vision)
        pair=tuple(sorted((u,v)));assert pair not in pairs;pairs.add(pair)
        graph[u].append((v,vision));total+=k
    assert total<=100000
    counts=[0]*(2*n);visited=0
    def walk(path,vision):
        nonlocal visited
        visited+=1;assert visited<=1_000_000
        common=min(len(path),len(vision))
        if path[:common]!=vision[:common] or len(vision)>2*n+1:return
        edges=len(path)-1
        if edges and path==vision:counts[edges-1]+=1
        if edges==2*n:return
        for v,extra in graph[path[-1]]:walk(path+(v,),vision+extra)
    for start in range(1,n+1):walk((start,),())
    return [str(count%1000000007) for count in counts]


ORACLES = {'331_E2': deja_vu_walks, '544_E': remembering_certificates, '167_C': wizard_game, '938_B': prizes, '1129_A2': toy_train, '915_A': garden, '1030_E': bit_rearrangements, '1195_D2': submarine,
           '662_C': table_flips,
           '1053_C': boxes, '1107_D': compression, '1227_A': segments,
           '1334_D': cycles, '379_A': candles, '39_H': multiplication, '425_D': squares,
           '709_E': centroids, '820_A': reading, '990_E': lamps}

if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--tasks', nargs='+', choices=sorted(ORACLES), default=['1053_C', '1107_D'])
    parser.add_argument('--judged', type=Path, default=Path('outputs/validation-sft-human-v1/judged'))
    parser.add_argument('--output', type=Path, default=Path('reports/sft-first-findings-audit-v1.json'))
    args = parser.parse_args()
    root = args.judged
    audit_script_sha256 = sha256_file(Path(__file__))
    result = []
    for problem_id in args.tasks:
        oracle = ORACLES[problem_id]
        path = root/(problem_id+'.json')
        pool_path = Path('outputs/verified-validation-v2')/(problem_id+'-records.json')
        records = {r['source_sha256']: r for r in json.loads(pool_path.read_text())}
        for finding in json.loads(path.read_text()):
            if not finding['found']: continue
            expected = oracle(finding['input'])
            assert expected == finding['expected'].split()
            with Sandbox() as candidate:
                assert candidate.compile(records[finding['source_sha256']]['source']).status == 'compiled'
                repeats = candidate.run_many([finding['input']]*20)
            events = [{'status': r.status, 'stdout': r.stdout, 'returncode': r.returncode,
                       'wrong_tokens': r.status == 'ok' and r.stdout.split() != expected} for r in repeats]
            result.append({'id': problem_id, 'source_sha256': finding['source_sha256'],
                'input': finding['input'], 'independent_expected_tokens': expected,
                'constraints_checked': True, 'repeat_events': events,
                'repeat_wrong_answers': sum(r['wrong_tokens'] for r in events),
                'judged_file_sha256': sha256_file(path), 'pool_file_sha256': sha256_file(pool_path)})
    out = args.output
    if out.exists(): raise ValueError('Refusing to overwrite audit')
    write_json(out, {'role': 'targeted_model_findings_audit', 'judged': str(root), 'findings': result,
        'tasks_requested': args.tasks, 'audit_script_sha256': audit_script_sha256,
        'note': 'Post-hoc diagnostic on selected tasks; bounded independent oracles and 20 repeated executions. Not a benchmark-wide efficacy claim or proof of determinism.'})
    print([(r['id'], r['repeat_wrong_answers']) for r in result])
