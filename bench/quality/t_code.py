# Category "code": forty small Python functions. Each problem has a reference implementation; hidden cases are the reference outputs
# on fixed edge inputs plus seeded random inputs. The model only sees the specification and two examples.
import bisect
import collections
import copy
import heapq
import itertools
import json
import math
import random
import re

FORMAT = "Use only the Python standard library. Reply with the complete function in a single ```python code block and nothing else."
RANDOM_CASES = 8


def _ints(r, lo_n, hi_n, lo, hi):
    return [r.randint(lo, hi) for _ in range(r.randint(lo_n, hi_n))]


def _word(r, alphabet="abc", lo=0, hi=8):
    return "".join(r.choice(alphabet) for _ in range(r.randint(lo, hi)))


def _grid(r, lo, hi, chars, p):
    h, w = r.randint(lo, hi), r.randint(lo, hi)
    return ["".join(chars[0] if r.random() < p else chars[1] for _ in range(w)) for _ in range(h)]


# ---- reference implementations ----
def sum_even_squares(nums):
    return sum(x * x for x in nums if x % 2 == 0)


def reverse_words(s):
    return " ".join(reversed(s.split()))


def is_palindrome(s):
    t = [c.lower() for c in s if c.isalnum()]
    return t == t[::-1]


def second_largest(nums):
    d = sorted(set(nums))
    return d[-2] if len(d) >= 2 else None


def fizzbuzz(n):
    return ["FizzBuzz" if i % 15 == 0 else "Fizz" if i % 3 == 0 else "Buzz" if i % 5 == 0 else str(i) for i in range(1, n + 1)]


def most_common_char(s):
    if not s:
        return ""
    c = collections.Counter(s)
    return min(c, key=lambda k: (-c[k], k))


def gcd_list(nums):
    g = 0
    for x in nums:
        g = math.gcd(g, x)
    return g


def running_max(nums):
    out = []
    for x in nums:
        out.append(x if not out else max(out[-1], x))
    return out


ROMAN = [(1000, "M"), (900, "CM"), (500, "D"), (400, "CD"), (100, "C"), (90, "XC"), (50, "L"), (40, "XL"), (10, "X"), (9, "IX"), (5, "V"), (4, "IV"), (1, "I")]


def int_to_roman(n):
    out = ""
    for v, s in ROMAN:
        while n >= v:
            out += s
            n -= v
    return out


def roman_to_int(s):
    vals = dict(I=1, V=5, X=10, L=50, C=100, D=500, M=1000)
    total = 0
    for i, c in enumerate(s):
        total += -vals[c] if i + 1 < len(s) and vals[c] < vals[s[i + 1]] else vals[c]
    return total


def balanced(s):
    pairs, st = {")": "(", "]": "[", "}": "{"}, []
    for c in s:
        if c in "([{":
            st.append(c)
        elif c in pairs:
            if not st or st.pop() != pairs[c]:
                return False
    return not st


def rle_encode(s):
    return "".join(f"{k}{len(list(g))}" for k, g in itertools.groupby(s))


def rle_decode(s):
    return "".join(c * int(n) for c, n in re.findall(r"(\D)(\d+)", s))


def group_anagrams(words):
    groups = {}
    for w in words:
        groups.setdefault("".join(sorted(w)), []).append(w)
    return list(groups.values())


def merge_intervals(intervals):
    out = []
    for s, e in sorted(intervals):
        if out and s <= out[-1][1]:
            out[-1][1] = max(out[-1][1], e)
        else:
            out.append([s, e])
    return out


def two_sum(nums, target):
    for i in range(len(nums)):
        for j in range(i + 1, len(nums)):
            if nums[i] + nums[j] == target:
                return [i, j]
    return []


def longest_common_prefix(strs):
    if not strs:
        return ""
    p = strs[0]
    for s in strs[1:]:
        while not s.startswith(p):
            p = p[:-1]
    return p


def valid_ipv4(s):
    parts = s.split(".")
    return len(parts) == 4 and all(p.isascii() and p.isdigit() and (p == "0" or not p.startswith("0")) and int(p) <= 255 for p in parts)


def caesar(s, k):
    def sh(c):
        if c.isascii() and c.isalpha():
            base = ord("A") if c.isupper() else ord("a")
            return chr((ord(c) - base + k) % 26 + base)
        return c
    return "".join(sh(c) for c in s)


def rotate_matrix(m):
    return [list(row) for row in zip(*m[::-1])]


def primes_upto(n):
    return [p for p in range(2, n + 1) if all(p % d for d in range(2, int(p ** 0.5) + 1))]


def fib_mod(n, m):
    def fd(k):
        if k == 0:
            return (0, 1)
        a, b = fd(k >> 1)
        c = a * ((2 * b - a) % m) % m
        d = (a * a + b * b) % m
        return (d, (c + d) % m) if k & 1 else (c, d)
    return fd(n)[0] % m


def add_binary(a, b):
    return bin(int(a, 2) + int(b, 2))[2:]


def wrap_text(text, width):
    lines, cur = [], ""
    for w in text.split():
        if not cur:
            cur = w
        elif len(cur) + 1 + len(w) <= width:
            cur += " " + w
        else:
            lines.append(cur)
            cur = w
    return lines + ([cur] if cur else [])


def eval_rpn(tokens):
    st = []
    for t in tokens:
        if t in "+-*/" and len(t) == 1:
            b, a = st.pop(), st.pop()
            st.append(a + b if t == "+" else a - b if t == "-" else a * b if t == "*" else int(a / b))
        else:
            st.append(int(t))
    return st[0]


def spiral_order(m):
    out, m = [], [list(r) for r in m]
    while m:
        out += m.pop(0)
        m = [list(r) for r in zip(*m)][::-1]
    return out


def pascal_row(n):
    row = [1]
    for _ in range(n):
        row = [a + b for a, b in zip([0] + row, row + [0])]
    return row


def digital_root(n):
    while n >= 10:
        n = sum(map(int, str(n)))
    return n


def calc(expr):
    toks = re.findall(r"\d+|[-+*()]", expr)
    pos = 0

    def peek():
        return toks[pos] if pos < len(toks) else None

    def eat():
        nonlocal pos
        pos += 1
        return toks[pos - 1]

    def factor():
        t = eat()
        if t == "-":
            return -factor()
        if t == "(":
            v = expr_()
            eat()
            return v
        return int(t)

    def term():
        v = factor()
        while peek() == "*":
            eat()
            v *= factor()
        return v

    def expr_():
        v = term()
        while peek() in ("+", "-"):
            v = v + term() if eat() == "+" else v - term()
        return v
    return expr_()


def lis_length(nums):
    tails = []
    for x in nums:
        i = bisect.bisect_left(tails, x)
        if i == len(tails):
            tails.append(x)
        else:
            tails[i] = x
    return len(tails)


def edit_distance(a, b):
    prev = list(range(len(b) + 1))
    for i, ca in enumerate(a, 1):
        cur = [i]
        for j, cb in enumerate(b, 1):
            cur.append(min(prev[j] + 1, cur[j - 1] + 1, prev[j - 1] + (ca != cb)))
        prev = cur
    return prev[-1]


def min_coins(coins, amount):
    best = [0] + [math.inf] * amount
    for a in range(1, amount + 1):
        for c in coins:
            if c <= a:
                best[a] = min(best[a], best[a - c] + 1)
    return -1 if best[amount] == math.inf else best[amount]


def count_islands(grid):
    seen, n = set(), 0
    for i, row in enumerate(grid):
        for j, ch in enumerate(row):
            if ch == "1" and (i, j) not in seen:
                n += 1
                stack = [(i, j)]
                while stack:
                    x, y = stack.pop()
                    if (x, y) in seen or not (0 <= x < len(grid) and 0 <= y < len(grid[x])) or grid[x][y] != "1":
                        continue
                    seen.add((x, y))
                    stack += [(x + 1, y), (x - 1, y), (x, y + 1), (x, y - 1)]
    return n


def topo_order(n, edges):
    indeg, adj = [0] * n, [[] for _ in range(n)]
    for u, v in edges:
        adj[u].append(v)
        indeg[v] += 1
    heap = [i for i in range(n) if indeg[i] == 0]
    heapq.heapify(heap)
    out = []
    while heap:
        u = heapq.heappop(heap)
        out.append(u)
        for v in adj[u]:
            indeg[v] -= 1
            if indeg[v] == 0:
                heapq.heappush(heap, v)
    return out if len(out) == n else []


def lru_hits(capacity, requests):
    cache, hits = collections.OrderedDict(), 0
    for k in requests:
        if k in cache:
            hits += 1
            cache.move_to_end(k)
        elif capacity > 0:
            if len(cache) >= capacity:
                cache.popitem(last=False)
            cache[k] = True
    return hits


def next_permutation(nums):
    a = list(nums)
    i = len(a) - 2
    while i >= 0 and a[i] >= a[i + 1]:
        i -= 1
    if i < 0:
        return sorted(a)
    j = len(a) - 1
    while a[j] <= a[i]:
        j -= 1
    a[i], a[j] = a[j], a[i]
    a[i + 1:] = reversed(a[i + 1:])
    return a


def n_queens(n):
    def place(row, cols, d1, d2):
        if row == n:
            return 1
        return sum(place(row + 1, cols | {c}, d1 | {row - c}, d2 | {row + c}) for c in range(n) if c not in cols and row - c not in d1 and row + c not in d2)
    return place(0, set(), set(), set())


def grid_shortest(grid):
    h, w = len(grid), len(grid[0])
    if grid[0][0] == "#" or grid[h - 1][w - 1] == "#":
        return -1
    dist, q = {(0, 0): 0}, collections.deque([(0, 0)])
    while q:
        x, y = q.popleft()
        if (x, y) == (h - 1, w - 1):
            return dist[(x, y)]
        for nx, ny in ((x + 1, y), (x - 1, y), (x, y + 1), (x, y - 1)):
            if 0 <= nx < h and 0 <= ny < w and grid[nx][ny] == "." and (nx, ny) not in dist:
                dist[(nx, ny)] = dist[(x, y)] + 1
                q.append((nx, ny))
    return -1


def parse_duration(s):
    unit = dict(d=86400, h=3600, m=60, s=1)
    return sum(int(n) * unit[u] for n, u in re.findall(r"(\d+)\s*([dhms])", s))


def max_product_subarray(nums):
    best = cur_max = cur_min = nums[0]
    for x in nums[1:]:
        cands = (x, cur_max * x, cur_min * x)
        cur_max, cur_min = max(cands), min(cands)
        best = max(best, cur_max)
    return best


# ---- input generators for the random part of the hidden cases ----
def _expr(r, depth):
    if depth == 0 or r.random() < 0.25:
        return ("-" if r.random() < 0.15 else "") + str(r.randint(0, 20))
    s = f"{_expr(r, depth - 1)}{r.choice([' ', ''])}{r.choice('+-*')}{r.choice([' ', ''])}{_expr(r, depth - 1)}"
    return f"({s})" if r.random() < 0.6 else s


def _dag(r):
    n = r.randint(1, 8)
    order = r.sample(range(n), n)
    edges = [[order[i], order[j]] for i in range(n) for j in range(i + 1, n) if r.random() < 0.3]
    if r.random() < 0.25 and edges:
        u, v = edges[0]
        edges.append([v, u])
    r.shuffle(edges)
    return [n, edges]


def _intervals(r):
    out = []
    for _ in range(r.randint(0, 7)):
        s = r.randint(0, 20)
        out.append([s, s + r.randint(0, 6)])
    return [out]


def _roman_value(r):
    return [r.randint(1, 3999)]


# name, signature, spec, edge cases, random-input generator (all case args are JSON-serializable lists)
PROBLEMS = [
    (sum_even_squares, "sum_even_squares(nums)", "Return the sum of the squares of the even numbers in the list `nums` (0 for an empty list).",
     [[[]], [[1, 3]], [[-2, 3, 4]]], lambda r: [_ints(r, 0, 9, -9, 9)]),
    (reverse_words, "reverse_words(s)", "Return `s` with the order of its whitespace-separated words reversed, joined by single spaces (leading/trailing/repeated spaces are dropped).",
     [[""], ["  one  "], ["a b  c"]], lambda r: [" ".join(_word(r, "abcd ", 0, 3) for _ in range(r.randint(0, 5)))]),
    (is_palindrome, "is_palindrome(s)", "Return True if `s` reads the same forwards and backwards when only letters and digits are kept and case is ignored (an empty result counts as True).",
     [[""], ["A man, a plan, a canal: Panama"], ["race a car"], ["0P"]], lambda r: [_word(r, "aAbB ,1", 0, 8)]),
    (second_largest, "second_largest(nums)", "Return the second largest distinct value in `nums`, or None if there are fewer than two distinct values.",
     [[[]], [[5]], [[2, 2]], [[1, 2, 2]]], lambda r: [_ints(r, 0, 8, -5, 5)]),
    (fizzbuzz, "fizzbuzz(n)", "Return a list of strings for 1..n: 'FizzBuzz' for multiples of 15, 'Fizz' for multiples of 3, 'Buzz' for multiples of 5, otherwise the number as a string.",
     [[0], [1], [15]], lambda r: [r.randint(2, 40)]),
    (most_common_char, "most_common_char(s)", "Return the most frequent character of `s`; on ties return the smallest character in normal string ordering; return '' for an empty string.",
     [[""], ["aabb"], ["zzy"]], lambda r: [_word(r, "abcz", 0, 12)]),
    (gcd_list, "gcd_list(nums)", "Return the greatest common divisor of all non-negative integers in `nums`; return 0 for an empty list.",
     [[[]], [[0, 0]], [[12, 18, 30]]], lambda r: [[r.randint(0, 5) * r.choice([6, 4]) for _ in range(r.randint(0, 5))]]),
    (running_max, "running_max(nums)", "Return a list where element i is the maximum of nums[0..i].",
     [[[]], [[3, 1, 4, 1, 5]]], lambda r: [_ints(r, 0, 9, -9, 9)]),
    (roman_to_int, "roman_to_int(s)", "Convert a valid Roman numeral (standard subtractive notation, 1..3999) to an integer.",
     [["III"], ["MCMXCIV"], ["IV"]], lambda r: [int_to_roman(r.randint(1, 3999))]),
    (int_to_roman, "int_to_roman(n)", "Convert an integer 1..3999 to a Roman numeral in standard subtractive notation.",
     [[4], [1994], [3999]], _roman_value),
    (balanced, "balanced(s)", "Return True if the brackets ()[]{} in `s` are balanced and correctly nested; all other characters are ignored.",
     [[""], ["([)]"], ["{[()]}"], ["(("]], lambda r: [_word(r, "()[]{}a", 0, 10)]),
    (rle_encode, "rle_encode(s)", "Run-length encode `s`: every run of equal characters becomes the character followed by the run length, including runs of length 1 ('aaabcc' -> 'a3b1c2').",
     [[""], ["a"], ["aaabcc"]], lambda r: [_word(r, "abc", 0, 12)]),
    (rle_decode, "rle_decode(s)", "Inverse of the encoding 'a3b1c2' -> 'aaabcc': the string is made of (non-digit character, decimal count) pairs; counts can have several digits.",
     [[""], ["a3b1c2"], ["x12"]], lambda r: [rle_encode(_word(r, "abc", 0, 14)) + (f"z{r.randint(10, 15)}" if r.random() < 0.4 else "")]),
    (group_anagrams, "group_anagrams(words)", "Group words that are anagrams of each other. Return a list of groups; words inside a group keep their input order and groups are ordered by the first appearance of their first word.",
     [[[]], [["eat", "tea", "tan", "ate", "nat", "bat"]]], lambda r: [[_word(r, "abc", 1, 3) for _ in range(r.randint(0, 7))]]),
    (merge_intervals, "merge_intervals(intervals)", "Merge overlapping closed intervals [start, end] (intervals that touch, such as [1,2] and [2,3], are merged). Input may be unsorted; return the merged list sorted by start.",
     [[[]], [[[1, 3], [2, 6], [8, 10]]], [[[1, 2], [2, 3]]]], _intervals),
    (two_sum, "two_sum(nums, target)", "Return [i, j] with i < j and nums[i] + nums[j] == target, choosing the smallest i and then the smallest j; return [] if no pair exists.",
     [[[], 1], [[3, 3], 6], [[1, 2, 3], 7]], lambda r: [_ints(r, 0, 8, -5, 9), r.randint(-4, 12)]),
    (longest_common_prefix, "longest_common_prefix(strs)", "Return the longest common prefix of all strings in `strs` ('' if the list is empty or there is none).",
     [[[]], [["flower", "flow", "flight"]], [["a"]]], lambda r: [[_word(r, "ab", 0, 5) for _ in range(r.randint(0, 4))]]),
    (valid_ipv4, "valid_ipv4(s)", "Return True if `s` is a valid dotted IPv4 address: exactly four decimal fields of digits only, each 0..255 with no leading zeros (the field '0' is fine).",
     [["192.168.1.1"], ["256.1.1.1"], ["01.2.3.4"], ["1.2.3"], ["1.2.3.4."]], lambda r: [".".join(str(r.choice([0, 1, 9, 10, 99, 255, 256, 300, "01", ""])) for _ in range(r.choice([3, 4, 4, 4, 5])))]),
    (caesar, "caesar(s, k)", "Shift every ASCII letter of `s` forward by k positions in the alphabet, wrapping around and keeping case; k may be negative or larger than 26; other characters are unchanged.",
     [["abc", 1], ["Hello, World!", 13], ["xyz", -3]], lambda r: [_word(r, "aZ y,", 0, 8), r.randint(-60, 60)]),
    (rotate_matrix, "rotate_matrix(m)", "Return the square matrix `m` (list of lists) rotated by 90 degrees clockwise as a new matrix.",
     [[[[1]]], [[[1, 2], [3, 4]]]], lambda r: [[[r.randint(0, 9) for _ in range(n)] for _ in range(n)] for n in [r.randint(1, 5)]]),
    (primes_upto, "primes_upto(n)", "Return the list of all prime numbers <= n in increasing order.",
     [[0], [2], [30]], lambda r: [r.randint(0, 120)]),
    (fib_mod, "fib_mod(n, m)", "Return F(n) mod m where F(0)=0, F(1)=1, F(k)=F(k-1)+F(k-2); n can be as large as 10**12 and m is a positive integer up to 10**9+7, so a linear loop is too slow.",
     [[0, 5], [10, 1000], [10 ** 12, 1000000007], [90, 1]], lambda r: [r.choice([r.randint(0, 50), r.randint(0, 10 ** 12)]), r.randint(1, 10 ** 9 + 7)]),
    (add_binary, "add_binary(a, b)", "Add two non-negative integers given as binary strings (no prefix, possibly with leading zeros) and return the sum as a binary string without leading zeros ('0' for zero).",
     [["0", "0"], ["11", "1"], ["1010", "1011"]], lambda r: [bin(r.randint(0, 300))[2:].zfill(r.randint(1, 10)), bin(r.randint(0, 300))[2:]]),
    (wrap_text, "wrap_text(text, width)", "Greedy word wrap: split `text` into words on whitespace and fill lines left to right so that each line has at most `width` characters, words separated by one space; a word longer than width goes on a line of its own. Return the list of lines ([] for no words).",
     [["", 5], ["the quick brown fox", 9], ["a verylongword b", 4]], lambda r: [" ".join(_word(r, "ab", 1, 7) for _ in range(r.randint(0, 9))), r.randint(3, 12)]),
    (eval_rpn, "eval_rpn(tokens)", "Evaluate a Reverse Polish Notation expression given as a list of string tokens with integers and the operators + - * /; division truncates toward zero. Return an int.",
     [[["2", "3", "+"]], [["7", "-2", "/"]], [["4", "13", "5", "/", "+"]]], lambda r: [["3", "4", "+", "2", "*", "-7", "/"] if r.random() < 0.3 else [str(r.randint(-9, 9)), str(r.randint(1, 9)), r.choice("+-*/"), str(r.randint(1, 9)), r.choice("+-*")]]),
    (spiral_order, "spiral_order(m)", "Return the elements of the rectangular matrix `m` (list of lists, possibly 1 row or 1 column) in clockwise spiral order starting at the top-left.",
     [[[[1]]], [[[1, 2, 3], [4, 5, 6], [7, 8, 9]]], [[[1, 2], [3, 4], [5, 6]]]], lambda r: [[[r.randint(0, 9) for _ in range(w)] for _ in range(h)] for h, w in [(r.randint(1, 5), r.randint(1, 5))]]),
    (pascal_row, "pascal_row(n)", "Return row n (0-indexed) of Pascal's triangle as a list: row 0 is [1], row 2 is [1, 2, 1].",
     [[0], [1], [5]], lambda r: [r.randint(0, 25)]),
    (digital_root, "digital_root(n)", "Repeatedly replace the non-negative integer n by the sum of its decimal digits until a single digit remains; return that digit.",
     [[0], [9], [38]], lambda r: [r.randint(0, 10 ** r.randint(1, 18))]),
    (calc, "calc(expr)", "Evaluate an arithmetic expression string with non-negative integer literals, binary + - *, unary minus, parentheses and optional spaces, using normal precedence (* before + and -, left to right). Return an int.",
     [["2+3*4"], ["-(1+2)*3"], ["10 - 4 - 3"], ["--5"]], lambda r: [_expr(r, r.randint(1, 3))]),
    (lis_length, "lis_length(nums)", "Return the length of the longest strictly increasing subsequence of `nums` (0 for an empty list).",
     [[[]], [[2, 2, 2]], [[10, 9, 2, 5, 3, 7, 101, 18]]], lambda r: [_ints(r, 0, 12, 0, 9)]),
    (edit_distance, "edit_distance(a, b)", "Return the Levenshtein distance between strings a and b (minimum number of single-character insertions, deletions and substitutions).",
     [["", ""], ["kitten", "sitting"], ["abc", ""]], lambda r: [_word(r, "abc", 0, 7), _word(r, "abc", 0, 7)]),
    (min_coins, "min_coins(coins, amount)", "Return the minimum number of coins (unlimited supply of each denomination in `coins`) needed to make `amount`; 0 if amount is 0; -1 if impossible.",
     [[[1, 2, 5], 11], [[2], 3], [[3], 0], [[], 5]], lambda r: [sorted(r.sample(range(1, 12), r.randint(1, 3))), r.randint(0, 40)]),
    (count_islands, "count_islands(grid)", "`grid` is a list of equal-length strings of '0' and '1'. Return the number of islands: groups of '1' cells connected horizontally or vertically (not diagonally).",
     [[[]], [["11000", "11000", "00100", "00011"]]], lambda r: [_grid(r, 1, 6, "10", 0.45)]),
    (topo_order, "topo_order(n, edges)", "Nodes are 0..n-1 and each edge [u, v] means u must come before v. Return the topological order that is lexicographically smallest (always take the smallest available node); return [] if the graph has a cycle.",
     [[0, []], [3, [[2, 0], [2, 1]]], [2, [[0, 1], [1, 0]]]], _dag),
    (lru_hits, "lru_hits(capacity, requests)", "Simulate an LRU cache of the given capacity (capacity 0 stores nothing) on the list of requested keys. A request is a hit if the key is in the cache; a hit refreshes the key. On a miss the key is inserted, evicting the least recently used key if the cache is full. Return the number of hits.",
     [[2, [1, 2, 1, 3, 2]], [0, [1, 1]], [3, []]], lambda r: [r.randint(0, 4), _ints(r, 0, 14, 1, 5)]),
    (next_permutation, "next_permutation(nums)", "Return the next lexicographically greater permutation of the list `nums` as a new list; if `nums` is already the greatest arrangement return it sorted ascending. Duplicates are allowed.",
     [[[1, 2, 3]], [[3, 2, 1]], [[1, 1, 5]], [[]]], lambda r: [_ints(r, 0, 6, 0, 3)]),
    (n_queens, "n_queens(n)", "Return the number of ways to place n non-attacking queens on an n x n chessboard (n between 1 and 8).",
     [[1], [2], [3], [4], [5], [6], [7], [8]], lambda r: [r.randint(1, 8)]),
    (grid_shortest, "grid_shortest(grid)", "`grid` is a list of equal-length strings with '.' (open) and '#' (wall). Return the minimum number of moves (up/down/left/right) from the top-left to the bottom-right cell through open cells, or -1 if the path does not exist or either end is a wall.",
     [[["."]], [["..", ".."]], [[".#", "#."]], [["#."]]], lambda r: [_grid(r, 1, 6, "#.", 0.25)]),
    (parse_duration, "parse_duration(s)", "Convert a duration string made of number+unit parts with units d (days), h, m, s, in any order and optionally separated by spaces ('1h30m', '2d 3h', '45s'), into total seconds. An empty string is 0.",
     [[""], ["90m"], ["1h 30m 15s"], ["2d3h"]], lambda r: [" ".join(f"{r.randint(0, 99)}{u}" for u in r.sample("dhms", r.randint(0, 4)))]),
    (max_product_subarray, "max_product_subarray(nums)", "Return the largest product of any non-empty contiguous subarray of the non-empty list `nums`.",
     [[[2, 3, -2, 4]], [[-2]], [[-2, 0, -1]]], lambda r: [_ints(r, 1, 8, -3, 4)]),
]


def _norm(x):
    return json.loads(json.dumps(x))


def build(seed):
    tasks = []
    for i, (fn, sig, spec, edges, gen) in enumerate(PROBLEMS):
        r = random.Random(f"{seed}:code:{fn.__name__}")
        argsets = [list(e) for e in edges] + [gen(r) for _ in range(RANDOM_CASES)]
        cases = [[a, _norm(fn(*copy.deepcopy(a)))] for a in argsets]
        shown = [c for c in cases if len(json.dumps(c)) <= 110][:2]
        examples = "\n".join(f"- `{fn.__name__}({', '.join(json.dumps(x) for x in a)})` returns `{json.dumps(e)}`" for a, e in shown)
        text = f"Write a Python function `{sig}`.\n\n{spec}\n\nExamples:\n{examples}\n\n{FORMAT}"
        level = 1 + i * 4 // len(PROBLEMS)
        tasks.append(dict(id=f"code-{fn.__name__}", cat="code", level=level, messages=[{"role": "user", "content": text}], request={},
                          grader=dict(kind="code", func=fn.__name__, cases=cases)))
    return tasks
