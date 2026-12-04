"""
NBA winning-margin slip kit  (built Dec 2-3, 2026; recalibrated Dec 3 on 322 games with real lines; revenge cut to +0.5 on Dec 4)
====================================================
One file that does the whole job:
  1. simulate tonight's games around the betting lines
  2. build the set of slips with the best chance of at least 1 hit
  3. grade any set (yours or ours) and print it ready to copy

HOW TO USE (a fresh Claude chat should do this, not the user):
  - edit SLATE at the bottom (home, away, home-margin line, revenge)
  - python3 kit.py            -> builds and prints tonight's set
  - python3 kit.py selftest   -> checks the kit against known numbers

Model (see the playbook doc for why):
  margin ~ Normal(line + revenge shift, 13.5)        (real line misses: sd 13.8 over 322 games)
  revenge shift: +0.5 toward a revenge UNDERDOG (lost the last meeting and getting points), 0 for a revenge favourite
      (7,685 games 2007-2026 before this season: about +0.5 vs line, 50% covered, t 2.8; this season's 46-22 / +4.6
       on 68 games looks like a hot streak. Was +5 until Dec 4.)
  late-foul push: |margin|<=3 gets +3..5 with prob 0.3
  blowout compression: big favourites (|line|>=8) winning by 16+ are pulled back into 9..15 with prob Q=0.26
      (104 big favourites: 28% won by 16+ vs 38% for a plain bell curve)
Bands: 1-5, 6-10, 11-15, 16-20, 21-25, 26+   (outcome code: 0-5 home bands, 6-11 away bands)
"""
import sys, numpy as np
from itertools import combinations

BANDS = ['1-5', '6-10', '11-15', '16-20', '21-25', '26+']
SD, PUSH_P, REV_SHIFT, REV_FAV, Q, BIG = 13.5, 0.3, 0.5, 0.0, 0.26, 8.0


def labels(slate):
    return [[f"{h} {b}" for b in BANDS] + [f"{a} {b}" for b in BANDS] for h, a, *_ in slate]


def center(line, rev, shift=REV_SHIFT, fav_shift=REV_FAV):
    """Expected home margin. rev=+1 home lost the last meeting, -1 away did. Underdogs get shift, favourites fav_shift."""
    if rev == 0: return line
    dog = (rev > 0 and line < 0) or (rev < 0 and line > 0) or line == 0
    return line + (shift if dog else fav_shift) * rev


def margins(slate, n=200_000, seed=1, shift=REV_SHIFT, p=PUSH_P, q=Q, fav_shift=REV_FAV, sd=None):
    """Raw simulated home margins [games, n] (use for spreads, moneylines and parlays)."""
    sd = SD if sd is None else sd
    rng = np.random.default_rng(seed)
    out = np.zeros((len(slate), n))
    for g, (h, a, line, rev) in enumerate(slate):
        c = center(line, rev, shift, fav_shift)
        m = np.round(rng.normal(c, sd, n))
        while (m == 0).any():
            z = m == 0; m[z] = np.round(rng.normal(c, sd, z.sum()))
        aa = np.abs(m)
        push = (aa <= 3) & (rng.random(n) < p)
        m[push] = np.sign(m[push]) * (aa[push] + rng.integers(3, 6, push.sum()))
        if abs(line) >= BIG and q > 0:                       # blowout compression, favourite side only
            fav = np.sign(line)
            gt = (np.sign(m) == fav) & (np.abs(m) >= 16) & (rng.random(n) < q)
            m[gt] = fav * rng.integers(9, 16, gt.sum())
        out[g] = m
    return out


def simulate(slate, n=200_000, seed=1, shift=REV_SHIFT, p=PUSH_P, q=Q, fav_shift=REV_FAV, sd=None):
    """Return int8 array [games, n] of band outcome codes."""
    m = margins(slate, n, seed, shift, p, q, fav_shift, sd)
    return ((m < 0) * 6 + np.digitize(np.abs(m), [5.5, 10.5, 15.5, 20.5, 25.5])).astype(np.int8)


def american(a):
    return 1 + (100 / abs(a) if a < 0 else a / 100)


def bet_value(slate, bets, n=400_000, seed=5):
    """Small-night tool. bets = list of (name, legs, american_odds_per_leg) where a leg is
    ('home'|'away', game_index, spread) and spread None means moneyline; e.g. ('away', 2, +10.5) = away +10.5.
    Prints hit chance, payout and value per $1 for each straight bet or parlay."""
    M = margins(slate, n, seed)
    for name, legs, odds in bets:
        w = np.ones(n, bool); d = 1.0
        for (side, g, sp), o in zip(legs, odds):
            mm = M[g] if side == 'home' else -M[g]
            w &= (mm > 0) if sp is None else (mm + sp > 0)
            d *= american(o)
        print(f"{name:40} hits {w.mean():5.1%}  pays {d:6.2f}x  value per $1 {w.mean()*d-1:+.2f}")


def mixture(slate, n=240_000, seed=1):
    """Average over 27 scenarios (revenge-dog shift 0/0.5/1.5 x push 0/.3/.5 x blowout q .15/.26/.35)
    so the set isn't tuned to one guess."""
    parts, k = [], 0
    w_rev, w_push, w_q = {0: .3, .5: .4, 1.5: .3}, {0: .25, .3: .5, .5: .25}, {.15: .3, .26: .4, .35: .3}
    for s, ws in w_rev.items():
        for p, wp in w_push.items():
            for q, wq in w_q.items():
                parts.append(simulate(slate, max(1, int(n * ws * wp * wq)), seed + k, s, p, q)); k += 1
    return np.concatenate(parts, axis=1)


class Builder:
    def __init__(self, slate, sims, legs_per_game=None):
        self.slate, self.O, self.N = slate, sims, sims.shape[1]
        G = len(slate)
        if legs_per_game is None:                            # small slates: every outcome is a candidate
            legs_per_game = 12 if G <= 4 else (8 if G <= 6 else 5)
        self.probs = [np.bincount(sims[g], minlength=12) / self.N for g in range(G)]
        top = [list(np.argsort(self.probs[g])[::-1][:legs_per_game]) for g in range(G)]
        leg = {(g, o): np.packbits(sims[g] == o) for g in range(G) for o in top[g]}
        self.cands = [(i, a, j, b, k, c) for i, j, k in combinations(range(G), 3)
                      for a in top[i] for b in top[j] for c in top[k]]
        C = np.stack([leg[(i, a)] & leg[(j, b)] & leg[(k, c)] for i, a, j, b, k, c in self.cands])
        pad = (-C.shape[1]) % 8
        if pad: C = np.pad(C, ((0, 0), (0, pad)))
        self.C = C.view(np.uint64)
        cnt = np.bitwise_count(self.C).sum(1)
        keep = cnt > 0
        self.cands = [s for s, kp in zip(self.cands, keep) if kp]
        self.C, self.cnt = self.C[keep], cnt[keep]
        self.idx = {s: n for n, s in enumerate(self.cands)}

    # ---- rules a set may be forced to obey (the small-night "catch" hedge) ----
    def tags(self, s):
        """Which hedge rules slip s satisfies: ('upset', g) and ('blowout', g)."""
        t = set()
        for g, o in ((s[0], s[1]), (s[2], s[3]), (s[4], s[5])):
            line = self.slate[g][2]
            fav_home = line > 0
            winner_home = o < 6
            if line != 0 and winner_home != fav_home: t.add(('upset', g))
            if winner_home == fav_home and (o % 6) >= 3: t.add(('blowout', g))
        return t

    def score(self, S):
        if not S: return 0.0
        return np.bitwise_count(np.bitwise_or.reduce(self.C[S], axis=0)).sum() / self.N

    def build(self, n_slips=30, need=None, passes=10):
        """Greedy max-coverage + swap search. need = {('upset', g): k, ('blowout', g): k, ...}"""
        need = dict(need or {})
        S, cov = [], np.zeros(self.C.shape[1], np.uint64)
        T = [self.tags(s) for s in self.cands]
        # 1) satisfy each rule with the best slip for it
        for rule, k in need.items():
            for _ in range(k - sum(rule in T[x] for x in S)):
                ok = np.array([rule in t for t in T])
                g = np.bitwise_count(self.C & ~cov).sum(1).astype(np.int64)
                g[~ok] = -1; g[S] = -1
                if g.max() < 0: break
                n = int(np.argmax(g)); S.append(n); cov |= self.C[n]
        # 2) fill greedily
        while len(S) < n_slips:
            g = np.bitwise_count(self.C & ~cov).sum(1).astype(np.int64); g[S] = -1
            n = int(np.argmax(g)); S.append(n); cov |= self.C[n]
        # 3) swap search that never breaks a rule
        def rules_ok(SS):
            return all(sum(r in T[x] for x in SS) >= k for r, k in need.items())
        for _ in range(passes):
            improved = False
            for pos in range(len(S)):
                others = np.bitwise_or.reduce(self.C[S[:pos] + S[pos + 1:]], axis=0)
                gain = np.bitwise_count(self.C & ~others).sum(1).astype(np.int64)
                gain[S] = -1
                cur = np.bitwise_count(self.C[S[pos]] & ~others).sum()
                for nb in np.argsort(gain)[::-1][:25]:
                    if gain[nb] <= cur: break
                    trial = S[:pos] + [int(nb)] + S[pos + 1:]
                    if rules_ok(trial): S = trial; improved = True; break
            if not improved: break
        return [self.cands[x] for x in S]


def grade(sims, slips):
    hit = np.zeros(sims.shape[1], bool)
    for i, a, j, b, k, c in slips: hit |= (sims[i] == a) & (sims[j] == b) & (sims[k] == c)
    return hit.mean()


def show(slate, slips, sims, sims_plain=None):
    lab = labels(slate)
    print("| # | Leg 1 | Leg 2 | Leg 3 | Odds |\n|---|---|---|---|---|")
    for n, (i, a, j, b, k, c) in enumerate(slips, 1):
        p = ((sims[i] == a) & (sims[j] == b) & (sims[k] == c)).mean()
        print(f"| {n} | {lab[i][a]} | {lab[j][b]} | {lab[k][c]} | 1 in {1/p:.0f} |" if p else f"| {n} | {lab[i][a]} | {lab[j][b]} | {lab[k][c]} | never in sims |")
    extra = f" | without the blowout fix: {grade(sims_plain, slips):.1%}" if sims_plain is not None else ""
    print(f"\nChance at least 1 hits: {grade(sims, slips):.1%} with blowout fix Q={Q}{extra}  ({len(slips)} slips, ${0.5*len(slips):.2f})")


def parse(slate, text):
    """'DET 6-10, ORL 6-10, LAL 6-10; ...' -> slip tuples (to grade a set the user already played)."""
    lab = labels(slate); out = []
    for s in text.strip().split(';'):
        legs = []
        for l in s.split(','):
            l = l.strip()
            g = next(g for g in range(len(slate)) if l in lab[g]); legs += [g, lab[g].index(l)]
        out.append(tuple(legs))
    return out


# ------------------------------------------------------------------ self-test
DEC2 = [('PHI', 'DEN', -6.5, 0), ('DET', 'MEM', 7.5, 0), ('BOS', 'CHA', 12.5, -1), ('DAL', 'ORL', 1.5, 0),
        ('OKC', 'BKN', 11.5, -1), ('SAS', 'TOR', 13.5, 0), ('NOP', 'LAL', -9.5, 0), ('MIL', 'NYK', -8.5, +1),
        ('ATL', 'IND', 6.0, -1), ('PHX', 'SAC', 10.5, -1), ('LAC', 'MIN', -5.5, +1)]
NOSPURS = ("DEN 6-10,OKC 6-10,PHX 6-10;BOS 6-10,OKC 6-10,NYK 6-10;ATL 6-10,PHX 6-10,MIN 6-10;BOS 11-15,OKC 6-10,NYK 6-10;"
           "DEN 6-10,DET 6-10,BOS 6-10;DET 6-10,NYK 6-10,MIN 6-10;DET 11-15,NYK 6-10,ATL 6-10;BOS 6-10,LAL 11-15,MIN 6-10;"
           "DET 6-10,DAL 6-10,LAL 6-10;DEN 6-10,BOS 11-15,MIN 6-10;DEN 6-10,OKC 6-10,PHX 11-15;DEN 6-10,OKC 11-15,ATL 6-10;"
           "DEN 1-5,OKC 6-10,PHX 6-10;DEN 6-10,LAL 6-10,PHX 6-10;DET 6-10,LAL 11-15,PHX 6-10;DET 11-15,BOS 6-10,PHX 6-10;"
           "BOS 11-15,OKC 11-15,NYK 6-10;DAL 6-10,OKC 6-10,MIN 6-10;BOS 6-10,DAL 6-10,ATL 6-10;BOS 6-10,OKC 11-15,NYK 6-10;"
           "DET 6-10,ORL 6-10,LAL 6-10;DET 6-10,DAL 1-5,LAL 6-10;DEN 6-10,OKC 6-10,PHX 1-5;OKC 6-10,LAL 6-10,ATL 6-10;"
           "DEN 11-15,LAL 6-10,PHX 6-10;DET 6-10,LAL 11-15,PHX 11-15;DEN 6-10,OKC 11-15,ATL 1-5;BOS 6-10,LAL 6-10,PHX 11-15;"
           "BOS 11-15,DAL 6-10,ATL 6-10;DET 6-10,OKC 6-10,LAL 16-20")


def selftest():
    s = simulate(DEC2, 300_000, 8080, shift=2.5, fav_shift=2.5, q=0, sd=12.5)   # the original Dec 2 model
    ns = parse(DEC2, NOSPURS)
    v = grade(s, ns)
    print(f"No-Spurs set on old model (expect ~12.6%): {v:.1%}")
    assert 0.115 < v < 0.135, "model drifted from the Dec 2 numbers"
    s2 = simulate([('H', 'A', 10.5, 0)], 300_000, 9)            # a typical big favourite, no revenge
    r = np.isin(s2[0], [3, 4, 5]).mean()
    print(f"Big favourites winning by 16+ with Q={Q} (real: 28% of 104): {r:.0%}")
    assert 0.22 < r < 0.34
    sl = [('POR', 'UTA', 10.5, -1)]
    m = margins(sl, 300_000, 3)[0]
    print(f"Dec 3 UTA +10.5 (revenge dog, +0.5 shift) covers (expect ~53%): {(m < 10.5).mean():.0%}")
    assert 0.50 < (m < 10.5).mean() < 0.56
    m = margins([('DAL', 'SAS', -8.5, 1)], 300_000, 3)[0]
    print(f"Dec 4 DAL +8.5 (revenge dog) covers / wins (playbook: ~50% / 27%): {(m > -8.5).mean():.0%} / {(m > 0).mean():.0%}")
    assert 0.47 < (m > -8.5).mean() < 0.53 and 0.24 < (m > 0).mean() < 0.30
    print("self-test OK")


if __name__ == '__main__':
    if len(sys.argv) > 1 and sys.argv[1] == 'selftest':
        selftest(); sys.exit()
    # ===== EDIT TONIGHT'S SLATE HERE: (home, away, home margin line, revenge: +1 home / -1 away / 0) =====
    DEC3 = [('MIA', 'WAS', 10.5, 0), ('CHI', 'CLE', -3.5, -1), ('POR', 'UTA', 10.5, -1)]   # last slate run
    SLATE = DEC3
    N_SLIPS = 39
    NEED = {}            # small nights: e.g. {('upset', 0): 2, ('blowout', 0): 2, ...} -- see playbook
    train = mixture(SLATE, 240_000, 1)
    B = Builder(SLATE, train)
    slips = B.build(N_SLIPS, NEED)
    test = simulate(SLATE, 300_000, 777)                     # grade on fresh sims, not the ones searched on
    show(SLATE, slips, test, simulate(SLATE, 300_000, 778, q=0))
