"""Player-prop pricer and slip builder (Dec 4 method, rebuilt Dec 4 evening).

Pricing
  model chance  = 50% weighted share of past games over the line (recent games count more, decay 0.93)
                + 50% smooth fit (normal for big stats, Poisson for threes/steals/blocks/turnovers)
  book chance   = no-vig price when both sides of a line are listed, else implied / 1.07
  real chance   = 25% model + 75% book      (the model alone averaged -16% value on 274 props, so it is shrunk hard)
  value         = real chance x decimal odds - 1

Slips
  legs from different games only (same-game pricing at Island Luck is untested), each leg used once,
  payout per slip inside a target window, chosen to maximise the chance that at least one slip hits.

Input CSV (one row per listed price):  game,player,market,line,side,odds
  market: pts reb ast 3pm stl blk to pts_reb pts_ast reb_ast pra stl_blk
  "10+ points" is line 9.5 side over.  odds are American (-130, +145).

Usage
  python3 model/props.py score odds.csv            -> prints and saves odds_scored.csv
  python3 model/props.py slips odds_scored.csv [stake] [min_pay] [max_pay] [n_slips]
Player logs: GitHub noevillaes/nba-player-forecasting, predictions/historial.csv (set LOGS below).
"""
import sys, itertools
import numpy as np, pandas as pd
from math import erf, sqrt, exp, factorial

LOGS = '/home/claude/ext/nbapf/predictions/historial.csv'
W_MODEL = 0.25
POISSON = {'3pm', 'stl', 'blk', 'to', 'stl_blk'}
COLS = {'pts': ['PTS'], 'reb': ['REB'], 'ast': ['AST'], '3pm': ['3PM'], 'stl': ['STL'], 'blk': ['BLK'], 'to': ['TO'],
        'pts_reb': ['PTS', 'REB'], 'pts_ast': ['PTS', 'AST'], 'reb_ast': ['REB', 'AST'],
        'pra': ['PTS', 'REB', 'AST'], 'stl_blk': ['STL', 'BLK']}

Phi = lambda x: 0.5 * (1 + erf(x / sqrt(2)))
dec = lambda o: 1 + o / 100 if o > 0 else 1 + 100 / abs(o)
imp = lambda o: 100 / (o + 100) if o > 0 else -o / (-o + 100)


def logs():
    h = pd.read_csv(LOGS)
    h = h[(h.estado == 'Jugó') & h.real.notna()].drop_duplicates(['gameId', 'personId', 'estadistica'])
    w = h.pivot_table(index=['fecha', 'gameId', 'jugador', 'equipo'], columns='estadistica',
                      values='real', aggfunc='first').reset_index()
    w = w[(w.MIN >= 10) & (w.fecha >= '2026-10-01')]
    print('player logs through', w.fecha.max())
    return w


def p_over(x, L, market):
    n = len(x); wt = 0.93 ** np.arange(n)[::-1]; wt /= wt.sum()
    mu = (x * wt).sum(); sd = max(np.sqrt(((x - mu) ** 2 * wt).sum()), 1.0)
    emp = (wt * (x > L)).sum()
    if market in POISSON:
        k = int(np.floor(L)); fit = 1 - sum(exp(-mu) * mu ** i / factorial(i) for i in range(k + 1))
    else:
        fit = 1 - Phi((L - mu) / sd)
    return 0.5 * emp + 0.5 * fit, mu, n


def score(path):
    O = pd.read_csv(path, comment='#'); w = logs(); out = []
    for _, r in O.iterrows():
        d = w[w.jugador == r.player].sort_values('fecha')
        if len(d) < 5 or r.market not in COLS:
            out.append({**r, 'model': np.nan, 'avg': np.nan, 'games': len(d)}); continue
        x = d[COLS[r.market]].sum(axis=1).values
        po, mu, n = p_over(x, r.line, r.market)
        out.append({**r, 'model': po if r.side == 'over' else 1 - po, 'avg': mu, 'games': n})
    R = pd.DataFrame(out)
    R['imp'] = R.odds.apply(imp); key = ['game', 'player', 'market', 'line']
    s = R.groupby(key).imp.transform('sum'); both = R.groupby(key).side.transform('nunique') == 2
    R['book'] = np.where(both, R.imp / s, R.imp / 1.07)
    R['real'] = np.where(R.model.notna(), W_MODEL * R.model + (1 - W_MODEL) * R.book, R.book)
    R['value'] = R.real * R.odds.apply(dec) - 1
    R = R.sort_values('value', ascending=False)
    miss = R[R.model.isna()].player.unique()
    if len(miss): print('no logs for (check spelling):', ', '.join(miss))
    print(R[['game', 'player', 'market', 'line', 'side', 'odds', 'avg', 'model', 'book', 'real', 'value']]
          .head(30).round(3).to_string(index=False))
    out_path = path.replace('.csv', '_scored.csv'); R.to_csv(out_path, index=False); print('saved', out_path)
    return R


def build(R, stake=2.0, lo=30, hi=50, n_slips=6, min_value=0.0, sims=200_000, seed=7):
    """Greedy: each slip takes the best unused legs from games not yet on it until the payout reaches the window."""
    L = R[(R.value > min_value) & R.model.notna()].copy()
    L = L.sort_values('real', ascending=False).drop_duplicates(['player'])     # one leg per player across the whole set
    L = L.sort_values('value', ascending=False).reset_index(drop=True)
    used, slips = set(), []
    for _ in range(n_slips):
        slip, games, mult = [], set(), 1.0
        for i, r in L.iterrows():
            if i in used or r.game in games: continue
            d = dec(r.odds)
            if stake * mult * d > hi and stake * mult >= lo / 3: continue          # would overshoot: try a shorter price
            slip.append(i); games.add(r.game); mult *= d
            if stake * mult >= lo: break
        if stake * mult < lo or len(slip) < 2: break
        used.update(slip); slips.append(slip)
    rng = np.random.default_rng(seed)
    hits = {i: rng.random(sims) < L.real[i] for s in slips for i in s}
    slip_hit = [np.logical_and.reduce([hits[i] for i in s]) for s in slips]
    rows = []
    for k, s in enumerate(slips):
        p = np.prod([L.real[i] for i in s]); pay = stake * np.prod([dec(L.odds[i]) for i in s])
        rows.append({'slip': k + 1, 'legs': ' | '.join(f"{L.player[i]} {L.market[i]} {L.side[i]} {L.line[i]} ({int(L.odds[i]):+d}, {L.game[i]})" for i in s),
                     'chance': p, 'pays': pay, 'value': p * pay / stake - 1})
    S = pd.DataFrame(rows)
    any_hit = np.logical_or.reduce(slip_hit).mean() if slip_hit else 0
    return S, any_hit


if __name__ == '__main__':
    if sys.argv[1] == 'score':
        score(sys.argv[2])
    elif sys.argv[1] == 'slips':
        R = pd.read_csv(sys.argv[2]); a = [float(x) for x in sys.argv[3:]]
        S, any_hit = build(R, *(a[:3]), *([int(a[3])] if len(a) > 3 else []))
        pd.set_option('display.max_colwidth', 200); print(S.round(3).to_string(index=False))
        print(f'chance at least one slip hits: {any_hit:.1%}  (staked ${len(S) * (a[0] if a else 2):.2f})')
