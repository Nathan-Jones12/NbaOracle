import csv, numpy as np
G = {(r['date'],r['home'],r['away']):int(r['home_pts'])-int(r['away_pts']) for r in csv.DictReader(open('../data/season_2026_27.csv'))}
L = list(csv.DictReader(open('../data/lines_2026_27.csv')))
# revenge flag from earlier meetings this season
order = sorted(G); last = {}; rev = {}
for k in order:
    d,h,a = k; p = last.get(frozenset((h,a)))
    rev[k] = 0 if p is None else (1 if p == a else -1)   # +1: home lost last meeting
    last[frozenset((h,a))] = h if G[k] > 0 else a
line = np.array([float(r['home_line']) for r in L]); m = np.array([G[(r['date'],r['home'],r['away'])] for r in L])
rv = np.array([rev[(r['date'],r['home'],r['away'])] for r in L])
err = m - line
print(f"n={len(m)}: market line miss sd {err.std():.1f}, avg miss {np.abs(err).mean():.1f}, bias {err.mean():+.1f}")
k = np.polyfit(line, m, 1); print(f"real margin ≈ {k[0]:.2f} x line {k[1]:+.1f}")
big = np.abs(line) >= 8; fm = m*np.sign(line); rng = np.random.default_rng(0)
exp16 = sum(np.mean(np.abs(np.round(rng.normal(abs(c),12.5,50000)))*(np.sign(np.round(rng.normal(abs(c),12.5,50000)))>0) >= 16) for c in line[big])
pp = [np.mean(np.round(rng.normal(abs(c),12.5,50000)) >= 16) for c in line[big]]
cover = np.mean(fm[big] > np.abs(line[big]))
print(f"big favs (8+): n={big.sum()}, won by 16+: {(fm[big]>=16).sum()} vs plain model {np.sum(pp):.1f}; covered {cover:.0%}; avg miss vs line {np.mean(fm[big]-np.abs(line[big])):+.1f}")
mk = rv != 0; e = err[mk]*rv[mk]
print(f"revenge games: {mk.sum()}, revenge team beat the line by {e.mean():+.1f} on avg (se {e.std(ddof=1)/np.sqrt(mk.sum()):.1f}), covered {np.mean(e>0):.0%}")
