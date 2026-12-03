import csv, sys, datetime as dt
games = {(r['date'], r['home'], r['away']): (int(r['home_pts']), int(r['away_pts'])) for r in csv.DictReader(open('../data/season_2026_27.csv'))}
lines = {}; bad = []; conflict = []
team = None
for ln in open(sys.argv[1]):
    ln = ln.strip()
    if not ln: continue
    if ln.startswith('#'): team = ln[1:]; continue
    d, opp, ha, res, sp, ou = (ln.split(',') + [''])[:6]
    m, dd, y = d.split('/'); d = f"{y}-{int(m):02d}-{int(dd):02d}"
    h, a = (team, opp) if ha == 'vs' else (opp, team)
    key = (d, h, a)
    if key not in games: bad.append(('nogame', key)); continue
    hp, ap = games[key]; tp, op = map(int, res.split()[1].split('-'))
    if (tp, op) != ((hp, ap) if team == h else (ap, hp)): bad.append(('score', key, res)); continue
    hl = -float(sp) if team == h else float(sp)          # home margin line: + = home favored
    if key in lines and abs(lines[key][0] - hl) > 1.01: conflict.append((key, lines[key][0], hl))
    lines.setdefault(key, (hl, float(ou) if ou else None))
print(f"games with a market line: {len(lines)} of {len(games)} | bad rows {len(bad)} | conflicts {len(conflict)}")
for b in bad[:10]: print(" ", b)
for c in conflict[:10]: print("  conflict", c)
w = csv.writer(open('../data/lines_2026_27.csv', 'w')); w.writerow(['date','home','away','home_line','total'])
for k, (l, t) in sorted(lines.items()): w.writerow([*k, l, t if t else ''])
