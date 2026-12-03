import csv, numpy as np, sys
sys.path.insert(0,'../model'); import kit
R = list(csv.DictReader(open('../data/season_2026_27.csv')))
GM = {(r['date'],r['home'],r['away']):(int(r['home_pts']),int(r['away_pts'])) for r in R}
LN = {(r['date'],r['home'],r['away']):(float(r['home_line']), float(r['total']) if r['total'] else None) for r in csv.DictReader(open('../data/lines_2026_27.csv'))}
def band(x): return int(np.digitize(abs(x),[5.5,10.5,15.5,20.5,25.5]))
def code(m): return (m<0)*6+band(m)
