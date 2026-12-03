import csv, sys, collections
AB = {'Atlanta Hawks':'ATL','Boston Celtics':'BOS','Brooklyn Nets':'BKN','Charlotte Hornets':'CHA','Chicago Bulls':'CHI','Cleveland Cavaliers':'CLE',
 'Dallas Mavericks':'DAL','Denver Nuggets':'DEN','Detroit Pistons':'DET','Golden State Warriors':'GSW','Houston Rockets':'HOU','Indiana Pacers':'IND',
 'Los Angeles Clippers':'LAC','Los Angeles Lakers':'LAL','Memphis Grizzlies':'MEM','Miami Heat':'MIA','Milwaukee Bucks':'MIL','Minnesota Timberwolves':'MIN',
 'New Orleans Pelicans':'NOP','New York Knicks':'NYK','Oklahoma City Thunder':'OKC','Orlando Magic':'ORL','Philadelphia 76ers':'PHI','Phoenix Suns':'PHX',
 'Portland Trail Blazers':'POR','Sacramento Kings':'SAC','San Antonio Spurs':'SAS','Toronto Raptors':'TOR','Utah Jazz':'UTA','Washington Wizards':'WAS'}
rows = [(d, AB[v], int(vp), AB[h], int(hp)) for d,v,vp,h,hp in csv.reader(open(sys.argv[1]))]
print("games:", len(rows), "| dupes:", len(rows)-len(set((d,v,h) for d,v,_,h,_ in rows)))
cnt = collections.Counter([r[1] for r in rows]+[r[3] for r in rows]); print("games per team:", min(cnt.values()), "-", max(cnt.values()), "| teams:", len(cnt))
byday = collections.Counter()
for d,v,_,h,_ in rows: byday[(d,v)]+=1; byday[(d,h)]+=1
print("team playing twice same day:", [k for k,c in byday.items() if c>1])
S = {(d,v,h):(vp,hp) for d,v,vp,h,hp in rows}
team=None; ok=bad=miss=0
for line in open(sys.argv[2]):
    line=line.strip()
    if line.startswith('#'): team=line[1:]; continue
    d,opp,ha,tp,op = line.split(','); tp,op=int(tp),int(op)
    key=(d,opp,team) if ha=='home' else (d,team,opp)
    want=(op,tp) if ha=='home' else (tp,op)
    if key not in S: miss+=1; print("missing", key, want)
    elif S[key]!=want: bad+=1; print("MISMATCH", key, "site", S[key], "logs", want)
    else: ok+=1
print(f"vs old logs: {ok} match, {bad} mismatch, {miss} missing")
w=csv.writer(open(sys.argv[3],'w')); w.writerow(['date','away','away_pts','home','home_pts']); w.writerows(rows)
