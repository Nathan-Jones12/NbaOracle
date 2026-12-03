# NBA margin slip kit — read me first (for Claude)

The user bets $0.50 slips of 3 legs (team + winning-margin band) for fun and wants the best chance
of at least one hit per night. They copy and paste; do not ask them to run or integrate code.
Talk to them casually, like Instagram comments.

Before anything else, read the playbook doc (link in the user's message). It holds the rules, the
model, what has been tested and rejected, results so far, and the small-night plan.

## Files
- `kit.py` — everything needed each night. Self-contained (numpy only).
  - `python3 kit.py selftest` should print `self-test OK`.
  - Edit `SLATE` at the bottom: `(home, away, home-margin line, revenge)`.
    Line > 0 means home is favored. Revenge = +1 if the home team lost the last meeting,
    -1 if the away team did, 0 otherwise.
  - `N_SLIPS = 39`. `NEED` forces hedge slips on small nights, e.g.
    `{('upset', 0): 2, ('blowout', 0): 2}` (game index 0 = first game in SLATE).
  - `python3 kit.py` prints the set as a table with odds, graded on fresh sims,
    with and without the blowout fix.
  - `parse(slate, "DET 6-10, ORL 6-10, LAL 6-10; ...")` + `grade(sims, slips)` grade any set.
- `research/` — every script and data file from the first two nights (Dec 1-2, 2026).
  Run scripts from inside that folder. Main ones:
  - `logs.txt` — ~20-game logs for 22 teams (from nbastat.io team pages).
  - `profile.py` (ridge ratings), `patterns.py` (pre-game predictions, `pat_rows.json`),
    `revenge.py` (revenge test), `empgrade.py` (real-error grader), `compress.py` (blowout test),
    `ga2.py` / `ga3.py` / `ensemble.py` (set searches), `*.pkl` (saved search pools for Dec 2).

## Nightly routine
1. Get tonight's spreads (search the web) and figure out revenge games (who lost the last meeting).
2. Fill `SLATE`, run `kit.py`, give the user the table. Quote both hit chances (with/without blowout fix).
3. Load the slips into the tracker Sheet (Slips tab; copy the formula block in columns H:J from an
   existing row) and the games into the Games tab (yellow score cells stay blank).
4. After the games: get final scores (sports data tool), type them into Games F:G, read back the
   Summary tab, report hits and the two model checks. The user types payouts into Slips column K.
5. Weekly: recalibrate `Q` in kit.py so big favorites (line 8+) win by 16+ at the tracker's real rate.
