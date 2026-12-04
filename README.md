# NbaOracle

Predicting NBA **winning-margin bands** for 3-leg slips. Each leg is a team plus a band
(1-5, 6-10, 11-15, 16-20, 21-25, 26+), all three legs must land, and no two legs can come from the same game.

This repo is the starting point for a recurrent neural network. Everything here is the data, the current
model, and what we learned testing it, so the RNN has a baseline to beat.

## Folders

| Folder | What's in it |
|---|---|
| `data/` | All the inputs |
| `model/` | `kit.py`, the current model (simulate → build slips → grade), plus the older research scripts |
| `analysis/` | The Dec 3 tests (backtests, upset scan, style tests, learned-band test, revenge retest, totals gauntlet, parlay plans) |
| `slips/` | Dec 3 slip sets (WAS @ MIA, CLE @ CHI, UTA @ POR) and the spread/parlay plan |

### data/
- `season_2026_27.csv`: every 2026-27 game through Dec 2 (322 games, all 30 teams). Columns: `date, away, away_pts, home, home_pts`.
  Source: basketball-reference. Checked against the older logs (437 of 437 scores match).
- `lines_2026_27_full.csv`: **spread and total for all 322 games** (FantasyData team odds pages, pulled Dec 3).
  321 of 322 scores matched our season file; the one partial score was fixed from our records.
  Same columns as below. Raw per-team pulls are in `data/fantasydata_raw/`.
- `lines_2026_27.csv`: the older StatMuse set, real closing lines for 129 of those games. `home_line` is the expected **home** margin
  (+ means home favored), `total` is the over/under where known. Source: StatMuse team ATS pages.
- `team_stats_own.csv`, `team_stats_allowed.json`: season per-game team stats, own and allowed (ESPN, about Dec 1).
  Note: these include games you'd be predicting, so treat them as style descriptors, not pre-game inputs.
- `old_logs_22teams.txt`: earlier logs for 22 teams (`#TEAM`, then `date,opp,home|away,team_pts,opp_pts`).

## The current model (the baseline to beat)

For each game: margin ~ Normal(line + revenge shift, sd 13.5), then
- **Late-foul push:** margins of 3 or less get pushed out 3-5 points 30% of the time
- **Blowout fix:** for favorites of 8+, wins of 16+ are pulled into 9-15 with probability Q = 0.26
  (322 games: big favorites won by 16+ 28% of the time vs 38% for a plain bell curve)
- **Revenge:** +0.5 points toward an **underdog** that lost the last meeting, 0 for a favorite.
  Was +5 until Dec 4: this season's 46-22 (+4.6 vs the line, 68 games) did not hold over 18 seasons
  (7,685 games: about +0.5, 50% covered), so it looks like a hot streak.

Then pick slips to maximize the chance that at least one slip hits. On a 3-game night that is simply
the most likely combos. On big nights a coverage optimizer beats picking the most likely slips one by one.

## What we learned (Dec 1-3, 2026)

- **The betting line is the best center.** It misses by about 13.8 points on a typical game (322 games), with no bias. Homemade
  team ratings miss by about 14.3, even with all 30 teams.
- **Odds are calibrated.** Backtests: 22 nights with real lines → 3.9 hit nights expected, 5 actual; 26 nights
  replayed Nov 6-Dec 2 → 4.2 expected, 3 actual.
- **Favorites land 6-15 more than a bell curve says** (68 games vs 53 expected out of 201) and 1-5 or 16-20 less.
- **Revenge for underdogs is the only upset factor that beat the line** (+4.5 to +6.4 points, about 30 games).
  35 other factors (rest, back-to-backs, streaks, travel, pace, form...) did not.
- **Team "chaos" doesn't persist.** How wild a team's results are early in the season says nothing about later.
- **Style:** out of 81 style tests, only "underdog steals → more close games" held against real lines (watch list, not proven).
- **A learned 12-band model lost to the simple model** on 129 games (log-score -2.32 vs -2.22): it memorized noise.
  **An RNN will need several seasons of lines to beat the baseline.** Get more data before getting a bigger model.

## Dec 3 additions

- **Totals:** the full gauntlet (14 tests, ~30 splits: ratings, total size, month, close games, blowouts,
  rematches, rest, streaks, bounce-back, team tendencies, road trips, same-night links, slate size) found **no edge**.
  The market total misses by 18 points with a normal shape; our ratings miss by 18.5. Watch list only:
  unders 176-146 overall, and spreads of 12+ going under 26-15. See `analysis/tgaunt.py`, `analysis/rating3.py`.
- **Small nights (3 games):** margin slips are weakest there. Better: straight bets and short parlays on the one
  real edge (a big revenge underdog). The value of a parlay is the product of its legs' values, so only legs with an
  edge add value; other legs add payout and risk, not edge. Bet the edge mostly straight (spread, +4.5, ML), so
  you get paid when the underdog covers, not only when it wins. Don't hedge with the other side of your edge.
  `kit.bet_value()` grades straight bets and parlays; `analysis/final_ladder.py` compares whole plans.
- **Margin legs on this site pay about 74% of fair per leg**, so they cost about 26¢ per $1 unless the model
  strongly disagrees with the book.

## Dec 4 additions: player props

- Margin bands, moneylines and totals at Island Luck are priced worse than fair. The only edges found are **player props**.
- `model/props.py` prices props: real chance = 25% model (recent-weighted game logs) + 75% the book's no-vig price.
  It builds slips with one leg per game, no player reused, and a payout window (default $2 stake, $30-50), then
  reports the chance that at least one slip hits.
- Player logs: GitHub `noevillaes/nba-player-forecasting`, `predictions/historial.csv` (updated daily). Clone it to
  `/home/claude/ext/nbapf` or change `LOGS` in the script.
- Run: `python3 model/props.py score odds.csv`, then `python3 model/props.py slips odds_scored.csv 2 30 50 6`.
  Odds CSV columns: `game,player,market,line,side,odds` (see the script's top comment).
- Still untested: whether Island Luck multiplies same-game legs straight.

## How to judge the RNN

Score it on games it never saw (train on earlier dates, test on later ones), using the average log
probability it gave the band that actually happened. The baseline scores about **-2.22** on the 129 lined games
(10-fold cross-validation, see `analysis/shape.py`). Then backtest it on whole nights like `analysis/bt.py`.

## Notes

- The scripts were written in a scratch workspace. Some read intermediate `.pkl` files that are built by
  other scripts, so paths may need adjusting.
- This is a just-for-fun project. The site pays about 33-40% of fair odds, so no set of slips is expected to make money.
