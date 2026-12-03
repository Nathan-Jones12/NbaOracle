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
| `analysis/` | The Dec 3 tests (backtests, upset scan, style tests, learned-band test) |
| `slips/` | Dec 3 slip sets (WAS @ MIA, CLE @ CHI, UTA @ POR) |

### data/
- `season_2026_27.csv`: every 2026-27 game through Dec 2 (322 games, all 30 teams). Columns: `date, away, away_pts, home, home_pts`.
  Source: basketball-reference. Checked against the older logs (437 of 437 scores match).
- `lines_2026_27.csv`: real closing lines for 129 of those games. `home_line` is the expected **home** margin
  (+ means home favored), `total` is the over/under where known. Source: StatMuse team ATS pages.
- `team_stats_own.csv`, `team_stats_allowed.json`: season per-game team stats, own and allowed (ESPN, about Dec 1).
  Note: these include games you'd be predicting, so treat them as style descriptors, not pre-game inputs.
- `old_logs_22teams.txt`: earlier logs for 22 teams (`#TEAM`, then `date,opp,home|away,team_pts,opp_pts`).

## The current model (the baseline to beat)

For each game: margin ~ Normal(line + revenge shift, sd 13), then
- **Late-foul push:** margins of 3 or less get pushed out 3-5 points 30% of the time
- **Blowout fix:** for favorites of 8+, wins of 16+ are pulled into 9-15 with probability Q ≈ 0.25
- **Revenge:** about +4 points toward an **underdog** that lost the last meeting; only about +1.5 for a favorite

Then pick slips to maximize the chance that at least one slip hits. On a 3-game night that is simply
the most likely combos. On big nights a coverage optimizer beats picking the most likely slips one by one.

## What we learned (Dec 1-3, 2026)

- **The betting line is the best center.** It misses by about 13 points on a typical game, with no bias. Homemade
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

## How to judge the RNN

Score it on games it never saw (train on earlier dates, test on later ones), using the average log
probability it gave the band that actually happened. The baseline scores about **-2.22** on the 129 lined games
(10-fold cross-validation, see `analysis/shape.py`). Then backtest it on whole nights like `analysis/bt.py`.

## Notes

- The scripts were written in a scratch workspace. Some read intermediate `.pkl` files that are built by
  other scripts, so paths may need adjusting.
- This is a just-for-fun project. The site pays about 33-40% of fair odds, so no set of slips is expected to make money.
