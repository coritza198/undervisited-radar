# Undervisited Radar — Rank the Next Roblox Breakout

Entry for the make.fun bounty "Undervisited Radar: Rank the Next Roblox
Breakout". The program (`main.py`, Python 3.13, standard library only) reads
one snapshot of game records per test case from the input directory and
writes a ranked shortlist of the games under 25,000 visits it expects to
pass 100,000 visits within the 30 days after the snapshot.

## Approach

For every eligible game the program projects its visits over the next 30
days and ranks games by estimated breakout probability:

- **Level** — a recent-weighted level of the 14 daily visit counts, so the
  last days count more than the first.
- **Trend** — a robust fit of the daily growth over the 14 days. A single
  spike day is discounted: the fit resists one-day outliers, and a level
  carried by one spike is pulled back toward the game's typical day.
- **Staying power** — the favorites-per-visit share and the average session
  length stretch or shrink how long the fitted growth is projected to
  persist; young games and old games are treated differently.
- **Week type** — the platform-wide drift of total daily visits (established
  games included) classifies the week as dead, quiet, normal or viral. The
  class sets how many picks are printed: fewer in quiet weeks, up to ten in
  viral ones, and an empty list when the week looks dead — an empty list is
  the only passing answer in a week where nothing breaks out, and the
  program only prints one when even its strongest candidate projects well
  short of 100,000.

The constants in `main.py` were fitted on the 12 public practice snapshots
shipped with the bounty kit, using each snapshot's recorded 30-day
outcomes, and checked with the kit's own scorer. The program is
deterministic, reads no clock and uses no randomness, so two runs write
identical bytes.

## Measured on the public examples

Kit grade-local (two executions, byte-identical): **84 of 100 points**.
The brief's example scores 1.0 (it names `g114` alone). Of the 12 practice
snapshots, 10 pass the 0.4 bar — all three viral weeks (0.41–0.87), all
three normal weeks (0.41–0.65), one quiet week (0.64) and all three
no-breakout weeks (empty list, 1.0 each). The two remaining quiet weeks
score 0.30 and 0.39, just under the bar. A last-week-slope variant raised
the in-sample fit but failed a no-breakout week under leave-one-out
cross-validation, so it was rejected in favour of the steadier model.
Each case runs in well under 0.2 seconds of the 2-second cap.
