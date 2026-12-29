# Transfernomics

Code, data and results for *Money Moves, the Network Holds? Neymar's €222m Transfer, the Saudi
Spending Surge and the Structure of Football's Transfer Network*, coursework for COMP0123 Complex
Networks and Online Social Networks (UCL). The full report is [`report/main.pdf`](report/main.pdf).

**Research question.** Did Neymar's record €222m move from Barcelona to PSG (August 2017) and the
Saudi spending surge that followed Cristiano Ronaldo's move to Al-Nassr (January 2023) change the
*structure* of the global football transfer network (who trades with whom), or only the *money*
flowing through it?

## Key findings

* We find no firm evidence that either event rewired the network's structure. The results are consistent with a network
  that held, but do not establish that nothing changed. The share of spending outside the Big-5
  leagues rose at the Saudi date, but the surge coincides with the PIF takeover and the post-COVID recovery, so we do not
  attribute the rise to any one cause. Of 13 measures, one change per event is *robust* (at least 5%, and among
  the two largest of nine candidate dates on all clubs, on tracked clubs and on a fixed panel, called `balanced` in the code): the share spent
  outside the Big-5 at the Saudi date (26% to 35%, about three quarters of the rise paid by Saudi clubs) and clustering at Neymar's date
  (1.9% to 2.6%). The first holds with every window and in four of five versions of the data
  (`tables/history_steps.csv`). The second fails with other windows and did not last, and we detect no clear additional rise
  among the clubs that Neymar's fee reached. Twelve seasons limit statistical power: none of the 26 event tests survives correction for multiple tests
  (Benjamini-Hochberg or Holm; `tables/calibrated_steps.csv`).
* Undisclosed fees are not confirmed free transfers. If they were paid as often as comparable disclosed moves, the share spent
  outside the Big-5 still rises (by 26% instead of 34.5%) and passes. If every one hid a sale, an extreme case, the
  answer depends on the price given to them: +2% (fails) at the fee-to-value ratios of similar sales, +19% (passes) at the median ratio
  (`tables/missing_fees.csv`). Over both sources 62% of moves have an unknown fee and 22% are recorded as free (`tables/missing_fees_shares.csv`).
* Missing records can create a result. The main dataset has no transfers for more than half of its players. On it
  alone, two-way trading beyond chance rose by 109% at Neymar's date and passed the three robustness checks; with the
  missing players added it rises by 19% and fails.
* We detect no clear difference between the clubs that the money reached and similar clubs in the share of repeat
  partners (those they already had), after either event. Clubs that
  trade with each other are not independent, so each difference is also ranked among placebos; the interval at Neymar's
  date is probably too narrow (`tables/exposed_interval_check.csv`).
* About 7-8% of the links of the two seasons before each event survived into the two after it, within the range of the other
  dates (5-8%); 5-7% of the later links already existed (`tables/partners.csv`).
* Between the events, structure may have changed in 2022/23, the season Ronaldo moved: clubs with similar numbers of
  partners traded more with each other, though not robustly with equal numbers of links. The change is as large without the Saudi clubs and comes mostly from links that involve Big-5
  clubs (`tables/break_by_league.csv`). Paths also became shorter, but no more than in random networks with the same
  degrees, so that reflects more links after COVID.
* What passes depends on the measure. Transitivity, a second measure of clustering, passes at the Saudi date (with or
  without Saudi clubs) and not at Neymar's; with every season cut to the same number of links, neither measure passes
  at either date (`tables/equal_links.csv`), though that check is strict: random removal itself lowers clustering. The local measure counts every
  club once, so clubs with 2-4 partners drive it; transitivity counts every triple, so hubs do (`tables/clustering_by_degree.csv`).
  A null model that keeps each club's number of partners gives the same robust changes (`tables/undirected_null_steps.csv`).
* A sensitivity check, not a power calculation, shows what the design can see. Shocks planted in the real networks are noticed once a few per
  cent of links move towards a denser elite, triangles, tighter communities or two-way trading. A Saudi hub shows in
  the league's betweenness rank before it shows in the network metrics, which noticed
  even the largest one in only 2 of 8 draws.
* Neymar's fee was mostly recycled within the Big-5 leagues (65%, the same share as of all fees); at the Saudi date a larger share of all spending came from buyers outside them.
* Neymar's €222m reached far, but within the range of other large fees. A time-respecting cascade
  model traces it to 231 clubs, the 87th percentile of fully observed large sales after adjusting
  for fee size and season. We detect no faster price rise near PSG and Barcelona, also
  after dropping the focal sale or keeping only buyers seen before the shock, but the test is noisy: a rise in fees of up
  to 38% cannot be excluded.
* Saudi Arabia jumped to second place among leagues by fees paid to other leagues, behind only the Premier League
  (fourth if fees within a league are counted), but ranked only 29th of 32 by betweenness, a measure of brokerage. The exact
  rank depends on how the network is drawn: it is 21st when only leagues are nodes (95% interval 14th–29th;
  `tables/betweenness_leagues_only.csv`). Either way it is far below the spending rank. Saudi
  clubs pay large fees but earn little back. Of 163 departures (162 players), 18 earned a recorded fee; 78 fees are undisclosed.
* Russia is a similar case: its clubs paid 7–10% of all fees in each season from 2010/11 to 2013/14 and ranked second
  in 2012/13, but under 1% by 2015/16 (`tables/history_leagues.csv`).
* Saudi clubs resell fewer players for a recorded fee than other clubs would resell the same players. Using
  the rest of the market as a null model (a logistic resale model on age, fee, market value,
  position, league tier and season), Saudi clubs resold 4 of 50 players bought in 2023/24 for a fee
  within two years, against 10.2 expected (95% prediction interval 5–16, p = 0.01; `tables/resale_checks.csv`); 18 of the 162 departures that the model covers earned a fee, against 41.0
  expected. If the 4 onward sales with no recorded fee had all been paid for,
  the first shortfall would no longer be clear (p = 0.27), and 16 hidden sales would do the same for the second.
* Time-respecting paths: within a season a fee travels further along chains of dated transfers than
  when the dates are shuffled, and a player mostly less far (clubs sell first, then buy). We
  detect no robust change in this reachability at either event, and removing the Saudi clubs cuts reachability between other clubs far
  less than removing clubs with similar total fees, so Saudi Arabia is a sink in the temporal
  network too.
* Other blockbusters: ranked by Wikipedia page views in eight languages, the most talked-about
  transfer of the decade was Ronaldo's €17m return to Manchester United (2021), and four of the ten
  most-viewed moves were free. The four most-viewed moves outside the two events (Ronaldo to Juventus
  and to Manchester United, Messi to PSG, Mbappé to Real Madrid) show no clear extra rise in premiums near their clubs.
* Removal simulation: removing the fifth of clubs with the most partners leaves 25% of the original clubs in the
  main group in 2023/24, against 67% for a random fifth. Compared with rewired networks
  with the same degrees, the change in robustness ranks 7th of nine dates at Neymar's date and 4th at the Saudi date.
* Saudi clubs became a major source of income for some European sellers, yet removing them changes
  the share of clubs in the largest connected group (the giant component) no more than removing random clubs with similar total fees. The rise in
  modularity after 2022 persists without them, but it is not robust: it is much weaker among
  clubs active in at least 10 of 12 seasons, so the changing set of clubs may explain it.
* Owners and agents (exploratory): the Saudi state clubs paid about 2.5 times what other Saudi buyers
  paid for comparable players, while Manchester City, PSG and Newcastle paid no more than their
  leagues. No agency dominates the largest moves.

![League-level transfer network before and after the Saudi entry](figures/fig_league_network.png)

*The league-level network seen from the Saudi node, before (left) and after (right) the Saudi entry.
Each row is a league that sold players to Saudi clubs; curves run from seller to buyer, their width
shows the fees paid by Saudi clubs, and the Saudi node's area shows its total spending.*

![What changed at the two events](figures/fig_main_comparison.png)

*(a) The change in each measure at the two events against the seven other possible dates; black outlines mark
robust changes. (b) Clustering, how often two partners of a club also trade with each other, against random networks. (c) Share of fees paid by clubs outside the
Big-5, with and without Saudi clubs.*

## Data

[Transfermarkt datasets](https://github.com/dcaribou/transfermarkt-datasets) by David Cariboo,
snapshot of **6 July 2026** (tables `transfers`, `clubs`, `competitions`, `players`).
The dataset is released under the [CC0 1.0](https://github.com/dcaribou/transfermarkt-datasets/blob/master/LICENSE)
public-domain licence. The careers of players that it leaves out come from
[football-datasets](https://github.com/salimt/football-datasets) (pinned to one commit), which states no licence.
The snapshot of the first dataset is in `data/raw/`, because its download address always serves the newest version.
`src/download.py` fetches the second (81 MB) and stops if any file differs from `data/raw/CHECKSUMS.txt`. The cleaned table `data/processed/transfers_clean.csv.gz`
contains rows from the second dataset, so it is not redistributed; `src/clean.py` rebuilds it byte for byte in under a
minute, and its SHA-256 checksum is in `data/processed/CHECKSUMS.txt`.

**Attention.** `src/attention.py` downloads daily page views of the players' Wikipedia articles in
eight languages (Wikimedia pageviews API, titles via Wikidata), July 2015 to June 2026, into
`data/external/wiki_pageviews.csv.gz`. The committed file is the snapshot used in the report.

**Network.** Nodes are clubs; a directed link goes from the selling club to the buying club.
One network per season, 2014/15–2025/26, in two layers:

| Layer | Links | Weight | Clubs per season |
|---|---|---|---|
| paid | transfers with a fee > 0 | total fee (EUR) | 643–1,137 |
| movement | all permanent moves (loans removed) | number of moves | 3,952–5,598 |

Cleaning rules (all switchable, see `src/clean.py`): drop future-dated placeholder rows; bridge
free-agent gaps (*club → Without Club → club*) into direct moves; map youth/reserve sides onto
their parent club (by name, main destination, or main trading partner with a matching name); detect and remove loans.
Loans are recognised by the player's return, so about 490 loans of 2025/26 that were still running still count as
permanent moves, nearly all of them free; `src/unfinished_loans.py` shows that no main result depends on them.
Each club has one league for all seasons (the one listed in the dataset), so promotion and relegation are ignored.

## Reproduce

```bash
python -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt     # or requirements-lock.txt for the exact versions used
python src/download.py        # fetch the second dataset (81 MB) and check every raw file
python src/clean.py           # -> data/processed/transfers_clean.csv.gz
./run_notebooks.sh            # executes src/panel.py and notebooks/00 ... 18 -> figures/, tables/   (~3 hours)
python -m pytest -q tests     # unit tests of the core methods
python src/check_claims.py    # the report's key claims, checked against tables/
python src/report_numbers.py  # tables/ -> report/numbers.tex and report tables
cd report && latexmk -pdf main.tex   # -> report/main.pdf
```

`./verify.sh` checks the raw-data checksums (run `src/download.py` first), runs the unit tests and the claim checks;
`./verify.sh --full` also re-runs the whole pipeline in a temporary copy of the repository and
confirms that every committed file is reproduced byte for byte (your working copy is not touched).

Notebook sources are the `notebooks/*.py` files (jupytext percent format); the `.ipynb` files are
the executed versions with outputs. All random procedures are seeded.

| Notebook | Contents |
|---|---|
| `00_data_audit` | cleaning audit, sanity checks, loan detection, coverage over time |
| `01_basic_properties` | size, degree distributions, path length, clustering, assortativity, reciprocity vs null models |
| `02_neymar` | follow-the-money cascade, fee inflation by network distance, elite core |
| `03_ronaldo` | Saudi timeline, hub vs sink, network position, communities, dependency |
| `04_comparison` | both shocks on the same metric panel, placebo-date step tests, attribution |
| `05_robustness` | fact-check, FIFA validation, coverage controls, sensitivity to cleaning rules |
| `06_visualisation` | league-level and club-level network drawings; combined basic-properties and FIFA-validation figure |
| `07_uncertainty` | bootstrap confidence intervals, cascade-rule sensitivity, fake-date placebos, null-seed stability |
| `08_saudi_resale` | why Saudi Arabia is a sink: market-wide resale model as a null, purchases and departures, bootstrap, undisclosed fees; follow-up, prediction interval and calibration of the model |
| `09_temporal` | time-respecting reachability per season (money and player directions) vs date-shuffled nulls; Saudi clubs as go-betweens |
| `10_attack` | removal simulation: highest-degree clubs first vs random order, robustness R vs link-pair rewired nulls, steps at both events |
| `11_sensitivity` | step test with one, two or three seasons on each side; time-respecting paths with other time windows (summer, winter, calendar year, two seasons); reciprocal pairs among clubs paid by large sales |
| `12_blockbusters` | the most talked-about transfers by Wikipedia page views; cascade, price test with placebos and season test for the four most-viewed moves outside the two events; whether the 2017/18 rise in two-way trading belongs to that season's large sales |
| `13_owners_agents` | Gulf-owned buyers (fee share, premium against league peers, resale, spending rank before and after takeovers) and agents at the time of the 63 large or famous moves; ownership dates and agents with sources in `data/external/` |
| `14_calibrated` | Permutation test of every step change (two null models that reorder the twelve seasons jointly across metrics, with all 495 and 2,970 distinct assignments listed; Benjamini–Hochberg and Holm over the 26 event tests; joint tests per date); module `src/steptest.py` |
| `15_positive_control` | structural shocks of known size planted in the real networks (module `src/planted.py`): which would the step test flag, and how large must a Saudi hub be? Draws the report's main figure |
| `16_partners` | who trades with whom, followed directly (module `src/partners.py`): share of links that already existed, survival, dissolution and Jaccard overlap of links at all nine dates, league-to-league mixing; and the step test on all permanent moves, free ones included |
| `17_robust_changes` | total fees ranked in euros and in logs |
| `18_exposed_clubs` | did the clubs that the money reached change partners? Clubs compared at one date, with placebo sales, buyers and dates (module `src/exposure.py`) |

Notebooks 04, 05, 11, 14 and 15 read one season-by-metric panel, computed once by `src/panel.py` (1,000
randomisations per season; `tables/metric_panels.csv`).

`src/equal_links.py` repeats the step test with every season cut to the same number of links
(`tables/equal_links.csv`), and `src/rule_rate.py` measures how often the robustness rule passes for random orders of
the seasons (`tables/rule_rate.csv`).

`src/unfinished_loans.py` repeats the step test and the Saudi results with loans treated alike in every season
(`tables/unfinished_loans*.csv`) and ranks the leagues by betweenness with leagues as the only nodes
(`tables/betweenness_leagues_only.csv`).

`src/undirected_null.py` repeats the comparison with random networks that keep each club's number of partners and splits the
clustering steps by degree (`tables/undirected_null*.csv`, `tables/clustering_by_degree.csv`); `src/missing_fees.py` fills
in undisclosed fees (`tables/missing_fees*.csv`); `src/communities.py` compares the communities before and after each date
(`tables/community_persistence.csv`).

`run_notebooks.sh` also runs `src/structural_constraints.py` (with notebook 01, ~6 min): for the Table 1
networks it places the observed degree assortativity within the range reachable by degree-preserving,
connected rewiring (approximate bounds; Zhou & Mondragón 2007; `tables/assort_range.csv`, other starting networks in
`tables/assort_bounds_check.csv`) and compares path length and
clustering with Erdős–Rényi graphs of the same size (`tables/small_world.csv`).

The main dataset has no transfers for almost every player last seen in its competitions before 2023/24.
`src/clean.py` adds them from a second public dataset with the same ids, compiled in October 2025 (so the 2025/26
movement layer is incomplete), and `src/history.py` (run by
`run_notebooks.sh`) repeats the main results without them, with every player of that second dataset, and on a longer
period from 2009/10 (`tables/history_*.csv`).

## Checks

* Every result quoted in the report is a LaTeX macro generated from `tables/` by
  `src/report_numbers.py`, so each one can be traced to the notebook that produced it.
* `src/check_claims.py` encodes the report's key qualitative statements (e.g. "stayed in the
  bottom half", "on every set of clubs") as assertions on the outputs and fails if any no longer holds.
* The methods are unit-tested on synthetic inputs with known answers (`tests/`): degree preservation
  of the null models, money conservation in the cascade, loan and free-agent detection, metrics.
* The focal fees are fact-checked against press reports (`tables/fact_check.csv`, with sources), and
  yearly totals are compared with FIFA's Global Transfer Reports (`tables/fifa_validation.csv`).
* All random procedures are seeded, so repeated runs on one machine with the package versions in
  `requirements-lock.txt` give the same outputs. Infomap partitions and the order of tied rows can
  differ slightly between platforms.
* The headline results are recomputed under coverage controls and alternative cleaning rules
  (`tables/robustness_headlines.csv`), with bootstrap intervals (`tables/bootstrap_*.csv`).
* The step test and the temporal analysis are repeated with other window choices
  (`tables/sensitivity_step_width.csv`, `tables/temporal_window_*.csv`).
* The blockbuster cases' fees and dates are checked against club statements and press reports
  (`tables/blockbuster_fact_check.csv`, with sources).

## Repository layout

| Path | Contents |
|---|---|
| `src/` | cleaning, network, null-model, cascade, temporal and removal code; report-number and claim checks |
| `notebooks/` | the analysis, one notebook per part of the report |
| `data/raw/` | snapshot of the main dataset (CC0) and checksums of all raw files |
| `data/processed/`, `data/external/` | club table and checksum of the cleaned transfers; page views, ownership dates and agents, with sources |
| `tables/`, `figures/` | all outputs; some figures are used only in the notebooks |
| `report/` | the coursework report |
