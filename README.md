# Transfernomics

A network analysis of football transfers. Did Neymar's record move to Paris Saint-Germain and the Saudi spending surge reshape who trades with whom, or mainly change the money?

**[Read the full report (PDF)](report/main.pdf)**

[Notebooks](notebooks/) | [Results](tables/) | [Figures](figures/) | [Reproduce the analysis](#reproducing-the-analysis)

## Overview

In August 2017 Neymar left Barcelona for €222m, more than twice the previous record. In 2023, after Cristiano Ronaldo's free move to Al-Nassr, Saudi clubs began spending heavily. This project uses 134,509 transfers from 2014/15 to 2025/26 to separate financial change (how much is paid, and by whom) from structural change (which clubs trade with each other).

![Paid transfers before and after the Saudi surge](figures/fig_club_network.png)

*Paid transfers among the 160 clubs with the largest total fees, two seasons before and after the Saudi surge. Links with a Saudi club (orange) rise from seven to 53.*

## Key findings

- **Neymar.** Followed through later purchases, the fee reaches 231 clubs, but 65% of the money traced went to clubs in Europe's top five leagues, the same share as for all fees. No market-wide money measure stood out.
- **Saudi Arabia.** The league rose from 20th to 2nd of 32 by fees paid to other leagues in 2023/24. It stayed in the bottom half by betweenness (17th to 30th), a measure of how much a league connects others.
- **The network as a whole.** Saudi clubs gained many trading partners, but there is no firm evidence that either event reshaped the overall structure. Twelve seasons give little statistical power, so this does not prove that nothing changed.

## Data and methodology

Clubs are nodes, and each transfer is a directed link from the selling club to the buying club. Every season has a *paid layer*, with recorded fees, and a *movement layer*, with all permanent moves. Networks are compared with random ones that keep every club's number of links, and events with ordinary dates.

| Source | Availability |
|---|---|
| [transfermarkt-datasets](https://github.com/dcaribou/transfermarkt-datasets), snapshot of 6 July 2026 | Included (CC0) |
| [football-datasets](https://github.com/salimt/football-datasets), transfer histories | Downloaded by script; no stated licence, so not redistributed |

The fee is unknown for 62% of moves. These are not confirmed free transfers, so financial results cover recorded fees only.

## Reproducing the analysis

The results were produced with Python 3.13.

```bash
git clone https://github.com/bernardoguterres/Transfernomics.git
cd Transfernomics
python3.13 -m venv .venv
source .venv/bin/activate
pip install -r requirements-lock.txt
python src/download.py
```

The last command fetches the supplementary dataset (81 MB) and checks all raw files.

**Quick verification (about a minute).** Rebuilds the cleaned data, runs the unit tests and checks the report's claims against the saved results:

```bash
./verify.sh
```

**Full reproduction (about three hours).** Reruns every analysis and overwrites the saved results:

```bash
python src/clean.py
./run_notebooks.sh
python src/report_numbers.py
```

<details>
<summary>Compile the report</summary>

Requires LaTeX with `latexmk`.

```bash
cd report
latexmk -pdf main.tex
```

</details>

## Repository structure

| Path | Contents |
|---|---|
| [`report/`](report/) | Report and LaTeX source |
| [`notebooks/`](notebooks/) | Analysis, in order |
| [`src/`](src/) | Cleaning, methods and checks |
| [`data/`](data/) | Data and checksums |
| [`tables/`](tables/), [`figures/`](figures/) | Saved results |
| [`tests/`](tests/) | Unit tests |

## Academic context

Coursework by Bernardo Guterres for UCL COMP0123 Complex Networks and Online Social Networks.
