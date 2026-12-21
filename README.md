# Competitive equilibrium with unequal budgets for two agents with additive values: proved cases, counterexamples and an overlap conjecture

Tohid Atashbar. Version v1.0, 6 December 2026. Not yet peer reviewed.

Archived on Zenodo: https://doi.org/10.5281/zenodo.24884592 (all versions). Version 1.0: https://doi.org/10.5281/zenodo.24884593 .

## What this is

A paper (`paper/ce_two_agents.pdf`, 12 pages, with its LaTeX source), the programs behind every result
(`code/`) and their saved outputs (`outputs/`).

## The question

Two agents divide a set of indivisible goods. Each has additive values and an artificial budget. A competitive
equilibrium is a price for each good and a split of the goods such that each agent can afford their bundle and
cannot afford any bundle they like better. With equal budgets an equilibrium can fail to exist: with one good,
whoever does not get it can afford it. Does an equilibrium exist at almost every ratio of the two budgets? For
two agents with different additive values and arbitrary unequal budgets this is open (Babaioff, Nisan and
Talgam-Cohen 2021; Segal-Halevi 2020).

## What is in the paper

- A reduction. Every Pareto optimal split is supported by an interval of budget ratios. If the intervals of
  neighbouring Pareto optimal splits always meet, an equilibrium exists at all but finitely many ratios
  (Theorem 5). That the intervals meet is stated as the overlap conjecture.
- Proved cases of the overlap: neighbours that straddle equal budgets, a new bundle that is a single good, a
  heavy good, and the fact that any gap would need a lopsided certificate. If agent 1 only gains goods,
  exactly one good moves, and each neighbour clears at an explicit share with the moved good priced at zero.
- A computer-assisted theorem: with at most five goods an equilibrium exists at every budget ratio other than
  one (Theorem 19). All 31,950,720 pairs of additive orders over five goods are covered, with exact rational
  certificates.
- Six natural shortcuts that fail, five of them refuted by exact certificates: one price shared by both
  neighbours (nine goods), a four-number family of value prices, a packing lemma, the moved good free in both
  splits, and value or counting prices.
- The linear-programming dual of a gap, a further conjecture (half-shared prices) and a table of tests of the
  overlap conjecture up to twelve goods.

## What is known and is used as such

- That every Pareto optimal split is an equilibrium for some budgets, with prices that combine the two agents'
  values: Babaioff, Nisan and Talgam-Cohen (2021). The paper restates it with its short proof (Proposition 3).
- Existence for two additive agents at budgets close to equal but not equal, and for identical preferences at
  all generic budgets: Babaioff, Nisan and Talgam-Cohen (2021).
- Existence at almost all ratios for two agents with three or four goods, even for monotone preferences, and
  failure for monotone preferences with five goods: Babaioff, Nisan and Talgam-Cohen (2019), Segal-Halevi
  (2020). For four goods the computation here adds that the only exceptional ratio is one.
- The numbers of additive orders (14 for four goods, 516 for five, 124,187 for six, up to relabelling):
  Maclagan (1998). The five-good theorem uses the number 516 to know that the list of orders is complete.
- Two earlier examples in which simple value-based prices give no equilibrium although one exists (seven and
  eight goods): Babaioff, Nisan and Talgam-Cohen (2021).
- We did not find an earlier statement of the reduction, of the proved cases of Section 4, of the five-good theorem
  or of the six counterexamples.

## Limits

- The overlap conjecture and the stronger conjecture (an equilibrium at every ratio other than one) are open.
  Nothing is proved for six or more goods beyond the structural cases of Section 4.
- The five-good theorem is computer-assisted. Its certificates are exact rational numbers checked by the
  programs, not by a proof assistant, and the completeness of the list of orders rests on the published count.
- The counts of pairs with no equilibrium at equal budgets, the three numerical refutations, the tests of
  half-shared prices and all but the first three rows of the evidence table are floating-point results. They
  are evidence, not proofs. The random and annealing searches depend on the generators used.
- In one of the 3,000 seven-good markets of the exact cover test the program could not certify one window of
  ratios automatically; `code/check_market7.py` covers that window exactly.

## How to check

Python 3.10 or later with `numpy` and `scipy` (`code/requirements.txt` gives the versions of the second run).
No network access is needed. The `.pkl` files in `code/` are Python pickles written by the programs here
(saved tables and saved markets).

From inside `code/`:

```
bash run_checks.sh
python independent_checks.py 300 exh
python check_market7.py
```

- `run_checks.sh` reruns every exact check of the paper (about fifteen minutes on a busy desktop). It writes to
  `outputs/checks/`; compare with `outputs/first_run/checks/`.
- `independent_checks.py` was written from the definitions, not from the other programs. It checks the two
  lists of orders, all pairs of orders with one to four goods, a random sample of pairs with five goods (the
  first argument is the sample size), the five exact counterexamples and the explicit prices of Sections 2 to 4
  on random markets. Its output is `outputs/second_run/independent_checks.txt`.
- `check_market7.py` is the separate exact check of one seven-good market.

The five-good theorem, from scratch, from inside `code/exh/` (the saved tables make the first three steps
optional):

```
python orders.py 5
python upsets.py 5
python exhaust.py 5 6
python certify.py 5
python sweep_strict.py 5
python switch_keys.py
python switch_solve.py 4
```

`orders.py` enumerates the 516 sorted additive orders, `upsets.py` builds the upper sets, `exhaust.py` solves the
91,050 distinct interval programs (the last argument is the number of processes), `certify.py` certifies each
nonempty interval in exact arithmetic, and `sweep_strict.py` checks, for all pairs of orders, that the certified
intervals leave no ratio other than one uncovered. `sweep.py 5` is the first version of that last step.
`switch_keys.py` and `switch_solve.py` are the shared-price check for five goods.

Which program backs which claim:

| Claim in the paper | Program | Saved output |
|---|---|---|
| Value prices, explicit shares | `general/exact_lemmas.py` | `checks/exact_lemmas.txt` |
| Theorem 12 (neighbours that straddle equal budgets) | `general/caseI_exact.py` | `checks/caseI_exact.txt` |
| Theorem 13 and its mirror | `general/gamma_both_exact.py`, `general/mirror_exact.py` | `checks/gamma_both_exact.txt`, `checks/mirror_exact.txt` |
| Lemma 11 and Theorem 16 (one-good moves) | `general/move_exact.py` | `checks/move_exact.txt` |
| Counting prices (323 of 6,958 moves) | `general/counting_exact.py` | `checks/counting_exact.txt` |
| Theorem 19 (five goods) | `exh/orders.py`, `upsets.py`, `exhaust.py`, `certify.py`, `sweep_strict.py`, `sweep.py` | `second_run/exh_rebuild/`, `second_run/sweep_strict5.txt`, `checks/sweep5.txt` |
| Shared prices for all five-good consecutive pairs | `exh/switch_keys.py`, `exh/switch_solve.py` | `second_run/exh_rebuild/switch_keys5.txt`, `checks/switch_solve5.txt` |
| Counterexample 1 (nine goods) | `general/cert9.py`, `general/overlap9.py` | `checks/cert9.txt`, `checks/overlap9.txt` |
| Counterexample 2 (value price family) | `general/famfail_exact.py` | `checks/famfail_exact.txt` |
| Counterexample 3 (packing lemma) | `general/packfail_exact.py`, `general/packmarket.py` | `checks/packfail_exact.txt`, `second_run/extra/packmarket.txt` |
| Counterexample 4 (moved good free in both) | `general/xfree_refute_exact.py` | `checks/xfree_refute_exact.txt` |
| Counterexample 5 (value or counting prices; 107 failures in the hunt) | `general/dfail_exact.py`, `general/dhunt.py` | `checks/dfail_exact.txt`, `first_run/logs/general/dhunt_*.txt`, `second_run/trace_dhunt.txt` |
| Numerical refutations (item 6) | `general/c1.py`, `general/parity.py`, `general/yform.py` | `second_run/extra/c1_*.txt`, `parity*.txt`, `yform*.txt` |
| Share of interval ends given by packings | `general/packing.py` | `second_run/extra/packing*.txt` |
| Half-shared prices | `general/jointfam.py`, `general/jointfam_hard.py`, `general/ghunt2.py` | `first_run/logs/general/jf_*.txt`, `gh2_*.txt`, `gh3_*.txt`, `second_run/extra/jointfam_hard.txt` |
| Evidence table: exact cover | `general/exactcover.py`, `check_market7.py` | `first_run/logs/general/exactB*.txt`, `second_run/check_market7.txt` |
| Evidence table: exact switching prices | `general/exactswitch.py` | `first_run/logs/general/exsw*.txt` |
| Evidence table: annealing | `general/advwin.py`, `general/squeeze3.py` | `first_run/logs/general/advwin*.txt`, `sq3_*.txt` |
| Evidence table: boundary pairs | `general/overlap_adv.py` | `second_run/extra/overlap_adv*.txt` |
| Touches at share 1/2 | `general/touch.py` | `second_run/extra/touch*.txt` |

`checks/` stands for `outputs/first_run/checks/`; the same files from the second run are in
`outputs/second_run/checks/` and are equal apart from run times. `outputs/second_run/trace_numbers.txt` adds up
the numbers of the saved logs that the text quotes, `numbers_of_second_run.txt` (from `code/make_numbers.py`) gives
the numbers taken from the second run, and `compare_rebuild.txt` (from `code/compare_rebuild.py`) compares the
rebuilt five-good tables with the saved ones. The theorem numbers are those of the PDF. The other
programs in `code/general/` are the searches and trials made along the way; they are kept for the record.

## How this work was carried out

The modeling work in this paper was carried out by the author with the use of Claude (Anthropic) inside his own AI modeling tool,
[Economic Modeling Studio](https://github.com/tatashbar/Economic-Modeling-Studio) ("The Studio"), under the
author's direction and step-by-step guidance. The author chose the problem, directed the work at each stage,
decided which results to pursue and set the standards of verification. Under that direction the AI system was
used to derive and check the proofs, to write the programs, to run the computations and to draft the text. The author has read the statements of the results and followed the overall structure of the proofs, but has not checked every argument line by line. The line-by-line verification was delegated to separate AI-assisted checks of the arguments, with corrections where needed. The
author is responsible for the content and for any errors. The results have not yet been peer reviewed.

Every statement and every proof was derived again in a separate AI-assisted check. All
exact programs were run a second time and reproduce the saved outputs; the five-good tables were rebuilt from
the enumeration of the orders onward and are equal to the saved ones.

The views expressed are those of the author and do not necessarily represent the views of the IMF, its
Executive Board, or IMF management.

## Licence

Paper, saved outputs, saved tables and text: CC BY 4.0. Programs: MIT. See `LICENSE`.

## How to cite

Atashbar, T. (2026). *Competitive equilibrium with unequal budgets for two agents with additive values: proved cases, counterexamples and an overlap conjecture.* Version 1.0, 6 December 2026. https://doi.org/10.5281/zenodo.24884592 (all versions); https://github.com/tatashbar/competitive-equilibrium-two-agents-unequal-budgets.

> This repository is part of the **experiments** I run in [my AI Studio](https://github.com/tatashbar/Economic-Modeling-Studio) using different AI models. I choose each problem, propose an approach, and guide the work step by step. I follow the main reasoning and decide whether to accept it, reject it, or suggest an alternative. I generally review the text and code at a high level, looking more closely when needed. So if you ask me about a specific detail later, I'll probably need to revisit it to refresh my memory. Any errors are mine. The results have not yet been peer reviewed.
