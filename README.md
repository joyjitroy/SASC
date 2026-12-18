# Selective Adversarial Self-Critique (SASC)

**Act, Critique, or Defer Decisions for Enterprise AI Agents**

SASC is a controller for enterprise AI agents that draft decisions for human reviewers. Before any critic runs, it decides which drafts to challenge once. After the revisions return, it decides which cases to withhold for full manual review, and sends the rest to a reviewer. Both choices respect fixed limits on critique and manual review. A person makes every final decision.

This repository holds the code, settings, model outputs, figures, and tables behind the paper. Every number in the paper can be reproduced on a CPU from the stored outputs in a few seconds.

![SASC architecture](figures/F1_Architecture.png)

---

## Key results

Six routing policies were compared on the same stored drafts, critiques, and revisions. All policies except Never-Critique refer 20% of cases for full manual review.

**Error among sent recommendations (%), with 95% confidence intervals**

| Policy | Critiqued | Health appeals (1,500 cases) | Housing law (750 cases) |
|---|---|---|---|
| Never-Critique | 0% | 32.1 [29.8, 34.5] | 19.9 [14.3, 25.5] |
| Always-Critique | 100% | 30.1 [27.5, 32.8] | **9.5** [6.5, 13.0] |
| Uncertainty-Gated | 30% | 30.6 [28.0, 33.2] | 14.0 [9.7, 18.8] |
| Benefit-Gated | 30% | 29.8 [27.2, 32.5] | 13.2 [8.9, 17.9] |
| Act-or-Defer | 0% | 30.3 [27.8, 33.0] | 15.5 [10.0, 21.6] |
| **SASC** | 30% | **28.7** [26.1, 31.3] | 11.3 [7.4, 15.5] |

**SASC minus each policy (points)**

| Comparison | Health appeals | Housing law |
|---|---|---|
| vs Always-Critique | −1.42 [−2.95, +0.14] | +1.83 [−0.93, +4.50] |
| vs Uncertainty-Gated | −1.92 [−3.47, −0.46] | −2.67 [−5.20, −0.46] |
| vs Act-or-Defer | −1.67 [−3.04, −0.32] | −4.17 [−7.23, −1.33] |
| vs Benefit-Gated | −1.08 [−2.20, +0.00] | −1.83 [−4.03, +0.04] |

* In health appeals, SASC is non-inferior to Always-Critique within the two-point margin set before testing, with 70% fewer critic calls.
* In housing law, Always-Critique still has the lowest error.
* Critique fixed 138 wrong drafts and broke 161 correct ones in health appeals. In housing law it fixed 74 and broke 36.
* A feasibility check on 65 commercial underwriting applications ran the same controller design in a third domain.

---

## Repository layout

```
sasc/
├── src/                     code that produced the results
│   ├── sasc_run.py          GPU run: drafts, critiques, revisions (main test)
│   ├── sasc_eval.py         policies, routing, and scoring (CPU)
│   ├── stage2_pilot.py      model loading, prompts, and scoring helpers
│   ├── sasc_snorkel.py      GPU run for the underwriting check
│   ├── snk_eval.py          scoring for the underwriting check (CPU)
│   └── development/         earlier runs on training cases (pilot, critic trials, training run)
├── scripts/                 analysis behind each table and figure (CPU)
├── config/                  limits, fitted thresholds, model versions
├── data/                    dataset sources, the housing split, underwriting cases
├── results/                 stored model outputs from every stage
├── figures/                 all eight figures, Draw.io sources, plotting code
└── tables/                  LaTeX source of the paper tables
```

---

## Reproduce the paper on a CPU

No GPU and no datasets are needed. The stored outputs in `results/` are enough.

```bash
pip install -r requirements.txt
cd scripts
python reproduce.py      # Tables V and VI
python ci.py             # confidence intervals for every comparison
python sweep.py          # Figs. 6 and 7, critique and referral limits
python diag.py           # Table VIII, ablation study
python order.py          # Fig. 8, 1,000 random batch orders (several minutes)
python fail.py           # Table IX, failure analysis
cd ..
python src/snk_eval.py results/underwriting data/underwriting/snorkel_answers.json   # underwriting check
```

`scripts/common.py` refits each domain's policy from the stored training outputs and stops if the fitted thresholds or referral cost differ from `config/policy.json`.

To redraw a figure, run its script in `figures/code/`. Figures 1 to 3 were drawn in Draw.io, and their source files are in `figures/`.

---

## Run the models (GPU)

The model runs need one GPU with about 80 GB of memory. The paper used an NVIDIA RTX PRO 6000 (96 GB).

| Role | Model | Revision |
|---|---|---|
| Drafting and revision | Qwen/Qwen2.5-7B-Instruct | `a09a35458c702b33eeacc393d103063234e8bc28` |
| Critic | Qwen/Qwen2.5-32B-Instruct | `5ede1c97bbab6ce5cda5812749b4c0bdf79b18dd` |

Text is generated with greedy decoding. The critic is limited to 500 tokens.

**Main test**

1. Prepare the data files listed in [`data/README.md`](data/README.md).
2. Put them in one folder with every file from `src/` and `config/locked_thresholds.json`.
3. Rehearse on training cases: `python sasc_run.py dev big`
4. Run the test once: `python sasc_run.py final big --approve-final`

The script checks every input file before it starts, records each case exactly once, and resumes after an interruption.

**Underwriting check**

Put `sasc_run.py`, `stage2_pilot.py`, `sasc_eval.py`, `sasc_snorkel.py`, and `data/underwriting/snorkel_cases.json` in one folder, then run `python sasc_snorkel.py`. No answers are needed on the GPU machine.

---

## Results folder

| Folder | Stage | Cases |
|---|---|---|
| `results/pilot/` | First pilot on training cases | 500 health, 300 housing, 10 underwriting |
| `results/training/` | Training run used to fit every threshold, estimator, and referral cost | 250 health, 300 housing |
| `results/rehearsal/` | Rehearsal of the final pipeline on training cases | 80 |
| `results/final_test/` | Main test, run once | 1,500 health, 750 housing |
| `results/underwriting/` | Underwriting feasibility check | 65 companies, both possible drafts |

Each run folder holds `records.json` (drafts, critiques, revisions, and scores), `answers.json` (kept separate and joined only after routing), `timing.json`, and `manifest.json`. Correct answers never enter a prompt.

---

## Method in brief

For each draft, the drafting model scores both answer orders. Three signals come from those scores: the distance from the decision threshold, the score itself, and the disagreement between the two orders. Regularized logistic regression maps these to the risk of error, the chance that critique fixes the draft, and the chance that it breaks the draft. Ridge regression estimates the value of withholding a revision that remains risky.

Routing then runs in batches of 50:

1. Up to 30% of drafts are critiqued, chosen by expected benefit. Slots stay empty when critique is not expected to help.
2. The critic checks each selected draft in four steps: rule, facts, application, check.
3. The drafting model scores the case again with the critic's notes.
4. The riskiest 20% of cases are referred for full manual review without the draft.
5. All remaining cases go to the reviewer.

All settings were fitted on training cases and fixed before the test cases were scored.

---

## Data and licenses

| Domain | Source | License |
|---|---|---|
| Health insurance appeals | [Persius/imr-appeals](https://huggingface.co/datasets/Persius/imr-appeals) | CC BY-SA 4.0 |
| Housing law | [gydou/DeonticBench](https://huggingface.co/datasets/gydou/DeonticBench), housing config | CC BY 4.0 |
| Commercial underwriting | [snorkelai/Multi-Turn-Insurance-Underwriting](https://huggingface.co/datasets/snorkelai/Multi-Turn-Insurance-Underwriting) | Apache 2.0 |

The datasets are not copied here. The stored model outputs quote case text, so they remain under the license of the dataset they came from. Outputs derived from the health appeals data are shared under CC BY-SA 4.0.

The code is released under the MIT License. See [`LICENSE`](LICENSE).

---

## Citation

The paper is under review. Please cite it as:

```
J. Roy, "Selective Adversarial Self-Critique (SASC): Act, Critique, or Defer Decisions for Enterprise AI Agents," 2026, under review.
```

This work builds on:

```
J. Roy and S. K. Singh, "Agentic AI for Commercial Insurance Underwriting with Adversarial Self-Critique," in Proc. 2026 Int. Conf. Modern Computing, Networking and Applications (MCNA), IEEE, 2026, pp. 144–153. doi: 10.1109/MCNA69896.2026.11574363
```
