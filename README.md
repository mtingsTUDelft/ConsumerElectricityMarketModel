# ADMM Electricity Market (EOM & EOM+AO)

**Author:** Milena Tings — PhD Researcher at TU Delft ([m.c.tings@tudelft.nl](mailto:m.c.tings@tudelft.nl))

*Multi-agent electricity market equilibrium with endogenous capacity, risk aversion (CVaR), and optional ancillary options (AO). Solved via **ADMM** (Alternating Direction Method of Multipliers).*

This project implements a **distributed equilibrium** for an **energy-only market (EOM)** and an **EOM with ancillary options (EOM+AO)**. Generators and consumers each solve their own optimisation; market clearing is achieved by iteratively updating prices and penalty terms so that supply and demand balance.

- **Agents**: Generators (e.g. baseload, mid-merit, peak, wind, solar) and consumers with elastic demand.
- **Markets**: Electricity (EOM); optionally CfD, Pool, and/or AO (options) from config.
- **Run modes**: **Beta sensitivity** (all market setups × risk-aversion levels β) or a **single run** from scenario/sensitivity overview files.
- **Scenarios**: 9 (one per time series) or 27 (9 × 3 fuel scenarios), built from clustered representative days.

For **mathematical formulation**, algorithm details, and file reference, see `DOCUMENTATION.md`.

---

## Table of Contents

- [Overview](#overview)
- [Features](#features)
- [Prerequisites](#prerequisites)
- [Installation](#installation)
- [Quick Start](#quick-start)
- [Project Structure](#project-structure)
- [Configuration](#configuration)
- [Running the Model](#running-the-model)
- [Output Files](#output-files)
- [Visualisation & Analysis](#visualisation--analysis)
- [Troubleshooting](#troubleshooting)
- [References](#references)
- [License](#license)

---

## Overview

The model simulates an electricity market where **generators** (different technologies) and **consumers** (elastic demand) are coordinated through ADMM. You can run:

1. **EOM only** — pure energy-only market.
2. **EOM+AO** — energy market plus **ancillary options** (e.g. strike-based options); consumer welfare then includes premium and payoff terms.

**Risk aversion** is controlled by the parameter **β** (e.g. 1.0, 0.8, …, 0.2). Lower β means more weight on tail risk (CVaR). The code supports:

- **Beta sensitivity**: Run all combinations of (market setup, β); results are written under `Results/<9scen|27scen>/<setup_folder>/`.
- **Single run**: One (scenario, sensitivity) from `overview_scenarios.csv` and `overview_sensitivity.csv`.

**Scenario set**: Either **9 scenarios** (one per clustered time series, fuel from folder name) or **27 scenarios** (9 time series × 3 fuel scenarios). The choice is set by `CROSS_TIMESERIES_WITH_FUEL` in `MAIN.jl`.

---

## Features

- **Electricity market (EOM)**: Single energy market cleared via ADMM; optional **CfD**, **Pool**, and **AO** from config.
- **Generator types**: e.g. Baseload, MidMerit, Peak, WindOnshore, SolarCommercial (configurable).
- **Consumers**: Elastic demand (quadratic utility / inverse demand).
- **Endogenous capacity**: Generators have capacity/investment decisions; results include installed capacity per type.
- **Risk aversion (CVaR)**: Optional per-agent CVaR at confidence level β; β sensitivity over [1.0, 0.8, 0.6, 0.4, 0.2].
- **Representative days**: Temporal reduction via clustered representative days (weights and profiles per scenario folder).
- **Adaptive penalty (ρ)**: Market-specific ADMM penalty updates for convergence.
- **Postprocessing (Gadfly)**: Stacked capacity, consumer welfare, CVaR and CVaR-difference plots, price duration curves; SVG/PNG output.

---

## Prerequisites

### Julia

- **Julia 1.9+** (tested with 1.10). Download from [julialang.org](https://julialang.org/downloads/).
- Add Julia to your PATH so that `julia` is available from the command line.

### Gurobi

- **Gurobi** with a valid license (version must match the installed library, e.g. 12.x or 13.x). Academic licenses: [gurobi.com/academia](https://www.gurobi.com/academia/academic-program-and-licenses/).
- Set `GUROBI_HOME` if needed and run `grbgetkey` to activate the license.

### Operating system

- Tested on **Windows 10/11**; should work on macOS and Linux with the same structure.

---

## Installation

### 1. Clone or download the project

```bash
git clone <repository-url>
cd copy-admm-market
```

(or unpack the project into a folder such as `copy-admm-market/`).

### 2. Install Julia dependencies

From the **project root** (directory containing `MAIN.jl` and `Project.toml`):

```bash
julia --project=. -e "using Pkg; Pkg.instantiate()"
```

This installs the versions in `Project.toml` / `Manifest.toml`, including JuMP, Gurobi.jl, DataFrames, CSV, YAML, Gadfly, etc.

### 3. Verify Gurobi

```bash
julia --project=. -e "using Gurobi; Gurobi.Env(); println(\"Gurobi OK\")"
```

If you see a version/license error (e.g. license for 12.0 but library 13.0), either install Gurobi 12.x or obtain a license for your installed version.

### 4. Input data

- **Config**: `Input/config.yaml` or `Input/config_10consumers.yaml` (used when `USE_CLUSTERED_REPR_DAYS = true`).
- **Clustered representative days**: `Input/clusteredrepresentativedays/` with one subfolder per time series (e.g. `2020_S1`, `2021_S2`, …). Each folder should contain:
  - `decision_variables_short.csv` (e.g. `periods`, `weights`)
  - `resulting_profiles.csv` (hourly profiles: Load, Wind_Onshore, Solar_*, etc.)
- **Single-run mode**: `overview_scenarios.csv` and `overview_sensitivity.csv` in the project root (see Running the Model).

---

## Quick Start

1. **Instantiate and check Gurobi**

   ```bash
   julia --project=. -e "using Pkg; Pkg.instantiate()"
   julia --project=. -e "using Gurobi; Gurobi.Env(); println(\"Gurobi OK\")"
   ```

2. **Run beta sensitivity** (default in `MAIN.jl`: all setups × all β)

   ```bash
   julia --project=. MAIN.jl
   ```

   With `RUN_BETA_SENSITIVITY = true`, this runs all market setups in `market_setups` (e.g. EOM only, EOM+AO) for each β in `beta_values`, and writes to `Results/9scen/` or `Results/27scen/` (depending on `CROSS_TIMESERIES_WITH_FUEL`).

3. **Run postprocessing** (plots)

   ```bash
   julia --project=. postprocess_results.jl
   ```

   Enable the plots you want in `run_all()` inside `postprocess_results.jl`. Outputs (e.g. SVG/PNG) go to the paths defined in that script (e.g. under `Results/` or a chosen figure folder).

---

## Project Structure

```
copy-admm-market/
├── MAIN.jl                    # Entry point: beta sensitivity or single run
├── postprocess_results.jl     # Gadfly plots: capacity, welfare, CVaR, price duration
├── Project.toml               # Julia dependencies
├── Manifest.toml              # Locked package versions
├── DOCUMENTATION.md           # Technical documentation
├── README.md                  # This file
│
├── Input/
│   ├── config.yaml            # Config (3 consumers)
│   ├── config_10consumers.yaml # Config (10 consumers, used with clustered repr days)
│   ├── fuelprices.csv
│   ├── clusteredrepresentativedays/
│   │   ├── 2020_S1/           # One folder per time series
│   │   │   ├── decision_variables_short.csv
│   │   │   └── resulting_profiles.csv
│   │   ├── 2020_S2/
│   │   └── ...
│   └── ...
│
├── Source/
│   ├── define_common_parameters.jl
│   ├── define_EOM_parameters.jl
│   ├── define_consumer_parameters.jl
│   ├── define_generator_parameters.jl
│   ├── build_consumer_agent.jl
│   ├── build_generator_agent.jl
│   ├── define_results.jl
│   ├── ADMM.jl                # Main ADMM loop (EOM, CfD, Pool, AO variants)
│   ├── ADMM_subroutine.jl
│   ├── solve_consumer_agent.jl
│   ├── solve_generator_agent.jl
│   ├── update_rho.jl
│   ├── save_results.jl
│   ├── calculate_avg_EOM_price.jl
│   ├── optimal_social_planner.jl      # Optional centralised benchmark (not working yet)
│   └── define_social_planner_parameters.jl
│
└── Results/                   # Created by MAIN.jl
    ├── 9scen/                 # or 27scen
    │   ├── EOM_only/          # Scenario_*_EOMresults_*, Scenario_*_Capacities_*
    │   └── AO_strike_0_1/     # EOM+AO results + Scenario_*_AO_*
    └── ...

```

---

## Configuration

### MAIN.jl flags (top of file)

| Flag | Effect |
|------|--------|
| `USE_CLUSTERED_REPR_DAYS` | If `true`, load from `Input/clusteredrepresentativedays/` and use `config_10consumers.yaml`. |
| `CROSS_TIMESERIES_WITH_FUEL` | `false` → 9 scenarios; `true` → 27 scenarios (9 × 3 fuel). |
| `RUN_BETA_SENSITIVITY` | `true` → run all (setup, β); `false` → single run from overview CSVs. |

### Market setups

In `MAIN.jl`, `market_setups` is a list of tuples `(setup_name, CfD, Pool, AO)`, e.g.:

- `("EOM_only", false, false, false)` — energy-only.
- `("AO", false, false, true)` — EOM + ancillary options (strike from config `General.λ_AO`).

Results for AO are written under `Results/<9scen|27scen>/AO_strike_<value>/`.

### Config YAML (Input/)

- **General**: `nReprDays`, `nTimesteps`, `beta`, `risk`, `CfD_market_active`, `Pool_market_active`, `AO_market_active`, `λ_AO` (strike for AO), etc.
- **Consumers / Generators**: Per-agent parameters (demand, costs, capacities, CfD/AO participation).

---

## Running the Model

### Beta sensitivity (default)

Set `RUN_BETA_SENSITIVITY = true` in `MAIN.jl`. Then:

```bash
julia --project=. MAIN.jl
```

- Builds scenario set once (9 or 27 from `CROSS_TIMESERIES_WITH_FUEL`).
- For each market setup in `market_setups`, runs each β in `beta_values` and saves under `Results/<scenario_label>/<setup_folder>/`.

### Single run (one scenario, one sensitivity)

Set `RUN_BETA_SENSITIVITY = false`. Ensure `overview_scenarios.csv` and `overview_sensitivity.csv` exist and point to the desired scenario and sensitivity. Then run the same command; the script will load that single scenario/sensitivity and write results accordingly (e.g. under `Results/`).

### Optional: social planner

A separate script `Optimal_social_planner_MAIN.jl` (and `Source/optimal_social_planner.jl`) can be used as a centralised benchmark; run it independently if needed.

---

## Output Files

Written by `save_results.jl` into `Results/<9scen|27scen>/<setup_folder>/` (e.g. `EOM_only`, `AO_strike_0_1`).

| Pattern / File | Description |
|----------------|-------------|
| `Scenario_<n>_EOMresults_<sens>_<setup>.csv` | EOM results (prices, quantities, etc.) per scenario and sensitivity. |
| `Scenario_<n>_Capacities_<sens>_<setup>.csv` | Installed capacity by generator type. |
| `Scenario_<n>_AO_<sens>.csv` | AO-related data (premium, D_AO, etc.) when AO is active. |
| `Scenario_<n>_avg_lambda_<sens>.csv` | Average EOM price per scenario/sensitivity. |
| `ADMM_iteration_diagnostics_*.csv` | Iteration diagnostics (timestamped). |

Exact filenames depend on `sens_str` (e.g. `beta1_0`, `beta0_2`) and setup suffix (e.g. `EOMonly_withrisk`, `EOM_AO_withrisk`).

---

## Visualisation & Analysis

**Script**: `postprocess_results.jl` (Gadfly).

Run from the project root (or set `COPY_ADMM_HOME` to the project root):

```bash
julia --project=. postprocess_results.jl
```

Configure the results base (e.g. `RESULTS_BASE_SUBDIR = "9scen"`), setup folders (`SETUPS_CAPACITY`, `SETUPS_EOM_SUFFIX`), and beta values to match your `MAIN.jl` runs. Then enable the plots you want in `run_all()`:

1. **Stacked capacity** — Installed capacity (MW) by generator type vs β; EOM and EOM+AO.
2. **Consumer welfare** — Welfare per scenario; points by β and setup (EOM / EOM+AO); includes AO premium and payoff when applicable.
3. **CVaR** — Bar chart of CVaR of consumer welfare by β and setup.
4. **CVaR difference** — Difference from EOM at β = 1.0.
5. **Price duration curves** — Price (€/MWh) vs hours, sorted high to low; one figure per β, two lines (EOM, EOM+AO).
6. **Load duration curves** — Optional load duration per β.

Output format (e.g. SVG, PNG) and paths are set in each plot function. Plots use a white background theme for readability.

---

## Troubleshooting

### Gurobi version / license (e.g. Error 10009)

- The **license** must match the **installed Gurobi version** (e.g. 12.x license for 12.x library). If you upgraded Gurobi to 13.x, obtain a 13.x license or install Gurobi 12.x and point `GUROBI_HOME` to it.

### `home_dir not defined`

- `MAIN.jl` sets `home_dir = @__DIR__` at the top. Ensure you run `MAIN.jl` from the project root (or that the script is unchanged so that `@__DIR__` is the folder containing `MAIN.jl`).

### No EOM results / postprocess fails

- Check that `RESULTS_DIR` in `postprocess_results.jl` points to your `Results/` folder (or set `COPY_ADMM_HOME`).
- Ensure CSV names and column names match what `postprocess_results.jl` expects (e.g. `weights` in decision_variables_short; semicolon vs comma delimiter). The script uses `safe_csv_read` and `fix_csv_columns!` for robustness.

### ADMM does not converge

- Increase `max_iter` in config; relax tolerance if defined in the ADMM block. Check `ADMM_iteration_diagnostics_*.csv` for residual evolution.

---

## References

- Boyd, S., Parikh, N., Chu, E., Peleato, B., & Eckstein, J. (2011). *Distributed Optimization and Statistical Learning via the Alternating Direction Method of Multipliers*. Foundations and Trends in Machine Learning, 3(1), 1–122.
- Dunning, I., Huchette, J., & Lubin, M. (2017). *JuMP: A Modeling Language for Mathematical Optimization*. SIAM Review, 59(2), 295–320.

---

## License

This project is developed for academic research at TU Delft. Contact the author for licensing and collaboration inquiries.
