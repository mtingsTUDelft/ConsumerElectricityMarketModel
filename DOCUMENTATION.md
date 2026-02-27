# ADMM Electricity Market — Technical Documentation

## Table of Contents

0. [Notation and Units](#0-notation-and-units)
1. [Overview](#1-overview)
2. [Markets and Setups](#2-markets-and-setups)
3. [Agents](#3-agents)
4. [Mathematical Formulation](#4-mathematical-formulation)
5. [ADMM Algorithm](#5-admm-algorithm)
6. [Data and Indexing](#6-data-and-indexing)
7. [Configuration Reference](#7-configuration-reference)
8. [Project Structure](#8-project-structure)
9. [File Reference](#9-file-reference)
10. [Output Files](#10-output-files)
11. [Code Conventions](#11-code-conventions)

---

## 0. Notation and Units

### 0.1 Indices and Sets

- **Agents**: generators (e.g. Baseload, MidMerit, Peak, WindOnshore, SolarCommercial) and consumers.
- **Markets**: Electricity (EOM); optionally CfD, Pool, AO (ancillary options).
- $h \in \mathcal{H}$: hours within a representative day (`nTimesteps`, typically 24).
- $d \in \mathcal{D}$: representative days (`nReprDays`).
- $s \in \mathcal{S}$ or $y \in \mathcal{Y}$: scenarios (e.g. 9 or 27), built from time series × fuel.

In the code: `JH`, `JD`, and scenario index (e.g. `JY` or scenario key in `scenarios`).

### 0.2 Weights and Probabilities

- $W_{d,s}$: weight of representative day $d$ in scenario $s$ (from `decision_variables_short.csv`, column `weights`).
- Used to scale objectives to a full-year equivalent and to form scenario probabilities for CVaR.

### 0.3 Prices and Quantities

- $\lambda_{\text{EOM}}(h,d,s)$: electricity price (€/MWh) at $(h,d,s)$.
- Net positions: positive = supply, negative = demand. Market imbalance = sum of net positions; at equilibrium ≈ 0.
- **AO**: strike price $\lambda_{\text{AO}}$ (e.g. million €/GWh in config); premium and payoff terms enter consumer welfare in EOM+AO.

### 0.4 Units

- Electricity: MWh; prices: €/MWh (or consistent units as in config).
- VOLL and consumer utility parameters in config must match the units used in result CSVs for correct welfare in postprocessing.

### 0.5 Risk (CVaR)

- $\beta \in (0,1]$: confidence level (e.g. 1.0, 0.8, …, 0.2). Lower β emphasises tail risk.
- CVaR is computed over scenarios; scenario probabilities come from the weight matrix (e.g. from representative-day weights per scenario).

---

## 1. Overview

This project implements a **multi-agent electricity market equilibrium** coordinated via **ADMM**. Each agent (generator or consumer) has its own JuMP model; the **energy-only market (EOM)** is cleared by iteratively updating prices and penalty terms. Optional extensions:

- **CfD** (Contracts for Difference)
- **Pool**
- **AO** (Ancillary options): consumers can hold options; welfare includes premium and payoff.

**Entry point**: `MAIN.jl`.

- **Beta sensitivity** (`RUN_BETA_SENSITIVITY = true`): for each market setup (e.g. EOM only, EOM+AO), run all β values; results under `Results/<9scen|27scen>/<setup_folder>/`.
- **Single run** (`RUN_BETA_SENSITIVITY = false`): one scenario and sensitivity from `overview_scenarios.csv` and `overview_sensitivity.csv`.

**Scenario set**: Either **9 scenarios** (one per clustered time series) or **27** (9 × 3 fuel scenarios), controlled by `CROSS_TIMESERIES_WITH_FUEL`. Time series and weights are loaded from `Input/clusteredrepresentativedays/`.

An optional **social planner** (`Optimal_social_planner_MAIN.jl`, `Source/optimal_social_planner.jl`) provides a centralised benchmark; it is run separately.

---

## 2. Markets and Setups

### 2.1 Electricity Market (EOM)

- Single energy market: supply = demand in each (h, d, scenario).
- Prices $\lambda_{\text{EOM}}$ are updated by ADMM from the market imbalance.
- All generators and consumers participate in the EOM.

### 2.2 Optional Markets (from config)

| Option | Config flag | Description |
|--------|-------------|-------------|
| **CfD** | `CfD_market_active` | Contracts for Difference market; selected generators and consumers participate. |
| **Pool** | `Pool_market_active` | Pool market; selected agents participate. |
| **AO** | `AO_market_active` | Ancillary options; strike $\lambda_{\text{AO}}$ in config. Consumer welfare in EOM+AO includes premium and payoff (see `solve_consumer_agent.jl` and postprocessing). |

### 2.3 Result Folders

- **EOM only**: `Results/<9scen|27scen>/EOM_only/`.
- **EOM+AO**: `Results/<9scen|27scen>/AO_strike_<value>/` (value from `General.λ_AO`).

---

## 3. Agents

### 3.1 Generators

Defined in config under `Generators`; types (e.g. Baseload, MidMerit, Peak, WindOnshore, SolarCommercial) and parameters (capacity, costs, availability, CfD/AO participation) are read in `define_generator_parameters.jl` and used in `build_generator_agent.jl`. Generators can have:

- **Endogenous capacity** (investment decisions).
- **Optional CVaR** in the objective when `risk = YES` and β < 1.

### 3.2 Consumers

Defined in config under `Consumers`. Elastic demand with quadratic utility; parameters (e.g. VOLL, demand curvature) in `define_consumer_parameters.jl`, build in `build_consumer_agent.jl`. In **EOM+AO**, the consumer objective includes **premium** (cost of options) and **payoff** (e.g. max(price − strike, 0) × quantity); these are saved in `Scenario_*_AO_*.csv` and used in postprocessing for consumer welfare.

---

## 4. Mathematical Formulation

### 4.1 Agent Objectives (ADMM)

Each agent minimises an augmented Lagrangian that includes:

1. **Economic part**: cost minus revenue (and, for consumers, minus utility). For consumers in EOM+AO, this includes premium and payoff terms for options.
2. **Optional CVaR term**: when risk is active, a CVaR term on (e.g.) profit/loss over scenarios at confidence level β.
3. **ADMM penalty**: $\frac{\rho}{2} \sum_{h,d,s} W_{d,s} \, (g - \bar{g})^2$, where $g$ is the agent’s net position and $\bar{g}$ the consensus target.

At convergence, primal and dual residuals are below tolerance, so net positions clear the market and the solution corresponds to a risk-adjusted equilibrium.

### 4.2 Consumer Welfare (for postprocessing)

- **EOM**: Welfare = utility minus EOM cost (price × demand). Utility and prices are taken from result CSVs; units must be consistent (e.g. VOLL in same units as prices).
- **EOM+AO**: Add AO contribution: (payoff − premium) per scenario, using `Scenario_*_AO_*.csv` (payoff and premium columns; sign of D_AO as in the model).

### 4.3 CVaR (postprocessing)

CVaR of consumer welfare at level β: scenarios are sorted by welfare; VaR_β is the β-quantile (worst tail); CVaR is the average welfare in the tail (e.g. $(1/\beta) \sum_{s \in S^*} P_s \, \pi_s$ over scenarios $s$ in the tail $S^*$). Implemented in `postprocess_results.jl` for bar charts and CVaR-difference plots.

---

## 5. ADMM Algorithm

### 5.1 Iteration Structure

1. **Per-agent step** (`ADMM_subroutine.jl`): given current prices λ and penalty ρ, update consensus target; rebuild objective (including CVaR terms with current λ if applicable); solve agent’s problem; record quantities.
2. **Imbalances**: For the EOM, sum net positions over all agents (and subtract demand if modelled separately).
3. **Residuals**: Primal = ‖imbalance‖₂; dual = norm of change in consensus deviation (scaled by ρ).
4. **Price update**: λ ← λ − η ρ × imbalance (or equivalent), with optional step size η.
5. **ρ update** (`update_rho.jl`): adaptive rule per market (increase ρ when primal is large, decrease when dual is large, possibly freeze ρ near convergence).
6. **Convergence**: Stop when primal and dual residuals are below tolerance for the EOM (and any other active markets).

### 5.2 Consensus (sharing form)

Consensus target for each agent is updated so that the sum of deviations from the target equals the imbalance; the exact formula is in `ADMM_subroutine.jl` (sharing ADMM with one market copy).

### 5.3 Sign Convention

- **Supplier**: net position > 0.
- **Consumer**: net position < 0 (demand).
- **Imbalance** = sum of net positions. Excess supply → positive imbalance → price decrease; excess demand → negative → price increase.

---

## 6. Data and Indexing

### 6.1 Temporal and Scenario Dimensions

- **Hours**: 1 to `nTimesteps` (e.g. 24).
- **Representative days**: 1 to `nReprDays` (from clustered-representative-days data).
- **Scenarios**: 9 (one per time-series folder) or 27 (9 × 3 fuel). Each scenario has a weight vector over representative days (`weights` in `decision_variables_short.csv`).

### 6.2 Arrays

Prices, quantities, and imbalances are stored over (hour, representative day, scenario). Result CSVs are written per scenario and sensitivity (e.g. `Scenario_1_EOMresults_beta1_0_EOMonly_withrisk.csv`).

### 6.3 Clustered Representative Days

Under `Input/clusteredrepresentativedays/<folder>/`:

- `decision_variables_short.csv`: columns include `periods`, `weights` (and optionally others). Used for representative-day weights and, in some setups, for scenario probabilities.
- `resulting_profiles.csv`: hourly profiles (e.g. Load, Wind_Onshore, Solar_*) used to build the time series for that scenario folder.

---

## 7. Configuration Reference

### 7.1 MAIN.jl

| Variable | Meaning |
|----------|--------|
| `USE_CLUSTERED_REPR_DAYS` | If true, load from `Input/clusteredrepresentativedays/` and use `config_10consumers.yaml`. |
| `CROSS_TIMESERIES_WITH_FUEL` | false → 9 scenarios; true → 27 scenarios. |
| `RUN_BETA_SENSITIVITY` | true → all (setup, β); false → single run from overview CSVs. |
| `market_setups` | List of (name, CfD, Pool, AO). |
| `beta_values` | e.g. [1.0, 0.8, 0.6, 0.4, 0.2]. |

### 7.2 Input YAML (e.g. config_10consumers.yaml)

**General**: `nReprDays`, `nTimesteps`, `beta`, `risk`, `CfD_market_active`, `Pool_market_active`, `AO_market_active`, `λ_AO`, etc.

**Consumers**: Per-consumer parameters (demand, VOLL, utility parameters, AO participation if applicable).

**Generators**: Per-generator parameters (type, capacity, costs, availability, CfD/AO participation).

**ADMM**: `rho_initial`, `max_iter`, tolerances (if defined).

---

## 8. Project Structure

```
copy-admm-market/
├── MAIN.jl
├── postprocess_results.jl
├── Project.toml
├── Manifest.toml
├── DOCUMENTATION.md
├── README.md
├── overview_scenarios.csv
├── overview_sensitivity.csv
├── Input/
│   ├── config.yaml
│   ├── config_10consumers.yaml
│   ├── fuelprices.csv
│   └── clusteredrepresentativedays/
│       └── <year>_<S1|S2|S3>/
│           ├── decision_variables_short.csv
│           └── resulting_profiles.csv
├── Source/
│   ├── define_common_parameters.jl
│   ├── define_EOM_parameters.jl
│   ├── define_consumer_parameters.jl
│   ├── define_generator_parameters.jl
│   ├── build_consumer_agent.jl
│   ├── build_generator_agent.jl
│   ├── define_results.jl
│   ├── ADMM.jl
│   ├── ADMM_subroutine.jl
│   ├── solve_consumer_agent.jl
│   ├── solve_generator_agent.jl
│   ├── update_rho.jl
│   ├── save_results.jl
│   ├── calculate_avg_EOM_price.jl
│   ├── optimal_social_planner.jl
│   └── define_social_planner_parameters.jl
├── Results/
│   ├── 9scen/   (or 27scen)
│   │   ├── EOM_only/
│   │   └── AO_strike_0_1/
│   └── ...
└── Optimal_social_planner_MAIN.jl   (optional)
```

---

## 9. File Reference

### 9.1 Runners

| File | Purpose |
|------|---------|
| `MAIN.jl` | Entry point. Sets `home_dir`, loads config and scenario data, then either (a) beta sensitivity: for each (setup, β) calls `_run_one_beta!`, or (b) single run: builds models once and runs ADMM, then saves. |
| `postprocess_results.jl` | Reads result CSVs, computes welfare and CVaR, produces Gadfly plots (capacity, welfare, CVaR, price duration, etc.). |
| `Optimal_social_planner_MAIN.jl` | Optional: runs the centralised social planner. |

### 9.2 Parameter and Model Building

| File | Role |
|------|------|
| `define_common_parameters.jl` | Sets, weights, market flags, ADMM placeholders (λ, ρ, ḡ) on each agent model. |
| `define_EOM_parameters.jl` | EOM market parameters and dimensions. |
| `define_consumer_parameters.jl` | Consumer parameters (demand, utility, VOLL). |
| `define_generator_parameters.jl` | Generator parameters (capacity, costs, availability). |
| `build_consumer_agent.jl` | Builds consumer JuMP model (EOM ± CfD/Pool/AO, risk/CVaR). |
| `build_generator_agent.jl` | Builds generator JuMP model (EOM, CfD, Pool, AO variants, risk/CVaR). |

### 9.3 ADMM and Solve

| File | Role |
|------|------|
| `ADMM.jl` | Main loop: call ADMM_subroutine for each agent, compute imbalances and residuals, update λ and ρ, check convergence. Dispatches to ADMM_EOM!, ADMM_AO!, ADMM_CfD!, etc. |
| `ADMM_subroutine.jl` | Per-agent step: update consensus and parameters on model, call solve_consumer_agent! or solve_generator_agent!, record quantities. |
| `solve_consumer_agent.jl` | Rebuild objective with current λ (and AO premium/payoff if AO); for CVaR, recompute loss and re-add CVaR constraints; optimize!. |
| `solve_generator_agent.jl` | Rebuild objective with current λ, ρ, ḡ; for CVaR agents, recompute loss and CVaR constraints; optimize!. |
| `update_rho.jl` | Adaptive ρ update per market (Boyd-style with history and freeze). |

### 9.4 Results and Postprocessing

| File | Role |
|------|------|
| `save_results.jl` | Writes EOM result CSVs, capacity CSVs, AO CSVs (when AO active), and diagnostics. |
| `calculate_avg_EOM_price.jl` | Computes average EOM price (e.g. for avg_lambda CSVs). |
| `postprocess_results.jl` | Load helpers (`safe_csv_read`, `fix_csv_columns!`, `_find_column`), weight loading, welfare and CVaR computation, Gadfly plot functions (stacked capacity, consumer welfare, CVaR, CVaR diff, price duration). |

---

## 10. Output Files

### 10.1 Written by save_results.jl

- **EOM results**: `Scenario_<n>_EOMresults_<sens>_<setup>.csv` — prices, quantities, and related columns per (scenario, sensitivity, setup).
- **Capacities**: `Scenario_<n>_Capacities_<sens>_<setup>.csv` — installed capacity by generator type.
- **AO**: `Scenario_<n>_AO_<sens>.csv` — premium, D_AO, payoff-related columns when AO is active.
- **Average price**: `Scenario_<n>_avg_lambda_<sens>.csv`.
- **Diagnostics**: `ADMM_iteration_diagnostics_<timestamp>.csv` — iteration-level diagnostics.

### 10.2 Used by postprocess_results.jl

- EOM and capacity CSVs under `Results/<base>/<setup_folder>/`.
- AO CSVs for EOM+AO welfare.
- Weights: from `decision_variables_short.csv` (e.g. under `Input/clusteredrepresentativedays/`) or inferred from EOM DataFrame when weights are missing.

---

## 11. Code Conventions

### 11.1 Model Extensions

Agent models use `mod.ext` (or equivalent) for sets, parameters, timeseries, variables, constraints, and expressions. Common parameters (λ, ρ, ḡ) are set in `define_common_parameters!` and updated each ADMM iteration in the solve step.

### 11.2 Paths

- `home_dir = @__DIR__` in `MAIN.jl` (directory of MAIN.jl).
- In `postprocess_results.jl`, `home_dir` is resolved via `COPY_ADMM_HOME`, script directory, or `pwd()` so that `Results/` and `Input/` are found.

### 11.3 CSV Handling

- Postprocessing uses semicolon-delimited EOM/result CSVs by default; comma for some files (e.g. `decision_variables_short.csv`). Column names are normalised (BOM stripped, Symbols) in `fix_csv_columns!`. Column lookup is case-insensitive via `_find_column`.

### 11.4 Data Flow

```
Config YAML + clusteredrepresentativedays
    → define_*_parameters!, define_EOM_parameters!
    → build_*_agent!
    → ADMM loop (MAIN.jl / _run_one_beta!)
    → save_results.jl → Results/.../Scenario_*.csv
    → postprocess_results.jl → welfare, CVaR, plots (Gadfly)
```
