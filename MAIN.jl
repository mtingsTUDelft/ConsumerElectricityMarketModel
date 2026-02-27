# =============================================================================
# MAIN.jl — ADMM electricity market with EOM, optional CfD/Pool, and options (AO)
# =============================================================================
# Topic: Go-E
# Author: Kenneth Bruninx
# Last update: November 2022
#
# Run modes (see flags below):
#   • RUN_BETA_SENSITIVITY = true  → one run per (market setup, β); 9 or 27 scenarios from CROSS_TIMESERIES_WITH_FUEL
#   • Else: single run for one beta/scenario from config (overview_scenarios / overview_sensitivity)
# =============================================================================

# Include packages 
using JuMP, Gurobi # Optimization packages
using DataFrames, CSV, YAML, DataStructures # dataprocessing
using ProgressBars, Printf # progress bar
using TimerOutputs # profiling 
using Base.Threads: @spawn 
using Base: split
using ArgParse # Parsing arguments from the command line
using Statistics
using Dates
# using JLD2 # save workspace

# Project root (directory containing MAIN.jl); used for Input/, Results/, Source/
home_dir = @__DIR__

# Gurobi environment to suppress output
println("Define Gurobi environment...")
println("        ")
const GUROBI_ENV = Gurobi.Env()
# set parameters:
GRBsetparam(GUROBI_ENV, "OutputFlag", "0")   
GRBsetparam(GUROBI_ENV, "Threads", "8")   
println("        ")

# Include functions
include(joinpath(home_dir,"Source","define_common_parameters.jl"))
include(joinpath(home_dir,"Source","define_EOM_parameters.jl"))
include(joinpath(home_dir,"Source","define_consumer_parameters.jl"))
include(joinpath(home_dir,"Source","define_generator_parameters.jl"))
include(joinpath(home_dir,"Source","build_consumer_agent.jl"))
include(joinpath(home_dir,"Source","build_generator_agent.jl"))
include(joinpath(home_dir,"Source","define_results.jl"))
include(joinpath(home_dir,"Source","ADMM.jl"))
include(joinpath(home_dir,"Source","ADMM_subroutine.jl"))
include(joinpath(home_dir,"Source","solve_consumer_agent.jl"))
include(joinpath(home_dir,"Source","solve_generator_agent.jl"))
include(joinpath(home_dir,"Source","update_rho.jl"))
include(joinpath(home_dir,"Source","save_results.jl"))
include(joinpath(home_dir,"Source","calculate_avg_EOM_price.jl"))



# ---------------------------------------------------------------------------
# 1. Configuration: data source, scenario count, run mode
# ---------------------------------------------------------------------------
# Clustered representative days: Input/clusteredrepresentativedays (decision_variables_short, resulting_profiles)
USE_CLUSTERED_REPR_DAYS = true
# Run 9 or 27 scenarios: false = 9 (one per time series), true = 27 (9 × 3 fuel). Built in section 2 below.
CROSS_TIMESERIES_WITH_FUEL = false
# Run mode: true = beta sensitivity (all setups × all β); false = single run from config (one beta, one scenario set).
RUN_BETA_SENSITIVITY = true
# AO strike (million €/GWh) comes from config (General.λ_AO).
# Data common to all scenarios data
if USE_CLUSTERED_REPR_DAYS
    CONFIG_FILE = "config_10consumers.yaml"   # or "config.yaml" for 3 consumers
    data = YAML.load_file(joinpath(home_dir, "Input", CONFIG_FILE))
else
    CONFIG_FILE = "config.yaml"
    data = YAML.load_file(joinpath(home_dir, "Input", CONFIG_FILE))
end

# ---------------------------------------------------------------------------
# 2. Load time series and representative days (and build scenario set)
# ---------------------------------------------------------------------------
ts = Dict()
order_matrix = Dict()
repr_days = Dict()

if USE_CLUSTERED_REPR_DAYS
    # Load from Input/clusteredrepresentativedays: one subfolder per time-series (e.g. 2020_S1, 2021_S2, ...)
    clustered_dir = joinpath(home_dir, "Input", "clusteredrepresentativedays")
    scenario_folders = sort([d for d in readdir(clustered_dir) if isdir(joinpath(clustered_dir, d))])
    n_timeseries = length(scenario_folders)   # 9 folders => 9 time series (ts[1]..ts[9])
    fuel_scenarios_list = ["Low", "Mid", "High"]
    n_timesteps = 24
    for (scen_idx, folder) in enumerate(scenario_folders)
        subdir = joinpath(clustered_dir, folder)
        # Representative days: decision_variables_short (periods, weights)
        repr_df = CSV.read(joinpath(subdir, "decision_variables_short.csv"), DataFrame)
        n_repr_days = nrow(repr_df)
        repr_days[scen_idx] = repr_df
        # Timeseries: resulting_profiles (period, time_step, Load, Wind_Onshore, ...)
        profiles = CSV.read(joinpath(subdir, "resulting_profiles.csv"), DataFrame)
        # Build ts[scen_idx] with n_repr_days * 24 rows so row = (jd-1)*24 + jh matches downstream indexing
        orig_periods = repr_df[!, :periods]
        row_indices = Int[]
        for jd in 1:n_repr_days
            period = orig_periods[jd]
            for jh in 1:n_timesteps
                idx = findfirst(r -> r.period == period && r.time_step == jh, eachrow(profiles))
                push!(row_indices, idx)
            end
        end
        ts_df = profiles[row_indices, :]
        # Rename to match config (LOAD, WIND_ONSHORE, SOLAR_*). Keep Cons_1..Cons_10 for 10-consumer config.
        col_rename = Dict(
            :Load => :LOAD, :Wind_Onshore => :WIND_ONSHORE, :Wind_Offshore => :WIND_OFFSHORE,
            :Solar_South => :SOLAR_SOUTH, :Solar_East_West => :SOLAR_WEST, :Solar_Commercial => :SOLAR_COMMERCIAL
        )
        for (on, nn) in col_rename
            if on in names(ts_df)
                rename!(ts_df, on => nn)
            end
        end
        ts[scen_idx] = ts_df
        # So downstream row = (period-1)*24 + jh works, set periods to 1,2,...,n_repr_days
        repr_days[scen_idx][!, :periods] = collect(1:n_repr_days)
    end
    data["General"]["nReprDays"] = nrow(repr_days[1])
    data["General"]["nTimesteps"] = n_timesteps

    # Build scenario set: either 9 (one per folder, fuel from S1/S2/S3) or 27 (9 time series × 3 fuel)
    fuel_map = Dict("S1" => "Low", "S2" => "Mid", "S3" => "High")
    if CROSS_TIMESERIES_WITH_FUEL
        n_scenarios = n_timeseries * length(fuel_scenarios_list)   # 27
        scenarios = Dict{Int, Dict{Symbol, Any}}()
        for jy in 1:n_scenarios
            ts_idx = div(jy - 1, length(fuel_scenarios_list)) + 1   # 1..9
            fuel_idx = mod1(jy, length(fuel_scenarios_list))       # 1,2,3
            fuel_name = fuel_scenarios_list[fuel_idx]
            folder_name = scenario_folders[ts_idx]
            scenarios[jy] = Dict(
                :year => ts_idx,
                :scenario_name => folder_name * "_" * fuel_name,
                :year_name => split(folder_name, "_")[1],
                :fuel_scenario => fuel_name,
            )
        end
        println("Clustered representative days: ", n_timeseries, " time series × ", length(fuel_scenarios_list), " fuel = ", n_scenarios, " scenarios, ", data["General"]["nReprDays"], " repr days each.")
    else
        n_scenarios = n_timeseries
        scenarios = Dict(scen_idx => Dict(
            :year => scen_idx,
            :scenario_name => scenario_folders[scen_idx],
            :year_name => split(scenario_folders[scen_idx], "_")[1],
            :fuel_scenario => get(fuel_map, split(scenario_folders[scen_idx], "_")[2], split(scenario_folders[scen_idx], "_")[2])
        ) for scen_idx in 1:n_timeseries)
        println("Clustered representative days: ", n_scenarios, " scenarios (fuel from folder S1/S2/S3), ", data["General"]["nReprDays"], " repr days each.")
    end
    years = Dict(scen_idx => scenario_folders[scen_idx] for scen_idx in 1:n_timeseries)
else
    # Original: years × fuel scenarios, timeseries and weights per year
    years = Dict(1 => "2days_high", 2 => "2days_low", 3 => "2days_mid")
    fuel_scenarios = ["Low", "Mid", "High"]
    scenarios = Dict()
    scenario_counter = 1
    for (yr_key, yr_name) in years
        for fuel_scenario in fuel_scenarios
            scenarios[scenario_counter] = Dict(
                :year => yr_key,
                :year_name => yr_name,
                :fuel_scenario => fuel_scenario,
                :scenario_name => "$(yr_name)_$(fuel_scenario)"
            )
            global scenario_counter += 1
        end
    end
    for yr in keys(years)
        ts[yr] = CSV.read(joinpath(home_dir, "Input", string("timeseries_", years[yr], ".csv")), delim=";", DataFrame)
        repr_days[yr] = CSV.read(joinpath(home_dir, "Input", string("representative_days_weights_", years[yr], ".csv")), delim=";", DataFrame)
    end
end

# Load fuel prices
fuel_prices = CSV.read(joinpath(home_dir, "Input", "fuelprices.csv"), DataFrame, delim=";")

# Create folder for results
if isdir(joinpath(home_dir,string("Results"))) != 1
    mkdir(joinpath(home_dir,string("Results")))
end


println("    ")
println("Including all required input data: done")
println("   ")

# ---------------------------------------------------------------------------
# 4. Beta sensitivity × market setup (RUN_BETA_SENSITIVITY = true)
#     One simulation per (setup, beta); results under Results/<setup_folder>/
#      1. EOM only - runs
#      2. AO - runs
#      3. CfD - under development
#      4. Pool - under development
#      5. CfD_AO - under development
#      6. Pool_AO - under development
# ---------------------------------------------------------------------------
beta_values = [1.0, 0.8, 0.6, 0.4, 0.2]
# (folder name, CfD_market_active, Pool_market_active, AO_market_active). Comment/uncomment setups to run.
market_setups = [
    ("EOM_only", false, false, false),
    ("AO", false, false, true),
    #("CfD", true, false, false),
    #("Pool", false, true, false),
    #("CfD_AO", true, false, true),
    #("Pool_AO", false, true, true),
]

# ----------  Helper: one (setup, β) run; results under Results/<results_subdir_base>/  ----------
function _run_one_beta!(beta_val, setup_name, cf, pool, ao, results_subdir_base, strike_for_ao)
    data = YAML.load_file(joinpath(home_dir, "Input", CONFIG_FILE))
    data["General"]["CfD_market_active"] = cf ? "YES" : "NO"
    data["General"]["Pool_market_active"] = pool ? "YES" : "NO"
    data["General"]["AO_market_active"] = ao ? "YES" : "NO"
    data["General"]["beta"] = beta_val
    # So that β actually affects the objective (CVaR), force risk ON during beta sensitivity
    data["General"]["risk"] = "YES"
    if strike_for_ao !== nothing
        data["General"]["λ_AO"] = strike_for_ao
    end
    for c in keys(data["Consumers"])
        data["Consumers"][c]["beta"] = beta_val
    end
    for g in keys(data["Generators"])
        data["Generators"][g]["beta"] = beta_val
    end
    sens_str = "beta$(replace(string(beta_val), '.' => '_'))"
    is_risk = uppercase(data["General"]["risk"]) == "YES"
    CfD_market_active = data["General"]["CfD_market_active"] == "YES"
    Pool_market_active = data["General"]["Pool_market_active"] == "YES"
    AO_market_active = data["General"]["AO_market_active"] == "YES"
    agents = Dict()
    agents[:Gen] = [id for id in keys(data["Generators"])]
    agents[:Cons] = [id for id in keys(data["Consumers"])]
    agents[:all] = union(agents[:Gen], agents[:Cons])
    agents[:eom] = union(agents[:Gen], agents[:Cons])
    agents[:GensCfD] = []
    agents[:GensAO] = []
    agents[:CfD] = []
    agents[:AO] = []
    if CfD_market_active || Pool_market_active
        agents[:GensCfD] = [id for id in keys(data["Generators"]) if data["Generators"][id]["CfD"] == "YES"]
        agents[:CfD] = union(agents[:Cons], agents[:GensCfD])
    end
    if AO_market_active
        agents[:GensAO] = [id for id in keys(data["Generators"]) if data["Generators"][id]["AO"] == "YES"]
        agents[:AO] = union(agents[:Cons], agents[:GensAO])
    end
    mdict = Dict(i => Model(optimizer_with_attributes(() -> Gurobi.Optimizer(GUROBI_ENV))) for i in agents[:all])
    EOM = Dict()
    CfD = Dict()
    AO = Dict()
    CfD["global_AF_dict"] = Dict{String, Array{Float64,3}}()
    define_EOM_parameters!(EOM, data, ts, repr_days, scenarios)
    W_matrix = zeros(data["General"]["nReprDays"], length(scenarios))
    for (scen_idx, scen) in scenarios
        yr = scen[:year]
        W_matrix[:, scen_idx] = repr_days[yr][!, :weights]
    end
    for m in agents[:Cons]
        define_common_parameters!(mdict[m], data, ts, agents, repr_days, scenarios, fuel_prices, W_matrix)
        define_consumer_parameters!(mdict[m], merge(data["General"], data["Consumers"][m]), ts, repr_days, m, scenarios)
    end
    for m in agents[:Gen]
        define_common_parameters!(mdict[m], data, ts, agents, repr_days, scenarios, fuel_prices, W_matrix)
        define_generator_parameters!(mdict[m], merge(data["General"], data["Generators"][m]), ts, CfD["global_AF_dict"], m, repr_days, scenarios, fuel_prices)
    end
    EOM["nAgents"] = length(agents[:eom])
    CfD["nCfD"] = length(agents[:CfD])
    AO["nAO"] = length(agents[:AO])
    for m in agents[:Cons]
        build_consumer_agent!(mdict[m], CfD["global_AF_dict"], m, data, is_risk, CfD_market_active, Pool_market_active, AO_market_active)
    end
    for m in agents[:Gen]
        if m in agents[:GensCfD] && m in agents[:GensAO]
            print("The generator should not be in both")
        elseif m in agents[:GensCfD] && CfD_market_active
            build_generator_agent_CfD!(mdict[m], m, data, CfD["global_AF_dict"], is_risk, CfD_market_active, Pool_market_active, AO_market_active)
        elseif m in agents[:GensCfD] && Pool_market_active
            build_generator_agent_Pool!(mdict[m], m, data, CfD["global_AF_dict"], is_risk, CfD_market_active, Pool_market_active, AO_market_active)
        elseif m in agents[:GensAO] && AO_market_active
            build_generator_agent_AO!(mdict[m], m, is_risk)
        else
            build_generator_agent_EOM!(mdict[m], is_risk)
        end
    end
    results = Dict()
    ADMM = Dict()
    TO = TimerOutput()
    define_results!(merge(data["General"], data["ADMM"]), results, ADMM, agents, scenarios)
    diag_stamp = Dates.format(now(), "yyyymmdd_HHMMSS")
    mkpath(joinpath(home_dir, "Results", results_subdir_base))
    admm_diag_path = joinpath(home_dir, "Results", results_subdir_base, "ADMM_iteration_diagnostics_$(diag_stamp).csv")
    if CfD_market_active && AO_market_active
        ADMM_CfD_AO!(results, ADMM, EOM, mdict, agents, data, TO, PPA, is_risk; diagnostics_path=admm_diag_path)
    elseif Pool_market_active && AO_market_active
        ADMM_Pool_AO!(results, ADMM, EOM, mdict, agents, data, TO, PPA, is_risk; diagnostics_path=admm_diag_path)
    elseif CfD_market_active
        ADMM_CfD!(results, ADMM, EOM, mdict, agents, data, TO, PPA, is_risk; diagnostics_path=admm_diag_path)
    elseif Pool_market_active
        ADMM_Pool!(results, ADMM, EOM, mdict, agents, data, TO, PPA, is_risk; diagnostics_path=admm_diag_path)
    elseif AO_market_active
        ADMM_AO!(results, ADMM, EOM, mdict, agents, data, TO, is_risk, W_matrix; diagnostics_path=admm_diag_path)
    else
        ADMM_EOM!(results, ADMM, EOM, mdict, agents, data, TO, is_risk; diagnostics_path=admm_diag_path)
    end
    ADMM["walltime"] = TimerOutputs.tottime(TO) * 1e-9 / 60
    save_results(mdict, EOM, ADMM, results, data, agents, sens_str, CfD_market_active, Pool_market_active, AO_market_active, is_risk;
        results_subdir = results_subdir_base, diagnostics_path = admm_diag_path, strike_price = strike_for_ao)
    println("        Required iterations: ", ADMM["n_iter"])
end

# Scenario count: 9 (one per time series) or 27 (9 × 3 fuel), from CROSS_TIMESERIES_WITH_FUEL set above.
scenario_label = CROSS_TIMESERIES_WITH_FUEL ? "27scen" : "9scen"

if RUN_BETA_SENSITIVITY
    # One run per (market setup, β). Results under Results/<scenario_label>/<setup_folder>/.
    for (setup_name, cf, pool, ao) in market_setups
        data_cfg = YAML.load_file(joinpath(home_dir, "Input", CONFIG_FILE))
        strike_for_ao = ao ? data_cfg["General"]["λ_AO"] : nothing
        setup_folder = ao ? "AO_strike_$(replace(string(strike_for_ao), '.' => '_'))" : setup_name
        results_subdir_base = "$(scenario_label)/$(setup_folder)"
        println("")
        println("========== $scenario_label / $setup_folder ($setup_name) ==========")
        for beta_val in beta_values
            println("  --- beta = $beta_val ---")
            _run_one_beta!(beta_val, setup_name, cf, pool, ao, results_subdir_base, strike_for_ao)
        end
    end
    println("")
    println("Beta sensitivity: all runs done.")
else
    # ---------------------------------------------------------------------------
    # 5. Single run from config (when RUN_BETA_SENSITIVITY is false)
    # ---------------------------------------------------------------------------
    # Check which market setup is active from config
    is_risk = uppercase(data["General"]["risk"]) == "YES"
    CfD_market_active = data["General"]["CfD_market_active"] == "YES"
    Pool_market_active = data["General"]["Pool_market_active"] == "YES"
    AO_market_active = data["General"]["AO_market_active"] == "YES"

    ## 2. Initiate models for representative agents 
    agents = Dict()
    agents[:Gen] = [id for id in keys(data["Generators"])] 
    agents[:Cons] = [id for id in keys(data["Consumers"])]
    agents[:all] = union(agents[:Gen],agents[:Cons]) # all agents in the game  
    agents[:eom] = union(agents[:Gen],agents[:Cons]) # agents participating in the EOM 
    agents[:GensCfD] = []
    agents[:GensAO] = []
    agents[:CfD] = []
    agents[:AO] = []
    if CfD_market_active || Pool_market_active
        agents[:GensCfD] = [id for id in keys(data["Generators"]) if data["Generators"][id]["CfD"] == "YES"] # agents participating in the CfD market 
        agents[:CfD] = union(agents[:Cons], agents[:GensCfD]) # agents participating in the CfD market  
    end
    if AO_market_active
        agents[:GensAO] = [id for id in keys(data["Generators"]) if data["Generators"][id]["AO"] == "YES"] # agents participating in the AOs 
        agents[:AO] = union(agents[:Cons], agents[:GensAO]) # agents participating in the AOs
    end
    mdict = Dict(i => Model(optimizer_with_attributes(() -> Gurobi.Optimizer(GUROBI_ENV))) for i in agents[:all])

    println("Gens CfD or Pool: ", agents[:GensCfD])
    println("Gens AO: ", agents[:GensAO])



    ## 3. Define parameters for markets and representative agents
    # Parameters/variables EOM
    EOM = Dict()
    CfD = Dict()
    AO = Dict()
    CfD["global_AF_dict"] = Dict{String, Array{Float64,3}}() # global AF dict for PPA
    define_EOM_parameters!(EOM,data,ts, repr_days,scenarios)

    totConsumersaggegation = data["General"]["totConsumersaggegation"]

    # Daily weights - one column per scenario (scenarios = years × fuel, so more columns than nYears)
    W_matrix = zeros(data["General"]["nReprDays"], length(scenarios))
    for (scen_idx, scen) in scenarios
        yr = scen[:year]
        W_matrix[:, scen_idx] = repr_days[yr][!, :weights]
    end

    for m in agents[:Cons]
        define_common_parameters!(mdict[m],data,ts,agents, repr_days, scenarios, fuel_prices, W_matrix)                                  # Parameters common to all agents
        define_consumer_parameters!(mdict[m], merge(data["General"], data["Consumers"][m]), ts, repr_days, m, scenarios)                        # Consumers
    end
    # Generator models
    for m in agents[:Gen]
        define_common_parameters!(mdict[m],data,ts,agents, repr_days, scenarios, fuel_prices, W_matrix)                                  # Parameters common to all agents
        define_generator_parameters!(mdict[m],merge(data["General"],data["Generators"][m]),ts, CfD["global_AF_dict"], m, repr_days, scenarios, fuel_prices)                      # Generators
    end

    # Calculate number of agents in each market
    EOM["nAgents"] = length(agents[:eom])
    CfD["nCfD"] = length(agents[:CfD])
    AO["nAO"] = length(agents[:AO])

    println("Inititate model, sets and parameters: done")
    println("   ")

    ## 4. Build models

    for m in agents[:Cons]
        build_consumer_agent!(mdict[m], CfD["global_AF_dict"], m, data, is_risk, CfD_market_active, Pool_market_active, AO_market_active) #the choice which function to built is inside the consumer function
    end

    for m in agents[:Gen]
        #@timeit TO "Solve generator problems" begin
        if m in agents[:GensCfD] && m in agents[:GensAO]
            print("The generator should not be in both")
        elseif m in agents[:GensCfD] && CfD_market_active
            build_generator_agent_CfD!(mdict[m], m, data, CfD["global_AF_dict"], is_risk, CfD_market_active, Pool_market_active, AO_market_active)
        elseif m in agents[:GensCfD] && Pool_market_active
            build_generator_agent_Pool!(mdict[m], m, data, CfD["global_AF_dict"], is_risk, CfD_market_active, Pool_market_active, AO_market_active)
        elseif m in agents[:GensAO] && AO_market_active
            build_generator_agent_AO!(mdict[m], m, is_risk)
        else
            build_generator_agent_EOM!(mdict[m], is_risk)       
        end   
        #end
    end

    println("Build model: done")
    println("   ")

    ## 5. ADMM proces to calculate equilibrium
    println("Find equilibrium solution...")
    println("   ")
    println("(Progress indicators on primal residuals, relative to tolerance: <1 indicates convergence)")
    println("   ")

    results = Dict()
    ADMM = Dict()
    TO = TimerOutput()

    define_results!(merge(data["General"],data["ADMM"]),results,ADMM,agents,scenarios)           # initialize structure of results, only those that will be stored in each iteration
    # Diagnostics CSV updated every iteration (survives crashes); timestamp so runs don't overwrite
    diag_stamp = Dates.format(now(), "yyyymmdd_HHMMSS")
    admm_diag_path = joinpath(home_dir, "Results", "ADMM_iteration_diagnostics_$(diag_stamp).csv")
    #call the right ADMM function 
    if CfD_market_active && AO_market_active
        ADMM_CfD_AO!(results,ADMM,EOM,mdict,agents,data,TO,PPA, is_risk; diagnostics_path=admm_diag_path)                 # calculate equilibrium 
    elseif Pool_market_active && AO_market_active
        ADMM_Pool_AO!(results,ADMM,EOM,mdict,agents,data,TO,PPA, is_risk; diagnostics_path=admm_diag_path)                 # calculate equilibrium 
    elseif CfD_market_active 
        ADMM_CfD!(results,ADMM,EOM,mdict,agents,data,TO,PPA, is_risk; diagnostics_path=admm_diag_path)                 # calculate equilibrium 
    elseif Pool_market_active
        ADMM_Pool!(results,ADMM,EOM,mdict,agents,data,TO,PPA, is_risk; diagnostics_path=admm_diag_path)                 # calculate equilibrium 
    elseif AO_market_active
        ADMM_AO!(results,ADMM,EOM,mdict,agents,data,TO, is_risk, W_matrix; diagnostics_path=admm_diag_path)
    else
        ADMM_EOM!(results,ADMM,EOM,mdict,agents,data,TO, is_risk; diagnostics_path=admm_diag_path)                 # calculate equilibrium 
    end
    ADMM["walltime"] =  TimerOutputs.tottime(TO)*10^-9/60                              # wall time 

    println(string("Done!"))
    println(string("        "))
    println(string("Required iterations: ",ADMM["n_iter"]))
    println(string("        "))
    println(string("RP EOM: ",  ADMM["Residuals"]["Primal"]["EOM"][end], " -- Tolerance: ",ADMM["Tolerance"]["EOM"]))
    println(string("RD EOM: ",  ADMM["Residuals"]["Dual"]["EOM"][end], " -- Tolerance: ",ADMM["Tolerance"]["EOM"]))
    println(string("        "))
    ## 6. Postprocessing and save results 
    save_results(mdict,EOM,ADMM,results,data,agents, CfD_market_active, Pool_market_active, AO_market_active, is_risk; diagnostics_path = admm_diag_path) 

    println("Postprocessing & save results: done")
end # end if RUN_BETA_SENSITIVITY
println("   ")

# end # end loop over sensititivity
# end # end for loop over scenarios

println(string("##############################################################################################"))