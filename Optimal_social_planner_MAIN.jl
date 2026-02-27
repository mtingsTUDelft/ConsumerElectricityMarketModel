## Topic: Go-E
# Author: Kenneth Bruninx
# Last update: November 2022
# Optimal risk-averse social planner: ONE welfare maximization (no ADMM, no contracts).

## 0. Set-up code
HPC = "NA" # NA (not applicable) or DelftBlue

const home_dir = @__DIR__

if HPC == "DelftBlue"
    ENV["GRB_LICENSE_FILE"] = "./Hpc/gurobi.lic"
    ENV["GUROBI_HOME"] = "./scratch/kbruninx/gurobi950/linux64"
    println(string("Number of threads: ", Threads.nthreads()))
end

if HPC == "ThinKing"
    # ENV["GRB_LICENSE_FILE"] = " "
    # ENV["GUROBI_HOME"] = " "
end

println("Optimal social planner running (single welfare maximization)...")
using JuMP, Gurobi, MathOptInterface
const MOI = MathOptInterface
using DataFrames, CSV, YAML, DataStructures
using ProgressBars, Printf
using TimerOutputs
using Base.Threads: @spawn
using Base: split
using ArgParse
using Statistics

println("Define Gurobi environment...")
const GUROBI_ENV = Gurobi.Env()
GRBsetparam(GUROBI_ENV, "OutputFlag", "0")
GRBsetparam(GUROBI_ENV, "Threads", "8")
println(" ")

# Include only what the social planner needs (no ADMM, no contract markets)
include(joinpath(home_dir, "Source", "define_EOM_parameters.jl"))
include(joinpath(home_dir, "Source", "define_social_planner_parameters.jl"))
include(joinpath(home_dir, "Source", "optimal_social_planner.jl"))

# ---------------------------------------------------------------------------
# Data common to all scenarios
# ---------------------------------------------------------------------------
CONFIG_FILE = "config_10consumers.yaml"   # or "config.yaml" for 3 consumers
data = YAML.load_file(joinpath(home_dir, "Input", CONFIG_FILE))

ts = Dict()
repr_days = Dict()

# Choose data source: clustered representative days (many scenarios/days) or original (years × fuel)
USE_CLUSTERED_REPR_DAYS = false   # set true to use Input/clusteredrepresentativedays (decision_variables_short, resulting_profiles)

if USE_CLUSTERED_REPR_DAYS
    clustered_dir = joinpath(home_dir, "Input", "clusteredrepresentativedays")
    scenario_folders = sort([d for d in readdir(clustered_dir) if isdir(joinpath(clustered_dir, d))])
    fuel_map = Dict("S1" => "Low", "S2" => "Mid", "S3" => "High")
    scenarios = Dict(scen_idx => Dict(
        :year => scen_idx,
        :scenario_name => name,
        :year_name => split(name, "_")[1],
        :fuel_scenario => get(fuel_map, split(name, "_")[2], split(name, "_")[2])
    ) for (scen_idx, name) in enumerate(scenario_folders))
    n_timesteps = 24
    for (scen_idx, folder) in enumerate(scenario_folders)
        subdir = joinpath(clustered_dir, folder)
        repr_df = CSV.read(joinpath(subdir, "decision_variables_short.csv"), DataFrame)
        n_repr_days = nrow(repr_df)
        repr_days[scen_idx] = repr_df
        profiles = CSV.read(joinpath(subdir, "resulting_profiles.csv"), DataFrame)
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
        repr_days[scen_idx][!, :periods] = collect(1:n_repr_days)
    end
    data["General"]["nReprDays"] = nrow(repr_days[1])
    data["General"]["nTimesteps"] = n_timesteps
    years = Dict(scen_idx => scenario_folders[scen_idx] for scen_idx in 1:length(scenario_folders))
    println("Clustered representative days: ", length(scenarios), " scenarios, ", data["General"]["nReprDays"], " repr days each.")
else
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

fuel_prices = CSV.read(joinpath(home_dir, "Input", "fuelprices.csv"), DataFrame, delim=";")
scenario_overview = CSV.read(joinpath(home_dir, "overview_scenarios.csv"), DataFrame, delim=";")

if !isdir(joinpath(home_dir, "Results"))
    mkdir(joinpath(home_dir, "Results"))
end

# Scenario row for this run
scen_number = 1
println(" ")
println(string("######################  Scenario ", scen_number, "  #########################"))
scenario_overview_row = scenario_overview[scen_number, :]
data = YAML.load_file(joinpath(home_dir, "Input", CONFIG_FILE))

# ---------------------------------------------------------------------------
# Agents: only consumers and generators (no CfD/AO/PPA for the planner)
# ---------------------------------------------------------------------------
is_risk = uppercase(data["General"]["risk"]) == "YES"
agents = Dict()
agents[:Gen] = [id for id in keys(data["Generators"])]
agents[:Cons] = [id for id in keys(data["Consumers"])]
agents[:all] = union(agents[:Gen], agents[:Cons])

# EOM system demand and weights
EOM = Dict()
define_EOM_parameters!(EOM, data, ts, scenario_overview_row, repr_days, scenarios)
W_matrix = zeros(data["General"]["nReprDays"], length(scenarios))
for (scen_idx, scen) in scenarios
    yr = scen[:year]
    W_matrix[:, scen_idx] = repr_days[yr][!, :weights]
end

# Global AF dict for generators (filled by define_social_planner_parameters!)
global_AF_dict = Dict{String, Array{Float64,3}}()

# ---------------------------------------------------------------------------
# One model: define parameters then build and solve the planner
# ---------------------------------------------------------------------------
mod = Model(optimizer_with_attributes(() -> Gurobi.Optimizer(GUROBI_ENV)))
define_social_planner_parameters!(mod, data, ts, agents, scenario_overview_row, repr_days, scenarios, fuel_prices, W_matrix, global_AF_dict)
optimal_social_planner!(mod, agents, data, global_AF_dict, is_risk, EOM)

# ---------------------------------------------------------------------------
# Report and save results
# ---------------------------------------------------------------------------
println(" ")
if termination_status(mod) in (MOI.OPTIMAL, MOI.LOCALLY_SOLVED)
    println("Solution status: ", termination_status(mod))
    println("Objective value: ", objective_value(mod))
    # Optional: write key results to CSV (e.g. capacities, welfare per scenario)
    res_dir = joinpath(home_dir, "Results", "SocialPlanner")
    if !isdir(res_dir)
        mkdir(res_dir)
    end
    vars = mod.ext[:variables]
    # Capacities
    cap_gen_df = DataFrame(Generator=String[], Capacity_GW=Float64[])
    for r in agents[:Gen]
        push!(cap_gen_df, (r, value(vars[:cap_gen][r])))
    end
    CSV.write(joinpath(res_dir, "generator_capacity.csv"), cap_gen_df, delim=";")
    pv_stor_df = DataFrame(Consumer=String[], PV_cap_GW=Float64[], Storage_cap_GWh=Float64[])
    for c in agents[:Cons]
        push!(pv_stor_df, (c, value(vars[:pv_cap][c]), value(vars[:storage_cap][c])))
    end
    CSV.write(joinpath(res_dir, "consumer_capacity.csv"), pv_stor_df, delim=";")
    # Welfare per scenario
    if haskey(mod.ext[:expressions], :system_welfare)
        sw = mod.ext[:expressions][:system_welfare]
        welfare_df = DataFrame(Scenario=Int[], Welfare=Float64[])
        for jy in mod.ext[:sets][:JY]
            push!(welfare_df, (jy, value(sw[jy])))
        end
        CSV.write(joinpath(res_dir, "welfare_per_scenario.csv"), welfare_df, delim=";")
    end
    println("Results written to ", res_dir)
else
    println("Solver did not find optimal solution: ", termination_status(mod))
end
println(string("##############################################################################################"))
