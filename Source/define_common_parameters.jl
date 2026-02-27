# define_common_parameters.jl — Shared sets, parameters, and data (W, scenarios, AO pairs, etc.) for all agent models.

function define_common_parameters!(mod::Model, data::Dict, ts::Dict, agents::Dict, repr_days::Dict, scenarios::Dict, fuel_prices::DataFrame, W_matrix)
    # Solver settings
    # Define dictonaries for sets, parameters, timeseries, variables, constraints & expressions
    mod.ext[:sets] = Dict()
    mod.ext[:parameters] = Dict()
    mod.ext[:timeseries] = Dict()
    mod.ext[:variables] = Dict()
    mod.ext[:constraints] = Dict()
    mod.ext[:expressions] = Dict()

    # Sets
    mod.ext[:sets][:JH] = 1:data["General"]["nTimesteps"]
    mod.ext[:sets][:JD] = 1:data["General"]["nReprDays"]
    mod.ext[:sets][:JY] = 1:length(scenarios)  # Total number of combined scenarios
    mod.ext[:sets][:fuel_prices] = ["Low", "Mid", "High"]
    # Build CfD and AO pairs directly from string keys
    mod.ext[:sets][:CfD_PAIRS] = [(cons, gen) for cons in agents[:Cons], gen in agents[:GensCfD]]
    mod.ext[:sets][:AO_PAIRS] = [(cons, gen) for cons in agents[:Cons], gen in agents[:GensAO]]

    # Scenario probabilities (equal probability for now)
    mod.ext[:parameters][:P] = ones(length(scenarios)) / length(scenarios)
    

    mod.ext[:parameters][:W] = W_matrix

    # Parameters related to the EOM
    mod.ext[:parameters][:λ_EOM] = fill(1.0, data["General"]["nTimesteps"], data["General"]["nReprDays"], length(scenarios))   # Price structure
    mod.ext[:parameters][:g_bar] = zeros(data["General"]["nTimesteps"], data["General"]["nReprDays"], length(scenarios))   # ADMM penalty term
    mod.ext[:parameters][:ρ_EOM] = data["ADMM"]["rho_EOM"]                # ADMM rho value 


    #Parameters related to CfD and AO
    mod.ext[:parameters][:λ_CfD] = Dict((c, g) => 0.0 for (c, g) in mod.ext[:sets][:CfD_PAIRS])
    mod.ext[:parameters][:g_bar_CfD] = Dict((c, g) => 0.0 for (c, g) in mod.ext[:sets][:CfD_PAIRS])    
    mod.ext[:parameters][:ρ_CfD] = Dict((c, g) => data["ADMM"]["rho_CfD"] for (c, g) in mod.ext[:sets][:CfD_PAIRS])                  # ADMM rho value
    
    # Store AO premium as Float64 so it can be updated with floating-point values in ADMM
    mod.ext[:parameters][:premium_AO] = Dict((c, g) => Float64(data["General"]["λ_AO"]) for (c, g) in mod.ext[:sets][:AO_PAIRS])
    mod.ext[:parameters][:g_bar_AO] = Dict((c, g) => 0.0 for (c, g) in mod.ext[:sets][:AO_PAIRS])    
    mod.ext[:parameters][:ρ_AO] = Dict((c, g) => data["ADMM"]["rho_AO"] for (c, g) in mod.ext[:sets][:AO_PAIRS])                  # ADMM rho value 
    mod.ext[:parameters][:λ_AO] = data["General"]["λ_AO"]   #AO strike price is set exogenously
    mod.ext[:parameters][:λ_EOM_scenario_average] = data["General"]["λ_AO"]   #average EOM price (initial value same as strike price)

    return mod, agents
end