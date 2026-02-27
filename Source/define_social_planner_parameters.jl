function annuity(rate, years, Inst_cost)
    A = (1-(1/(1+(rate/100))^years))/(rate/100)
    IC = Inst_cost/A
    return IC
end

"""
    define_social_planner_parameters!(mod, data, ts, agents, scenario_overview_row, repr_days, scenarios, fuel_prices, W_matrix, global_AF_dict)

Fill the single social planner model with sets and per-consumer / per-generator data.
Uses the same scenario structure as the rest of the project (scenarios = years × fuel).
No contract markets (CfD, Pool, AO, PPA).
"""
function define_social_planner_parameters!(mod::Model, data::Dict, ts::Dict, agents::Dict, scenario_overview_row::DataFrameRow, repr_days::Dict, scenarios::Dict, fuel_prices::DataFrame, W_matrix::AbstractMatrix, global_AF_dict::Dict)
    mod.ext[:sets] = Dict()
    mod.ext[:parameters] = Dict()
    mod.ext[:planner] = Dict()

    JH = 1:data["General"]["nTimesteps"]
    JD = 1:data["General"]["nReprDays"]
    JY = 1:length(scenarios)
    mod.ext[:sets][:JH] = JH
    mod.ext[:sets][:JD] = JD
    mod.ext[:sets][:JY] = JY

    # Scenario probabilities and day weights (same as common parameters)
    mod.ext[:parameters][:P] = ones(length(scenarios)) / length(scenarios)
    mod.ext[:parameters][:W] = W_matrix  # size (nReprDays, length(scenarios))
    mod.ext[:parameters][:γ] = data["General"]["gamma"]
    mod.ext[:parameters][:β] = data["General"]["beta"]

    # --- Consumer data (same structure as define_consumer_parameters) ---
    cons = Dict{Symbol,Any}(
        :d_ELA_max => Dict{String,Array{Float64,3}}(),
        :d_VOLL_max => Dict{String,Array{Float64,3}}(),
        :PV_AF => Dict{String,Array{Float64,3}}(),
        :VOLL => Dict{String,Float64}(),
        :PV_cap_max => Dict{String,Float64}(),
        :Storage_cap_max => Dict{String,Float64}(),
        :ICpv => Dict{String,Float64}(),
        :ICs => Dict{String,Float64}(),
        :ICinvs => Dict{String,Float64}(),
        :ICinvpv => Dict{String,Float64}(),
        :EC => Dict{String,Float64}(),
        :ED => Dict{String,Float64}(),
        :Decay => Dict{String,Float64}(),
        :wwith => Dict{String,Float64}(),
        :winj => Dict{String,Float64}(),
    )

    for c in agents[:Cons]
        cdata = merge(data["General"], data["Consumers"][c])
        d_ela = zeros(Float64, length(JH), length(JD), length(JY))
        d_voll = zeros(Float64, length(JH), length(JD), length(JY))
        pv_af = zeros(Float64, length(JH), length(JD), length(JY))
        for (jy_idx, jy) in enumerate(JY)
            year_idx = scenarios[jy][:year]
            for (jd_idx, jd) in enumerate(JD)
                for (jh_idx, jh) in enumerate(JH)
                    row = round(Int, length(JH) * (repr_days[year_idx][!, :periods][jd] - 1) + jh)
                    demand_col = Symbol(cdata["D"])
                    base_demand = ts[year_idx][row, demand_col] / 1000
                    d_ela[jh_idx, jd_idx, jy_idx] = cdata["totConsumers"] * cdata["Share"] * base_demand * cdata["share_ela"]
                    d_voll[jh_idx, jd_idx, jy_idx] = cdata["totConsumers"] * cdata["Share"] * base_demand * (1 - cdata["share_ela"])
                    pv_col = Symbol(cdata["PV_AF"])
                    pv_af[jh_idx, jd_idx, jy_idx] = ts[year_idx][row, pv_col]
                end
            end
        end
        cons[:d_ELA_max][c] = d_ela
        cons[:d_VOLL_max][c] = d_voll
        cons[:PV_AF][c] = pv_af
        cons[:VOLL][c] = cdata["VOLL"]
        cons[:PV_cap_max][c] = cdata["PV_cap_max"] * cdata["totConsumers"] * cdata["Share"]
        cons[:Storage_cap_max][c] = cdata["totConsumers"] * cdata["Share"] * cdata["Storage_cap_max"]
        cons[:ICpv][c] = annuity(cdata["i"], 25, cdata["PV_inst"])
        cons[:ICs][c] = annuity(cdata["i"], 18, cdata["Bat_inst"])
        cons[:ICinvs][c] = annuity(cdata["i"], 20, cdata["Bat_inv_inst"])
        cons[:ICinvpv][c] = annuity(cdata["i"], 15, cdata["PV_inv_inst"])
        cons[:EC][c] = cdata["EC"]
        cons[:ED][c] = cdata["ED"]
        cons[:Decay][c] = cdata["Decay"]
        cons[:wwith][c] = cdata["totConsumers"] * cdata["Share"] * cdata["wwith"]
        cons[:winj][c] = cdata["totConsumers"] * cdata["Share"] * cdata["winj"]
    end

    # --- Generator data (same structure as define_generator_parameters) ---
    gens = Dict{Symbol,Any}(
        :A => Dict{String,Float64}(),
        :B => Dict{String,Vector{Float64}}(),  # B[r][jy] for fuel-dependent cost
        :C => Dict{String,Float64}(),
        :IC => Dict{String,Float64}(),
        :AF => Dict{String,Array{Float64,3}}(),
    )

    for r in agents[:Gen]
        rdata = merge(data["General"], data["Generators"][r])
        # A: scalar (quadratic cost coefficient)
        gens[:A][r] = Float64(rdata["a"])
        # B: per-scenario if fuel column, else scalar
        if isa(rdata["b"], String)
            b_col = rdata["b"]
            B_values = fill(0.0, length(scenarios))
            for (scen_idx, scen) in scenarios
                fuel_scen = scen[:fuel_scenario]
                fuel_idx = findfirst(x -> x == fuel_scen, fuel_prices[!, 1])
                fuel_idx === nothing && error("Fuel scenario '$fuel_scen' not found in fuelprices.csv")
                B_val = fuel_prices[fuel_idx, b_col]
                B_values[scen_idx] = Float64(B_val === missing ? 0.0 : B_val)
            end
            gens[:B][r] = B_values
        else
            gens[:B][r] = fill(Float64(rdata["b"]), length(scenarios))
        end
        gens[:C][r] = rdata["C"]
        gens[:IC][r] = annuity(rdata["i"], 25, rdata["IC"])
        # AF
        if haskey(rdata, "AF")
            AF_array = zeros(Float64, length(JH), length(JD), length(JY))
            af_col = rdata["AF"]
            for (jy_idx, jy) in enumerate(JY)
                year_idx = scenarios[jy][:year]
                for (jd_idx, jd) in enumerate(JD)
                    for (jh_idx, jh) in enumerate(JH)
                        row = round(Int, length(JH) * (repr_days[year_idx][!, :periods][jd] - 1) + jh)
                        AF_array[jh_idx, jd_idx, jy_idx] = ts[year_idx][row, Symbol(af_col)]
                    end
                end
            end
            global_AF_dict[r] = AF_array
        end
        gens[:AF][r] = haskey(global_AF_dict, r) ? global_AF_dict[r] : ones(Float64, length(JH), length(JD), length(JY))
    end

    mod.ext[:planner] = Dict(:consumers => cons, :generators => gens)
    return mod
end
