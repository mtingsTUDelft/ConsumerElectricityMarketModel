function annuity(rate, years, Inst_cost)
    A = (1-(1/(1+(rate/100))^years))/(rate/100)
    IC = Inst_cost/A
    return IC
end

function define_consumer_parameters!(mod::Model, data::Dict, ts::Dict, repr_days::Dict, consumer_type::String, scenarios::Dict)
    # Parameters - note consumers are rescaled (total number of consumers x share of this type of consumer)
    JH = data["nTimesteps"]
    JD = data["nReprDays"]
    JY = length(scenarios)

    mod.ext[:timeseries][:D] = zeros(JH, JD, JY)
    mod.ext[:timeseries][:d_ELA_max] = zeros(JH, JD, JY)
    mod.ext[:timeseries][:d_VOLL_max] = zeros(JH, JD, JY)
    mod.ext[:timeseries][:PV_AF] = zeros(JH, JD, JY)

    # Loop over years, days, timesteps
    for jy in 1:JY
        year_idx = scenarios[jy][:year]
        for jd in 1:JD
            for jh in 1:JH
                # Compute row index in the full timeseries (map scenario to its year)
                row = round(Int, JH * (repr_days[year_idx][!, :periods][jd] - 1) + jh)

                # Demand from config
                demand_col = Symbol(data["D"])
                base_demand = ts[year_idx][row, demand_col]/1000000  # Convert kWh to GWh
                mod.ext[:timeseries][:D][jh,jd,jy]         = data["totConsumers"]*data["Share"]*base_demand
                mod.ext[:timeseries][:d_ELA_max][jh,jd,jy] = data["totConsumers"]*data["Share"]*base_demand*data["share_ela"]
                mod.ext[:timeseries][:d_VOLL_max][jh,jd,jy]= data["totConsumers"]*data["Share"]*base_demand*(1 - data["share_ela"])

                # PV availability from config (copy from corresponding year's column for all fuel scenarios)
                pv_col = Symbol(data["PV_AF"]) 
                mod.ext[:timeseries][:PV_AF][jh,jd,jy] = ts[year_idx][row, pv_col]
            end
        end
    end


    mod.ext[:parameters][:PV_cap_max] = data["PV_cap_max"]*data["totConsumers"]*data["Share"] # PV capacity
    mod.ext[:parameters][:Storage_cap_max] = data["totConsumers"]*data["Share"]*data["Storage_cap_max"] # Storage capacity

    mod.ext[:parameters][:ICpv] = annuity(data["i"],25,data["PV_inst"]) #PV investment cost (daily)
    mod.ext[:parameters][:ICs] = annuity(data["i"],18,data["Bat_inst"]) #PV investment cost (daily)
    mod.ext[:parameters][:ICinvs] = annuity(data["i"],20,data["Bat_inv_inst"])#PV investment cost (daily)
    mod.ext[:parameters][:ICinvpv] = annuity(data["i"],15,data["PV_inv_inst"])#PV investment cost (daily)

    mod.ext[:parameters][:EC] = data["EC"] # Efficiency of storage charge
    mod.ext[:parameters][:ED] = data["ED"] # Efficiency of storage discharge
    mod.ext[:parameters][:Decay] = data["Decay"] # Hourly decay

    mod.ext[:parameters][:VOLL] = data["VOLL"] # Value of lost load in €/GWh
    mod.ext[:parameters][:wwith] = data["totConsumers"]*data["Share"]*data["wwith"] # withdrawal capacity limit
    mod.ext[:parameters][:winj] = data["totConsumers"]*data["Share"]*data["winj"] # injection capacity limit

    mod.ext[:parameters][:γ] = data["gamma"] # weight of risk measure
    mod.ext[:parameters][:β] = data["beta"] # risk aversion parametrization


    return mod
end
