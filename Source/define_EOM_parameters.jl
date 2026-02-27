function define_EOM_parameters!(EOM::Dict,data::Dict,ts::Dict, repr_days::Dict,scenarios::Dict)
    # timeseries
    
    EOM["D"] = Array{Float64}(undef, data["General"]["nTimesteps"], data["General"]["nReprDays"], length(scenarios))          # energy demand
    EOM["W"] = Dict()
    
    # Fill demand for each scenario (map back to source year)
    for (scen_idx, scen) in scenarios
        year_idx = scen[:year]
        EOM["D"][:,:,scen_idx] = [ts[year_idx][!,:LOAD][round(Int, data["General"]["nTimesteps"]*(repr_days[year_idx][!,:periods][jd]-1) + jh)]/10000 for jh=1:data["General"]["nTimesteps"], jd=1:data["General"]["nReprDays"]]
        EOM["W"][scen_idx] = Dict(jd => repr_days[year_idx][!,:weights][jd] for jd=1:data["General"]["nReprDays"])
    end

    return EOM
end