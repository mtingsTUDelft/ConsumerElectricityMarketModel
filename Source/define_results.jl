function define_results!(data::Dict,results::Dict,ADMM::Dict,agents::Dict,scenarios::Dict) 

    results["g"] = Dict()
    for m in agents[:eom]
        results["g"][m] = CircularBuffer{Array{Float64,3}}(data["CircularBufferSize"]) 
        push!(results["g"][m], zeros(data["nTimesteps"], data["nReprDays"], length(scenarios)))
    end

    # Define all CfD pairs once
    CfD_PAIRS = [(c, g) for c in agents[:Cons], g in agents[:GensCfD]]
    n_pairs_CfD = length(CfD_PAIRS)
    AO_PAIRS = [(cons, gen) for cons in agents[:Cons], gen in agents[:GensAO]]
    n_pairs_AO = length(AO_PAIRS)


    # Consumer-specific EOM data
    results["pv_cap"] = Dict()
    results["storage_cap"] = Dict()
    results["d_ELA"] = Dict()
    results["d_VOLL"] = Dict()
    results["gpv"] = Dict()
    results["d_ELA_max"] = Dict()
    results["d_VOLL_max"] = Dict()
    results["ch"] = Dict()
    results["dis"] = Dict()
    results["cap"] = Dict()
    results["D_CfD"] = Dict()
    results["D_CfD_scaled"] = Dict()
    results["usage_CfD"] = Dict()
    results["D_AO"] = Dict()

    for m in agents[:Cons]
        results["pv_cap"][m] = CircularBuffer{Float64}(data["CircularBufferSize"]); push!(results["pv_cap"][m], 0.0)
        results["storage_cap"][m] = CircularBuffer{Float64}(data["CircularBufferSize"]); push!(results["storage_cap"][m], 0.0)
        results["d_ELA"][m] = CircularBuffer{Array{Float64,3}}(data["CircularBufferSize"]); push!(results["d_ELA"][m], zeros(data["nTimesteps"], data["nReprDays"], length(scenarios)))
        results["d_VOLL"][m] = CircularBuffer{Array{Float64,3}}(data["CircularBufferSize"]); push!(results["d_VOLL"][m], zeros(data["nTimesteps"], data["nReprDays"], length(scenarios)))
        results["gpv"][m] = CircularBuffer{Array{Float64,3}}(data["CircularBufferSize"]); push!(results["gpv"][m], zeros(data["nTimesteps"], data["nReprDays"], length(scenarios)))
        results["d_ELA_max"][m] = CircularBuffer{Array{Float64,3}}(data["CircularBufferSize"]); push!(results["d_ELA_max"][m], zeros(data["nTimesteps"], data["nReprDays"], length(scenarios)))
        results["d_VOLL_max"][m] = CircularBuffer{Array{Float64,3}}(data["CircularBufferSize"]); push!(results["d_VOLL_max"][m], zeros(data["nTimesteps"], data["nReprDays"], length(scenarios)))
        results["ch"][m] = CircularBuffer{Array{Float64,3}}(data["CircularBufferSize"]); push!(results["ch"][m], zeros(data["nTimesteps"], data["nReprDays"], length(scenarios)))
        results["dis"][m] = CircularBuffer{Array{Float64,3}}(data["CircularBufferSize"]); push!(results["dis"][m], zeros(data["nTimesteps"], data["nReprDays"], length(scenarios))) 
        results["D_CfD"][m] = Dict()
        results["D_CfD_scaled"][m] = Dict()
        results["D_AO"][m] = Dict()
        
        local_pairs = [(m, g) for g in agents[:GensCfD]]  # only relevant pairs for this consumer
        for pair in local_pairs
            results["D_CfD"][m][pair] = CircularBuffer{Float64}(data["CircularBufferSize"])
            push!(results["D_CfD"][m][pair], 0.0)
            results["D_CfD_scaled"][m][pair] = CircularBuffer{Float64}(data["CircularBufferSize"])
            push!(results["D_CfD_scaled"][m][pair], 0.0)
        end

        local_pairs = [(m, g) for g in agents[:GensAO]]  # only relevant pairs for this consumer
        for pair in local_pairs
            results["D_AO"][m][pair] = CircularBuffer{Float64}(data["CircularBufferSize"])
            push!(results["D_AO"][m][pair], 0.0)
        end
    end

    for m in agents[:Gen]
        results["cap"][m] = CircularBuffer{Float64}(data["CircularBufferSize"])
        push!(results["cap"][m], 0.0)
    end

    for m in agents[:GensCfD]
        results["D_CfD"][m] = Dict()
        results["D_CfD_scaled"][m] = Dict()
        local_pairs = [(c, m) for c in agents[:Cons]]
        for pair in local_pairs
            results["D_CfD"][m][pair] = CircularBuffer{Float64}(data["CircularBufferSize"])
            push!(results["D_CfD"][m][pair], 0.0)
            results["D_CfD_scaled"][m][pair] = CircularBuffer{Float64}(data["CircularBufferSize"])
            push!(results["D_CfD_scaled"][m][pair], 0.0)
        end
    end

    for m in agents[:GensAO]
        results["D_AO"][m] = Dict()
        local_pairs = [(c, m) for c in agents[:Cons]]
        for pair in local_pairs
            results["D_AO"][m][pair] = CircularBuffer{Float64}(data["CircularBufferSize"])
            push!(results["D_AO"][m][pair], 0.0)
        end
    end

 
    # Prices
    results["λ"] = Dict()
    results["λ"]["EOM"] = CircularBuffer{Array{Float64,3}}(data["CircularBufferSize"]) 
    push!(results["λ"]["EOM"], zeros(data["nTimesteps"], data["nReprDays"], length(scenarios)))

    results["λ"]["CfD"] = Dict()
    for pair in CfD_PAIRS
        results["λ"]["CfD"][pair] = CircularBuffer{Float64}(data["CircularBufferSize"])
        push!(results["λ"]["CfD"][pair], 0.0)  # initial zero
    end

    #initialize premium for AO contract
    results["AO_premium"] = Dict()
    for pair in AO_PAIRS
        results["AO_premium"][pair] = CircularBuffer{Float64}(data["CircularBufferSize"])
        push!(results["AO_premium"][pair] , 0.1)  # initial zero
    end

    #initialize average EOM price used for AO
    results["λ"]["EOMaveragedforAO"] = CircularBuffer{Array{Float64}}(data["CircularBufferSize"])
    push!(results["λ"]["EOMaveragedforAO"], zeros(length(scenarios)))

    # ADMM data
    ADMM["Imbalances"] = Dict()
    ADMM["Imbalances"]["EOM"] = CircularBuffer{Array{Float64,3}}(data["CircularBufferSize"])
    push!(ADMM["Imbalances"]["EOM"], zeros(data["nTimesteps"], data["nReprDays"], length(scenarios)))
    ADMM["Imbalances"]["CfD"] = Dict()
    for pair in CfD_PAIRS
        ADMM["Imbalances"]["CfD"][pair] = CircularBuffer{Float64}(data["CircularBufferSize"])
        push!(ADMM["Imbalances"]["CfD"][pair], 0.0)  # initial zero
    end

    ADMM["Imbalances"]["AO"] = Dict()
    for pair in AO_PAIRS
        ADMM["Imbalances"]["AO"][pair] = CircularBuffer{Float64}(data["CircularBufferSize"])
        push!(ADMM["Imbalances"]["AO"][pair], 0.0)  # initial zero
    end

    ADMM["Residuals"] = Dict()
    ADMM["Residuals"]["Primal"] = Dict()
    ADMM["Residuals"]["Primal"]["EOM"] = CircularBuffer{Float64}(data["CircularBufferSize"])
    push!(ADMM["Residuals"]["Primal"]["EOM"], 0.0)
    ADMM["Residuals"]["Primal"]["CfD"] = Dict()
    for pair in CfD_PAIRS
        ADMM["Residuals"]["Primal"]["CfD"][pair] = CircularBuffer{Float64}(data["CircularBufferSize"])
        push!(ADMM["Residuals"]["Primal"]["CfD"][pair], 0.0)  # initial zero
    end
    ADMM["Residuals"]["Primal"]["AO"] = Dict()
    for pair in AO_PAIRS
        ADMM["Residuals"]["Primal"]["AO"][pair] = CircularBuffer{Float64}(data["CircularBufferSize"])
        push!(ADMM["Residuals"]["Primal"]["AO"][pair], 0.0)  # initial zero
    end

    ADMM["Residuals"]["Dual"] = Dict()
    ADMM["Residuals"]["Dual"]["EOM"] = CircularBuffer{Float64}(data["CircularBufferSize"])
    push!(ADMM["Residuals"]["Dual"]["EOM"], 0.0)
    ADMM["Residuals"]["Dual"]["CfD"] = Dict()
    for pair in CfD_PAIRS
        ADMM["Residuals"]["Dual"]["CfD"][pair] = CircularBuffer{Float64}(data["CircularBufferSize"])
        push!(ADMM["Residuals"]["Dual"]["CfD"][pair], 0.0)  # initial zero
    end
    ADMM["Residuals"]["Dual"]["AO"] = Dict()
    for pair in AO_PAIRS
        ADMM["Residuals"]["Dual"]["AO"][pair] = CircularBuffer{Float64}(data["CircularBufferSize"])
        push!(ADMM["Residuals"]["Dual"]["AO"][pair], 0.0)  # initial zero
    end

    ADMM["Tolerance"] = Dict()
    ADMM["Tolerance"]["EOM"] = data["epsilon_EOM"]
    ADMM["Tolerance"]["CfD"] = data["epsilon_CfD"]
    ADMM["Tolerance"]["PPA"] = data["epsilon_CfD"]   # CfD/Pool both use PPA key in ADMM loops; same tolerance
    ADMM["Tolerance"]["PPA"] = data["epsilon_CfD"]   # CfD/Pool use PPA key in ADMM loops
    ADMM["Tolerance"]["AO"] = data["epsilon_AO"]

    ADMM["ρ"] = Dict()
    ADMM["ρ"]["EOM"] = CircularBuffer{Float64}(data["CircularBufferSize"]) 
    push!(ADMM["ρ"]["EOM"], data["rho_EOM"])
    ADMM["ρ"]["CfD"] = Dict()
    for pair in CfD_PAIRS
        ADMM["ρ"]["CfD"][pair] = CircularBuffer{Float64}(data["CircularBufferSize"])
        push!(ADMM["ρ"]["CfD"][pair], data["rho_CfD"])
    end

    ADMM["ρ"]["AO"] = Dict()
    for pair in AO_PAIRS
        ADMM["ρ"]["AO"][pair] = CircularBuffer{Float64}(data["CircularBufferSize"])
        push!(ADMM["ρ"]["AO"][pair], data["rho_AO"])
    end

    ADMM["n_iter"] = 1
    ADMM["walltime"] = 0

    # Per-iteration diagnostics (prices, duals, imbalances) for debugging
    ADMM["iter_diagnostics"] = []

    return results, ADMM
end
