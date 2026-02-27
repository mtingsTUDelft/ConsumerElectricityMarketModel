function build_consumer_agent!(mod::Model, global_AF_dict::Dict{String, Array{Float64,3}}, consumer_id::String, data::Dict, is_risk::Bool, CfD_market_active::Bool, Pool_market_active::Bool, AO_market_active::Bool)
    # Extract sets

    JH = mod.ext[:sets][:JH]
    JD = mod.ext[:sets][:JD]
    JY = mod.ext[:sets][:JY]

    # Extract time series data
    D = mod.ext[:timeseries][:D] 
    d_ELA_max = mod.ext[:timeseries][:d_ELA_max]
    d_VOLL_max = mod.ext[:timeseries][:d_VOLL_max]
    PV_AF = mod.ext[:timeseries][:PV_AF]

    # Extract parameters
    ICpv        = mod.ext[:parameters][:ICpv] 
    PV_cap_max  = mod.ext[:parameters][:PV_cap_max] 
    ICs         = mod.ext[:parameters][:ICs] 
    Storage_cap_max = mod.ext[:parameters][:Storage_cap_max] 
    ICinvs      = mod.ext[:parameters][:ICinvs] 
    ICinvpv     = mod.ext[:parameters][:ICinvpv] 
    EC          = mod.ext[:parameters][:EC] 
    ED          = mod.ext[:parameters][:ED]   
    Decay       = mod.ext[:parameters][:Decay] 
    VOLL        = mod.ext[:parameters][:VOLL]            
    wwith       = mod.ext[:parameters][:wwith]                                   
    winj        = mod.ext[:parameters][:winj]      
    γ           = mod.ext[:parameters][:γ] # weight of expected revenues and CVAR
    β           = mod.ext[:parameters][:β] # risk aversion parametrization   
    P           = mod.ext[:parameters][:P] # probability of each scenario 
    W           = mod.ext[:parameters][:W] # weights for representative days [jd, jy]                   

    # Create variables
    g          = mod.ext[:variables][:g]        = @variable(mod, [jh=JH, jd=JD, jy=JY], base_name="generation") # generation is negative for consumers
    gpv        = mod.ext[:variables][:gpv]      = @variable(mod, [jh=JH, jd=JD, jy=JY], base_name="pv_generation", lower_bound = 0) 
    ch         = mod.ext[:variables][:ch]       = @variable(mod, [jh=JH, jd=JD, jy=JY], base_name="charge", lower_bound = 0) 
    dis        = mod.ext[:variables][:dis]      = @variable(mod, [jh=JH, jd=JD, jy=JY], base_name="discharge", lower_bound = 0) 
    e          = mod.ext[:variables][:e]        = @variable(mod, [jh=JH, jd=JD, jy=JY], base_name="storage_energy", lower_bound = 0)
    d_ELA      = mod.ext[:variables][:d_ELA]    = @variable(mod, [jh=JH, jd=JD, jy=JY], lower_bound=0, base_name="elastic_demand") 
    d_VOLL     = mod.ext[:variables][:d_VOLL]   = @variable(mod, [jh=JH, jd=JD, jy=JY], lower_bound=0, base_name="demand_at_VOLL") 
    w_off_p    = mod.ext[:variables][:w_off_p]  = @variable(mod, [jh=JH, jd=JD, jy=JY], lower_bound=0, base_name="withdrawal") 
    w_inj_p    = mod.ext[:variables][:w_inj_p]  = @variable(mod, [jh=JH, jd=JD, jy=JY], lower_bound=0, base_name="injection") 

    storage_cap    = mod.ext[:variables][:storage_cap]    = @variable(mod, base_name="storage_capacity", lower_bound = 0) 
    inverter_cap_s = mod.ext[:variables][:inverter_cap_s] = @variable(mod, base_name="inverter_capacity_storage", lower_bound = 0) 
    inverter_cap_pv= mod.ext[:variables][:inverter_cap_pv]= @variable(mod, base_name="inverter_capacity_pv", lower_bound = 0) 
    pv_cap         = mod.ext[:variables][:pv_cap]         = @variable(mod, base_name="pv_capacity", lower_bound = 0)

    profit_EOM = mod.ext[:expressions][:profit] = @expression(mod, [jy = JY], 0            
    )
    penalty_EOM = mod.ext[:expressions][:penalty_EOM] = @expression(mod, 0)

    mod.ext[:objective] = @objective(mod, Max, 0)




    if CfD_market_active
        println("CfD market active for consumer ", consumer_id)
        mod.ext[:parameters][:S] = Dict(pair => sum(W[jd, jy] * (sum(CfD_AF[pair][jh, jd, jy] for jh in JH)/length(JH)) for jd in JD, jy in JY)  for pair in local_CfD_PAIRS)
        S = mod.ext[:parameters][:S]

        CfD_PAIRS = mod.ext[:sets][:CfD_PAIRS]
        local_CfD_PAIRS = [(c, g) for (c, g) in CfD_PAIRS if c == consumer_id]
        # Build a lookup table for AFs for relevant pairs only
        CfD_AF = Dict{Tuple{String,String}, Any}()
        for (c, generator_id) in local_CfD_PAIRS
            CfD_AF[(c, generator_id)] = global_AF_dict[generator_id]
        end
        mod.ext[:timeseries][:CfD_AF] = CfD_AF

        # CfD-related variables
        D_CfD      = mod.ext[:variables][:D_CfD]    = @variable(mod, [cfd_pair = local_CfD_PAIRS], upper_bound = 0, base_name="cfd_demand")
        profit_CfD = mod.ext[:expressions][:profitCfDutility] = @expression(mod, [jy = JY], 0)
        penalty_CfD = mod.ext[:expressions][:penalty_CfD] = @expression(mod, 0)

    elseif Pool_market_active
        println("Pool market active for consumer ", consumer_id)
        # Build a lookup table for AFs for relevant pairs only
        CfD_AF = Dict{Tuple{String,String}, Any}()
        for (c, generator_id) in local_CfD_PAIRS
            CfD_AF[(c, generator_id)] = global_AF_dict[generator_id]
        end
        mod.ext[:timeseries][:CfD_AF] = CfD_AF
        D_Pool      = mod.ext[:variables][:D_Pool]    = @variable(mod, upper_bound = 0, base_name="pool_demand")
        profit_Pool = mod.ext[:expressions][:profitPoolutility] = @expression(mod, [jy = JY], 0)
        penalty_Pool = mod.ext[:expressions][:penalty_Pool] = @expression(mod, 0)
    else 
        println("No CfD/Pool market active for consumer ", consumer_id)
    end 

    if AO_market_active
        AO_PAIRS = mod.ext[:sets][:AO_PAIRS]
        local_AO_PAIRS = [(c, g) for (c, g) in AO_PAIRS if c == consumer_id]
        println("AO market active for consumer ", consumer_id)
        D_AO      = mod.ext[:variables][:D_AO]    = @variable(mod, [ao_pair = local_AO_PAIRS], upper_bound = 0, base_name="ao_demand") # in GWh; consumer D_AO ≤ 0, option quantity Q = -D_AO
        profit_AO = mod.ext[:expressions][:profitAOutility] = @expression(mod, [jy = JY], 0)
        penalty_AO = mod.ext[:expressions][:penalty_AO] = @expression(mod, 0)
        # Option quantity (-D_AO) cannot exceed consumer's peak demand over all (jh, jd, jy). So D_AO >= -maximum(D).
        peak_D = maximum(D)
        mod.ext[:constraints][:AO_max] = @constraint(mod, [pair in local_AO_PAIRS], D_AO[pair] >= -peak_D)

    else
            println("No AO market active for consumer ", consumer_id)
    end
        
    
    if is_risk
        print("risk active for consumer", consumer_id)
        α = mod.ext[:variables][:α] = @variable(mod, base_name="VAR")
        u = mod.ext[:variables][:u] = @variable(mod, [jy = JY], lower_bound = 0, base_name = "tail profit difference") 
        CVAR = mod.ext[:expressions][:CVAR] = @expression(mod,
        α - ((1/β) * sum(P[jy] * u[jy] for jy in JY)))

        if CfD_market_active && AO_market_active
            if γ < 1
                mod.ext[:constraints][:VAR_threshold] = @constraint(mod, [jy = JY],
                    α - (profit_EOM[jy]+profit_CfD[jy]+profit_AO[jy]) <= u[jy] )
            end  
        elseif Pool_market_active && AO_market_active
            if γ < 1
                mod.ext[:constraints][:VAR_threshold] = @constraint(mod, [jy = JY],
                    α - (profit_EOM[jy]+profit_Pool[jy]+profit_AO[jy]) <= u[jy] )
            end  
        elseif CfD_market_active 
            if γ < 1
                mod.ext[:constraints][:VAR_threshold] = @constraint(mod, [jy = JY],
                    α - (profit_EOM[jy]+profit_CfD[jy]) <= u[jy] )
            end  
        elseif Pool_market_active
            if γ < 1
                mod.ext[:constraints][:VAR_threshold] = @constraint(mod, [jy = JY],
                    α - (profit_EOM[jy]+profit_Pool[jy]) <= u[jy] )
            end  
        elseif AO_market_active
            if γ < 1
                mod.ext[:constraints][:VAR_threshold] = @constraint(mod, [jy = JY],
                    α - (profit_EOM[jy]+profit_AO[jy]) <= u[jy] )
            end  
        
        else
            if γ < 1
                mod.ext[:constraints][:VAR_threshold] = @constraint(mod, [jy = JY],
                    α - (profit_EOM[jy]) <= u[jy] )
            end  
        end  
    end

    mod.ext[:constraints][:demand_balance] = @constraint(mod, [jh=JH, jd=JD, jy=JY],
        g[jh, jd, jy] == gpv[jh, jd, jy] + dis[jh, jd, jy] - ch[jh, jd, jy] - d_ELA[jh, jd, jy] - d_VOLL[jh, jd, jy]
    )

    #PV constraints
    mod.ext[:constraints][:pv_capacity_limit] = @constraint(mod,
    pv_cap ==  PV_cap_max
    )

    mod.ext[:constraints][:pv_generation_limit] = @constraint(mod, [jh=JH, jd=JD, jy=JY],
    gpv[jh, jd, jy] <= PV_AF[jh, jd, jy] * pv_cap
    )


    mod.ext[:constraints][:gen_inverterpv] = @constraint(mod, [jh=JH, jd=JD, jy=JY],
        inverter_cap_pv >= gpv[jh, jd, jy]
    )

    # Storage limits and dynamics
    mod.ext[:constraints][:storage_capacity_limit] = @constraint(mod,
        storage_cap ==  Storage_cap_max
    )



    mod.ext[:constraints][:battery_balance] = @constraint(mod, [jd=JD, jy=JY, t in JH[2:end]],
        e[t, jd, jy] == Decay * e[t-1, jd, jy] + ch[t, jd, jy] * EC - dis[t, jd, jy] / ED
    )
    mod.ext[:constraints][:battery_init] = @constraint(mod, [jd=JD, jy=JY],
        e[1, jd, jy] == storage_cap / 2
    )
    mod.ext[:constraints][:battery_end] = @constraint(mod, [jd=JD, jy=JY],
        e[last(JH), jd, jy] == storage_cap / 2
    )

    mod.ext[:constraints][:energy_capacity_limit] = @constraint(mod, [jh=JH, jd=JD, jy=JY],
        e[jh, jd, jy] <= storage_cap
    )
    mod.ext[:constraints][:charge_inverter_limit] = @constraint(mod, [jh=JH, jd=JD, jy=JY],
       ch[jh, jd, jy] <= inverter_cap_s
    )
    mod.ext[:constraints][:discharge_inverter_limit] = @constraint(mod, [jh=JH, jd=JD, jy=JY],
        dis[jh, jd, jy] <= inverter_cap_s
    )
    mod.ext[:constraints][:cap_inverter_ratio] = @constraint(mod,
        storage_cap >= inverter_cap_s
    )

    # Physical balance
    mod.ext[:constraints][:physical_balance] = @constraint(mod, [jh=JH, jd=JD, jy=JY],
        d_ELA[jh, jd, jy] + d_VOLL[jh, jd, jy] - gpv[jh, jd, jy] + ch[jh, jd, jy] - dis[jh, jd, jy] ==
        w_off_p[jh, jd, jy] - w_inj_p[jh, jd, jy]
    )

    # Demand & withdrawal limits
    mod.ext[:constraints][:d_ela_limit] = @constraint(mod, [jh=JH, jd=JD, jy=JY],
        d_ELA[jh, jd, jy] <= d_ELA_max[jh, jd, jy]
    )
    mod.ext[:constraints][:d_voll_limit] = @constraint(mod, [jh=JH, jd=JD, jy=JY],
        d_VOLL[jh, jd, jy] <= d_VOLL_max[jh, jd, jy]
    )
    mod.ext[:constraints][:c_capwith] = @constraint(mod, [jh=JH, jd=JD, jy=JY],
        wwith - w_off_p[jh, jd, jy] >= 0
    )

    mod.ext[:constraints][:c_capinj] = @constraint(mod, [jh=JH, jd=JD, jy=JY],
        winj - w_inj_p[jh, jd, jy] >= 0
    )

    return mod

end
