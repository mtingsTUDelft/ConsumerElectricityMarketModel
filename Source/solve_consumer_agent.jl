function solve_consumer_agent_EOM!(mod::Model, consumer_id::String, is_risk::Bool)
    set_optimizer_attribute(mod, "OutputFlag", 0)

    # Sets
    JH = mod.ext[:sets][:JH]
    JD = mod.ext[:sets][:JD]
    JY = mod.ext[:sets][:JY]

    # Time series
    d_ELA_max = mod.ext[:timeseries][:d_ELA_max]
    d_VOLL_max = mod.ext[:timeseries][:d_VOLL_max]
    PV_AF = mod.ext[:timeseries][:PV_AF]

    # Parameters
    λ_EOM       = mod.ext[:parameters][:λ_EOM] 
    g_bar       = mod.ext[:parameters][:g_bar] 
    ρ_EOM       = mod.ext[:parameters][:ρ_EOM] 
    ICpv = mod.ext[:parameters][:ICpv] 
    PV_cap_max = mod.ext[:parameters][:PV_cap_max] 
    ICs = mod.ext[:parameters][:ICs] 
    Storage_cap_max = mod.ext[:parameters][:Storage_cap_max] 
    ICinvs = mod.ext[:parameters][:ICinvs] 
    ICinvpv = mod.ext[:parameters][:ICinvpv] 
    EC = mod.ext[:parameters][:EC] 
    ED = mod.ext[:parameters][:ED]   
    Decay = mod.ext[:parameters][:Decay] 
    VOLL = mod.ext[:parameters][:VOLL]            
    wwith = mod.ext[:parameters][:wwith]                                   
    winj = mod.ext[:parameters][:winj]      
    γ           = mod.ext[:parameters][:γ] # weight of expected revenues and CVAR
    β           = mod.ext[:parameters][:β] # risk aversion parametrization   
    P           = mod.ext[:parameters][:P] # probability of each scenario 
    W           = mod.ext[:parameters][:W] # weights for representative days [jd, jy]                              

    # Variables
    g = mod.ext[:variables][:g]
    pv_cap = mod.ext[:variables][:pv_cap]
    gpv = mod.ext[:variables][:gpv]
    storage_cap = mod.ext[:variables][:storage_cap]
    inverter_cap_s = mod.ext[:variables][:inverter_cap_s]
    inverter_cap_pv = mod.ext[:variables][:inverter_cap_pv]
    ch = mod.ext[:variables][:ch]
    dis = mod.ext[:variables][:dis]
    e = mod.ext[:variables][:e]
    d_ELA = mod.ext[:variables][:d_ELA]
    d_VOLL = mod.ext[:variables][:d_VOLL]
    w_off_p = mod.ext[:variables][:w_off_p]
    w_inj_p = mod.ext[:variables][:w_inj_p]

    
    profit_EOM = mod.ext[:expressions][:profit] = @expression(mod, [jy = JY], sum(W[jd, jy] * (
                VOLL * (d_VOLL[jh, jd, jy] + d_ELA[jh, jd, jy])
                -(d_ELA[jh, jd, jy]^2 * VOLL) / max(1e-6, 2 * d_ELA_max[jh, jd, jy])
                + λ_EOM[jh, jd, jy] * g[jh, jd, jy]
            ) for jh in JH, jd in JD)
            
            - pv_cap * ICpv
            - storage_cap * ICs
            - inverter_cap_s * ICinvs
            - inverter_cap_pv * ICinvpv
    ) 
    
    penalty_EOM = mod.ext[:expressions][:penalty_EOM] = @expression(mod, ρ_EOM/2 * (sum(W[jd, jy] * g[jh, jd, jy]^2 for jh in JH, jd in JD, jy in JY) - 2 * sum(W[jd, jy] * g[jh, jd, jy]* g_bar[jh, jd, jy] for jh in JH, jd in JD, jy in JY )))


    if is_risk
                    # Risk-related variables and expressions
        α = mod.ext[:variables][:α]
        u = mod.ext[:variables][:u]
        CVAR = mod.ext[:expressions][:CVAR] = @expression(mod,
            α - ((1/β) * sum(P[jy] * u[jy] for jy in JY)))

        
        mod.ext[:objective] = @objective(mod, Max,
            γ * sum(P[jy] * profit_EOM[jy] for jy in JY) + (1 - γ) * CVAR
            - penalty_EOM
        )
        if γ < 1
            for jy in JY
                delete(mod, mod.ext[:constraints][:VAR_threshold][jy])
            end

            
            mod.ext[:constraints][:VAR_threshold] = @constraint(mod, [jy = JY],
            α - profit_EOM[jy] <= u[jy] )
        end
        #end

    else
        # Objective
        mod.ext[:objective] = @objective(mod, Max,
            + sum(P[jy] * profit_EOM[jy] for jy in JY)
            - penalty_EOM
        )
    end

    optimize!(mod)
    #=
    println("Termination status Consumer: ", termination_status(mod))
    println("Primal status: ", primal_status(mod))
    println("Dual status: ", dual_status(mod))
     =#
    return mod
end


function solve_consumer_agent_CfD!(mod::Model, consumer_id::String, is_risk::Bool, PPA_market_active::Bool)
    set_optimizer_attribute(mod, "OutputFlag", 0)

    # Sets
    JH = mod.ext[:sets][:JH]
    JD = mod.ext[:sets][:JD]
    JY = mod.ext[:sets][:JY]
    PPA_PAIRS = mod.ext[:sets][:PPA_PAIRS]
    PPA_PAIRS_CONSUMER = [(c, g) for (c, g) in PPA_PAIRS if c == consumer_id]

    # Time series
    d_ELA_max = mod.ext[:timeseries][:d_ELA_max]
    d_VOLL_max = mod.ext[:timeseries][:d_VOLL_max]
    PV_AF = mod.ext[:timeseries][:PV_AF]
    PPA_AF = mod.ext[:timeseries][:PPA_AF]

    # Parameters
    λ_EOM       = mod.ext[:parameters][:λ_EOM] 
    λ_CfD       = mod.ext[:parameters][:λ_CfD] 
    λ_AO        = mod.ext[:parameters][:λ_AO] #fixed exogenously
    g_bar       = mod.ext[:parameters][:g_bar] 
    g_bar_CfD   = mod.ext[:parameters][:g_bar_CfD] 
    g_bar_AO    = mod.ext[:parameters][:g_bar_AO] 
    premium_AO  = mod.ext[:parameters][:premium_AO] #this is adjusted every iteration
    ρ_EOM       = mod.ext[:parameters][:ρ_EOM] 
    ρ_CfD       = mod.ext[:parameters][:ρ_CfD] 
    ρ_AO        = mod.ext[:parameters][:ρ_AO] 
    ICpv = mod.ext[:parameters][:ICpv] 
    PV_cap_max = mod.ext[:parameters][:PV_cap_max] 
    ICs = mod.ext[:parameters][:ICs] 
    Storage_cap_max = mod.ext[:parameters][:Storage_cap_max] 
    ICinvs = mod.ext[:parameters][:ICinvs] 
    ICinvpv = mod.ext[:parameters][:ICinvpv] 
    EC = mod.ext[:parameters][:EC] 
    ED = mod.ext[:parameters][:ED]   
    Decay = mod.ext[:parameters][:Decay] 
    VOLL = mod.ext[:parameters][:VOLL]            
    wwith = mod.ext[:parameters][:wwith]                                   
    winj = mod.ext[:parameters][:winj]      
    γ           = mod.ext[:parameters][:γ] # weight of expected revenues and CVAR
    β           = mod.ext[:parameters][:β] # risk aversion parametrization   
    P           = mod.ext[:parameters][:P] # probability of each scenario 
    W           = mod.ext[:parameters][:W] # weights for representative days [jd, jy]                              

    # Variables
    g = mod.ext[:variables][:g]
    pv_cap = mod.ext[:variables][:pv_cap]
    gpv = mod.ext[:variables][:gpv]
    storage_cap = mod.ext[:variables][:storage_cap]
    inverter_cap_s = mod.ext[:variables][:inverter_cap_s]
    inverter_cap_pv = mod.ext[:variables][:inverter_cap_pv]
    ch = mod.ext[:variables][:ch]
    dis = mod.ext[:variables][:dis]
    e = mod.ext[:variables][:e]
    d_ELA = mod.ext[:variables][:d_ELA]
    d_VOLL = mod.ext[:variables][:d_VOLL]
    w_off_p = mod.ext[:variables][:w_off_p]
    w_inj_p = mod.ext[:variables][:w_inj_p]


    
    S = mod.ext[:parameters][:S]
    
    profit_EOM = mod.ext[:expressions][:profit] = @expression(mod, [jy = JY], sum(W[jd, jy] * (
                VOLL * (d_VOLL[jh, jd, jy] + d_ELA[jh, jd, jy])
                -(d_ELA[jh, jd, jy]^2 * VOLL) / (2 * (d_ELA_max[jh, jd, jy] ))
                + λ_EOM[jh, jd, jy] * g[jh, jd, jy]
            ) for jh in JH, jd in JD)
            
            - pv_cap * ICpv
            - storage_cap * ICs
            - inverter_cap_s * ICinvs
            - inverter_cap_pv * ICinvpv
    ) 
    penalty_EOM = mod.ext[:expressions][:penalty_EOM] = @expression(mod, ρ_EOM/2 * (sum(W[jd, jy] * g[jh, jd, jy]^2 for jh in JH, jd in JD, jy in JY) - 2 * sum(W[jd, jy] * g[jh, jd, jy]* g_bar[jh, jd, jy] for jh in JH, jd in JD, jy in JY )))

    if PPA_market_active
        D_PPA = mod.ext[:variables][:D_PPA]
        usage_PPA = mod.ext[:variables][:usage_PPA]
        profit_PPA = mod.ext[:expressions][:profitPPAutility] = @expression(mod, [jy = JY], sum(W[jd, jy] * (λ_PPA[(c, g)] * D_PPA[(c, g)] * PPA_AF[(c, g)][jh, jd, jy]) for jh in JH, jd in JD, (c, g) in PPA_PAIRS_CONSUMER))
        penalty_PPA = mod.ext[:expressions][:penalty_PPA] = @expression(mod, sum(ρ_PPA[(c, g)]/2 * (D_PPA[(c, g)] * S[(c, g)] - g_bar_PPA[(c, g)])^2 for (c, g) in PPA_PAIRS_CONSUMER))

        if is_risk
            α = mod.ext[:variables][:α]
            u = mod.ext[:variables][:u]
            CVAR = mod.ext[:expressions][:CVAR] = @expression(mod,
                α - ((1/β) * sum(P[jy] * u[jy] for jy in JY)))
            
            mod.ext[:objective] = @objective(mod, Max,
                 γ * sum(P[jy] * (profit_EOM[jy] + profit_PPA[jy]) for jy in JY)  + (1 - γ) * CVAR
                - penalty_EOM
                - penalty_PPA
            )
            if γ < 1
                for jy in JY
                    delete(mod, mod.ext[:constraints][:VAR_threshold][jy])
                end

                mod.ext[:constraints][:VAR_threshold] = @constraint(mod, [jy = JY],
                α - (profit_EOM[jy] + profit_PPA[jy]) <= u[jy] )
            end

        else
            # Objective
            mod.ext[:objective] = @objective(mod, Max,
                sum(P[jy] * (profit_EOM[jy] + profit_PPA[jy]) for jy in JY)
                - penalty_EOM
                - penalty_PPA
            )
        end
    else #not PPA market active
        if is_risk
                        # Risk-related variables and expressions
            α = mod.ext[:variables][:α]
            u = mod.ext[:variables][:u]
            CVAR = mod.ext[:expressions][:CVAR] = @expression(mod,
                α - ((1/β) * sum(P[jy] * u[jy] for jy in JY)))

            
            mod.ext[:objective] = @objective(mod, Max,
                γ * sum(P[jy] * profit_EOM[jy] for jy in JY) + (1 - γ) * CVAR
                - penalty_EOM
            )
            if γ < 1
                for jy in JY
                    delete(mod, mod.ext[:constraints][:VAR_threshold][jy])
                end

                
                mod.ext[:constraints][:VAR_threshold] = @constraint(mod, [jy = JY],
                α - profit_EOM[jy] <= u[jy] )
            end
            #end

        else
            # Objective
            mod.ext[:objective] = @objective(mod, Max,
                + sum(P[jy] * profit_EOM[jy] for jy in JY)
                - penalty_EOM
            )
        end
    end
    # Build feasibility relaxation as a new model

    optimize!(mod)
    #=
    println("Termination status Consumer: ", termination_status(mod))
    println("Primal status: ", primal_status(mod))
    println("Dual status: ", dual_status(mod))
    =#
    return mod
end


function solve_consumer_agent_Pool!(mod::Model, consumer_id::String, is_risk::Bool, PPA_market_active::Bool)
    set_optimizer_attribute(mod, "OutputFlag", 0)

    # Sets
    JH = mod.ext[:sets][:JH]
    JD = mod.ext[:sets][:JD]
    JY = mod.ext[:sets][:JY]
    PPA_PAIRS = mod.ext[:sets][:PPA_PAIRS]
    PPA_PAIRS_CONSUMER = [(c, g) for (c, g) in PPA_PAIRS if c == consumer_id]

    # Time series
    d_ELA_max = mod.ext[:timeseries][:d_ELA_max]
    d_VOLL_max = mod.ext[:timeseries][:d_VOLL_max]
    PV_AF = mod.ext[:timeseries][:PV_AF]
    PPA_AF = mod.ext[:timeseries][:PPA_AF]

    # Parameters
    λ_EOM       = mod.ext[:parameters][:λ_EOM] 
    λ_CfD       = mod.ext[:parameters][:λ_CfD] 
    λ_AO        = mod.ext[:parameters][:λ_AO] #fixed exogenously
    g_bar       = mod.ext[:parameters][:g_bar] 
    g_bar_CfD   = mod.ext[:parameters][:g_bar_CfD] 
    g_bar_AO    = mod.ext[:parameters][:g_bar_AO] 
    premium_AO  = mod.ext[:parameters][:premium_AO] #this is adjusted every iteration
    ρ_EOM       = mod.ext[:parameters][:ρ_EOM] 
    ρ_CfD       = mod.ext[:parameters][:ρ_CfD] 
    ρ_AO        = mod.ext[:parameters][:ρ_AO] 
    ICpv = mod.ext[:parameters][:ICpv] 
    PV_cap_max = mod.ext[:parameters][:PV_cap_max] 
    ICs = mod.ext[:parameters][:ICs] 
    Storage_cap_max = mod.ext[:parameters][:Storage_cap_max] 
    ICinvs = mod.ext[:parameters][:ICinvs] 
    ICinvpv = mod.ext[:parameters][:ICinvpv] 
    EC = mod.ext[:parameters][:EC] 
    ED = mod.ext[:parameters][:ED]   
    Decay = mod.ext[:parameters][:Decay] 
    VOLL = mod.ext[:parameters][:VOLL]            
    wwith = mod.ext[:parameters][:wwith]                                   
    winj = mod.ext[:parameters][:winj]      
    γ           = mod.ext[:parameters][:γ] # weight of expected revenues and CVAR
    β           = mod.ext[:parameters][:β] # risk aversion parametrization   
    P           = mod.ext[:parameters][:P] # probability of each scenario 
    W           = mod.ext[:parameters][:W] # weights for representative days [jd, jy]                              

    # Variables
    g = mod.ext[:variables][:g]
    pv_cap = mod.ext[:variables][:pv_cap]
    gpv = mod.ext[:variables][:gpv]
    storage_cap = mod.ext[:variables][:storage_cap]
    inverter_cap_s = mod.ext[:variables][:inverter_cap_s]
    inverter_cap_pv = mod.ext[:variables][:inverter_cap_pv]
    ch = mod.ext[:variables][:ch]
    dis = mod.ext[:variables][:dis]
    e = mod.ext[:variables][:e]
    d_ELA = mod.ext[:variables][:d_ELA]
    d_VOLL = mod.ext[:variables][:d_VOLL]
    w_off_p = mod.ext[:variables][:w_off_p]
    w_inj_p = mod.ext[:variables][:w_inj_p]


    
    S = mod.ext[:parameters][:S]
    
    profit_EOM = mod.ext[:expressions][:profit] = @expression(mod, [jy = JY], sum(W[jd, jy] * (
                VOLL * (d_VOLL[jh, jd, jy] + d_ELA[jh, jd, jy])
                -(d_ELA[jh, jd, jy]^2 * VOLL) / (2 * (d_ELA_max[jh, jd, jy] ))
                + λ_EOM[jh, jd, jy] * g[jh, jd, jy]
            ) for jh in JH, jd in JD)
            
            - pv_cap * ICpv
            - storage_cap * ICs
            - inverter_cap_s * ICinvs
            - inverter_cap_pv * ICinvpv
    ) 
    penalty_EOM = mod.ext[:expressions][:penalty_EOM] = @expression(mod, ρ_EOM/2 * (sum(W[jd, jy] * g[jh, jd, jy]^2 for jh in JH, jd in JD, jy in JY) - 2 * sum(W[jd, jy] * g[jh, jd, jy]* g_bar[jh, jd, jy] for jh in JH, jd in JD, jy in JY )))

    if PPA_market_active
        D_PPA = mod.ext[:variables][:D_PPA]
        usage_PPA = mod.ext[:variables][:usage_PPA]
        profit_PPA = mod.ext[:expressions][:profitPPAutility] = @expression(mod, [jy = JY], sum(W[jd, jy] * (λ_PPA[(c, g)] * D_PPA[(c, g)] * PPA_AF[(c, g)][jh, jd, jy]) for jh in JH, jd in JD, (c, g) in PPA_PAIRS_CONSUMER))
        penalty_PPA = mod.ext[:expressions][:penalty_PPA] = @expression(mod, sum(ρ_PPA[(c, g)]/2 * (D_PPA[(c, g)] * S[(c, g)] - g_bar_PPA[(c, g)])^2 for (c, g) in PPA_PAIRS_CONSUMER))

        if is_risk
            α = mod.ext[:variables][:α]
            u = mod.ext[:variables][:u]
            CVAR = mod.ext[:expressions][:CVAR] = @expression(mod,
                α - ((1/β) * sum(P[jy] * u[jy] for jy in JY)))
            
            mod.ext[:objective] = @objective(mod, Max,
                 γ * sum(P[jy] * (profit_EOM[jy] + profit_PPA[jy]) for jy in JY)  + (1 - γ) * CVAR
                - penalty_EOM
                - penalty_PPA
            )
            if γ < 1
                for jy in JY
                    delete(mod, mod.ext[:constraints][:VAR_threshold][jy])
                end

                mod.ext[:constraints][:VAR_threshold] = @constraint(mod, [jy = JY],
                α - (profit_EOM[jy] + profit_PPA[jy]) <= u[jy] )
            end

        else
            # Objective
            mod.ext[:objective] = @objective(mod, Max,
                sum(P[jy] * (profit_EOM[jy] + profit_PPA[jy]) for jy in JY)
                - penalty_EOM
                - penalty_PPA
            )
        end
    else #not PPA market active
        if is_risk
                        # Risk-related variables and expressions
            α = mod.ext[:variables][:α]
            u = mod.ext[:variables][:u]
            CVAR = mod.ext[:expressions][:CVAR] = @expression(mod,
                α - ((1/β) * sum(P[jy] * u[jy] for jy in JY)))

            
            mod.ext[:objective] = @objective(mod, Max,
                γ * sum(P[jy] * profit_EOM[jy] for jy in JY) + (1 - γ) * CVAR
                - penalty_EOM
            )
            if γ < 1
                for jy in JY
                    delete(mod, mod.ext[:constraints][:VAR_threshold][jy])
                end

                
                mod.ext[:constraints][:VAR_threshold] = @constraint(mod, [jy = JY],
                α - profit_EOM[jy] <= u[jy] )
            end
            #end

        else
            # Objective
            mod.ext[:objective] = @objective(mod, Max,
                + sum(P[jy] * profit_EOM[jy] for jy in JY)
                - penalty_EOM
            )
        end
    end
    # Build feasibility relaxation as a new model

    optimize!(mod)
    #=
    println("Termination status Consumer: ", termination_status(mod))
    println("Primal status: ", primal_status(mod))
    println("Dual status: ", dual_status(mod))
    =#
    return mod
end


function solve_consumer_agent_AO!(mod::Model, consumer_id::String, is_risk::Bool)
    set_optimizer_attribute(mod, "OutputFlag", 0)

    # Sets
    JH = mod.ext[:sets][:JH]
    JD = mod.ext[:sets][:JD]
    JY = mod.ext[:sets][:JY]

    AO_PAIRS = mod.ext[:sets][:AO_PAIRS]
    local_AO_PAIRS = [(c, g) for (c, g) in AO_PAIRS if c == consumer_id]

    # Time series
    d_ELA_max = mod.ext[:timeseries][:d_ELA_max]
    d_VOLL_max = mod.ext[:timeseries][:d_VOLL_max]
    PV_AF = mod.ext[:timeseries][:PV_AF]

    # Parameters
    λ_EOM       = mod.ext[:parameters][:λ_EOM] 
    λ_AO        = mod.ext[:parameters][:λ_AO] # strike price fixed exogenously
    λ_avg       = mod.ext[:parameters][:λ_EOM_scenario_average]
    g_bar       = mod.ext[:parameters][:g_bar] 
    g_bar_AO    = mod.ext[:parameters][:g_bar_AO] 
    premium_AO  = mod.ext[:parameters][:premium_AO] #this is adjusted every iteration
    ρ_EOM       = mod.ext[:parameters][:ρ_EOM] 
    ρ_AO        = mod.ext[:parameters][:ρ_AO] 
    ICpv = mod.ext[:parameters][:ICpv] 
    PV_cap_max = mod.ext[:parameters][:PV_cap_max] 
    ICs = mod.ext[:parameters][:ICs] 
    Storage_cap_max = mod.ext[:parameters][:Storage_cap_max] 
    ICinvs = mod.ext[:parameters][:ICinvs] 
    ICinvpv = mod.ext[:parameters][:ICinvpv] 
    EC = mod.ext[:parameters][:EC] 
    ED = mod.ext[:parameters][:ED]   
    Decay = mod.ext[:parameters][:Decay] 
    VOLL = mod.ext[:parameters][:VOLL]            
    wwith = mod.ext[:parameters][:wwith]                                   
    winj = mod.ext[:parameters][:winj]      
    γ           = mod.ext[:parameters][:γ] # weight of expected revenues and CVAR
    β           = mod.ext[:parameters][:β] # risk aversion parametrization   
    P           = mod.ext[:parameters][:P] # probability of each scenario 
    W           = mod.ext[:parameters][:W] # weights for representative days [jd, jy]                              

    # Variables
    g = mod.ext[:variables][:g]
    pv_cap = mod.ext[:variables][:pv_cap]
    gpv = mod.ext[:variables][:gpv]
    storage_cap = mod.ext[:variables][:storage_cap]
    inverter_cap_s = mod.ext[:variables][:inverter_cap_s]
    inverter_cap_pv = mod.ext[:variables][:inverter_cap_pv]
    ch = mod.ext[:variables][:ch]
    dis = mod.ext[:variables][:dis]
    e = mod.ext[:variables][:e]
    d_ELA = mod.ext[:variables][:d_ELA]
    d_VOLL = mod.ext[:variables][:d_VOLL]
    w_off_p = mod.ext[:variables][:w_off_p]
    w_inj_p = mod.ext[:variables][:w_inj_p]

    
    profit_EOM = mod.ext[:expressions][:profit] = @expression(mod, [jy = JY], sum(W[jd, jy] * (
                VOLL * (d_VOLL[jh, jd, jy] + d_ELA[jh, jd, jy])
                -(d_ELA[jh, jd, jy]^2 * VOLL) / (2 * (d_ELA_max[jh, jd, jy] ))
                + λ_EOM[jh, jd, jy] * g[jh, jd, jy]
            ) for jh in JH, jd in JD)
            
            - pv_cap * ICpv
            - storage_cap * ICs
            - inverter_cap_s * ICinvs
            - inverter_cap_pv * ICinvpv
    ) 
    penalty_EOM = mod.ext[:expressions][:penalty_EOM] = @expression(mod, ρ_EOM/2 * (sum(W[jd, jy] * g[jh, jd, jy]^2 for jh in JH, jd in JD, jy in JY) - 2 * sum(W[jd, jy] * g[jh, jd, jy]* g_bar[jh, jd, jy] for jh in JH, jd in JD, jy in JY )))

    D_AO      = mod.ext[:variables][:D_AO]
    # AO payoff (per unit): consumer receives max(λ_EOM - λ_AO, 0) when EOM price exceeds strike. Consumer D_AO ≤ 0, so option quantity Q = -D_AO ≥ 0.
    #AO_payoff = [max((λ_EOM[jh, jd, jy] - λ_AO), 0.0) for jh in JH, jd in JD, jy in JY]
    # Consumer profit_AO = payoff*Q - premium*Q. With Q = -D_AO: payoff*(-D_AO) + premium*D_AO = (payoff - premium)*Q. premium_AO is the price the consumer pays (≥ 0; ADMM clamps it).
    AO_payoff_jy = [sum(W[jd,jy] * max(λ_EOM[jh,jd,jy] - λ_AO, 0.0) for jh in JH, jd in JD) / sum(W[jd,jy] for jd in JD) for jy in JY]
    profit_AO = mod.ext[:expressions][:profitAOutility] = @expression(mod, [jy = JY], sum(AO_payoff_jy[jy] * -D_AO[(c,g)] + premium_AO[(c,g)] * D_AO[(c,g)]  for (c, g) in local_AO_PAIRS))
    # ADMM penalty: penalize deviation from consensus g_bar (same sign convention as D_AO).
    penalty_AO = mod.ext[:expressions][:penalty_AO] = @expression(mod, sum(ρ_AO[(c, g)]/2 * (D_AO[(c, g)] - g_bar_AO[(c, g)])^2 for (c, g) in local_AO_PAIRS))

 
    if is_risk
        α = mod.ext[:variables][:α]
        u = mod.ext[:variables][:u]
        CVAR = mod.ext[:expressions][:CVAR] = @expression(mod,
            α - ((1/β) * sum(P[jy] * u[jy] for jy in JY)))
        
        mod.ext[:objective] = @objective(mod, Max,
                γ * sum(P[jy] * (profit_EOM[jy] + profit_AO[jy]) for jy in JY)  + (1 - γ) * CVAR
            - penalty_EOM
            - penalty_AO
        )
        if γ < 1
            for jy in JY
                delete(mod, mod.ext[:constraints][:VAR_threshold][jy])
            end

            mod.ext[:constraints][:VAR_threshold] = @constraint(mod, [jy = JY],
            α - (profit_EOM[jy] + profit_AO[jy]) <= u[jy] )
        end

    else
        # Objective
        mod.ext[:objective] = @objective(mod, Max,
            sum(P[jy] * (profit_EOM[jy] + profit_AO[jy]) for jy in JY)
            - penalty_EOM
            - penalty_AO
        )
    end
    
    optimize!(mod)
    #=
    println("Termination status Consumer: ", termination_status(mod))
    println("Primal status: ", primal_status(mod))
    println("Dual status: ", dual_status(mod))
    =#
    return mod
end


function solve_consumer_agent_CfD_AO!(mod::Model, consumer_id::String, is_risk::Bool, PPA_market_active::Bool)
    set_optimizer_attribute(mod, "OutputFlag", 0)

    # Sets
    JH = mod.ext[:sets][:JH]
    JD = mod.ext[:sets][:JD]
    JY = mod.ext[:sets][:JY]
    PPA_PAIRS = mod.ext[:sets][:PPA_PAIRS]
    PPA_PAIRS_CONSUMER = [(c, g) for (c, g) in PPA_PAIRS if c == consumer_id]

    # Time series
    d_ELA_max = mod.ext[:timeseries][:d_ELA_max]
    d_VOLL_max = mod.ext[:timeseries][:d_VOLL_max]
    PV_AF = mod.ext[:timeseries][:PV_AF]
    PPA_AF = mod.ext[:timeseries][:PPA_AF]

    # Parameters
    λ_EOM       = mod.ext[:parameters][:λ_EOM] 
    λ_CfD       = mod.ext[:parameters][:λ_CfD] 
    λ_AO        = mod.ext[:parameters][:λ_AO] #fixed exogenously
    g_bar       = mod.ext[:parameters][:g_bar] 
    g_bar_CfD   = mod.ext[:parameters][:g_bar_CfD] 
    g_bar_AO    = mod.ext[:parameters][:g_bar_AO] 
    premium_AO  = mod.ext[:parameters][:premium_AO] #this is adjusted every iteration
    ρ_EOM       = mod.ext[:parameters][:ρ_EOM] 
    ρ_CfD       = mod.ext[:parameters][:ρ_CfD] 
    ρ_AO        = mod.ext[:parameters][:ρ_AO] 
    ICpv = mod.ext[:parameters][:ICpv] 
    PV_cap_max = mod.ext[:parameters][:PV_cap_max] 
    ICs = mod.ext[:parameters][:ICs] 
    Storage_cap_max = mod.ext[:parameters][:Storage_cap_max] 
    ICinvs = mod.ext[:parameters][:ICinvs] 
    ICinvpv = mod.ext[:parameters][:ICinvpv] 
    EC = mod.ext[:parameters][:EC] 
    ED = mod.ext[:parameters][:ED]   
    Decay = mod.ext[:parameters][:Decay] 
    VOLL = mod.ext[:parameters][:VOLL]            
    wwith = mod.ext[:parameters][:wwith]                                   
    winj = mod.ext[:parameters][:winj]      
    γ           = mod.ext[:parameters][:γ] # weight of expected revenues and CVAR
    β           = mod.ext[:parameters][:β] # risk aversion parametrization   
    P           = mod.ext[:parameters][:P] # probability of each scenario 
    W           = mod.ext[:parameters][:W] # weights for representative days [jd, jy]                              

    # Variables
    g = mod.ext[:variables][:g]
    pv_cap = mod.ext[:variables][:pv_cap]
    gpv = mod.ext[:variables][:gpv]
    storage_cap = mod.ext[:variables][:storage_cap]
    inverter_cap_s = mod.ext[:variables][:inverter_cap_s]
    inverter_cap_pv = mod.ext[:variables][:inverter_cap_pv]
    ch = mod.ext[:variables][:ch]
    dis = mod.ext[:variables][:dis]
    e = mod.ext[:variables][:e]
    d_ELA = mod.ext[:variables][:d_ELA]
    d_VOLL = mod.ext[:variables][:d_VOLL]
    w_off_p = mod.ext[:variables][:w_off_p]
    w_inj_p = mod.ext[:variables][:w_inj_p]


    
    S = mod.ext[:parameters][:S]
    
    profit_EOM = mod.ext[:expressions][:profit] = @expression(mod, [jy = JY], sum(W[jd, jy] * (
                VOLL * (d_VOLL[jh, jd, jy] + d_ELA[jh, jd, jy])
                -(d_ELA[jh, jd, jy]^2 * VOLL) / (2 * (d_ELA_max[jh, jd, jy] ))
                + λ_EOM[jh, jd, jy] * g[jh, jd, jy]
            ) for jh in JH, jd in JD)
            
            - pv_cap * ICpv
            - storage_cap * ICs
            - inverter_cap_s * ICinvs
            - inverter_cap_pv * ICinvpv
    ) 
    penalty_EOM = mod.ext[:expressions][:penalty_EOM] = @expression(mod, ρ_EOM/2 * (sum(W[jd, jy] * g[jh, jd, jy]^2 for jh in JH, jd in JD, jy in JY) - 2 * sum(W[jd, jy] * g[jh, jd, jy]* g_bar[jh, jd, jy] for jh in JH, jd in JD, jy in JY )))

    if PPA_market_active
        D_PPA = mod.ext[:variables][:D_PPA]
        usage_PPA = mod.ext[:variables][:usage_PPA]
        profit_PPA = mod.ext[:expressions][:profitPPAutility] = @expression(mod, [jy = JY], sum(W[jd, jy] * (λ_PPA[(c, g)] * D_PPA[(c, g)] * PPA_AF[(c, g)][jh, jd, jy]) for jh in JH, jd in JD, (c, g) in PPA_PAIRS_CONSUMER))
        penalty_PPA = mod.ext[:expressions][:penalty_PPA] = @expression(mod, sum(ρ_PPA[(c, g)]/2 * (D_PPA[(c, g)] * S[(c, g)] - g_bar_PPA[(c, g)])^2 for (c, g) in PPA_PAIRS_CONSUMER))

        if is_risk
            α = mod.ext[:variables][:α]
            u = mod.ext[:variables][:u]
            CVAR = mod.ext[:expressions][:CVAR] = @expression(mod,
                α - ((1/β) * sum(P[jy] * u[jy] for jy in JY)))
            
            mod.ext[:objective] = @objective(mod, Max,
                 γ * sum(P[jy] * (profit_EOM[jy] + profit_PPA[jy]) for jy in JY)  + (1 - γ) * CVAR
                - penalty_EOM
                - penalty_PPA
            )
            if γ < 1
                for jy in JY
                    delete(mod, mod.ext[:constraints][:VAR_threshold][jy])
                end

                mod.ext[:constraints][:VAR_threshold] = @constraint(mod, [jy = JY],
                α - (profit_EOM[jy] + profit_PPA[jy]) <= u[jy] )
            end

        else
            # Objective
            mod.ext[:objective] = @objective(mod, Max,
                sum(P[jy] * (profit_EOM[jy] + profit_PPA[jy]) for jy in JY)
                - penalty_EOM
                - penalty_PPA
            )
        end
    else #not PPA market active
        if is_risk
                        # Risk-related variables and expressions
            α = mod.ext[:variables][:α]
            u = mod.ext[:variables][:u]
            CVAR = mod.ext[:expressions][:CVAR] = @expression(mod,
                α - ((1/β) * sum(P[jy] * u[jy] for jy in JY)))

            
            mod.ext[:objective] = @objective(mod, Max,
                γ * sum(P[jy] * profit_EOM[jy] for jy in JY) + (1 - γ) * CVAR
                - penalty_EOM
            )
            if γ < 1
                for jy in JY
                    delete(mod, mod.ext[:constraints][:VAR_threshold][jy])
                end

                
                mod.ext[:constraints][:VAR_threshold] = @constraint(mod, [jy = JY],
                α - profit_EOM[jy] <= u[jy] )
            end
            #end

        else
            # Objective
            mod.ext[:objective] = @objective(mod, Max,
                + sum(P[jy] * profit_EOM[jy] for jy in JY)
                - penalty_EOM
            )
        end
    end
    # Build feasibility relaxation as a new model

    optimize!(mod)
    #=
    println("Termination status Consumer: ", termination_status(mod))
    println("Primal status: ", primal_status(mod))
    println("Dual status: ", dual_status(mod))
    =#
    return mod
end


function solve_consumer_agent_Pool_AO!(mod::Model, consumer_id::String, is_risk::Bool, PPA_market_active::Bool)
    set_optimizer_attribute(mod, "OutputFlag", 0)

    # Sets
    JH = mod.ext[:sets][:JH]
    JD = mod.ext[:sets][:JD]
    JY = mod.ext[:sets][:JY]
    PPA_PAIRS = mod.ext[:sets][:PPA_PAIRS]
    PPA_PAIRS_CONSUMER = [(c, g) for (c, g) in PPA_PAIRS if c == consumer_id]

    # Time series
    d_ELA_max = mod.ext[:timeseries][:d_ELA_max]
    d_VOLL_max = mod.ext[:timeseries][:d_VOLL_max]
    PV_AF = mod.ext[:timeseries][:PV_AF]
    PPA_AF = mod.ext[:timeseries][:PPA_AF]

    # Parameters
    λ_EOM       = mod.ext[:parameters][:λ_EOM] 
    λ_CfD       = mod.ext[:parameters][:λ_CfD] 
    λ_AO        = mod.ext[:parameters][:λ_AO] #fixed exogenously
    g_bar       = mod.ext[:parameters][:g_bar] 
    g_bar_CfD   = mod.ext[:parameters][:g_bar_CfD] 
    g_bar_AO    = mod.ext[:parameters][:g_bar_AO] 
    premium_AO  = mod.ext[:parameters][:premium_AO] #this is adjusted every iteration
    ρ_EOM       = mod.ext[:parameters][:ρ_EOM] 
    ρ_CfD       = mod.ext[:parameters][:ρ_CfD] 
    ρ_AO        = mod.ext[:parameters][:ρ_AO] 
    ICpv = mod.ext[:parameters][:ICpv] 
    PV_cap_max = mod.ext[:parameters][:PV_cap_max] 
    ICs = mod.ext[:parameters][:ICs] 
    Storage_cap_max = mod.ext[:parameters][:Storage_cap_max] 
    ICinvs = mod.ext[:parameters][:ICinvs] 
    ICinvpv = mod.ext[:parameters][:ICinvpv] 
    EC = mod.ext[:parameters][:EC] 
    ED = mod.ext[:parameters][:ED]   
    Decay = mod.ext[:parameters][:Decay] 
    VOLL = mod.ext[:parameters][:VOLL]            
    wwith = mod.ext[:parameters][:wwith]                                   
    winj = mod.ext[:parameters][:winj]      
    γ           = mod.ext[:parameters][:γ] # weight of expected revenues and CVAR
    β           = mod.ext[:parameters][:β] # risk aversion parametrization   
    P           = mod.ext[:parameters][:P] # probability of each scenario 
    W           = mod.ext[:parameters][:W] # weights for representative days [jd, jy]                              

    # Variables
    g = mod.ext[:variables][:g]
    pv_cap = mod.ext[:variables][:pv_cap]
    gpv = mod.ext[:variables][:gpv]
    storage_cap = mod.ext[:variables][:storage_cap]
    inverter_cap_s = mod.ext[:variables][:inverter_cap_s]
    inverter_cap_pv = mod.ext[:variables][:inverter_cap_pv]
    ch = mod.ext[:variables][:ch]
    dis = mod.ext[:variables][:dis]
    e = mod.ext[:variables][:e]
    d_ELA = mod.ext[:variables][:d_ELA]
    d_VOLL = mod.ext[:variables][:d_VOLL]
    w_off_p = mod.ext[:variables][:w_off_p]
    w_inj_p = mod.ext[:variables][:w_inj_p]


    
    S = mod.ext[:parameters][:S]
    
    profit_EOM = mod.ext[:expressions][:profit] = @expression(mod, [jy = JY], sum(W[jd, jy] * (
                VOLL * (d_VOLL[jh, jd, jy] + d_ELA[jh, jd, jy])
                -(d_ELA[jh, jd, jy]^2 * VOLL) / (2 * (d_ELA_max[jh, jd, jy] ))
                + λ_EOM[jh, jd, jy] * g[jh, jd, jy]
            ) for jh in JH, jd in JD)
            
            - pv_cap * ICpv
            - storage_cap * ICs
            - inverter_cap_s * ICinvs
            - inverter_cap_pv * ICinvpv
    ) 
    penalty_EOM = mod.ext[:expressions][:penalty_EOM] = @expression(mod, ρ_EOM/2 * (sum(W[jd, jy] * g[jh, jd, jy]^2 for jh in JH, jd in JD, jy in JY) - 2 * sum(W[jd, jy] * g[jh, jd, jy]* g_bar[jh, jd, jy] for jh in JH, jd in JD, jy in JY )))

    if PPA_market_active
        D_PPA = mod.ext[:variables][:D_PPA]
        usage_PPA = mod.ext[:variables][:usage_PPA]
        profit_PPA = mod.ext[:expressions][:profitPPAutility] = @expression(mod, [jy = JY], sum(W[jd, jy] * (λ_PPA[(c, g)] * D_PPA[(c, g)] * PPA_AF[(c, g)][jh, jd, jy]) for jh in JH, jd in JD, (c, g) in PPA_PAIRS_CONSUMER))
        penalty_PPA = mod.ext[:expressions][:penalty_PPA] = @expression(mod, sum(ρ_PPA[(c, g)]/2 * (D_PPA[(c, g)] * S[(c, g)] - g_bar_PPA[(c, g)])^2 for (c, g) in PPA_PAIRS_CONSUMER))

        if is_risk
            α = mod.ext[:variables][:α]
            u = mod.ext[:variables][:u]
            CVAR = mod.ext[:expressions][:CVAR] = @expression(mod,
                α - ((1/β) * sum(P[jy] * u[jy] for jy in JY)))
            
            mod.ext[:objective] = @objective(mod, Max,
                 γ * sum(P[jy] * (profit_EOM[jy] + profit_PPA[jy]) for jy in JY)  + (1 - γ) * CVAR
                - penalty_EOM
                - penalty_PPA
            )
            if γ < 1
                for jy in JY
                    delete(mod, mod.ext[:constraints][:VAR_threshold][jy])
                end

                mod.ext[:constraints][:VAR_threshold] = @constraint(mod, [jy = JY],
                α - (profit_EOM[jy] + profit_PPA[jy]) <= u[jy] )
            end

        else
            # Objective
            mod.ext[:objective] = @objective(mod, Max,
                sum(P[jy] * (profit_EOM[jy] + profit_PPA[jy]) for jy in JY)
                - penalty_EOM
                - penalty_PPA
            )
        end
    else #not PPA market active
        if is_risk
                        # Risk-related variables and expressions
            α = mod.ext[:variables][:α]
            u = mod.ext[:variables][:u]
            CVAR = mod.ext[:expressions][:CVAR] = @expression(mod,
                α - ((1/β) * sum(P[jy] * u[jy] for jy in JY)))

            
            mod.ext[:objective] = @objective(mod, Max,
                γ * sum(P[jy] * profit_EOM[jy] for jy in JY) + (1 - γ) * CVAR
                - penalty_EOM
            )
            if γ < 1
                for jy in JY
                    delete(mod, mod.ext[:constraints][:VAR_threshold][jy])
                end

                
                mod.ext[:constraints][:VAR_threshold] = @constraint(mod, [jy = JY],
                α - profit_EOM[jy] <= u[jy] )
            end
            #end

        else
            # Objective
            mod.ext[:objective] = @objective(mod, Max,
                + sum(P[jy] * profit_EOM[jy] for jy in JY)
                - penalty_EOM
            )
        end
    end
    # Build feasibility relaxation as a new model

    optimize!(mod)
    #=
    println("Termination status Consumer: ", termination_status(mod))
    println("Primal status: ", primal_status(mod))
    println("Dual status: ", dual_status(mod))
    =#
    return mod
end


