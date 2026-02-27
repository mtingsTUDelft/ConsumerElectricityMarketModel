function solve_generator_agent_EOM!(mod::Model, gen_name::String, is_risk::Bool)

    JH        = mod.ext[:sets][:JH]
    JD = mod.ext[:sets][:JD]   # representative days
    JY = mod.ext[:sets][:JY]   # years/scenarios
    fuel_prices = mod.ext[:sets][:fuel_prices]

    g   = mod.ext[:variables][:g]
    cap = mod.ext[:variables][:cap]

    # --- Parameters ---
    A      = mod.ext[:parameters][:A]
    B      = mod.ext[:parameters][:B]  
    IC     = mod.ext[:parameters][:IC]
    λ_EOM       = mod.ext[:parameters][:λ_EOM] 
    g_bar       = mod.ext[:parameters][:g_bar]  
    ρ_EOM       = mod.ext[:parameters][:ρ_EOM] 
    AF     = mod.ext[:timeseries][:AF]
    C      = mod.ext[:parameters][:C]  
    P           = mod.ext[:parameters][:P] # probability of each scenario 
    W           = mod.ext[:parameters][:W] # weights for representative days [jd, jy]   


     # Start objective terms
    profit_EOM = mod.ext[:expressions][:profit_EOM] = @expression(mod, [jy = JY], 
        - sum(W[jd, jy] * A[1]/2 * g[jh, jd, jy]^2 for jh in JH, jd in JD)
        - sum(W[jd, jy] * B[jy] * g[jh, jd, jy] for jh in JH, jd in JD)
        - IC * cap
        + sum(W[jd, jy] * λ_EOM[jh, jd, jy] * g[jh, jd, jy] for jh in JH, jd in JD)
    )
    #penalty_EOM = mod.ext[:expressions][:penalty_EOM] = @expression(mod,  sum(ρ_EOM/2 * W[jd, jy] * (g[jh, jd, jy] - g_bar[jh, jd, jy])^2 for jh in JH, jd in JD, jy in JY))
    penalty_EOM = mod.ext[:expressions][:penalty_EOM] = @expression(mod, ρ_EOM/2 * (sum(W[jd, jy] * g[jh, jd, jy]^2 for jh in JH, jd in JD, jy in JY) - 2 * sum(W[jd, jy] * g[jh, jd, jy]* g_bar[jh, jd, jy] for jh in JH, jd in JD, jy in JY )))

    if is_risk
        γ           = mod.ext[:parameters][:γ] # weight of expected revenues and CVAR
        β           = mod.ext[:parameters][:β] # risk aversion parametrization

        # Risk-related variables and expressions
        α = mod.ext[:variables][:α]
        u = mod.ext[:variables][:u]

        CVAR = mod.ext[:expressions][:CVAR] = @expression(mod,
            α - ((1/β) * sum(P[jy] * u[jy] for jy in JY))
        )

        # Objective with risk aversion
        mod.ext[:objective] = @objective(mod, Max,
            γ * sum(P[jy] * profit_EOM[jy] for jy in JY) + (1 - γ) * CVAR
            - penalty_EOM
        )
        if γ < 1
            for jy in JY
                delete(mod, mod.ext[:constraints][:VAR_threshold][jy])
            end
                
            # CVAR constraint
            mod.ext[:constraints][:VAR_threshold] = @constraint(mod, [jy = JY],
            α - profit_EOM[jy] <= u[jy] )
        end
        
    else
        # Objective without risk aversion
        mod.ext[:objective] = @objective(mod, Max,
            sum(P[jy] * profit_EOM[jy] for jy in JY)
            - penalty_EOM
        )
    end
    
    optimize!(mod)
    #=
    println("Termination status Generator: ", gen_name, termination_status(mod))
    println("Primal status: ", primal_status(mod))
    println("Dual status: ", dual_status(mod))
    try 
        obj = objective_value(mod) 
        println("Objective value: ", obj) 
    catch e 
        @warn "objective_value not available: $e" 
    end 
    if primal_status(mod) == MOI.FEASIBLE_POINT || termination_status(mod) in (MOI.OPTIMAL, MOI.LOCALLY_SOLVED)
        #println("α value: ", value(mod.ext[:variables][:α])) 
        #println("u values: ", [value(mod.ext[:variables][:u][jy]) for jy in JY])
        println("profit values EOM: ", [value(profit_EOM[jy]) for jy in JY])
        #println("profit values PPA: ", [value(profit_PPA[jy]) for jy in JY])
        #println("Penalty EOM", penalty_EOM)
        #println("Penalty PPA", penalty_PPA)
    else 
        @warn "No primal: don't call value() — inspect variable bounds." 
        for v in [mod.ext[:variables][:α], first(mod.ext[:variables][:g])] 
            println("Variable bounds for $(v): ", JuMP.lower_bound(v), " to ", JuMP.upper_bound(v)) 
        end 
    end
=#
    return mod
end

function solve_generator_agent_CfD!(mod::Model, gen_name::String, is_risk::Bool, PPA_market_active::Bool)

    JH        = mod.ext[:sets][:JH]
    JD = mod.ext[:sets][:JD]   # representative days
    JY = mod.ext[:sets][:JY]   # years/scenarios
    PPA_PAIRS = mod.ext[:sets][:PPA_PAIRS]
    fuel_prices = mod.ext[:sets][:fuel_prices]

    g   = mod.ext[:variables][:g]
    cap = mod.ext[:variables][:cap]

    # --- Parameters ---
    A      = mod.ext[:parameters][:A]
    B      = mod.ext[:parameters][:B]  
    IC     = mod.ext[:parameters][:IC]
    λ_EOM       = mod.ext[:parameters][:λ_EOM] 
    g_bar       = mod.ext[:parameters][:g_bar]  
    ρ_EOM       = mod.ext[:parameters][:ρ_EOM] 
    AF     = mod.ext[:timeseries][:AF]
    C      = mod.ext[:parameters][:C]  
    P           = mod.ext[:parameters][:P] # probability of each scenario 
    W           = mod.ext[:parameters][:W] # weights for representative days [jd, jy]   

    is_ppa  = mod.ext[:parameters][:is_PPA]
    
    
     # Start objective terms
    profit_EOM = mod.ext[:expressions][:profit_EOM] = @expression(mod, [jy = JY], 
        - sum(W[jd, jy] * A[1]/2 * g[jh, jd, jy]^2 for jh in JH, jd in JD)
        - sum(W[jd, jy] * B[jy] * g[jh, jd, jy] for jh in JH, jd in JD)
        - IC * cap
        + sum(W[jd, jy] * λ_EOM[jh, jd, jy] * g[jh, jd, jy] for jh in JH, jd in JD)
    )
    #penalty_EOM = mod.ext[:expressions][:penalty_EOM] = @expression(mod,  sum(ρ_EOM/2 * W[jd, jy] * (g[jh, jd, jy] - g_bar[jh, jd, jy])^2 for jh in JH, jd in JD, jy in JY))
    penalty_EOM = mod.ext[:expressions][:penalty_EOM] = @expression(mod, ρ_EOM/2 * (sum(W[jd, jy] * g[jh, jd, jy]^2 for jh in JH, jd in JD, jy in JY) - 2 * sum(W[jd, jy] * g[jh, jd, jy]* g_bar[jh, jd, jy] for jh in JH, jd in JD, jy in JY )))

    if is_ppa && PPA_market_active
     # Filter PPA pairs relevant to this generator
        local_pairs = [(c, gname) for (c, gname) in PPA_PAIRS if gname == gen_name]

        # Build PPA_AF dictionary
        PPA_AF = mod.ext[:timeseries][:PPA_AF]

        # Extract PPA parameters
        λ_PPA     = mod.ext[:parameters][:λ_PPA]
        g_bar_PPA = mod.ext[:parameters][:g_bar_PPA]
        ρ_PPA     = mod.ext[:parameters][:ρ_PPA]

        S = mod.ext[:parameters][:S]

        # PPA variables
        D_PPA = mod.ext[:variables][:D_PPA]
        # PPA contributions to objective
        profit_PPA = mod.ext[:expressions][:profit_PPA] = @expression(mod, [jy = JY],
            + sum(W[jd, jy] *λ_PPA[c, gname] * D_PPA[(c, gname)] * PPA_AF[(c, gname)][jh, jd, jy]
                  for jh in JH, jd in JD, (c, gname) in local_pairs)
        )
        penalty_PPA = mod.ext[:expressions][:penalty_PPA] = @expression(mod, sum(ρ_PPA[(c, gname)]/2 * (D_PPA[(c, gname)] * S[(c, gname)] - g_bar_PPA[(c, gname)])^2 for (c, gname) in local_pairs))

        if is_risk
            γ           = mod.ext[:parameters][:γ] # weight of expected revenues and CVAR
            β           = mod.ext[:parameters][:β] # risk aversion parametrization
    
            # Risk-related variables and expressions
            α = mod.ext[:variables][:α]
            u = mod.ext[:variables][:u]

            CVAR = mod.ext[:expressions][:CVAR] = @expression(mod,
                α - ((1/β) * sum(P[jy] * u[jy] for jy in JY))
            )

            # Objective with risk aversion
            mod.ext[:objective] = @objective(mod, Max,
                γ * sum(P[jy] * (profit_EOM[jy] + profit_PPA[jy]) for jy in JY) +  (1 - γ) * CVAR
                - penalty_EOM
                - penalty_PPA
            )
            if γ < 1
                for jy in JY
                    delete(mod, mod.ext[:constraints][:VAR_threshold][jy])
                end
                
                # CVAR constraint
                mod.ext[:constraints][:VAR_threshold] = @constraint(mod, [jy = JY],
                α - (profit_EOM[jy] + profit_PPA[jy]) <= u[jy])
            end

        else
            # Objective without risk aversion
            mod.ext[:objective] = @objective(mod, Max,
                sum(P[jy] * (profit_EOM[jy] + profit_PPA[jy])  for jy in JY)
                - penalty_EOM
                - penalty_PPA
            )
        end
    else #Conventional generator without PPA
        if is_risk
            γ           = mod.ext[:parameters][:γ] # weight of expected revenues and CVAR
            β           = mod.ext[:parameters][:β] # risk aversion parametrization

            # Risk-related variables and expressions
            α = mod.ext[:variables][:α]
            u = mod.ext[:variables][:u]

            CVAR = mod.ext[:expressions][:CVAR] = @expression(mod,
                α - ((1/β) * sum(P[jy] * u[jy] for jy in JY))
            )

            # Objective with risk aversion
            mod.ext[:objective] = @objective(mod, Max,
                γ * sum(P[jy] * profit_EOM[jy] for jy in JY) + (1 - γ) * CVAR
                - penalty_EOM
            )
            if γ < 1
                for jy in JY
                    delete(mod, mod.ext[:constraints][:VAR_threshold][jy])
                end
                    
                # CVAR constraint
                mod.ext[:constraints][:VAR_threshold] = @constraint(mod, [jy = JY],
                α - profit_EOM[jy] <= u[jy] )
            end
            
        else
            # Objective without risk aversion
            mod.ext[:objective] = @objective(mod, Max,
                sum(P[jy] * profit_EOM[jy] for jy in JY)
                - penalty_EOM
            )
        end
    end
    
    optimize!(mod)
    #=
    println("Termination status Generator: ", gen_name, termination_status(mod))
    println("Primal status: ", primal_status(mod))
    println("Dual status: ", dual_status(mod))
    try 
        obj = objective_value(mod) 
        println("Objective value: ", obj) 
    catch e 
        @warn "objective_value not available: $e" 
    end 
    if primal_status(mod) == MOI.FEASIBLE_POINT || termination_status(mod) in (MOI.OPTIMAL, MOI.LOCALLY_SOLVED)
        #println("α value: ", value(mod.ext[:variables][:α])) 
        #println("u values: ", [value(mod.ext[:variables][:u][jy]) for jy in JY])
        println("profit values EOM: ", [value(profit_EOM[jy]) for jy in JY])
        #println("profit values PPA: ", [value(profit_PPA[jy]) for jy in JY])
        #println("Penalty EOM", penalty_EOM)
        #println("Penalty PPA", penalty_PPA)
    else 
        @warn "No primal: don't call value() — inspect variable bounds." 
        for v in [mod.ext[:variables][:α], first(mod.ext[:variables][:g])] 
            println("Variable bounds for $(v): ", JuMP.lower_bound(v), " to ", JuMP.upper_bound(v)) 
        end 
    end
=#
    return mod
end


function solve_generator_agent_Pool!(mod::Model, gen_name::String, is_risk::Bool, PPA_market_active::Bool)

    JH        = mod.ext[:sets][:JH]
    JD = mod.ext[:sets][:JD]   # representative days
    JY = mod.ext[:sets][:JY]   # years/scenarios
    PPA_PAIRS = mod.ext[:sets][:PPA_PAIRS]
    fuel_prices = mod.ext[:sets][:fuel_prices]

    g   = mod.ext[:variables][:g]
    cap = mod.ext[:variables][:cap]

    # --- Parameters ---
    A      = mod.ext[:parameters][:A]
    B      = mod.ext[:parameters][:B]  
    IC     = mod.ext[:parameters][:IC]
    λ_EOM       = mod.ext[:parameters][:λ_EOM] 
    g_bar       = mod.ext[:parameters][:g_bar]  
    ρ_EOM       = mod.ext[:parameters][:ρ_EOM] 
    AF     = mod.ext[:timeseries][:AF]
    C      = mod.ext[:parameters][:C]  
    P           = mod.ext[:parameters][:P] # probability of each scenario 
    W           = mod.ext[:parameters][:W] # weights for representative days [jd, jy]   

    is_ppa  = mod.ext[:parameters][:is_PPA]
    
    
     # Start objective terms
    profit_EOM = mod.ext[:expressions][:profit_EOM] = @expression(mod, [jy = JY], 
        - sum(W[jd, jy] * A[1]/2 * g[jh, jd, jy]^2 for jh in JH, jd in JD)
        - sum(W[jd, jy] * B[jy] * g[jh, jd, jy] for jh in JH, jd in JD)
        - IC * cap
        + sum(W[jd, jy] * λ_EOM[jh, jd, jy] * g[jh, jd, jy] for jh in JH, jd in JD)
    )
    #penalty_EOM = mod.ext[:expressions][:penalty_EOM] = @expression(mod,  sum(ρ_EOM/2 * W[jd, jy] * (g[jh, jd, jy] - g_bar[jh, jd, jy])^2 for jh in JH, jd in JD, jy in JY))
    penalty_EOM = mod.ext[:expressions][:penalty_EOM] = @expression(mod, ρ_EOM/2 * (sum(W[jd, jy] * g[jh, jd, jy]^2 for jh in JH, jd in JD, jy in JY) - 2 * sum(W[jd, jy] * g[jh, jd, jy]* g_bar[jh, jd, jy] for jh in JH, jd in JD, jy in JY )))

    if is_ppa && PPA_market_active
     # Filter PPA pairs relevant to this generator
        local_pairs = [(c, gname) for (c, gname) in PPA_PAIRS if gname == gen_name]

        # Build PPA_AF dictionary
        PPA_AF = mod.ext[:timeseries][:PPA_AF]

        # Extract PPA parameters
        λ_PPA     = mod.ext[:parameters][:λ_PPA]
        g_bar_PPA = mod.ext[:parameters][:g_bar_PPA]
        ρ_PPA     = mod.ext[:parameters][:ρ_PPA]

        S = mod.ext[:parameters][:S]

        # PPA variables
        D_PPA = mod.ext[:variables][:D_PPA]
        # PPA contributions to objective
        profit_PPA = mod.ext[:expressions][:profit_PPA] = @expression(mod, [jy = JY],
            + sum(W[jd, jy] *λ_PPA[c, gname] * D_PPA[(c, gname)] * PPA_AF[(c, gname)][jh, jd, jy]
                  for jh in JH, jd in JD, (c, gname) in local_pairs)
        )
        penalty_PPA = mod.ext[:expressions][:penalty_PPA] = @expression(mod, sum(ρ_PPA[(c, gname)]/2 * (D_PPA[(c, gname)] * S[(c, gname)] - g_bar_PPA[(c, gname)])^2 for (c, gname) in local_pairs))

        if is_risk
            γ           = mod.ext[:parameters][:γ] # weight of expected revenues and CVAR
            β           = mod.ext[:parameters][:β] # risk aversion parametrization
    
            # Risk-related variables and expressions
            α = mod.ext[:variables][:α]
            u = mod.ext[:variables][:u]

            CVAR = mod.ext[:expressions][:CVAR] = @expression(mod,
                α - ((1/β) * sum(P[jy] * u[jy] for jy in JY))
            )

            # Objective with risk aversion
            mod.ext[:objective] = @objective(mod, Max,
                γ * sum(P[jy] * (profit_EOM[jy] + profit_PPA[jy]) for jy in JY) +  (1 - γ) * CVAR
                - penalty_EOM
                - penalty_PPA
            )
            if γ < 1
                for jy in JY
                    delete(mod, mod.ext[:constraints][:VAR_threshold][jy])
                end
                
                # CVAR constraint
                mod.ext[:constraints][:VAR_threshold] = @constraint(mod, [jy = JY],
                α - (profit_EOM[jy] + profit_PPA[jy]) <= u[jy])
            end

        else
            # Objective without risk aversion
            mod.ext[:objective] = @objective(mod, Max,
                sum(P[jy] * (profit_EOM[jy] + profit_PPA[jy])  for jy in JY)
                - penalty_EOM
                - penalty_PPA
            )
        end
    else #Conventional generator without PPA
        if is_risk
            γ           = mod.ext[:parameters][:γ] # weight of expected revenues and CVAR
            β           = mod.ext[:parameters][:β] # risk aversion parametrization

            # Risk-related variables and expressions
            α = mod.ext[:variables][:α]
            u = mod.ext[:variables][:u]

            CVAR = mod.ext[:expressions][:CVAR] = @expression(mod,
                α - ((1/β) * sum(P[jy] * u[jy] for jy in JY))
            )

            # Objective with risk aversion
            mod.ext[:objective] = @objective(mod, Max,
                γ * sum(P[jy] * profit_EOM[jy] for jy in JY) + (1 - γ) * CVAR
                - penalty_EOM
            )
            if γ < 1
                for jy in JY
                    delete(mod, mod.ext[:constraints][:VAR_threshold][jy])
                end
                    
                # CVAR constraint
                mod.ext[:constraints][:VAR_threshold] = @constraint(mod, [jy = JY],
                α - profit_EOM[jy] <= u[jy] )
            end
            
        else
            # Objective without risk aversion
            mod.ext[:objective] = @objective(mod, Max,
                sum(P[jy] * profit_EOM[jy] for jy in JY)
                - penalty_EOM
            )
        end
    end
    
    optimize!(mod)
    #=
    println("Termination status Generator: ", gen_name, termination_status(mod))
    println("Primal status: ", primal_status(mod))
    println("Dual status: ", dual_status(mod))
    try 
        obj = objective_value(mod) 
        println("Objective value: ", obj) 
    catch e 
        @warn "objective_value not available: $e" 
    end 
    if primal_status(mod) == MOI.FEASIBLE_POINT || termination_status(mod) in (MOI.OPTIMAL, MOI.LOCALLY_SOLVED)
        #println("α value: ", value(mod.ext[:variables][:α])) 
        #println("u values: ", [value(mod.ext[:variables][:u][jy]) for jy in JY])
        println("profit values EOM: ", [value(profit_EOM[jy]) for jy in JY])
        #println("profit values PPA: ", [value(profit_PPA[jy]) for jy in JY])
        #println("Penalty EOM", penalty_EOM)
        #println("Penalty PPA", penalty_PPA)
    else 
        @warn "No primal: don't call value() — inspect variable bounds." 
        for v in [mod.ext[:variables][:α], first(mod.ext[:variables][:g])] 
            println("Variable bounds for $(v): ", JuMP.lower_bound(v), " to ", JuMP.upper_bound(v)) 
        end 
    end
=#
    return mod
end


function solve_generator_agent_AO!(mod::Model, gen_name::String, is_risk::Bool)

    JH        = mod.ext[:sets][:JH]
    JD = mod.ext[:sets][:JD]   # representative days
    JY = mod.ext[:sets][:JY]   # years/scenarios

    AO_PAIRS = mod.ext[:sets][:AO_PAIRS]
    local_AO_PAIRS = [(c, g) for (c, g) in AO_PAIRS if g == gen_name]

    fuel_prices = mod.ext[:sets][:fuel_prices]

    g   = mod.ext[:variables][:g]
    cap = mod.ext[:variables][:cap]

    # --- Parameters ---
    A      = mod.ext[:parameters][:A]
    B      = mod.ext[:parameters][:B]  
    IC     = mod.ext[:parameters][:IC] 
    λ_EOM       = mod.ext[:parameters][:λ_EOM] 
    λ_AO        = mod.ext[:parameters][:λ_AO] # strike price fixed exogenously
    λ_avg       = mod.ext[:parameters][:λ_EOM_scenario_average]
    g_bar       = mod.ext[:parameters][:g_bar] 
    g_bar_AO    = mod.ext[:parameters][:g_bar_AO] 
    premium_AO  = mod.ext[:parameters][:premium_AO] #this is adjusted every iteration
    ρ_EOM       = mod.ext[:parameters][:ρ_EOM] 
    ρ_AO        = mod.ext[:parameters][:ρ_AO] 
    AF     = mod.ext[:timeseries][:AF]
    C      = mod.ext[:parameters][:C]  
    P           = mod.ext[:parameters][:P] # probability of each scenario 
    W           = mod.ext[:parameters][:W] # weights for representative days [jd, jy]   

    
     # Start objective terms
    profit_EOM = mod.ext[:expressions][:profit_EOM] = @expression(mod, [jy = JY], 
        - sum(W[jd, jy] * A[1]/2 * g[jh, jd, jy]^2 for jh in JH, jd in JD)
        - sum(W[jd, jy] * B[jy] * g[jh, jd, jy] for jh in JH, jd in JD)
        - IC * cap
        + sum(W[jd, jy] * λ_EOM[jh, jd, jy] * g[jh, jd, jy] for jh in JH, jd in JD)
    )
    #penalty_EOM = mod.ext[:expressions][:penalty_EOM] = @expression(mod,  sum(ρ_EOM/2 * W[jd, jy] * (g[jh, jd, jy] - g_bar[jh, jd, jy])^2 for jh in JH, jd in JD, jy in JY))
    penalty_EOM = mod.ext[:expressions][:penalty_EOM] = @expression(mod, ρ_EOM/2 * (sum(W[jd, jy] * g[jh, jd, jy]^2 for jh in JH, jd in JD, jy in JY) - 2 * sum(W[jd, jy] * g[jh, jd, jy]* g_bar[jh, jd, jy] for jh in JH, jd in JD, jy in JY )))

    D_AO      = mod.ext[:variables][:D_AO]
    # AO payoff (per unit): same as consumer — when λ_avg > λ_AO generator pays this to consumer. Generator D_AO ≥ 0 (quantity sold).
    #AO_payoff = [max((λ_avg[jy] - λ_AO), 0.0) for jy in JY]
    #AO_payoff = [max((λ_EOM[jh, jd, jy] - λ_AO), 0.0) for jh in JH, jd in JD, jy in JY]
    AO_payoff_jy = [sum(W[jd,jy] * max(λ_EOM[jh,jd,jy] - λ_AO, 0.0) for jh in JH, jd in JD) / sum(W[jd,jy] for jd in JD) for jy in JY]
    # Generator profit_AO = premium*D_AO - payoff*D_AO = (premium - payoff)*D_AO (D_AO positive).
    profit_AO = mod.ext[:expressions][:profitAOutility] = @expression(mod, [jy = JY], sum(AO_payoff_jy[jy] * -D_AO[(c,g)] + premium_AO[(c,g)] * D_AO[(c,g)]  for (c, g) in local_AO_PAIRS))
    # ADMM penalty: penalize deviation from consensus g_bar (same sign convention as D_AO).
    penalty_AO = mod.ext[:expressions][:penalty_AO] = @expression(mod, sum(ρ_AO[(c, g)]/2 * (D_AO[(c, g)] - g_bar_AO[(c, g)])^2 for (c, g) in local_AO_PAIRS))


    if is_risk
        γ           = mod.ext[:parameters][:γ] # weight of expected revenues and CVAR
        β           = mod.ext[:parameters][:β] # risk aversion parametrization

        # Risk-related variables and expressions
        α = mod.ext[:variables][:α]
        u = mod.ext[:variables][:u]

        CVAR = mod.ext[:expressions][:CVAR] = @expression(mod,
            α - ((1/β) * sum(P[jy] * u[jy] for jy in JY))
        )

        # Objective with risk aversion
        mod.ext[:objective] = @objective(mod, Max,
            γ * sum(P[jy] * (profit_EOM[jy] + profit_AO[jy]) for jy in JY) +  (1 - γ) * CVAR
            - penalty_EOM
            - penalty_AO
        )
        if γ < 1
            for jy in JY
                delete(mod, mod.ext[:constraints][:VAR_threshold][jy])
            end
            
            # CVAR constraint
            mod.ext[:constraints][:VAR_threshold] = @constraint(mod, [jy = JY],
            α - (profit_EOM[jy] + profit_AO[jy]) <= u[jy])
        end

    else
        # Objective without risk aversion
        mod.ext[:objective] = @objective(mod, Max,
            sum(P[jy] * (profit_EOM[jy] + profit_AO[jy])  for jy in JY)
            - penalty_EOM
            - penalty_AO
        )
    end
 
    
    optimize!(mod)
#=
    println("Termination status Generator: ", gen_name, termination_status(mod))
    println("Primal status: ", primal_status(mod))
    println("Dual status: ", dual_status(mod))
    try 
        obj = objective_value(mod) 
        println("Objective value: ", obj) 
    catch e 
        @warn "objective_value not available: $e" 
    end 
    if primal_status(mod) == MOI.FEASIBLE_POINT || termination_status(mod) in (MOI.OPTIMAL, MOI.LOCALLY_SOLVED)
        println("profit values EOM: ", [value(profit_EOM[jy]) for jy in JY])
    else 
        @warn "No primal: don't call value() — inspect variable bounds." 
        for v in [mod.ext[:variables][:α], first(mod.ext[:variables][:g])] 
            println("Variable bounds for $(v): ", JuMP.lower_bound(v), " to ", JuMP.upper_bound(v)) 
        end 
    end
    =#
    return mod
end
