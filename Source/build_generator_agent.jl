function build_generator_agent_EOM!(mod::Model, is_risk::Bool)
    # Extract sets
    JH = mod.ext[:sets][:JH]   # hours
    JD = mod.ext[:sets][:JD]   # representative days
    JY = mod.ext[:sets][:JY]   # years/scenarios

    # Extract time series data
    AC = mod.ext[:timeseries][:AC]
    AF = mod.ext[:timeseries][:AF]   # now should be indexed [jh, jd, jy]

    # Extract parameters
    A      = mod.ext[:parameters][:A] 
    B      = mod.ext[:parameters][:B]  
    C      = mod.ext[:parameters][:C]
    IC     = mod.ext[:parameters][:IC]
    λ_EOM       = mod.ext[:parameters][:λ_EOM] 
    g_bar       = mod.ext[:parameters][:g_bar] 
    ρ_EOM       = mod.ext[:parameters][:ρ_EOM] 

    P           = mod.ext[:parameters][:P] # probability of each scenario 
    W           = mod.ext[:parameters][:W] # weights for representative days [jd, jy]   

    # Variables
    g   = mod.ext[:variables][:g]   = @variable(mod, [jh=JH, jd=JD, jy=JY], lower_bound=0, base_name="generation")
    cap = mod.ext[:variables][:cap] = @variable(mod, lower_bound=0, base_name="capacity")


    # Start objective terms
    profit_EOM = mod.ext[:expressions][:profit_EOM] = @expression(mod, [jy = JY], 0)
    penalty_EOM = mod.ext[:expressions][:penalty_EOM] = @expression(mod, ρ_EOM/2 * (sum(W[jd, jy] * g[jh, jd, jy]^2 for jh in JH, jd in JD, jy in JY) - 2 * sum(W[jd, jy] * g[jh, jd, jy]* g_bar[jh, jd, jy] for jh in JH, jd in JD, jy in JY )))

    if is_risk
        γ           = mod.ext[:parameters][:γ] # weight of expected revenues and CVAR
        β           = mod.ext[:parameters][:β] # risk aversion parametrization

        # Risk-related variables and expressions
        α = mod.ext[:variables][:α] = @variable(mod, base_name = "VAR")
        u = mod.ext[:variables][:u] = @variable(mod, [jy = JY], lower_bound = 0, base_name = "tail profit difference") 

        CVAR = mod.ext[:expressions][:CVAR] = @expression(mod,
            α - ((1/β) * sum(P[jy] * u[jy] for jy in JY))
        )

        # Objective with risk aversion
        mod.ext[:objective] = @objective(mod, Max,
            0
        )
        if γ < 1
            mod.ext[:constraints][:VAR_threshold] = @constraint(mod, [jy = JY],
                α - profit_EOM[jy] <= u[jy] )
        end  
    else
        # Objective without risk aversion
        mod.ext[:objective] = @objective(mod, Max,
            0
        )
    end

        # Capacity constraints
    mod.ext[:constraints][:cap_limit] = @constraint(mod, [jh in JH, jd in JD, jy in JY],
        g[jh, jd, jy] <= AF[jh, jd, jy] * cap
        #g[jh, jd, jy] <= AF[jh, jd, jy] * C
    )

    mod.ext[:constraints][:cap_investment] = @constraint(mod,
        cap <= C
    )

    return mod
end


function build_generator_agent_CfD!(mod::Model, gen_name::String, data::Dict, global_AF_dict::Dict, is_risk::Bool, CfD_market_active::Bool, Pool_market_active::Bool, AO_market_active::Bool)
    # Extract sets
    JH = mod.ext[:sets][:JH]   # hours
    JD = mod.ext[:sets][:JD]   # representative days
    JY = mod.ext[:sets][:JY]   # years/scenarios
    PPA_PAIRS = mod.ext[:sets][:PPA_PAIRS]

    # Extract time series data
    AC = mod.ext[:timeseries][:AC]
    AF = mod.ext[:timeseries][:AF]   # now should be indexed [jh, jd, jy]

    # Extract parameters
    A      = mod.ext[:parameters][:A] 
    B      = mod.ext[:parameters][:B]  
    C      = mod.ext[:parameters][:C]
    IC     = mod.ext[:parameters][:IC]
    λ_EOM       = mod.ext[:parameters][:λ_EOM] 
    g_bar       = mod.ext[:parameters][:g_bar] 
    ρ_EOM       = mod.ext[:parameters][:ρ_EOM] 

    P           = mod.ext[:parameters][:P] # probability of each scenario 
    W           = mod.ext[:parameters][:W] # weights for representative days [jd, jy]   

    # Flags
    is_ppa  = mod.ext[:parameters][:is_PPA]
    
    # Variables
    g   = mod.ext[:variables][:g]   = @variable(mod, [jh=JH, jd=JD, jy=JY], lower_bound=0, base_name="generation")
    cap = mod.ext[:variables][:cap] = @variable(mod, lower_bound=0, base_name="capacity")


    # Start objective terms
    profit_EOM = mod.ext[:expressions][:profit_EOM] = @expression(mod, [jy = JY], 
        0
    )
    
    penalty_EOM = mod.ext[:expressions][:penalty_EOM] = @expression(mod, ρ_EOM/2 * (sum(W[jd, jy] * g[jh, jd, jy]^2 for jh in JH, jd in JD, jy in JY) - 2 * sum(W[jd, jy] * g[jh, jd, jy]* g_bar[jh, jd, jy] for jh in JH, jd in JD, jy in JY )))

    if is_ppa && PPA_market_active
     # Filter PPA pairs relevant to this generator
        local_pairs = [(c, gname) for (c, gname) in PPA_PAIRS if gname == gen_name]

        # Build PPA_AF dictionary
        PPA_AF = Dict(pair => global_AF_dict[gen_name] for pair in local_pairs)
        mod.ext[:timeseries][:PPA_AF] = PPA_AF

        # Extract PPA parameters
        λ_PPA     = mod.ext[:parameters][:λ_PPA]
        g_bar_PPA = mod.ext[:parameters][:g_bar_PPA]
        ρ_PPA     = mod.ext[:parameters][:ρ_PPA]

        mod.ext[:parameters][:S] = Dict(pair => sum(W[jd, jy] * (sum(PPA_AF[pair][jh, jd, jy] for jh in JH)/length(JH)) for jd in JD, jy in JY)  for pair in local_pairs)
        S = mod.ext[:parameters][:S]
        # PPA variables
        D_PPA = mod.ext[:variables][:D_PPA] = @variable(mod, [pair in local_pairs], lower_bound=0, base_name="ppa_demand")

        # PPA contributions to objective
        profit_PPA = mod.ext[:expressions][:profit_PPA] = @expression(mod, [jy = JY],
            + sum(W[jd, jy] *λ_PPA[c, gname] * D_PPA[(c, gname)] * PPA_AF[(c, gname)][jh, jd, jy]
                  for jh in JH, jd in JD, (c, gname) in local_pairs)
        )
        penalty_PPA = mod.ext[:expressions][:penalty_PPA] = @expression(mod, sum(ρ_PPA[(c, gname)]/2 * (D_PPA[(c, gname)] * S[(c, gname)] - g_bar_PPA[(c, gname)])^2 for (c, gname) in local_pairs))

        # PPA constraints
        mod.ext[:constraints][:ppa_limit] = @constraint(mod, [jh in JH, jd in JD, jy in JY],
            cap >= sum(D_PPA[pair] for pair in local_pairs)
            #C >= sum(D_PPA[pair] for pair in local_pairs)
        )

        mod.ext[:constraints][:gEOMreducedthroughPPA] = @constraint(mod, [jh in JH, jd in JD, jy in JY],
            g[jh, jd, jy] <= (cap - sum(D_PPA[pair] for pair in local_pairs)) * AF[jh, jd, jy]
            #g[jh, jd, jy] <= (C - sum(D_PPA[pair] for pair in local_pairs)) * AF[jh, jd, jy]
        )

        if is_risk
            γ           = mod.ext[:parameters][:γ] # weight of expected revenues and CVAR
            β           = mod.ext[:parameters][:β] # risk aversion parametrization
    
            # Risk-related variables and expressions
            α = mod.ext[:variables][:α] = @variable(mod, base_name = "VAR")
            u = mod.ext[:variables][:u] = @variable(mod, [jy = JY], lower_bound = 0, base_name = "tail profit difference") 

            CVAR = mod.ext[:expressions][:CVAR] = @expression(mod,
                α - ((1/β) * sum(P[jy] * u[jy] for jy in JY))
            )

            # Objective with risk aversion
            mod.ext[:objective] = @objective(mod, Max,
                0
            )
            if γ < 1
                    # CVAR constraint
                mod.ext[:constraints][:VAR_threshold] = @constraint(mod, [jy = JY],
                u[jy] == 0)   
            end

        else
            # Objective without risk aversion
            mod.ext[:objective] = @objective(mod, Max,
                0
            )
        end
    else #Conventional generator without PPA
        if is_risk
            γ           = mod.ext[:parameters][:γ] # weight of expected revenues and CVAR
            β           = mod.ext[:parameters][:β] # risk aversion parametrization

            # Risk-related variables and expressions
            α = mod.ext[:variables][:α] = @variable(mod, base_name = "VAR")
            u = mod.ext[:variables][:u] = @variable(mod, [jy = JY], lower_bound = 0, base_name = "tail profit difference") 

            CVAR = mod.ext[:expressions][:CVAR] = @expression(mod,
                α - ((1/β) * sum(P[jy] * u[jy] for jy in JY))
            )

            # Objective with risk aversion
            mod.ext[:objective] = @objective(mod, Max,
                0
            )
            if γ < 1
                mod.ext[:constraints][:VAR_threshold] = @constraint(mod, [jy = JY],
                u[jy] == 0)   
            end
        else
            # Objective without risk aversion
            mod.ext[:objective] = @objective(mod, Max,
                0
            )
        end
    end

        # Capacity constraints
    mod.ext[:constraints][:cap_limit] = @constraint(mod, [jh in JH, jd in JD, jy in JY],
        g[jh, jd, jy] <= AF[jh, jd, jy] * cap
        #g[jh, jd, jy] <= AF[jh, jd, jy] * C
    )

    mod.ext[:constraints][:cap_investment] = @constraint(mod,
        cap <= C
    )

    return mod
end


function build_generator_agent_Pool!(mod::Model, gen_name::String, data::Dict, global_AF_dict::Dict, is_risk::Bool, CfD_market_active::Bool, Pool_market_active::Bool, AO_market_active::Bool)
    # Extract sets
    JH = mod.ext[:sets][:JH]   # hours
    JD = mod.ext[:sets][:JD]   # representative days
    JY = mod.ext[:sets][:JY]   # years/scenarios
    PPA_PAIRS = mod.ext[:sets][:PPA_PAIRS]

    # Extract time series data
    AC = mod.ext[:timeseries][:AC]
    AF = mod.ext[:timeseries][:AF]   # now should be indexed [jh, jd, jy]

    # Extract parameters
    A      = mod.ext[:parameters][:A] 
    B      = mod.ext[:parameters][:B]  
    C      = mod.ext[:parameters][:C]
    IC     = mod.ext[:parameters][:IC]
    λ_EOM       = mod.ext[:parameters][:λ_EOM] 
    g_bar       = mod.ext[:parameters][:g_bar] 
    ρ_EOM       = mod.ext[:parameters][:ρ_EOM] 

    P           = mod.ext[:parameters][:P] # probability of each scenario 
    W           = mod.ext[:parameters][:W] # weights for representative days [jd, jy]   

    # Flags
    is_ppa  = mod.ext[:parameters][:is_PPA]
    
    # Variables
    g   = mod.ext[:variables][:g]   = @variable(mod, [jh=JH, jd=JD, jy=JY], lower_bound=0, base_name="generation")
    cap = mod.ext[:variables][:cap] = @variable(mod, lower_bound=0, base_name="capacity")


    # Start objective terms
    profit_EOM = mod.ext[:expressions][:profit_EOM] = @expression(mod, [jy = JY], 
        0
    )
    
    penalty_EOM = mod.ext[:expressions][:penalty_EOM] = @expression(mod, ρ_EOM/2 * (sum(W[jd, jy] * g[jh, jd, jy]^2 for jh in JH, jd in JD, jy in JY) - 2 * sum(W[jd, jy] * g[jh, jd, jy]* g_bar[jh, jd, jy] for jh in JH, jd in JD, jy in JY )))

    if is_ppa && PPA_market_active
     # Filter PPA pairs relevant to this generator
        local_pairs = [(c, gname) for (c, gname) in PPA_PAIRS if gname == gen_name]

        # Build PPA_AF dictionary
        PPA_AF = Dict(pair => global_AF_dict[gen_name] for pair in local_pairs)
        mod.ext[:timeseries][:PPA_AF] = PPA_AF

        # Extract PPA parameters
        λ_PPA     = mod.ext[:parameters][:λ_PPA]
        g_bar_PPA = mod.ext[:parameters][:g_bar_PPA]
        ρ_PPA     = mod.ext[:parameters][:ρ_PPA]

        mod.ext[:parameters][:S] = Dict(pair => sum(W[jd, jy] * (sum(PPA_AF[pair][jh, jd, jy] for jh in JH)/length(JH)) for jd in JD, jy in JY)  for pair in local_pairs)
        S = mod.ext[:parameters][:S]
        # PPA variables
        D_PPA = mod.ext[:variables][:D_PPA] = @variable(mod, [pair in local_pairs], lower_bound=0, base_name="ppa_demand")

        # PPA contributions to objective
        profit_PPA = mod.ext[:expressions][:profit_PPA] = @expression(mod, [jy = JY], 0   )
        penalty_PPA = mod.ext[:expressions][:penalty_PPA] = @expression(mod, 0)

        # PPA constraints
        mod.ext[:constraints][:ppa_limit] = @constraint(mod, [jh in JH, jd in JD, jy in JY],
            cap >= sum(D_PPA[pair] for pair in local_pairs)
            #C >= sum(D_PPA[pair] for pair in local_pairs)
        )

        mod.ext[:constraints][:gEOMreducedthroughPPA] = @constraint(mod, [jh in JH, jd in JD, jy in JY],
            g[jh, jd, jy] <= (cap - sum(D_PPA[pair] for pair in local_pairs)) * AF[jh, jd, jy]
            #g[jh, jd, jy] <= (C - sum(D_PPA[pair] for pair in local_pairs)) * AF[jh, jd, jy]
        )

        if is_risk
            γ           = mod.ext[:parameters][:γ] # weight of expected revenues and CVAR
            β           = mod.ext[:parameters][:β] # risk aversion parametrization
    
            # Risk-related variables and expressions
            α = mod.ext[:variables][:α] = @variable(mod, base_name = "VAR")
            u = mod.ext[:variables][:u] = @variable(mod, [jy = JY], lower_bound = 0, base_name = "tail profit difference") 

            CVAR = mod.ext[:expressions][:CVAR] = @expression(mod,
                α - ((1/β) * sum(P[jy] * u[jy] for jy in JY))
            )

            # Objective with risk aversion
            mod.ext[:objective] = @objective(mod, Max,
                0
            )
            if γ < 1
                    # CVAR constraint
                mod.ext[:constraints][:VAR_threshold] = @constraint(mod, [jy = JY],
                u[jy] == 0)   
            end

        else
            # Objective without risk aversion
            mod.ext[:objective] = @objective(mod, Max,
                0
            )
        end
    else #Conventional generator without PPA
        if is_risk
            γ           = mod.ext[:parameters][:γ] # weight of expected revenues and CVAR
            β           = mod.ext[:parameters][:β] # risk aversion parametrization

            # Risk-related variables and expressions
            α = mod.ext[:variables][:α] = @variable(mod, base_name = "VAR")
            u = mod.ext[:variables][:u] = @variable(mod, [jy = JY], lower_bound = 0, base_name = "tail profit difference") 

            CVAR = mod.ext[:expressions][:CVAR] = @expression(mod,
                α - ((1/β) * sum(P[jy] * u[jy] for jy in JY))
            )

            # Objective with risk aversion
            mod.ext[:objective] = @objective(mod, Max,
                0
            )
            if γ < 1
                mod.ext[:constraints][:VAR_threshold] = @constraint(mod, [jy = JY],
                u[jy] == 0)   
            end
        else
            # Objective without risk aversion
            mod.ext[:objective] = @objective(mod, Max,
                0
            )
        end
    end

        # Capacity constraints
    mod.ext[:constraints][:cap_limit] = @constraint(mod, [jh in JH, jd in JD, jy in JY],
        g[jh, jd, jy] <= AF[jh, jd, jy] * cap
        #g[jh, jd, jy] <= AF[jh, jd, jy] * C
    )

    mod.ext[:constraints][:cap_investment] = @constraint(mod,
        cap <= C
    )

    return mod
end


function build_generator_agent_AO!(mod::Model, gen_name::String, is_risk::Bool)
    # Extract sets 
    JH = mod.ext[:sets][:JH]   # hours
    JD = mod.ext[:sets][:JD]   # representative days
    JY = mod.ext[:sets][:JY]   # years/scenarios

    # Extract time series data
    AC = mod.ext[:timeseries][:AC]
    AF = mod.ext[:timeseries][:AF]   # now should be indexed [jh, jd, jy]

    # Extract parameters
    A      = mod.ext[:parameters][:A] 
    B      = mod.ext[:parameters][:B]  
    C      = mod.ext[:parameters][:C]
    IC     = mod.ext[:parameters][:IC]
    λ_EOM       = mod.ext[:parameters][:λ_EOM] 
    g_bar       = mod.ext[:parameters][:g_bar] 
    ρ_EOM       = mod.ext[:parameters][:ρ_EOM] 

    P           = mod.ext[:parameters][:P] # probability of each scenario 
    W           = mod.ext[:parameters][:W] # weights for representative days [jd, jy]   

    # Variables
    g   = mod.ext[:variables][:g]   = @variable(mod, [jh=JH, jd=JD, jy=JY], lower_bound=0, base_name="generation")
    cap = mod.ext[:variables][:cap] = @variable(mod, lower_bound=0, base_name="capacity")

    #AO additions
    AO_PAIRS = mod.ext[:sets][:AO_PAIRS]
    local_AO_PAIRS = [(c, g) for (c, g) in AO_PAIRS if g == gen_name]
    println("AO market active for generator ", gen_name)
    D_AO      = mod.ext[:variables][:D_AO]    = @variable(mod, [ao_pair = local_AO_PAIRS], lower_bound = 0, base_name="ao_demand") # in GWh; generator D_AO ≥ 0 = quantity sold
    profit_AO = mod.ext[:expressions][:profitAOutility] = @expression(mod, [jy = JY], 0)
    penalty_AO = mod.ext[:expressions][:penalty_AO] = @expression(mod, 0)
    # AO quantity (energy) per scenario cannot exceed cap * (hours in one scenario) = cap * nReprDays * nTimestepsPerDay
    n_hours_per_scenario = length(JH) * length(JD)
    mod.ext[:constraints][:AO_max] = @constraint(mod, [pair in local_AO_PAIRS], D_AO[pair] <= cap * n_hours_per_scenario)

    # Start objective terms
    profit_EOM = mod.ext[:expressions][:profit_EOM] = @expression(mod, [jy = JY], 0 )
    penalty_EOM = mod.ext[:expressions][:penalty_EOM] = @expression(mod, 0)


    if is_risk
        γ           = mod.ext[:parameters][:γ] # weight of expected revenues and CVAR
        β           = mod.ext[:parameters][:β] # risk aversion parametrization

        # Risk-related variables and expressions
        α = mod.ext[:variables][:α] = @variable(mod, base_name = "VAR")
        u = mod.ext[:variables][:u] = @variable(mod, [jy = JY], lower_bound = 0, base_name = "tail profit difference") 

        CVAR = mod.ext[:expressions][:CVAR] = @expression(mod,
            α - ((1/β) * sum(P[jy] * u[jy] for jy in JY))
        )

        # Objective with risk aversion
        mod.ext[:objective] = @objective(mod, Max,
            0
        )
        if γ < 1
            mod.ext[:constraints][:VAR_threshold] = @constraint(mod, [jy = JY],
                α - (profit_EOM[jy]+profit_AO[jy]) <= u[jy] )
        end  
    else
        # Objective without risk aversion
        mod.ext[:objective] = @objective(mod, Max,
            0
        )
    end

        # Capacity constraints
    mod.ext[:constraints][:cap_limit] = @constraint(mod, [jh in JH, jd in JD, jy in JY],
        g[jh, jd, jy] <= AF[jh, jd, jy] * cap
        #g[jh, jd, jy] <= AF[jh, jd, jy] * C
    )

    mod.ext[:constraints][:cap_investment] = @constraint(mod,
        cap <= C
    )

    return mod
end



function build_generator_agent_CfD_AO!(mod::Model, gen_name::String, data::Dict, global_AF_dict::Dict, is_risk::Bool, CfD_market_active::Bool, Pool_market_active::Bool, AO_market_active::Bool)
    #It is currently not planned to combine CfD and AO on the generator simulated
    print("I can't combine CfD and AO for generators")
    return mod
end

function build_generator_agent_Pool_AO!(mod::Model, gen_name::String, data::Dict, global_AF_dict::Dict, is_risk::Bool, CfD_market_active::Bool, Pool_market_active::Bool, AO_market_active::Bool)
    #It is currently not planned to combine CfD and AO on the generator simulated
    print("I can't combine Pool and AO for generators")
    return mod
end