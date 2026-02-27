"""
    optimal_social_planner!(mod, agents, data, global_AF_dict, is_risk, EOM)

Build and solve one welfare maximization: one risk-averse objective, all consumer and
generator constraints, no contract markets. Uses data from define_social_planner_parameters!.
"""
function optimal_social_planner!(
    mod::Model,
    agents::Dict,
    data::Dict,
    global_AF_dict::Dict,
    is_risk::Bool,
    EOM::Dict,
)
    println("Building optimal social planner (single welfare maximization)...")

    JH = mod.ext[:sets][:JH]
    JD = mod.ext[:sets][:JD]
    JY = mod.ext[:sets][:JY]
    P = mod.ext[:parameters][:P]
    W = mod.ext[:parameters][:W]
    γ = mod.ext[:parameters][:γ]
    β = mod.ext[:parameters][:β]
    planner = mod.ext[:planner]
    cons = planner[:consumers]
    gens = planner[:generators]
    system_demand = EOM["D"]

    # ---------- Variables ----------
    # Generators: dispatch and capacity
    g_gen = Dict{String,Any}()
    cap_gen = Dict{String,Any}()
    for r in agents[:Gen]
        g_gen[r] = @variable(mod, [jh=JH, jd=JD, jy=JY], lower_bound=0, base_name="g_" * r)
        cap_gen[r] = @variable(mod, lower_bound=0, base_name="cap_" * r)
    end

    # Consumers: same variables as build_consumer_agent (no contract vars)
    gpv = Dict{String,Any}()
    ch = Dict{String,Any}()
    dis = Dict{String,Any}()
    e = Dict{String,Any}()
    d_ELA = Dict{String,Any}()
    d_VOLL = Dict{String,Any}()
    w_off_p = Dict{String,Any}()
    w_inj_p = Dict{String,Any}()
    storage_cap = Dict{String,Any}()
    inverter_cap_s = Dict{String,Any}()
    inverter_cap_pv = Dict{String,Any}()
    pv_cap = Dict{String,Any}()

    for c in agents[:Cons]
        gpv[c] = @variable(mod, [jh=JH, jd=JD, jy=JY], lower_bound=0, base_name="gpv_" * c)
        ch[c] = @variable(mod, [jh=JH, jd=JD, jy=JY], lower_bound=0, base_name="ch_" * c)
        dis[c] = @variable(mod, [jh=JH, jd=JD, jy=JY], lower_bound=0, base_name="dis_" * c)
        e[c] = @variable(mod, [jh=JH, jd=JD, jy=JY], lower_bound=0, base_name="e_" * c)
        d_ELA[c] = @variable(mod, [jh=JH, jd=JD, jy=JY], lower_bound=0, base_name="dela_" * c)
        d_VOLL[c] = @variable(mod, [jh=JH, jd=JD, jy=JY], lower_bound=0, base_name="dvoll_" * c)
        w_off_p[c] = @variable(mod, [jh=JH, jd=JD, jy=JY], lower_bound=0, base_name="w_off_" * c)
        w_inj_p[c] = @variable(mod, [jh=JH, jd=JD, jy=JY], lower_bound=0, base_name="w_inj_" * c)
        storage_cap[c] = @variable(mod, lower_bound=0, base_name="storage_cap_" * c)
        inverter_cap_s[c] = @variable(mod, lower_bound=0, base_name="inv_s_" * c)
        inverter_cap_pv[c] = @variable(mod, lower_bound=0, base_name="inv_pv_" * c)
        pv_cap[c] = @variable(mod, lower_bound=0, base_name="pv_cap_" * c)
    end

    # Risk (system-level CVaR on social welfare)
    if is_risk
        α = @variable(mod, base_name="VaR_system")
        u = @variable(mod, [jy=JY], lower_bound=0, base_name="tail_welfare_system")
    end

    # ---------- Generator constraints ----------
    for r in agents[:Gen]
        AF_r = gens[:AF][r]
        @constraint(mod, [jh=JH, jd=JD, jy=JY], g_gen[r][jh, jd, jy] <= AF_r[jh, jd, jy] * cap_gen[r])
        @constraint(mod, cap_gen[r] <= gens[:C][r])
    end

    # ---------- Consumer constraints ----------
    d_ELA_max = cons[:d_ELA_max]
    d_VOLL_max = cons[:d_VOLL_max]
    PV_AF_c = cons[:PV_AF]
    PV_cap_max_c = cons[:PV_cap_max]
    Storage_cap_max_c = cons[:Storage_cap_max]

    for c in agents[:Cons]
        # Demand limits
        @constraint(mod, [jh=JH, jd=JD, jy=JY], d_ELA[c][jh, jd, jy] <= d_ELA_max[c][jh, jd, jy])
        @constraint(mod, [jh=JH, jd=JD, jy=JY], d_VOLL[c][jh, jd, jy] <= d_VOLL_max[c][jh, jd, jy])
        # PV: generation limit and inverter
        @constraint(mod, [jh=JH, jd=JD, jy=JY], gpv[c][jh, jd, jy] <= PV_AF_c[c][jh, jd, jy] * pv_cap[c])
        @constraint(mod, [jh=JH, jd=JD, jy=JY], gpv[c][jh, jd, jy] <= inverter_cap_pv[c])
        @constraint(mod, pv_cap[c] <= PV_cap_max_c[c])
        # Storage capacity
        @constraint(mod, storage_cap[c] <= Storage_cap_max_c[c])
        # Storage dynamics
        Decay = cons[:Decay][c]
        EC = cons[:EC][c]
        ED = cons[:ED][c]
        @constraint(mod, [jd=JD, jy=JY], e[c][1, jd, jy] == storage_cap[c] / 2)
        @constraint(mod, [jd=JD, jy=JY], e[c][last(JH), jd, jy] == storage_cap[c] / 2)
        @constraint(mod, [jd=JD, jy=JY, t in JH[2:end]], e[c][t, jd, jy] == Decay * e[c][t-1, jd, jy] + ch[c][t, jd, jy] * EC - dis[c][t, jd, jy] / ED)
        @constraint(mod, [jh=JH, jd=JD, jy=JY], e[c][jh, jd, jy] <= storage_cap[c])
        @constraint(mod, [jh=JH, jd=JD, jy=JY], ch[c][jh, jd, jy] <= inverter_cap_s[c])
        @constraint(mod, [jh=JH, jd=JD, jy=JY], dis[c][jh, jd, jy] <= inverter_cap_s[c])
        @constraint(mod, storage_cap[c] >= inverter_cap_s[c])
        # Physical balance (demand - pv + ch - dis = withdrawal - injection)
        @constraint(mod, [jh=JH, jd=JD, jy=JY],
            d_ELA[c][jh, jd, jy] + d_VOLL[c][jh, jd, jy] - gpv[c][jh, jd, jy] + ch[c][jh, jd, jy] - dis[c][jh, jd, jy] == w_off_p[c][jh, jd, jy] - w_inj_p[c][jh, jd, jy])
        # Withdrawal / injection limits
        @constraint(mod, [jh=JH, jd=JD, jy=JY], w_off_p[c][jh, jd, jy] <= cons[:wwith][c])
        @constraint(mod, [jh=JH, jd=JD, jy=JY], w_inj_p[c][jh, jd, jy] <= cons[:winj][c])
    end

    # ---------- System energy balance ----------
    # Total generation = system demand + total consumer net demand (d_ELA + d_VOLL - gpv - dis + ch)
    @constraint(mod, [jh=JH, jd=JD, jy=JY],
        sum(g_gen[r][jh, jd, jy] for r in agents[:Gen]) ==
        system_demand[jh, jd, jy] +
        sum(d_ELA[c][jh, jd, jy] + d_VOLL[c][jh, jd, jy] - gpv[c][jh, jd, jy] - dis[c][jh, jd, jy] + ch[c][jh, jd, jy] for c in agents[:Cons])
    )

    # ---------- Welfare expressions ----------
    # Consumer utility (same as solve_consumer_agent): VOLL*(d_ELA+d_VOLL) - (VOLL/(2*d_ELA_max))*d_ELA^2
    VOLL_c = cons[:VOLL]
    cons_welfare = Dict{String,Any}()
    for c in agents[:Cons]
        d_ela_max_c = d_ELA_max[c]
        cons_welfare[c] = @expression(mod, [jy=JY],
            sum(W[jd, jy] * (
                VOLL_c[c] * (d_ELA[c][jh, jd, jy] + d_VOLL[c][jh, jd, jy]) -
                (VOLL_c[c] / max(1e-12, 2 * d_ela_max_c[jh, jd, jy])) * d_ELA[c][jh, jd, jy]^2
            ) for jh in JH, jd in JD)
            - pv_cap[c] * cons[:ICpv][c]
            - storage_cap[c] * cons[:ICs][c]
            - inverter_cap_s[c] * cons[:ICinvs][c]
            - inverter_cap_pv[c] * cons[:ICinvpv][c]
        )
    end

    # Generator cost (variable + investment): A/2*g^2 + B[jy]*g + IC*cap
    A_r = gens[:A]
    B_r = gens[:B]
    IC_r = gens[:IC]
    gen_cost = Dict{String,Any}()
    for r in agents[:Gen]
        gen_cost[r] = @expression(mod, [jy=JY],
            sum(W[jd, jy] * (
                (A_r[r] / 2) * g_gen[r][jh, jd, jy]^2 + B_r[r][jy] * g_gen[r][jh, jd, jy]
            ) for jh in JH, jd in JD)
            + IC_r[r] * cap_gen[r]
        )
    end

    # System welfare per scenario
    system_welfare = @expression(mod, [jy=JY],
        sum(cons_welfare[c][jy] for c in agents[:Cons]) -
        sum(gen_cost[r][jy] for r in agents[:Gen])
    )

    # ---------- Objective ----------
    if is_risk
        CVAR = @expression(mod, α - (1/β) * sum(P[jy] * u[jy] for jy in JY))
        @objective(mod, Max, γ * sum(P[jy] * system_welfare[jy] for jy in JY) + (1 - γ) * CVAR)
        @constraint(mod, [jy=JY], α - system_welfare[jy] <= u[jy])
    else
        @objective(mod, Max, sum(P[jy] * system_welfare[jy] for jy in JY))
    end

    # Store references for later result extraction
    mod.ext[:variables] = Dict(
        :g_gen => g_gen, :cap_gen => cap_gen,
        :gpv => gpv, :ch => ch, :dis => dis, :e => e,
        :d_ELA => d_ELA, :d_VOLL => d_VOLL,
        :w_off_p => w_off_p, :w_inj_p => w_inj_p,
        :storage_cap => storage_cap, :inverter_cap_s => inverter_cap_s,
        :inverter_cap_pv => inverter_cap_pv, :pv_cap => pv_cap,
    )
    mod.ext[:expressions] = Dict(:system_welfare => system_welfare)

    println("Solving optimal social planner...")
    optimize!(mod)
    println("Optimal social planner completed.")
    return mod
end
