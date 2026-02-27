
import MathOptInterface as MOI

function ADMM_subroutine_EOM!(m::String, results::Dict, ADMM::Dict, EOM::Dict, mod::Model, agents::Dict, TO::TimerOutput, is_risk::Bool)
    TO_local = TimerOutput()

    # -------------------------------
    # 1) Compute ADMM penalty terms
    # -------------------------------
    @timeit TO_local "Compute ADMM penalty terms" begin
        # EOM (market) terms: 3D arrays over (jh, jd, jy)
        mod.ext[:parameters][:g_bar] = results["g"][m][end] .- (1/(EOM["nAgents"] + 1)) .* ADMM["Imbalances"]["EOM"][end]
        mod.ext[:parameters][:λ_EOM] = results["λ"]["EOM"][end]
        mod.ext[:parameters][:ρ_EOM] = ADMM["ρ"]["EOM"][end]
    end

    # -------------------------------
    # 2) Solve agent problem
    # -------------------------------
    if m in agents[:Gen]
        @timeit TO_local "Solve generator problems" begin
            solve_generator_agent_EOM!(mod, m, is_risk)            
        end
    elseif m in agents[:Cons]
        @timeit TO_local "Solve consumer problems" begin
            solve_consumer_agent_EOM!(mod, m, is_risk)
        end
    end

    # If the solver did not produce a feasible solution, value() will return NaN and ADMM will propagate NaNs.
    term = termination_status(mod)
    prim = primal_status(mod)
    if !(prim == MOI.FEASIBLE_POINT || term in (MOI.OPTIMAL, MOI.LOCALLY_SOLVED))
        error("Agent $m failed solve: termination_status=$term, primal_status=$prim")
    end

    # -------------------------------
    # 3) Query results
    # -------------------------------
    @timeit TO_local "Query results" begin
        # EOM decision (3D: jh, jd, jy)
        g_val = Array(value.(mod.ext[:variables][:g]))
        if any(isnan, g_val)
            error("Agent $m produced NaN values for g; likely due to infeasible/unbounded solve. termination_status=$(termination_status(mod)), primal_status=$(primal_status(mod))")
        end
        push!(results["g"][m], g_val)

        if m in agents[:Cons]

            push!(results["d_ELA"][m], Array(value.(mod.ext[:variables][:d_ELA])))
            push!(results["d_VOLL"][m], Array(value.(mod.ext[:variables][:d_VOLL])))
            push!(results["d_ELA_max"][m], Array(mod.ext[:timeseries][:d_ELA_max]))  # parameters, so no value()
            push!(results["d_VOLL_max"][m], Array(mod.ext[:timeseries][:d_VOLL_max]))
            push!(results["ch"][m], Array(value.(mod.ext[:variables][:ch])))
            push!(results["dis"][m], Array(value.(mod.ext[:variables][:dis])))
            push!(results["gpv"][m], Array(value.(mod.ext[:variables][:gpv])))
            push!(results["pv_cap"][m], value(mod.ext[:variables][:pv_cap]))
            push!(results["storage_cap"][m], value(mod.ext[:variables][:storage_cap]))

        end

        if m in agents[:Gen]
            push!(results["cap"][m], value(mod.ext[:variables][:cap]))
        end
    end
    # -------------------------------
    # 4) Merge timers
    # -------------------------------
    merge!(TO, TO_local)
end


function ADMM_subroutine_CfD!(m::String, results::Dict, ADMM::Dict, EOM::Dict, mod::Model, agents::Dict, TO::TimerOutput, PPA::Dict, is_risk::Bool, PPA_market_active::Bool)
    TO_local = TimerOutput()

    # -------------------------------
    # 1) Compute ADMM penalty terms
    # -------------------------------
    @timeit TO_local "Compute ADMM penalty terms" begin
        # EOM (market) terms: 3D arrays over (jh, jd, jy)
        mod.ext[:parameters][:g_bar] = results["g"][m][end] .- (1/(EOM["nAgents"] + 1)) .* ADMM["Imbalances"]["EOM"][end]
        mod.ext[:parameters][:λ_EOM] = results["λ"]["EOM"][end]
        mod.ext[:parameters][:ρ_EOM] = ADMM["ρ"]["EOM"][end]
        if PPA_market_active
            # PPA terms (scalar per pair)
            if m in agents[:Cons] || m in agents[:GensPPA]
                local_pairs = m in agents[:Cons] ? [(m, g) for g in agents[:GensPPA]] : [(c, m) for c in agents[:Cons]]
                for pair in local_pairs
                    # g_bar_PPA = last scaled decision - imbalance fraction
                    mod.ext[:parameters][:g_bar_PPA][pair] = results["D_PPA_scaled"][m][pair][end] -
                        (1/(PPA["nPPA"] + 1)) * ADMM["Imbalances"]["PPA"][pair][end]

                    mod.ext[:parameters][:λ_PPA][pair] = results["λ"]["PPA"][pair][end]
                    mod.ext[:parameters][:ρ_PPA][pair] = ADMM["ρ"]["PPA"][pair][end]
                end
            end
        end
    end

    # -------------------------------
    # 2) Solve agent problem
    # -------------------------------
    if m in agents[:Gen]
        @timeit TO_local "Solve generator problems" begin
            if m in agents[:GensCfD]
                solve_generator_agent_CfD!(mod, m, is_risk)  
            else
                solve_generator_agent_EOM!(mod,m, is_risk)       
            end   
        end
    elseif m in agents[:Cons]
        @timeit TO_local "Solve consumer problems" begin
            solve_consumer_agent_CfD!(mod, m, is_risk)
        end
    end


    # -------------------------------
    # 3) Query results
    # -------------------------------
    @timeit TO_local "Query results" begin
        # EOM decision (3D: jh, jd, jy)
        push!(results["g"][m], Array(value.(mod.ext[:variables][:g])))

        if m in agents[:Cons]

            push!(results["d_ELA"][m], Array(value.(mod.ext[:variables][:d_ELA])))
            push!(results["d_VOLL"][m], Array(value.(mod.ext[:variables][:d_VOLL])))
            push!(results["d_ELA_max"][m], Array(mod.ext[:timeseries][:d_ELA_max]))  # parameters, so no value()
            push!(results["d_VOLL_max"][m], Array(mod.ext[:timeseries][:d_VOLL_max]))
            push!(results["ch"][m], Array(value.(mod.ext[:variables][:ch])))
            push!(results["dis"][m], Array(value.(mod.ext[:variables][:dis])))
            push!(results["gpv"][m], Array(value.(mod.ext[:variables][:gpv])))
            push!(results["pv_cap"][m], value(mod.ext[:variables][:pv_cap]))
            push!(results["storage_cap"][m], value(mod.ext[:variables][:storage_cap]))

            # PPA per-pair outputs
            if PPA_market_active
                local_pairs = [(m, g) for g in agents[:GensPPA]]
                D_PPA    = mod.ext[:variables][:D_PPA]
                usagePPA = mod.ext[:variables][:usage_PPA]
                PPA_AF   = mod.ext[:timeseries][:PPA_AF]    # Dict[(c,g)] => Array{Float64,3}
                W        = mod.ext[:parameters][:W]         # 2D weights [jd, jy]

                JH = mod.ext[:sets][:JH]
                JD = mod.ext[:sets][:JD]
                JY = mod.ext[:sets][:JY]

                for pair in local_pairs
                    dppa = value(D_PPA[pair])
                    # Aggregate AF across hours and representative days with weights W; no scenario probability here
                    S = sum(W[jd, jy] * (sum(PPA_AF[pair][jh, jd, jy] for jh in JH)/length(JH)) for jd in JD, jy in JY)

                    push!(results["D_PPA"][m][pair], dppa)
                    push!(results["D_PPA_scaled"][m][pair], dppa * S)

                    # Extract the 3D slice (jh, jd, jy) from 4D usage_PPA variable
                    usage_array = Array([value(usagePPA[jh, jd, jy, pair]) for jh in JH, jd in JD, jy in JY])
                    push!(results["usage_PPA"][m][pair], usage_array)
                end
            end
        end

        if m in agents[:Gen]
            push!(results["cap"][m], value(mod.ext[:variables][:cap]))
            if PPA_market_active
                if m in agents[:GensPPA]
                    local_pairs = [(c, m) for c in agents[:Cons]]
                    D_PPA  = mod.ext[:variables][:D_PPA]
                    PPA_AF = mod.ext[:timeseries][:PPA_AF]    # Dict[(c,g)] => Array{Float64,3}
                    W      = mod.ext[:parameters][:W]

                    JH = mod.ext[:sets][:JH]
                    JD = mod.ext[:sets][:JD]
                    JY = mod.ext[:sets][:JY]

                    for pair in local_pairs
                        dppa = value(D_PPA[pair])
                        S = sum(W[jd, jy] * (sum(PPA_AF[pair][jh, jd, jy] for jh in JH)/length(JH)) for jd in JD, jy in JY)

                        push!(results["D_PPA"][m][pair], dppa)
                        push!(results["D_PPA_scaled"][m][pair], dppa * S)
                    end
                end
            end
        end
    end

    # -------------------------------
    # 4) Merge timers
    # -------------------------------
    merge!(TO, TO_local)
end


function ADMM_subroutine_Pool!(m::String, results::Dict, ADMM::Dict, EOM::Dict, mod::Model, agents::Dict, TO::TimerOutput, PPA::Dict, is_risk::Bool, PPA_market_active::Bool)
    TO_local = TimerOutput()

    # -------------------------------
    # 1) Compute ADMM penalty terms
    # -------------------------------
    @timeit TO_local "Compute ADMM penalty terms" begin
        # EOM (market) terms: 3D arrays over (jh, jd, jy)
        mod.ext[:parameters][:g_bar] = results["g"][m][end] .- (1/(EOM["nAgents"] + 1)) .* ADMM["Imbalances"]["EOM"][end]
        mod.ext[:parameters][:λ_EOM] = results["λ"]["EOM"][end]
        mod.ext[:parameters][:ρ_EOM] = ADMM["ρ"]["EOM"][end]
        if PPA_market_active
            # PPA terms (scalar per pair)
            if m in agents[:Cons] || m in agents[:GensPPA]
                local_pairs = m in agents[:Cons] ? [(m, g) for g in agents[:GensPPA]] : [(c, m) for c in agents[:Cons]]
                for pair in local_pairs
                    # g_bar_PPA = last scaled decision - imbalance fraction
                    mod.ext[:parameters][:g_bar_PPA][pair] = results["D_PPA_scaled"][m][pair][end] -
                        (1/(PPA["nPPA"] + 1)) * ADMM["Imbalances"]["PPA"][pair][end]

                    mod.ext[:parameters][:λ_PPA][pair] = results["λ"]["PPA"][pair][end]
                    mod.ext[:parameters][:ρ_PPA][pair] = ADMM["ρ"]["PPA"][pair][end]
                end
            end
        end
    end

    # -------------------------------
    # 2) Solve agent problem
    # -------------------------------
    if m in agents[:Gen]
        @timeit TO_local "Solve generator problems" begin
            if m in agents[:GensCfD]
                solve_generator_agent_Pool!(mod, m, is_risk)  
            else
                solve_generator_agent_EOM!(mod,m, is_risk)       
            end   
        end
    elseif m in agents[:Cons]
        @timeit TO_local "Solve consumer problems" begin
            solve_consumer_agent_Pool!(mod, m, is_risk)
        end
    end


    # -------------------------------
    # 3) Query results
    # -------------------------------
    @timeit TO_local "Query results" begin
        # EOM decision (3D: jh, jd, jy)
        push!(results["g"][m], Array(value.(mod.ext[:variables][:g])))

        if m in agents[:Cons]

            push!(results["d_ELA"][m], Array(value.(mod.ext[:variables][:d_ELA])))
            push!(results["d_VOLL"][m], Array(value.(mod.ext[:variables][:d_VOLL])))
            push!(results["d_ELA_max"][m], Array(mod.ext[:timeseries][:d_ELA_max]))  # parameters, so no value()
            push!(results["d_VOLL_max"][m], Array(mod.ext[:timeseries][:d_VOLL_max]))
            push!(results["ch"][m], Array(value.(mod.ext[:variables][:ch])))
            push!(results["dis"][m], Array(value.(mod.ext[:variables][:dis])))
            push!(results["gpv"][m], Array(value.(mod.ext[:variables][:gpv])))
            push!(results["pv_cap"][m], value(mod.ext[:variables][:pv_cap]))
            push!(results["storage_cap"][m], value(mod.ext[:variables][:storage_cap]))

            # PPA per-pair outputs
            if PPA_market_active
                local_pairs = [(m, g) for g in agents[:GensPPA]]
                D_PPA    = mod.ext[:variables][:D_PPA]
                usagePPA = mod.ext[:variables][:usage_PPA]
                PPA_AF   = mod.ext[:timeseries][:PPA_AF]    # Dict[(c,g)] => Array{Float64,3}
                W        = mod.ext[:parameters][:W]         # 2D weights [jd, jy]

                JH = mod.ext[:sets][:JH]
                JD = mod.ext[:sets][:JD]
                JY = mod.ext[:sets][:JY]

                for pair in local_pairs
                    dppa = value(D_PPA[pair])
                    # Aggregate AF across hours and representative days with weights W; no scenario probability here
                    S = sum(W[jd, jy] * (sum(PPA_AF[pair][jh, jd, jy] for jh in JH)/length(JH)) for jd in JD, jy in JY)

                    push!(results["D_PPA"][m][pair], dppa)
                    push!(results["D_PPA_scaled"][m][pair], dppa * S)

                    # Extract the 3D slice (jh, jd, jy) from 4D usage_PPA variable
                    usage_array = Array([value(usagePPA[jh, jd, jy, pair]) for jh in JH, jd in JD, jy in JY])
                    push!(results["usage_PPA"][m][pair], usage_array)
                end
            end
        end

        if m in agents[:Gen]
            push!(results["cap"][m], value(mod.ext[:variables][:cap]))
            if PPA_market_active
                if m in agents[:GensPPA]
                    local_pairs = [(c, m) for c in agents[:Cons]]
                    D_PPA  = mod.ext[:variables][:D_PPA]
                    PPA_AF = mod.ext[:timeseries][:PPA_AF]    # Dict[(c,g)] => Array{Float64,3}
                    W      = mod.ext[:parameters][:W]

                    JH = mod.ext[:sets][:JH]
                    JD = mod.ext[:sets][:JD]
                    JY = mod.ext[:sets][:JY]

                    for pair in local_pairs
                        dppa = value(D_PPA[pair])
                        S = sum(W[jd, jy] * (sum(PPA_AF[pair][jh, jd, jy] for jh in JH)/length(JH)) for jd in JD, jy in JY)

                        push!(results["D_PPA"][m][pair], dppa)
                        push!(results["D_PPA_scaled"][m][pair], dppa * S)
                    end
                end
            end
        end
    end

    # -------------------------------
    # 4) Merge timers
    # -------------------------------
    merge!(TO, TO_local)
end


function ADMM_subroutine_AO!(m::String, results::Dict, ADMM::Dict, EOM::Dict, mod::Model, agents::Dict, TO::TimerOutput, is_risk::Bool)
    TO_local = TimerOutput()

    # -------------------------------
    # 1) Compute ADMM penalty terms
    # -------------------------------
    @timeit TO_local "Compute ADMM penalty terms" begin
        # EOM (market) terms: 3D arrays over (jh, jd, jy)
        mod.ext[:parameters][:g_bar] = results["g"][m][end] .- (1/(EOM["nAgents"] + 1)) .* ADMM["Imbalances"]["EOM"][end]
        mod.ext[:parameters][:λ_EOM] = results["λ"]["EOM"][end]
        mod.ext[:parameters][:ρ_EOM] = ADMM["ρ"]["EOM"][end]
        if m in agents[:Cons] || m in agents[:GensAO]
            local_pairs = m in agents[:Cons] ? [(m, g) for g in agents[:GensAO]] : [(c, m) for c in agents[:Cons]]
            for pair in local_pairs
                mod.ext[:parameters][:premium_AO][pair] = results["AO_premium"][pair][end]
                mod.ext[:parameters][:g_bar_AO][pair] = results["D_AO"][m][pair][end] -
                    (1/(length(agents[:AO]) + 1)) * ADMM["Imbalances"]["AO"][pair][end]
                mod.ext[:parameters][:ρ_AO][pair] = ADMM["ρ"]["AO"][pair][end]
                mod.ext[:parameters][:λ_EOM_scenario_average] = results["λ"]["EOMaveragedforAO"][end]
            end
        end
    end

    # -------------------------------
    # 2) Solve agent problem
    # -------------------------------
    if m in agents[:Gen]
        @timeit TO_local "Solve generator problems" begin
            if m in agents[:GensAO]
                solve_generator_agent_AO!(mod, m, is_risk)  
            else
                solve_generator_agent_EOM!(mod,m, is_risk)       
            end   
        end
    elseif m in agents[:Cons]
        @timeit TO_local "Solve consumer problems" begin
            solve_consumer_agent_AO!(mod, m, is_risk)
        end
    end

    # Stop immediately if solver didn't produce a feasible point (otherwise value() -> NaN -> NaN prices next ADMM iter).
    term = termination_status(mod)
    prim = primal_status(mod)
    if !(prim == MOI.FEASIBLE_POINT || term in (MOI.OPTIMAL, MOI.LOCALLY_SOLVED))
        error("Agent $m failed AO solve: termination_status=$term, primal_status=$prim")
    end


    # -------------------------------
    # 3) Query results
    # -------------------------------
    @timeit TO_local "Query results" begin
        # EOM decision (3D: jh, jd, jy)
        g_val = Array(value.(mod.ext[:variables][:g]))
        if any(isnan, g_val)
            error("Agent $m produced NaN values for g in AO; termination_status=$(termination_status(mod)), primal_status=$(primal_status(mod))")
        end
        push!(results["g"][m], g_val)

        if m in agents[:Cons]

            push!(results["d_ELA"][m], Array(value.(mod.ext[:variables][:d_ELA])))
            push!(results["d_VOLL"][m], Array(value.(mod.ext[:variables][:d_VOLL])))
            push!(results["d_ELA_max"][m], Array(mod.ext[:timeseries][:d_ELA_max]))  # parameters, so no value()
            push!(results["d_VOLL_max"][m], Array(mod.ext[:timeseries][:d_VOLL_max]))
            push!(results["ch"][m], Array(value.(mod.ext[:variables][:ch])))
            push!(results["dis"][m], Array(value.(mod.ext[:variables][:dis])))
            push!(results["gpv"][m], Array(value.(mod.ext[:variables][:gpv])))
            push!(results["pv_cap"][m], value(mod.ext[:variables][:pv_cap]))
            push!(results["storage_cap"][m], value(mod.ext[:variables][:storage_cap]))


            local_pairs = [(m, g) for g in agents[:GensAO]]
            D_AO    = mod.ext[:variables][:D_AO]
            W        = mod.ext[:parameters][:W]         # 2D weights [jd, jy]

            for pair in local_pairs
                dao = value(D_AO[pair])
                push!(results["D_AO"][m][pair], dao)
            end
        end

        if m in agents[:Gen]
        push!(results["cap"][m], value(mod.ext[:variables][:cap]))
            if m in agents[:GensAO]
                local_pairs = [(c, m) for c in agents[:Cons]]
                D_AO  = mod.ext[:variables][:D_AO]

                for pair in local_pairs
                    dao = value(D_AO[pair])
                    push!(results["D_AO"][m][pair], dao)
                end
            end
        end
    end

    # -------------------------------
    # 4) Merge timers
    # -------------------------------
    merge!(TO, TO_local)
end


function ADMM_subroutine_CfD_AO!(m::String, results::Dict, ADMM::Dict, EOM::Dict, mod::Model, agents::Dict, TO::TimerOutput, PPA::Dict, is_risk::Bool, PPA_market_active::Bool)
    TO_local = TimerOutput()

    # -------------------------------
    # 1) Compute ADMM penalty terms
    # -------------------------------
    @timeit TO_local "Compute ADMM penalty terms" begin
        # EOM (market) terms: 3D arrays over (jh, jd, jy)
        mod.ext[:parameters][:g_bar] = results["g"][m][end] .- (1/(EOM["nAgents"] + 1)) .* ADMM["Imbalances"]["EOM"][end]
        mod.ext[:parameters][:λ_EOM] = results["λ"]["EOM"][end]
        mod.ext[:parameters][:ρ_EOM] = ADMM["ρ"]["EOM"][end]
        if PPA_market_active
            # PPA terms (scalar per pair)
            if m in agents[:Cons] || m in agents[:GensPPA]
                local_pairs = m in agents[:Cons] ? [(m, g) for g in agents[:GensPPA]] : [(c, m) for c in agents[:Cons]]
                for pair in local_pairs
                    # g_bar_PPA = last scaled decision - imbalance fraction
                    mod.ext[:parameters][:g_bar_PPA][pair] = results["D_PPA_scaled"][m][pair][end] -
                        (1/(PPA["nPPA"] + 1)) * ADMM["Imbalances"]["PPA"][pair][end]

                    mod.ext[:parameters][:λ_PPA][pair] = results["λ"]["PPA"][pair][end]
                    mod.ext[:parameters][:ρ_PPA][pair] = ADMM["ρ"]["PPA"][pair][end]
                end
            end
        end
    end

    # -------------------------------
    # 2) Solve agent problem
    # -------------------------------
    if m in agents[:Gen]
        @timeit TO_local "Solve generator problems" begin
            if m in agents[:GensCfD] && m in agents[:GensAO]
                print("This should not be reached")
            elseif m in agents[:GensCfD]
                solve_generator_agent_CfD!(mod,m, is_risk)
            elseif m in agents[:GensAO]
                solve_generator_agent_AO!(mod,m, is_risk)
            else
                solve_generator_agent_EOM!(mod,m, is_risk)       
            end   
        end
    elseif m in agents[:Cons]
        @timeit TO_local "Solve consumer problems" begin
            solve_consumer_agent_CfD_AO!(mod, m, is_risk)
        end
    end


    # -------------------------------
    # 3) Query results
    # -------------------------------
    @timeit TO_local "Query results" begin
        # EOM decision (3D: jh, jd, jy)
        push!(results["g"][m], Array(value.(mod.ext[:variables][:g])))

        if m in agents[:Cons]

            push!(results["d_ELA"][m], Array(value.(mod.ext[:variables][:d_ELA])))
            push!(results["d_VOLL"][m], Array(value.(mod.ext[:variables][:d_VOLL])))
            push!(results["d_ELA_max"][m], Array(mod.ext[:timeseries][:d_ELA_max]))  # parameters, so no value()
            push!(results["d_VOLL_max"][m], Array(mod.ext[:timeseries][:d_VOLL_max]))
            push!(results["ch"][m], Array(value.(mod.ext[:variables][:ch])))
            push!(results["dis"][m], Array(value.(mod.ext[:variables][:dis])))
            push!(results["gpv"][m], Array(value.(mod.ext[:variables][:gpv])))
            push!(results["pv_cap"][m], value(mod.ext[:variables][:pv_cap]))
            push!(results["storage_cap"][m], value(mod.ext[:variables][:storage_cap]))

            # PPA per-pair outputs
            if PPA_market_active
                local_pairs = [(m, g) for g in agents[:GensPPA]]
                D_PPA    = mod.ext[:variables][:D_PPA]
                usagePPA = mod.ext[:variables][:usage_PPA]
                PPA_AF   = mod.ext[:timeseries][:PPA_AF]    # Dict[(c,g)] => Array{Float64,3}
                W        = mod.ext[:parameters][:W]         # 2D weights [jd, jy]

                JH = mod.ext[:sets][:JH]
                JD = mod.ext[:sets][:JD]
                JY = mod.ext[:sets][:JY]

                for pair in local_pairs
                    dppa = value(D_PPA[pair])
                    # Aggregate AF across hours and representative days with weights W; no scenario probability here
                    S = sum(W[jd, jy] * (sum(PPA_AF[pair][jh, jd, jy] for jh in JH)/length(JH)) for jd in JD, jy in JY)

                    push!(results["D_PPA"][m][pair], dppa)
                    push!(results["D_PPA_scaled"][m][pair], dppa * S)

                    # Extract the 3D slice (jh, jd, jy) from 4D usage_PPA variable
                    usage_array = Array([value(usagePPA[jh, jd, jy, pair]) for jh in JH, jd in JD, jy in JY])
                    push!(results["usage_PPA"][m][pair], usage_array)
                end
            end
        end

        if m in agents[:Gen]
            push!(results["cap"][m], value(mod.ext[:variables][:cap]))
            if PPA_market_active
                if m in agents[:GensPPA]
                    local_pairs = [(c, m) for c in agents[:Cons]]
                    D_PPA  = mod.ext[:variables][:D_PPA]
                    PPA_AF = mod.ext[:timeseries][:PPA_AF]    # Dict[(c,g)] => Array{Float64,3}
                    W      = mod.ext[:parameters][:W]

                    JH = mod.ext[:sets][:JH]
                    JD = mod.ext[:sets][:JD]
                    JY = mod.ext[:sets][:JY]

                    for pair in local_pairs
                        dppa = value(D_PPA[pair])
                        S = sum(W[jd, jy] * (sum(PPA_AF[pair][jh, jd, jy] for jh in JH)/length(JH)) for jd in JD, jy in JY)

                        push!(results["D_PPA"][m][pair], dppa)
                        push!(results["D_PPA_scaled"][m][pair], dppa * S)
                    end
                end
            end
        end
    end

    # -------------------------------
    # 4) Merge timers
    # -------------------------------
    merge!(TO, TO_local)
end


function ADMM_subroutine_Pool_AO!(m::String, results::Dict, ADMM::Dict, EOM::Dict, mod::Model, agents::Dict, TO::TimerOutput, PPA::Dict, is_risk::Bool, PPA_market_active::Bool)
    TO_local = TimerOutput()

    # -------------------------------
    # 1) Compute ADMM penalty terms
    # -------------------------------
    @timeit TO_local "Compute ADMM penalty terms" begin
        # EOM (market) terms: 3D arrays over (jh, jd, jy)
        mod.ext[:parameters][:g_bar] = results["g"][m][end] .- (1/(EOM["nAgents"] + 1)) .* ADMM["Imbalances"]["EOM"][end]
        mod.ext[:parameters][:λ_EOM] = results["λ"]["EOM"][end]
        mod.ext[:parameters][:ρ_EOM] = ADMM["ρ"]["EOM"][end]
        if PPA_market_active
            # PPA terms (scalar per pair)
            if m in agents[:Cons] || m in agents[:GensPPA]
                local_pairs = m in agents[:Cons] ? [(m, g) for g in agents[:GensPPA]] : [(c, m) for c in agents[:Cons]]
                for pair in local_pairs
                    # g_bar_PPA = last scaled decision - imbalance fraction
                    mod.ext[:parameters][:g_bar_PPA][pair] = results["D_PPA_scaled"][m][pair][end] -
                        (1/(PPA["nPPA"] + 1)) * ADMM["Imbalances"]["PPA"][pair][end]

                    mod.ext[:parameters][:λ_PPA][pair] = results["λ"]["PPA"][pair][end]
                    mod.ext[:parameters][:ρ_PPA][pair] = ADMM["ρ"]["PPA"][pair][end]
                end
            end
        end
    end

    # -------------------------------
    # 2) Solve agent problem
    # -------------------------------
    if m in agents[:Gen]
        @timeit TO_local "Solve generator problems" begin
            if m in agents[:GensCfD] && m in agents[:GensAO]
                print("This should not be reached")
            elseif m in agents[:GensCfD]
                solve_generator_agent_Pool!(mod,m, is_risk)
            elseif m in agents[:GensAO]
                solve_generator_agent_AO!(mod,m, is_risk)
            else
                solve_generator_agent_EOM!(mod,m, is_risk)       
            end   
        end
    elseif m in agents[:Cons]
        @timeit TO_local "Solve consumer problems" begin
            solve_consumer_agent_Pool_AO!(mod, m, is_risk)
        end
    end


    # -------------------------------
    # 3) Query results
    # -------------------------------
    @timeit TO_local "Query results" begin
        # EOM decision (3D: jh, jd, jy)
        push!(results["g"][m], Array(value.(mod.ext[:variables][:g])))

        if m in agents[:Cons]

            push!(results["d_ELA"][m], Array(value.(mod.ext[:variables][:d_ELA])))
            push!(results["d_VOLL"][m], Array(value.(mod.ext[:variables][:d_VOLL])))
            push!(results["d_ELA_max"][m], Array(mod.ext[:timeseries][:d_ELA_max]))  # parameters, so no value()
            push!(results["d_VOLL_max"][m], Array(mod.ext[:timeseries][:d_VOLL_max]))
            push!(results["ch"][m], Array(value.(mod.ext[:variables][:ch])))
            push!(results["dis"][m], Array(value.(mod.ext[:variables][:dis])))
            push!(results["gpv"][m], Array(value.(mod.ext[:variables][:gpv])))
            push!(results["pv_cap"][m], value(mod.ext[:variables][:pv_cap]))
            push!(results["storage_cap"][m], value(mod.ext[:variables][:storage_cap]))

            # PPA per-pair outputs
            if PPA_market_active
                local_pairs = [(m, g) for g in agents[:GensPPA]]
                D_PPA    = mod.ext[:variables][:D_PPA]
                usagePPA = mod.ext[:variables][:usage_PPA]
                PPA_AF   = mod.ext[:timeseries][:PPA_AF]    # Dict[(c,g)] => Array{Float64,3}
                W        = mod.ext[:parameters][:W]         # 2D weights [jd, jy]

                JH = mod.ext[:sets][:JH]
                JD = mod.ext[:sets][:JD]
                JY = mod.ext[:sets][:JY]

                for pair in local_pairs
                    dppa = value(D_PPA[pair])
                    # Aggregate AF across hours and representative days with weights W; no scenario probability here
                    S = sum(W[jd, jy] * (sum(PPA_AF[pair][jh, jd, jy] for jh in JH)/length(JH)) for jd in JD, jy in JY)

                    push!(results["D_PPA"][m][pair], dppa)
                    push!(results["D_PPA_scaled"][m][pair], dppa * S)

                    # Extract the 3D slice (jh, jd, jy) from 4D usage_PPA variable
                    usage_array = Array([value(usagePPA[jh, jd, jy, pair]) for jh in JH, jd in JD, jy in JY])
                    push!(results["usage_PPA"][m][pair], usage_array)
                end
            end
        end

        if m in agents[:Gen]
            push!(results["cap"][m], value(mod.ext[:variables][:cap]))
            if PPA_market_active
                if m in agents[:GensPPA]
                    local_pairs = [(c, m) for c in agents[:Cons]]
                    D_PPA  = mod.ext[:variables][:D_PPA]
                    PPA_AF = mod.ext[:timeseries][:PPA_AF]    # Dict[(c,g)] => Array{Float64,3}
                    W      = mod.ext[:parameters][:W]

                    JH = mod.ext[:sets][:JH]
                    JD = mod.ext[:sets][:JD]
                    JY = mod.ext[:sets][:JY]

                    for pair in local_pairs
                        dppa = value(D_PPA[pair])
                        S = sum(W[jd, jy] * (sum(PPA_AF[pair][jh, jd, jy] for jh in JH)/length(JH)) for jd in JD, jy in JY)

                        push!(results["D_PPA"][m][pair], dppa)
                        push!(results["D_PPA_scaled"][m][pair], dppa * S)
                    end
                end
            end
        end
    end

    # -------------------------------
    # 4) Merge timers
    # -------------------------------
    merge!(TO, TO_local)
end