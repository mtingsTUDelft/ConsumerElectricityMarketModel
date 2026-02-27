# ADMM.jl — ADMM coordination for EOM (and optional CfD, Pool, AO): ADMM_EOM!, ADMM_AO!, _append_admm_eom_diagnostics, etc.
# Shared helper: append EOM diagnostics for this iteration and optionally write to CSV (so file is updated even if run errors later).
# When AO data is present (ADMM_AO!, ADMM_CfD_AO!, ADMM_Pool_AO!), appends AO columns: imbalance, rho, primal/dual residuals, duals (AO_premium).
function _append_admm_eom_diagnostics(iter, ADMM, results, diagnostics_path::Union{String,Nothing})
    imb = ADMM["Imbalances"]["EOM"][end]
    λ_cur = results["λ"]["EOM"][end]
    dual_EOM = (length(ADMM["Residuals"]["Dual"]["EOM"]) > 0) ? ADMM["Residuals"]["Dual"]["EOM"][end] : NaN
    row = (
        iter = iter,
        rho_EOM = ADMM["ρ"]["EOM"][end],
        primal_residual_EOM = ADMM["Residuals"]["Primal"]["EOM"][end],
        dual_residual_EOM = dual_EOM,
        lambda_EOM_min = minimum(λ_cur),
        lambda_EOM_max = maximum(λ_cur),
        lambda_EOM_mean = sum(λ_cur) / length(λ_cur),
        imbalance_EOM_min = minimum(imb),
        imbalance_EOM_max = maximum(imb),
        imbalance_EOM_mean = sum(imb) / length(imb),
        imbalance_EOM_norm = sqrt(sum(imb.^2)),
    )
    has_ao = haskey(ADMM["Imbalances"], "AO") && haskey(ADMM["Residuals"]["Primal"], "AO") && !isempty(ADMM["Residuals"]["Primal"]["AO"])
    if has_ao
        ao_primal_agg = sqrt(sum((ADMM["Residuals"]["Primal"]["AO"][p][end])^2 for p in keys(ADMM["Residuals"]["Primal"]["AO"])))
        ao_dual_agg = sqrt(sum((ADMM["Residuals"]["Dual"]["AO"][p][end])^2 for p in keys(ADMM["Residuals"]["Dual"]["AO"])))
        rho_ao_vals = [ADMM["ρ"]["AO"][p][end] for p in keys(ADMM["ρ"]["AO"])]
        imb_ao_norm_agg = sqrt(sum(sum(ADMM["Imbalances"]["AO"][p][end].^2) for p in keys(ADMM["Imbalances"]["AO"])))
        prem_ao_vals = [results["AO_premium"][p][end] for p in keys(results["AO_premium"])]
        row = (; row..., primal_residual_AO_agg = ao_primal_agg, dual_residual_AO_agg = ao_dual_agg,
            rho_AO_min = minimum(rho_ao_vals), rho_AO_max = maximum(rho_ao_vals), rho_AO_mean = sum(rho_ao_vals) / length(rho_ao_vals),
            imbalance_AO_norm_agg = imb_ao_norm_agg,
            AO_premium_min = minimum(prem_ao_vals), AO_premium_max = maximum(prem_ao_vals), AO_premium_mean = sum(prem_ao_vals) / length(prem_ao_vals))
    end
    push!(ADMM["iter_diagnostics"], row)
    if diagnostics_path !== nothing
        open(diagnostics_path, iter == 1 ? "w" : "a") do io
            if iter == 1
                header = "iter;rho_EOM;primal_residual_EOM;dual_residual_EOM;lambda_EOM_min;lambda_EOM_max;lambda_EOM_mean;imbalance_EOM_min;imbalance_EOM_max;imbalance_EOM_mean;imbalance_EOM_norm"
                if has_ao
                    header *= ";primal_residual_AO_agg;dual_residual_AO_agg;rho_AO_min;rho_AO_max;rho_AO_mean;imbalance_AO_norm_agg;AO_premium_min;AO_premium_max;AO_premium_mean"
                end
                println(io, header)
            end
            line_parts = [row.iter, row.rho_EOM, row.primal_residual_EOM, row.dual_residual_EOM, row.lambda_EOM_min, row.lambda_EOM_max, row.lambda_EOM_mean, row.imbalance_EOM_min, row.imbalance_EOM_max, row.imbalance_EOM_mean, row.imbalance_EOM_norm]
            if has_ao
                line_parts = vcat(line_parts, [row.primal_residual_AO_agg, row.dual_residual_AO_agg, row.rho_AO_min, row.rho_AO_max, row.rho_AO_mean, row.imbalance_AO_norm_agg, row.AO_premium_min, row.AO_premium_max, row.AO_premium_mean])
            end
            println(io, join(line_parts, ";"))
        end
    end
end

function ADMM_EOM!(results::Dict, ADMM::Dict, EOM::Dict, mdict::Dict, agents::Dict, data::Dict, TO::TimerOutput, is_risk::Bool; diagnostics_path::Union{String,Nothing}=nothing)
    convergence = 0
    iterations = ProgressBar(1:data["ADMM"]["max_iter"])

    for iter in iterations
        if convergence == 0
            # Multi-threaded version
            @sync for m in agents[:all] 
                try
                    ADMM_subroutine_EOM!(m, results, ADMM, EOM, mdict[m], agents, TO, is_risk)
                catch e
                    @warn "Error in ADMM subroutine for agent $m at iteration $iter: $e"
                    rethrow(e)
                end
            end

            # Imbalances 
            @timeit TO "Compute imbalances" begin
                push!(ADMM["Imbalances"]["EOM"], sum(results["g"][m][end] for m in agents[:eom]) .- EOM["D"]) 
            end

            # Primal residuals 
            @timeit TO "Compute primal residuals" begin
                push!(ADMM["Residuals"]["Primal"]["EOM"], sqrt(sum(ADMM["Imbalances"]["EOM"][end].^2)))
            end

            # Dual residuals
            @timeit TO "Compute dual residuals" begin 
                if iter > 2
                    # EOM dual residual
                    push!(ADMM["Residuals"]["Dual"]["EOM"], sqrt(sum(sum((ADMM["ρ"]["EOM"][end]*(
                        (results["g"][m][end] - sum(results["g"][mstar][end] for mstar in agents[:eom])./(EOM["nAgents"]+1)) -
                        (results["g"][m][end-1] - sum(results["g"][mstar][end-1] for mstar in agents[:eom])./(EOM["nAgents"]+1)))
                    ).^2 for m in agents[:eom]))))  

                end
            end

            # Price updates 
            @timeit TO "Update prices" begin
                # EOM price
                push!(results["λ"]["EOM"], results["λ"]["EOM"][end] - ADMM["ρ"]["EOM"][end]*ADMM["Imbalances"]["EOM"][end])
            end

            _append_admm_eom_diagnostics(iter, ADMM, results, diagnostics_path)

            # Update ρ-values
            @timeit TO "Update ρ" begin
                 update_rho_EOM!(ADMM, iter)
            end

            # Progress bar
            @timeit TO "Progress bar" begin
                set_description(iterations, string(@sprintf(
                    "Primal residual - EOM: %.6f -- Dual residual - EOM: %.6f -- EOM rho: %.3f",
                    ADMM["Residuals"]["Primal"]["EOM"][end],
                    ADMM["Residuals"]["Dual"]["EOM"][end],
                    ADMM["ρ"]["EOM"][end]
                )))
            end

            # Check convergence: primal and dual satisfy tolerance.
            # Large peak imbalances (e.g. 50–150+ MWh) indicate structural undersupply: agents cannot or will not
            # meet demand at those times; check capacity/investment or accept residual imbalance.
            if ADMM["Residuals"]["Primal"]["EOM"][end] <= ADMM["Tolerance"]["EOM"] && ADMM["Residuals"]["Dual"]["EOM"][end] <= ADMM["Tolerance"]["EOM"] 
                convergence = 1
            end

            # store number of iterations
            ADMM["n_iter"] = copy(iter)
        end
    end
end


function ADMM_CfD!(results::Dict, ADMM::Dict, EOM::Dict, mdict::Dict, agents::Dict, data::Dict, TO::TimerOutput, PPA::Dict, is_risk::Bool; diagnostics_path::Union{String,Nothing}=nothing)
    convergence = 0
    iterations = ProgressBar(1:data["ADMM"]["max_iter"])
    ppa_pairs = [(c, g) for c in agents[:Cons], g in agents[:GensPPA]]
    
    for iter in iterations
        if convergence == 0
            # Multi-threaded version
            @sync for m in agents[:all] 
                try
                    ADMM_subroutine_CfD!(m, results, ADMM, EOM, mdict[m], agents, TO, PPA, is_risk, PPA_market_active)
                catch e
                    @warn "Error in ADMM subroutine for agent $m at iteration $iter: $e"
                    rethrow(e)
                end
            end

            # Imbalances 
            @timeit TO "Compute imbalances" begin
                
                push!(ADMM["Imbalances"]["EOM"], sum(results["g"][m][end] for m in agents[:eom]) .- EOM["D"]) 
                if PPA_market_active
                    for pair in ppa_pairs
                        push!(ADMM["Imbalances"]["PPA"][pair], 
                            sum(results["D_PPA_scaled"][m][pair][end]  for m in agents[:PPA] if haskey(results["D_PPA_scaled"][m], pair))
                        )
                    end
                end
            end

            # Primal residuals 
            @timeit TO "Compute primal residuals" begin
                push!(ADMM["Residuals"]["Primal"]["EOM"], sqrt(sum(ADMM["Imbalances"]["EOM"][end].^2)))
                if PPA_market_active
                    for pair in ppa_pairs
                        # Only compute if the imbalance exists
                        if haskey(ADMM["Imbalances"]["PPA"], pair)
                            push!(ADMM["Residuals"]["Primal"]["PPA"][pair], sqrt(sum(ADMM["Imbalances"]["PPA"][pair][end].^2)))
                        end
                    end
                end
            end

            # Dual residuals
            @timeit TO "Compute dual residuals" begin 
                if iter > 2
                    # EOM dual residual
                    push!(ADMM["Residuals"]["Dual"]["EOM"], sqrt(sum(sum((ADMM["ρ"]["EOM"][end]*(
                        (results["g"][m][end] - sum(results["g"][mstar][end] for mstar in agents[:eom])./(EOM["nAgents"]+1)) -
                        (results["g"][m][end-1] - sum(results["g"][mstar][end-1] for mstar in agents[:eom])./(EOM["nAgents"]+1)))
                    ).^2 for m in agents[:eom]))))  

                    if PPA_market_active
                        # PPA dual residual per pair
                        for pair in ppa_pairs
                            reporting_agents = [m for m in agents[:PPA] if haskey(results["D_PPA_scaled"][m], pair)]
                            vals_iter = [results["D_PPA_scaled"][m][pair][end]   for m in reporting_agents]
                            vals_prev = [results["D_PPA_scaled"][m][pair][end-1] for m in reporting_agents]
                    
                            mean_iter = mean(vals_iter)
                            mean_prev = mean(vals_prev)
                    
                            diffs = (vals_iter .- mean_iter) .- (vals_prev .- mean_prev)
                            ρ_val = ADMM["ρ"]["PPA"][pair][end]
                    
                            push!(ADMM["Residuals"]["Dual"]["PPA"][pair], sqrt(sum((ρ_val .* diffs).^2)))
                        end
                    end
                end
            end

            # Price updates 
            @timeit TO "Update prices" begin
                # EOM price
                push!(results["λ"]["EOM"], results["λ"]["EOM"][end] - ADMM["ρ"]["EOM"][end]*ADMM["Imbalances"]["EOM"][end])
                if PPA_market_active
                    # PPA prices per pair
                    for pair in ppa_pairs
                        if haskey(ADMM["Imbalances"]["PPA"], pair)
                            push!(results["λ"]["PPA"][pair], results["λ"]["PPA"][pair][end] - ADMM["ρ"]["PPA"][pair][end]/100*ADMM["Imbalances"]["PPA"][pair][end])
                        end
                    end
                end
            end

            _append_admm_eom_diagnostics(iter, ADMM, results, diagnostics_path)

            # Update ρ-values
            @timeit TO "Update ρ" begin
                 update_rho_CfD!(ADMM, iter)
            end

            # Progress bar
            @timeit TO "Progress bar" begin
                # Aggregate PPA residuals across pairs (L2 over pairs)
                ppa_primal_residual = sqrt(sum((ADMM["Residuals"]["Primal"]["PPA"][pair][end])^2 for pair in keys(ADMM["Residuals"]["Primal"]["PPA"])))
                ppa_dual_residual   = sqrt(sum((ADMM["Residuals"]["Dual"]["PPA"][pair][end])^2   for pair in keys(ADMM["Residuals"]["Dual"]["PPA"])))

                set_description(iterations, string(@sprintf(
                    "Primal residual - EOM: %.6f -- Dual residual - EOM: %.6f -- PPA primal (agg): %.6f -- PPA dual (agg): %.6f -- EOM rho: %.3f",
                    ADMM["Residuals"]["Primal"]["EOM"][end],
                    ADMM["Residuals"]["Dual"]["EOM"][end],
                    ppa_primal_residual,
                    ppa_dual_residual,
                    ADMM["ρ"]["EOM"][end]
                )))
            end
            
            

            # Check convergence: primal and dual satisfy tolerance 
            if ADMM["Residuals"]["Primal"]["EOM"][end] <= ADMM["Tolerance"]["EOM"] && ADMM["Residuals"]["Dual"]["EOM"][end] <= ADMM["Tolerance"]["EOM"] 
                if PPA_market_active
                    # Aggregate PPA residuals
                    ppa_pr_agg = sqrt(sum((ADMM["Residuals"]["Primal"]["PPA"][pair][end])^2 for pair in keys(ADMM["Residuals"]["Primal"]["PPA"])))
                    ppa_du_agg = sqrt(sum((ADMM["Residuals"]["Dual"]["PPA"][pair][end])^2   for pair in keys(ADMM["Residuals"]["Dual"]["PPA"])))
                    if ppa_pr_agg <= ADMM["Tolerance"]["PPA"] && ppa_du_agg <= ADMM["Tolerance"]["PPA"]
                        convergence = 1
                    end
                else
                    convergence = 1
                end
            end


            # store number of iterations
            ADMM["n_iter"] = copy(iter)
        end
    end
end

# ADMM 

function ADMM_Pool!(results::Dict, ADMM::Dict, EOM::Dict, mdict::Dict, agents::Dict, data::Dict, TO::TimerOutput, PPA::Dict, is_risk::Bool; diagnostics_path::Union{String,Nothing}=nothing)
    convergence = 0
    iterations = ProgressBar(1:data["ADMM"]["max_iter"])
    ppa_pairs = [(c, g) for c in agents[:Cons], g in agents[:GensPPA]]
    
    for iter in iterations
        if convergence == 0
            # Multi-threaded version
            @sync for m in agents[:all] 
                try
                    ADMM_subroutine_Pool!(m, results, ADMM, EOM, mdict[m], agents, TO, PPA, is_risk, PPA_market_active)
                catch e
                    @warn "Error in ADMM subroutine for agent $m at iteration $iter: $e"
                    rethrow(e)
                end
            end

            # Imbalances 
            @timeit TO "Compute imbalances" begin
                
                push!(ADMM["Imbalances"]["EOM"], sum(results["g"][m][end] for m in agents[:eom]) .- EOM["D"]) 
                if PPA_market_active
                    for pair in ppa_pairs
                        push!(ADMM["Imbalances"]["PPA"][pair], 
                            sum(results["D_PPA_scaled"][m][pair][end]  for m in agents[:PPA] if haskey(results["D_PPA_scaled"][m], pair))
                        )
                    end
                end
            end

            # Primal residuals 
            @timeit TO "Compute primal residuals" begin
                push!(ADMM["Residuals"]["Primal"]["EOM"], sqrt(sum(ADMM["Imbalances"]["EOM"][end].^2)))
                if PPA_market_active
                    for pair in ppa_pairs
                        # Only compute if the imbalance exists
                        if haskey(ADMM["Imbalances"]["PPA"], pair)
                            push!(ADMM["Residuals"]["Primal"]["PPA"][pair], sqrt(sum(ADMM["Imbalances"]["PPA"][pair][end].^2)))
                        end
                    end
                end
            end

            # Dual residuals
            @timeit TO "Compute dual residuals" begin 
                if iter > 2
                    # EOM dual residual
                    push!(ADMM["Residuals"]["Dual"]["EOM"], sqrt(sum(sum((ADMM["ρ"]["EOM"][end]*(
                        (results["g"][m][end] - sum(results["g"][mstar][end] for mstar in agents[:eom])./(EOM["nAgents"]+1)) -
                        (results["g"][m][end-1] - sum(results["g"][mstar][end-1] for mstar in agents[:eom])./(EOM["nAgents"]+1)))
                    ).^2 for m in agents[:eom]))))  

                    if PPA_market_active
                        # PPA dual residual per pair
                        for pair in ppa_pairs
                            reporting_agents = [m for m in agents[:PPA] if haskey(results["D_PPA_scaled"][m], pair)]
                            vals_iter = [results["D_PPA_scaled"][m][pair][end]   for m in reporting_agents]
                            vals_prev = [results["D_PPA_scaled"][m][pair][end-1] for m in reporting_agents]
                    
                            mean_iter = mean(vals_iter)
                            mean_prev = mean(vals_prev)
                    
                            diffs = (vals_iter .- mean_iter) .- (vals_prev .- mean_prev)
                            ρ_val = ADMM["ρ"]["PPA"][pair][end]
                    
                            push!(ADMM["Residuals"]["Dual"]["PPA"][pair], sqrt(sum((ρ_val .* diffs).^2)))
                        end
                    end
                end
            end

            # Price updates 
            @timeit TO "Update prices" begin
                # EOM price
                push!(results["λ"]["EOM"], results["λ"]["EOM"][end] - ADMM["ρ"]["EOM"][end]/100*ADMM["Imbalances"]["EOM"][end])
                if PPA_market_active
                    # PPA prices per pair
                    for pair in ppa_pairs
                        if haskey(ADMM["Imbalances"]["PPA"], pair)
                            push!(results["λ"]["PPA"][pair], results["λ"]["PPA"][pair][end] - ADMM["ρ"]["PPA"][pair][end]/100*ADMM["Imbalances"]["PPA"][pair][end])
                        end
                    end
                end
            end

            _append_admm_eom_diagnostics(iter, ADMM, results, diagnostics_path)

            # Update ρ-values
            @timeit TO "Update ρ" begin
                 update_rho_Pool!(ADMM, iter)
            end

            # Progress bar
            @timeit TO "Progress bar" begin
                # Aggregate PPA residuals across pairs (L2 over pairs)
                ppa_primal_residual = sqrt(sum((ADMM["Residuals"]["Primal"]["PPA"][pair][end])^2 for pair in keys(ADMM["Residuals"]["Primal"]["PPA"])))
                ppa_dual_residual   = sqrt(sum((ADMM["Residuals"]["Dual"]["PPA"][pair][end])^2   for pair in keys(ADMM["Residuals"]["Dual"]["PPA"])))

                set_description(iterations, string(@sprintf(
                    "Primal residual - EOM: %.6f -- Dual residual - EOM: %.6f -- PPA primal (agg): %.6f -- PPA dual (agg): %.6f -- EOM rho: %.3f",
                    ADMM["Residuals"]["Primal"]["EOM"][end],
                    ADMM["Residuals"]["Dual"]["EOM"][end],
                    ppa_primal_residual,
                    ppa_dual_residual,
                    ADMM["ρ"]["EOM"][end]
                )))
            end
            
            

            # Check convergence: primal and dual satisfy tolerance 
            if ADMM["Residuals"]["Primal"]["EOM"][end] <= ADMM["Tolerance"]["EOM"] && ADMM["Residuals"]["Dual"]["EOM"][end] <= ADMM["Tolerance"]["EOM"] 
                if PPA_market_active
                    # Aggregate PPA residuals
                    ppa_pr_agg = sqrt(sum((ADMM["Residuals"]["Primal"]["PPA"][pair][end])^2 for pair in keys(ADMM["Residuals"]["Primal"]["PPA"])))
                    ppa_du_agg = sqrt(sum((ADMM["Residuals"]["Dual"]["PPA"][pair][end])^2   for pair in keys(ADMM["Residuals"]["Dual"]["PPA"])))
                    if ppa_pr_agg <= ADMM["Tolerance"]["PPA"] && ppa_du_agg <= ADMM["Tolerance"]["PPA"]
                        convergence = 1
                    end
                else
                    convergence = 1
                end
            end


            # store number of iterations
            ADMM["n_iter"] = copy(iter)
        end
    end
end

# ADMM 

function ADMM_AO!(results::Dict, ADMM::Dict, EOM::Dict, mdict::Dict, agents::Dict, data::Dict, TO::TimerOutput, is_risk::Bool, W_matrix; diagnostics_path::Union{String,Nothing}=nothing)
    convergence = 0
    iterations = ProgressBar(1:data["ADMM"]["max_iter"])
    ao_pairs = [(c, g) for c in agents[:Cons], g in agents[:GensAO]]
    
    for iter in iterations
        if convergence == 0
            # Multi-threaded version
            @sync for m in agents[:all] 
                try
                    ADMM_subroutine_AO!(m, results, ADMM, EOM, mdict[m], agents, TO, is_risk)
                catch e
                    @warn "Error in ADMM subroutine for agent $m at iteration $iter: $e"
                    rethrow(e)
                end
            end

            # Imbalances 
            @timeit TO "Compute imbalances" begin
                
                push!(ADMM["Imbalances"]["EOM"], sum(results["g"][m][end] for m in agents[:eom]) .- EOM["D"]) 
                for pair in ao_pairs
                    push!(ADMM["Imbalances"]["AO"][pair], 
                        sum(results["D_AO"][m][pair][end]  for m in agents[:AO] if haskey(results["D_AO"][m], pair))
                    )
                end
            end

            # Primal residuals 
            @timeit TO "Compute primal residuals" begin
                push!(ADMM["Residuals"]["Primal"]["EOM"], sqrt(sum(ADMM["Imbalances"]["EOM"][end].^2)))
                for pair in ao_pairs
                    # Only compute if the imbalance exists
                    if haskey(ADMM["Imbalances"]["AO"], pair)
                        push!(ADMM["Residuals"]["Primal"]["AO"][pair], sqrt(sum(ADMM["Imbalances"]["AO"][pair][end].^2)))
                    end
                end
            end

            # Dual residuals
            @timeit TO "Compute dual residuals" begin 
                if iter > 2
                    # EOM dual residual
                    push!(ADMM["Residuals"]["Dual"]["EOM"], sqrt(sum(sum((ADMM["ρ"]["EOM"][end]*(
                        (results["g"][m][end] - sum(results["g"][mstar][end] for mstar in agents[:eom])./(EOM["nAgents"]+1)) -
                        (results["g"][m][end-1] - sum(results["g"][mstar][end-1] for mstar in agents[:eom])./(EOM["nAgents"]+1)))
                    ).^2 for m in agents[:eom]))))  

                    for pair in ao_pairs
                        reporting_agents = [m for m in agents[:AO] if haskey(results["D_AO"][m], pair)]
                        vals_iter = [results["D_AO"][m][pair][end]   for m in reporting_agents]
                        vals_prev = [results["D_AO"][m][pair][end-1] for m in reporting_agents]
                
                        mean_iter = mean(vals_iter)
                        mean_prev = mean(vals_prev)
                
                        diffs = (vals_iter .- mean_iter) .- (vals_prev .- mean_prev)
                        ρ_val = ADMM["ρ"]["AO"][pair][end]
                
                        push!(ADMM["Residuals"]["Dual"]["AO"][pair], sqrt(sum((ρ_val .* diffs).^2)))
                    end
                end
            end

            # Price updates 
            @timeit TO "Update prices" begin
                λ_avg = calculate_avg_EOM_price(results["λ"]["EOM"][end], W_matrix)
                push!(results["λ"]["EOMaveragedforAO"], λ_avg)
                # EOM price
                push!(results["λ"]["EOM"], results["λ"]["EOM"][end] - ADMM["ρ"]["EOM"][end]*ADMM["Imbalances"]["EOM"][end])

                # AO premium (dual): premium - ρ*imbalance. Clamp to ≥ 0 so consumer always pays a non-negative premium.
                for pair in ao_pairs
                    if haskey(ADMM["Imbalances"]["AO"], pair)
                        #new_AO_premium = max(0.0, results["AO_premium"][pair][end] - ADMM["ρ"]["AO"][pair][end] * ADMM["Imbalances"]["AO"][pair][end])
                        push!(results["AO_premium"][pair], results["AO_premium"][pair][end] - ADMM["ρ"]["AO"][pair][end] * ADMM["Imbalances"]["AO"][pair][end])
                    end
                end
            end

            _append_admm_eom_diagnostics(iter, ADMM, results, diagnostics_path)

            # Update ρ-values
            @timeit TO "Update ρ" begin
                 update_rho_AO!(ADMM, iter)
            end

            # Progress bar
            @timeit TO "Progress bar" begin
                # Aggregate PPA residuals across pairs (L2 over pairs)
                ao_primal_residual = sqrt(sum((ADMM["Residuals"]["Primal"]["AO"][pair][end])^2 for pair in keys(ADMM["Residuals"]["Primal"]["AO"])))
                ao_dual_residual   = sqrt(sum((ADMM["Residuals"]["Dual"]["AO"][pair][end])^2   for pair in keys(ADMM["Residuals"]["Dual"]["AO"])))

                set_description(iterations, string(@sprintf(
                    "Primal residual - EOM: %.6f -- Dual residual - EOM: %.6f -- AO primal (agg): %.6f -- AO dual (agg): %.6f -- EOM rho: %.3f",
                    ADMM["Residuals"]["Primal"]["EOM"][end],
                    ADMM["Residuals"]["Dual"]["EOM"][end],
                    ao_primal_residual,
                    ao_dual_residual,
                    ADMM["ρ"]["EOM"][end]
                )))
            end
            
            

            # Check convergence: primal and dual satisfy tolerance 
            if ADMM["Residuals"]["Primal"]["EOM"][end] <= ADMM["Tolerance"]["EOM"] && ADMM["Residuals"]["Dual"]["EOM"][end] <= ADMM["Tolerance"]["EOM"] 
                # Aggregate AO residuals
                ao_primal_residual = sqrt(sum((ADMM["Residuals"]["Primal"]["AO"][pair][end])^2 for pair in keys(ADMM["Residuals"]["Primal"]["AO"])))
                ao_dual_residual   = sqrt(sum((ADMM["Residuals"]["Dual"]["AO"][pair][end])^2   for pair in keys(ADMM["Residuals"]["Dual"]["AO"])))
                if ao_primal_residual <= ADMM["Tolerance"]["AO"] && ao_dual_residual <= ADMM["Tolerance"]["AO"]
                    convergence = 1
                end
            end


            # store number of iterations
            ADMM["n_iter"] = copy(iter)
        end
    end
end

# ADMM 

function ADMM_CfD_AO!(results::Dict, ADMM::Dict, EOM::Dict, mdict::Dict, agents::Dict, data::Dict, TO::TimerOutput, PPA::Dict, is_risk::Bool; diagnostics_path::Union{String,Nothing}=nothing)
    convergence = 0
    iterations = ProgressBar(1:data["ADMM"]["max_iter"])
    ppa_pairs = [(c, g) for c in agents[:Cons], g in agents[:GensPPA]]
    ao_pairs = [(c, g) for c in agents[:Cons], g in agents[:GensAO]]
    PPA_market_active = !isempty(agents[:GensPPA])
    
    for iter in iterations
        if convergence == 0
            # Multi-threaded version
            @sync for m in agents[:all] 
                try
                    ADMM_subroutine_CfD_AO!(m, results, ADMM, EOM, mdict[m], agents, TO, PPA, is_risk, PPA_market_active)
                catch e
                    @warn "Error in ADMM subroutine for agent $m at iteration $iter: $e"
                    rethrow(e)
                end
            end

            # Imbalances 
            @timeit TO "Compute imbalances" begin
                
                push!(ADMM["Imbalances"]["EOM"], sum(results["g"][m][end] for m in agents[:eom]) .- EOM["D"]) 
                if PPA_market_active
                    for pair in ppa_pairs
                        push!(ADMM["Imbalances"]["PPA"][pair], 
                            sum(results["D_PPA_scaled"][m][pair][end]  for m in agents[:PPA] if haskey(results["D_PPA_scaled"][m], pair))
                        )
                    end
                end
                for pair in ao_pairs
                    if haskey(ADMM["Imbalances"]["AO"], pair)
                        push!(ADMM["Imbalances"]["AO"][pair], sum(results["D_AO"][m][pair][end] for m in agents[:AO] if haskey(results["D_AO"][m], pair)))
                    end
                end
            end

            # Primal residuals 
            @timeit TO "Compute primal residuals" begin
                push!(ADMM["Residuals"]["Primal"]["EOM"], sqrt(sum(ADMM["Imbalances"]["EOM"][end].^2)))
                if PPA_market_active
                    for pair in ppa_pairs
                        # Only compute if the imbalance exists
                        if haskey(ADMM["Imbalances"]["PPA"], pair)
                            push!(ADMM["Residuals"]["Primal"]["PPA"][pair], sqrt(sum(ADMM["Imbalances"]["PPA"][pair][end].^2)))
                        end
                    end
                end
                for pair in ao_pairs
                    if haskey(ADMM["Imbalances"]["AO"], pair)
                        push!(ADMM["Residuals"]["Primal"]["AO"][pair], sqrt(sum(ADMM["Imbalances"]["AO"][pair][end].^2)))
                    end
                end
            end

            # Dual residuals
            @timeit TO "Compute dual residuals" begin 
                if iter > 2
                    # EOM dual residual
                    push!(ADMM["Residuals"]["Dual"]["EOM"], sqrt(sum(sum((ADMM["ρ"]["EOM"][end]*(
                        (results["g"][m][end] - sum(results["g"][mstar][end] for mstar in agents[:eom])./(EOM["nAgents"]+1)) -
                        (results["g"][m][end-1] - sum(results["g"][mstar][end-1] for mstar in agents[:eom])./(EOM["nAgents"]+1)))
                    ).^2 for m in agents[:eom]))))  

                    if PPA_market_active
                        # PPA dual residual per pair
                        for pair in ppa_pairs
                            reporting_agents = [m for m in agents[:PPA] if haskey(results["D_PPA_scaled"][m], pair)]
                            vals_iter = [results["D_PPA_scaled"][m][pair][end]   for m in reporting_agents]
                            vals_prev = [results["D_PPA_scaled"][m][pair][end-1] for m in reporting_agents]
                    
                            mean_iter = mean(vals_iter)
                            mean_prev = mean(vals_prev)
                    
                            diffs = (vals_iter .- mean_iter) .- (vals_prev .- mean_prev)
                            ρ_val = ADMM["ρ"]["PPA"][pair][end]
                    
                            push!(ADMM["Residuals"]["Dual"]["PPA"][pair], sqrt(sum((ρ_val .* diffs).^2)))
                        end
                    end
                    for pair in ao_pairs
                        if haskey(ADMM["Imbalances"]["AO"], pair)
                            reporting_agents = [m for m in agents[:AO] if haskey(results["D_AO"][m], pair)]
                            vals_iter = [results["D_AO"][m][pair][end] for m in reporting_agents]
                            vals_prev = [results["D_AO"][m][pair][end-1] for m in reporting_agents]
                            mean_iter = mean(vals_iter)
                            mean_prev = mean(vals_prev)
                            diffs = (vals_iter .- mean_iter) .- (vals_prev .- mean_prev)
                            ρ_val = ADMM["ρ"]["AO"][pair][end]
                            push!(ADMM["Residuals"]["Dual"]["AO"][pair], sqrt(sum((ρ_val .* diffs).^2)))
                        end
                    end
                end
            end

            # Price updates 
            @timeit TO "Update prices" begin
                # EOM price
                push!(results["λ"]["EOM"], results["λ"]["EOM"][end] - ADMM["ρ"]["EOM"][end]/100*ADMM["Imbalances"]["EOM"][end])
                if PPA_market_active
                    # PPA prices per pair
                    for pair in ppa_pairs
                        if haskey(ADMM["Imbalances"]["PPA"], pair)
                            push!(results["λ"]["PPA"][pair], results["λ"]["PPA"][pair][end] - ADMM["ρ"]["PPA"][pair][end]/100*ADMM["Imbalances"]["PPA"][pair][end])
                        end
                    end
                end
                for pair in ao_pairs
                    if haskey(ADMM["Imbalances"]["AO"], pair)
                        new_AO_premium = max(0.0, results["AO_premium"][pair][end] - ADMM["ρ"]["AO"][pair][end] * ADMM["Imbalances"]["AO"][pair][end])
                        push!(results["AO_premium"][pair], new_AO_premium)
                    end
                end
            end

            _append_admm_eom_diagnostics(iter, ADMM, results, diagnostics_path)

            # Update ρ-values
            @timeit TO "Update ρ" begin
                 update_rho_CfD_AO!(ADMM, iter)
            end

            # Progress bar
            @timeit TO "Progress bar" begin
                # Aggregate PPA residuals across pairs (L2 over pairs)
                ppa_primal_residual = length(ADMM["Residuals"]["Primal"]["PPA"]) > 0 ? sqrt(sum((ADMM["Residuals"]["Primal"]["PPA"][pair][end])^2 for pair in keys(ADMM["Residuals"]["Primal"]["PPA"]))) : 0.0
                ppa_dual_residual   = length(ADMM["Residuals"]["Dual"]["PPA"]) > 0 ? sqrt(sum((ADMM["Residuals"]["Dual"]["PPA"][pair][end])^2   for pair in keys(ADMM["Residuals"]["Dual"]["PPA"]))) : 0.0

                set_description(iterations, string(@sprintf(
                    "Primal residual - EOM: %.6f -- Dual residual - EOM: %.6f -- PPA primal (agg): %.6f -- PPA dual (agg): %.6f -- EOM rho: %.3f",
                    ADMM["Residuals"]["Primal"]["EOM"][end],
                    ADMM["Residuals"]["Dual"]["EOM"][end],
                    ppa_primal_residual,
                    ppa_dual_residual,
                    ADMM["ρ"]["EOM"][end]
                )))
            end
            
            

            # Check convergence: primal and dual satisfy tolerance 
            if ADMM["Residuals"]["Primal"]["EOM"][end] <= ADMM["Tolerance"]["EOM"] && ADMM["Residuals"]["Dual"]["EOM"][end] <= ADMM["Tolerance"]["EOM"] 
                if PPA_market_active
                    # Aggregate PPA residuals
                    ppa_pr_agg = sqrt(sum((ADMM["Residuals"]["Primal"]["PPA"][pair][end])^2 for pair in keys(ADMM["Residuals"]["Primal"]["PPA"])))
                    ppa_du_agg = sqrt(sum((ADMM["Residuals"]["Dual"]["PPA"][pair][end])^2   for pair in keys(ADMM["Residuals"]["Dual"]["PPA"])))
                    if ppa_pr_agg <= ADMM["Tolerance"]["PPA"] && ppa_du_agg <= ADMM["Tolerance"]["PPA"]
                        convergence = 1
                    end
                else
                    convergence = 1
                end
            end


            # store number of iterations
            ADMM["n_iter"] = copy(iter)
        end
    end
end

# ADMM 

function ADMM_Pool_AO!(results::Dict, ADMM::Dict, EOM::Dict, mdict::Dict, agents::Dict, data::Dict, TO::TimerOutput, PPA::Dict, is_risk::Bool; diagnostics_path::Union{String,Nothing}=nothing)
    convergence = 0
    iterations = ProgressBar(1:data["ADMM"]["max_iter"])
    ppa_pairs = [(c, g) for c in agents[:Cons], g in agents[:GensPPA]]
    ao_pairs = [(c, g) for c in agents[:Cons], g in agents[:GensAO]]
    PPA_market_active = !isempty(agents[:GensPPA])
    
    for iter in iterations
        if convergence == 0
            # Multi-threaded version
            @sync for m in agents[:all] 
                try
                    ADMM_subroutine_Pool_AO!(m, results, ADMM, EOM, mdict[m], agents, TO, PPA, is_risk, PPA_market_active)
                catch e
                    @warn "Error in ADMM subroutine for agent $m at iteration $iter: $e"
                    rethrow(e)
                end
            end

            # Imbalances 
            @timeit TO "Compute imbalances" begin
                
                push!(ADMM["Imbalances"]["EOM"], sum(results["g"][m][end] for m in agents[:eom]) .- EOM["D"]) 
                if PPA_market_active
                    for pair in ppa_pairs
                        push!(ADMM["Imbalances"]["PPA"][pair], 
                            sum(results["D_PPA_scaled"][m][pair][end]  for m in agents[:PPA] if haskey(results["D_PPA_scaled"][m], pair))
                        )
                    end
                end
                for pair in ao_pairs
                    if haskey(ADMM["Imbalances"]["AO"], pair)
                        push!(ADMM["Imbalances"]["AO"][pair], sum(results["D_AO"][m][pair][end] for m in agents[:AO] if haskey(results["D_AO"][m], pair)))
                    end
                end
            end

            # Primal residuals 
            @timeit TO "Compute primal residuals" begin
                push!(ADMM["Residuals"]["Primal"]["EOM"], sqrt(sum(ADMM["Imbalances"]["EOM"][end].^2)))
                if PPA_market_active
                    for pair in ppa_pairs
                        # Only compute if the imbalance exists
                        if haskey(ADMM["Imbalances"]["PPA"], pair)
                            push!(ADMM["Residuals"]["Primal"]["PPA"][pair], sqrt(sum(ADMM["Imbalances"]["PPA"][pair][end].^2)))
                        end
                    end
                end
                for pair in ao_pairs
                    if haskey(ADMM["Imbalances"]["AO"], pair)
                        push!(ADMM["Residuals"]["Primal"]["AO"][pair], sqrt(sum(ADMM["Imbalances"]["AO"][pair][end].^2)))
                    end
                end
            end

            # Dual residuals
            @timeit TO "Compute dual residuals" begin 
                if iter > 2
                    # EOM dual residual
                    push!(ADMM["Residuals"]["Dual"]["EOM"], sqrt(sum(sum((ADMM["ρ"]["EOM"][end]*(
                        (results["g"][m][end] - sum(results["g"][mstar][end] for mstar in agents[:eom])./(EOM["nAgents"]+1)) -
                        (results["g"][m][end-1] - sum(results["g"][mstar][end-1] for mstar in agents[:eom])./(EOM["nAgents"]+1)))
                    ).^2 for m in agents[:eom]))))  

                    if PPA_market_active
                        # PPA dual residual per pair
                        for pair in ppa_pairs
                            reporting_agents = [m for m in agents[:PPA] if haskey(results["D_PPA_scaled"][m], pair)]
                            vals_iter = [results["D_PPA_scaled"][m][pair][end]   for m in reporting_agents]
                            vals_prev = [results["D_PPA_scaled"][m][pair][end-1] for m in reporting_agents]
                    
                            mean_iter = mean(vals_iter)
                            mean_prev = mean(vals_prev)
                    
                            diffs = (vals_iter .- mean_iter) .- (vals_prev .- mean_prev)
                            ρ_val = ADMM["ρ"]["PPA"][pair][end]
                    
                            push!(ADMM["Residuals"]["Dual"]["PPA"][pair], sqrt(sum((ρ_val .* diffs).^2)))
                        end
                    end
                    for pair in ao_pairs
                        if haskey(ADMM["Imbalances"]["AO"], pair)
                            reporting_agents = [m for m in agents[:AO] if haskey(results["D_AO"][m], pair)]
                            vals_iter = [results["D_AO"][m][pair][end] for m in reporting_agents]
                            vals_prev = [results["D_AO"][m][pair][end-1] for m in reporting_agents]
                            mean_iter = mean(vals_iter)
                            mean_prev = mean(vals_prev)
                            diffs = (vals_iter .- mean_iter) .- (vals_prev .- mean_prev)
                            ρ_val = ADMM["ρ"]["AO"][pair][end]
                            push!(ADMM["Residuals"]["Dual"]["AO"][pair], sqrt(sum((ρ_val .* diffs).^2)))
                        end
                    end
                end
            end

            # Price updates 
            @timeit TO "Update prices" begin
                # EOM price
                push!(results["λ"]["EOM"], results["λ"]["EOM"][end] - ADMM["ρ"]["EOM"][end]/100*ADMM["Imbalances"]["EOM"][end])
                if PPA_market_active
                    # PPA prices per pair
                    for pair in ppa_pairs
                        if haskey(ADMM["Imbalances"]["PPA"], pair)
                            push!(results["λ"]["PPA"][pair], results["λ"]["PPA"][pair][end] - ADMM["ρ"]["PPA"][pair][end]/100*ADMM["Imbalances"]["PPA"][pair][end])
                        end
                    end
                end
                for pair in ao_pairs
                    if haskey(ADMM["Imbalances"]["AO"], pair)
                        new_AO_premium = max(0.0, results["AO_premium"][pair][end] - ADMM["ρ"]["AO"][pair][end] * ADMM["Imbalances"]["AO"][pair][end])
                        push!(results["AO_premium"][pair], new_AO_premium)
                    end
                end
            end

            _append_admm_eom_diagnostics(iter, ADMM, results, diagnostics_path)

            # Update ρ-values
            @timeit TO "Update ρ" begin
                 update_rho_CfD_AO!(ADMM, iter)
            end

            # Progress bar
            @timeit TO "Progress bar" begin
                # Aggregate PPA residuals across pairs (L2 over pairs)
                ppa_primal_residual = length(ADMM["Residuals"]["Primal"]["PPA"]) > 0 ? sqrt(sum((ADMM["Residuals"]["Primal"]["PPA"][pair][end])^2 for pair in keys(ADMM["Residuals"]["Primal"]["PPA"]))) : 0.0
                ppa_dual_residual   = length(ADMM["Residuals"]["Dual"]["PPA"]) > 0 ? sqrt(sum((ADMM["Residuals"]["Dual"]["PPA"][pair][end])^2   for pair in keys(ADMM["Residuals"]["Dual"]["PPA"]))) : 0.0

                set_description(iterations, string(@sprintf(
                    "Primal residual - EOM: %.6f -- Dual residual - EOM: %.6f -- PPA primal (agg): %.6f -- PPA dual (agg): %.6f -- EOM rho: %.3f",
                    ADMM["Residuals"]["Primal"]["EOM"][end],
                    ADMM["Residuals"]["Dual"]["EOM"][end],
                    ppa_primal_residual,
                    ppa_dual_residual,
                    ADMM["ρ"]["EOM"][end]
                )))
            end
            
            

            # Check convergence: primal and dual satisfy tolerance 
            if ADMM["Residuals"]["Primal"]["EOM"][end] <= ADMM["Tolerance"]["EOM"] && ADMM["Residuals"]["Dual"]["EOM"][end] <= ADMM["Tolerance"]["EOM"] 
                if PPA_market_active
                    # Aggregate PPA residuals
                    ppa_pr_agg = sqrt(sum((ADMM["Residuals"]["Primal"]["PPA"][pair][end])^2 for pair in keys(ADMM["Residuals"]["Primal"]["PPA"])))
                    ppa_du_agg = sqrt(sum((ADMM["Residuals"]["Dual"]["PPA"][pair][end])^2   for pair in keys(ADMM["Residuals"]["Dual"]["PPA"])))
                    if ppa_pr_agg <= ADMM["Tolerance"]["PPA"] && ppa_du_agg <= ADMM["Tolerance"]["PPA"]
                        convergence = 1
                    end
                else
                    convergence = 1
                end
            end


            # store number of iterations
            ADMM["n_iter"] = copy(iter)
        end
    end
end

