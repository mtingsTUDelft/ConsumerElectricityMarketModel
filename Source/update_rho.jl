function update_rho_EOM!(ADMM::Dict, iter::Int64)
    if mod(iter, 1) == 0
        r_primal = ADMM["Residuals"]["Primal"]["EOM"][end]
        r_dual   = ADMM["Residuals"]["Dual"]["EOM"][end]
        tol      = ADMM["Tolerance"]["EOM"]
        ρ_cur    = ADMM["ρ"]["EOM"][end]
        r_max    = max(r_primal, r_dual)


        if r_primal > 10 * r_dual
            push!(ADMM["ρ"]["EOM"], min(100000, 1.1 * ρ_cur))
        elseif r_dual > 10 * r_primal
            push!(ADMM["ρ"]["EOM"], max(0.1, ρ_cur / 1.1))
        else
            push!(ADMM["ρ"]["EOM"], ρ_cur)
        end
    end
end


function update_rho_CfD!(ADMM::Dict, iter::Int64)
    if mod(iter, 1) == 0
        r_primal = ADMM["Residuals"]["Primal"]["EOM"][end]
        r_dual   = ADMM["Residuals"]["Dual"]["EOM"][end]
        tol      = ADMM["Tolerance"]["EOM"]
        ρ_cur    = ADMM["ρ"]["EOM"][end]

        if r_primal <= tol && r_dual > tol
            push!(ADMM["ρ"]["EOM"], max(0.1, ρ_cur / 1.25))
        elseif r_primal > 5 * r_dual
            push!(ADMM["ρ"]["EOM"], min(100000, 1.1 * ρ_cur))
        elseif r_dual > 5 * r_primal
            push!(ADMM["ρ"]["EOM"], ρ_cur / 1.1)
        elseif max(r_primal, r_dual) > tol && max(r_primal, r_dual) <= 10 * tol && r_primal >= r_dual / 5
            push!(ADMM["ρ"]["EOM"], min(100000, 1.05 * ρ_cur))
        elseif max(r_primal, r_dual) > 10 * tol && max(r_primal, r_dual) <= 2.0 && r_primal >= r_dual / 5
            push!(ADMM["ρ"]["EOM"], min(100000, 1.02 * ρ_cur))
        else
            push!(ADMM["ρ"]["EOM"], ρ_cur)
        end

        # --- PPA: update ρ individually for each pair ---
        tol_ppa = ADMM["Tolerance"]["PPA"]
        for (pair, ρ_history) in ADMM["ρ"]["PPA"]
            r_primal = ADMM["Residuals"]["Primal"]["PPA"][pair][end]
            r_dual   = ADMM["Residuals"]["Dual"]["PPA"][pair][end]
            ρ_new = ρ_history[end]

            if r_primal > 5 * r_dual
                ρ_new = min(1000, 1.1 * ρ_history[end])
            elseif r_dual > 5 * r_primal
                ρ_new = max(0.1, ρ_history[end] / 1.1)
            elseif max(r_primal, r_dual) > tol_ppa && max(r_primal, r_dual) <= 10 * tol_ppa && r_primal >= r_dual / 5
                ρ_new = min(1000, 1.05 * ρ_history[end])
            elseif max(r_primal, r_dual) > 10 * tol_ppa && max(r_primal, r_dual) <= 2.0 && r_primal >= r_dual / 5
                ρ_new = min(1000, 1.02 * ρ_history[end])
            end

            push!(ADMM["ρ"]["PPA"][pair], ρ_new)
        end
    end
end


function update_rho_Pool!(ADMM::Dict, iter::Int64)
    if mod(iter, 1) == 0
        r_primal = ADMM["Residuals"]["Primal"]["EOM"][end]
        r_dual   = ADMM["Residuals"]["Dual"]["EOM"][end]
        tol      = ADMM["Tolerance"]["EOM"]
        ρ_cur    = ADMM["ρ"]["EOM"][end]

        if r_primal <= tol && r_dual > tol
            push!(ADMM["ρ"]["EOM"], max(0.1, ρ_cur / 1.25))
        elseif r_primal > 5 * r_dual
            push!(ADMM["ρ"]["EOM"], min(100000, 1.1 * ρ_cur))
        elseif r_dual > 5 * r_primal
            push!(ADMM["ρ"]["EOM"], ρ_cur / 1.1)
        elseif max(r_primal, r_dual) > tol && max(r_primal, r_dual) <= 10 * tol && r_primal >= r_dual / 5
            push!(ADMM["ρ"]["EOM"], min(100000, 1.05 * ρ_cur))
        elseif max(r_primal, r_dual) > 10 * tol && max(r_primal, r_dual) <= 2.0 && r_primal >= r_dual / 5
            push!(ADMM["ρ"]["EOM"], min(100000, 1.02 * ρ_cur))
        else
            push!(ADMM["ρ"]["EOM"], ρ_cur)
        end

        # --- PPA: update ρ individually for each pair ---
        tol_ppa = ADMM["Tolerance"]["PPA"]
        for (pair, ρ_history) in ADMM["ρ"]["PPA"]
            r_primal = ADMM["Residuals"]["Primal"]["PPA"][pair][end]
            r_dual   = ADMM["Residuals"]["Dual"]["PPA"][pair][end]
            ρ_new = ρ_history[end]

            if r_primal <= tol_ppa && r_dual > tol_ppa
                ρ_new = max(0.1, ρ_history[end] / 1.25)
            elseif r_primal > 5 * r_dual
                ρ_new = min(1000, 1.1 * ρ_history[end])
            elseif r_dual > 5 * r_primal
                ρ_new = max(0.1, ρ_history[end] / 1.1)
            elseif max(r_primal, r_dual) > tol_ppa && max(r_primal, r_dual) <= 10 * tol_ppa && r_primal >= r_dual / 5
                ρ_new = min(1000, 1.05 * ρ_history[end])
            elseif max(r_primal, r_dual) > 10 * tol_ppa && max(r_primal, r_dual) <= 2.0 && r_primal >= r_dual / 5
                ρ_new = min(1000, 1.02 * ρ_history[end])
            end

            push!(ADMM["ρ"]["PPA"][pair], ρ_new)
        end
    end
end

function update_rho_AO!(ADMM::Dict, iter::Int64)
    if mod(iter, 1) == 0
        r_primal = ADMM["Residuals"]["Primal"]["EOM"][end]
        r_dual   = ADMM["Residuals"]["Dual"]["EOM"][end]
        tol      = ADMM["Tolerance"]["EOM"]
        ρ_cur    = ADMM["ρ"]["EOM"][end]

        if r_primal > 10 * r_dual
            push!(ADMM["ρ"]["EOM"], min(100000, 1.1 * ρ_cur))
        elseif r_dual > 10 * r_primal
            push!(ADMM["ρ"]["EOM"], max(0.1, ρ_cur / 1.1))
        else
            push!(ADMM["ρ"]["EOM"], ρ_cur)
        end

        # --- AO: update ρ individually for each pair ---
        tol_ao = ADMM["Tolerance"]["AO"]
        for (pair, ρ_history) in ADMM["ρ"]["AO"]
            r_primal = ADMM["Residuals"]["Primal"]["AO"][pair][end]
            r_dual   = ADMM["Residuals"]["Dual"]["AO"][pair][end]
            ρ_new = ρ_history[end]


            if r_primal > 15 * r_dual
                ρ_new = min(1000, 1.05 * ρ_history[end])
            elseif r_dual > 15 * r_primal
                ρ_new = max(0.1, ρ_history[end] / 1.05)
            else
                ρ_new = ρ_history[end]
            end

            push!(ADMM["ρ"]["AO"][pair], ρ_new)
        end
    end
end

# EOM + PPA + AO (used by ADMM_CfD_AO! and ADMM_Pool_AO!)
function update_rho_CfD_AO!(ADMM::Dict, iter::Int64)
    if mod(iter, 1) == 0
        r_primal = ADMM["Residuals"]["Primal"]["EOM"][end]
        r_dual   = ADMM["Residuals"]["Dual"]["EOM"][end]
        tol      = ADMM["Tolerance"]["EOM"]
        ρ_cur    = ADMM["ρ"]["EOM"][end]

        if r_primal <= tol && r_dual > tol
            push!(ADMM["ρ"]["EOM"], max(0.1, ρ_cur / 1.25))
        elseif r_primal > 5 * r_dual
            push!(ADMM["ρ"]["EOM"], min(100000, 1.1 * ρ_cur))
        elseif r_dual > 5 * r_primal
            push!(ADMM["ρ"]["EOM"], max(0.1, ρ_cur / 1.1))
        elseif max(r_primal, r_dual) > tol && max(r_primal, r_dual) <= 10 * tol && r_primal >= r_dual / 5
            push!(ADMM["ρ"]["EOM"], min(100000, 1.05 * ρ_cur))
        elseif max(r_primal, r_dual) > 10 * tol && max(r_primal, r_dual) <= 2.0 && r_primal >= r_dual / 5
            push!(ADMM["ρ"]["EOM"], min(100000, 1.02 * ρ_cur))
        else
            push!(ADMM["ρ"]["EOM"], ρ_cur)
        end

        tol_ppa = ADMM["Tolerance"]["PPA"]
        for (pair, ρ_history) in ADMM["ρ"]["PPA"]
            r_primal = ADMM["Residuals"]["Primal"]["PPA"][pair][end]
            r_dual   = ADMM["Residuals"]["Dual"]["PPA"][pair][end]
            ρ_new = ρ_history[end]
            if r_primal <= tol_ppa && r_dual > tol_ppa
                ρ_new = max(0.1, ρ_history[end] / 1.25)
            elseif r_primal > 5 * r_dual
                ρ_new = min(1000, 1.1 * ρ_history[end])
            elseif r_dual > 5 * r_primal
                ρ_new = max(0.1, ρ_history[end] / 1.1)
            elseif max(r_primal, r_dual) > tol_ppa && max(r_primal, r_dual) <= 10 * tol_ppa && r_primal >= r_dual / 5
                ρ_new = min(1000, 1.05 * ρ_history[end])
            elseif max(r_primal, r_dual) > 10 * tol_ppa && max(r_primal, r_dual) <= 2.0 && r_primal >= r_dual / 5
                ρ_new = min(1000, 1.02 * ρ_history[end])
            end
            push!(ADMM["ρ"]["PPA"][pair], ρ_new)
        end

        tol_ao = ADMM["Tolerance"]["AO"]
        for (pair, ρ_history) in ADMM["ρ"]["AO"]
            r_primal = ADMM["Residuals"]["Primal"]["AO"][pair][end]
            r_dual   = ADMM["Residuals"]["Dual"]["AO"][pair][end]
            ρ_new = ρ_history[end]
            if r_primal <= tol_ao && r_dual > tol_ao
                ρ_new = max(0.1, ρ_history[end] / 1.25)
            elseif r_primal > 5 * r_dual
                ρ_new = min(1000, 1.1 * ρ_history[end])
            elseif r_dual > 5 * r_primal
                ρ_new = max(0.1, ρ_history[end] / 1.1)
            elseif max(r_primal, r_dual) > tol_ao && max(r_primal, r_dual) <= 10 * tol_ao && r_primal >= r_dual / 5
                ρ_new = min(1000, 1.05 * ρ_history[end])
            elseif max(r_primal, r_dual) > 10 * tol_ao && max(r_primal, r_dual) <= 2.0 && r_primal >= r_dual / 5
                ρ_new = min(1000, 1.02 * ρ_history[end])
            end
            push!(ADMM["ρ"]["AO"][pair], ρ_new)
        end
    end
end