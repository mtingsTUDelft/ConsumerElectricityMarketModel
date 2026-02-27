# save_results.jl — Write ADMM results to CSV: overview, EOM prices/quantities, capacities, optional AO premiums/D_AO.

function save_results(mdict::Dict, EOM::Dict, ADMM::Dict, results::Dict,
                      data::Dict, agents::Dict,
                      scenario_overview_row::DataFrameRow, sens, CfD_market_active, Pool_market_active, AO_market_active, is_risk;
                      results_subdir::String = "", diagnostics_path::Union{String,Nothing}=nothing, strike_price::Union{Real,Nothing}=nothing)

    results_dir = isempty(results_subdir) ? joinpath(home_dir, "Results") : joinpath(home_dir, "Results", results_subdir)
    if !isempty(results_subdir)
        mkpath(results_dir)
    end

    # --- Overview row ---
    vector_output = [
        scenario_overview_row["scen_number"];
        sens;
        ADMM["n_iter"];
        ADMM["walltime"];
        ADMM["Residuals"]["Primal"]["EOM"][end];
        ADMM["Residuals"]["Dual"]["EOM"][end]
    ]
    overview_path = isempty(results_subdir) ? joinpath(home_dir, "overview_results.csv") : joinpath(results_dir, "overview_results.csv")
    CSV.write(overview_path,
              DataFrame(reshape(vector_output, 1, :), :auto),
              delim=";", append=true)

    # --- ADMM iteration diagnostics (prices, duals, imbalances per iteration) ---
    if haskey(ADMM, "iter_diagnostics") && !isempty(ADMM["iter_diagnostics"])
        diag_path = diagnostics_path !== nothing ? diagnostics_path : joinpath(results_dir, "ADMM_iteration_diagnostics.csv")
        CSV.write(diag_path, DataFrame(ADMM["iter_diagnostics"]), delim=";")
    end

    # --- Determine dimensions ---
    # Assume all g arrays have same dimensions: hours × days × scenarios
    sample_agent = agents[:eom][1]
    dims = size(results["g"][sample_agent][end])
    nHours, nDays, nScenarios = dims
    total_timesteps = nHours * nDays * nScenarios

    # --- Create timestep, day, scenario indices ---
    timestep_idx = repeat(1:nHours, nDays * nScenarios)
    day_idx = repeat(repeat(1:nDays, inner=nHours), nScenarios)
    scenario_idx = repeat(1:nScenarios, inner=nHours*nDays)

    # --- EOM generation outputs ---
    g_out = zeros(total_timesteps, EOM["nAgents"])
    for (mm, m) in enumerate(agents[:eom])
        # Convert GWh -> MWh for export
        g_out[:, mm] = 1000 .* vec(results["g"][m][end])
    end

    # Prices in million €/GWh -> €/MWh (multiply by 1000)
    λ_flat = 1000 .* vec(results["λ"]["EOM"][end])
    # Demand GWh -> MWh
    D_flat = 1000 .* vec(EOM["D"])

    # Base matrix: timestep, day, scenario, price, generation, demand
    mat_output = hcat(timestep_idx, day_idx, scenario_idx, λ_flat, g_out, -D_flat)

    # --- Headers ---
    headers = ["Timestep", "Day", "Scenario", "Price"]
    append!(headers, string.("G_", agents[:eom]))
    push!(headers, "Demand")

    # Add consumer-specific outputs
    for m in agents[:Cons]
        consumer_cols = [
            1000 .* vec(results["gpv"][m][end]),
            1000 .* vec(results["d_ELA"][m][end]),
            1000 .* vec(results["d_VOLL"][m][end]),
            1000 .* vec(results["d_ELA_max"][m][end]),
            1000 .* vec(results["d_VOLL_max"][m][end]),
            1000 .* vec(results["ch"][m][end]),
            1000 .* vec(results["dis"][m][end])
        ]
        mat_output = hcat(mat_output, consumer_cols...)
        append!(headers, [
            "gpv_$m", "d_ELA_$m", "d_VOLL_$m",
            "d_ELA_max_$m", "d_VOLL_max_$m", "ch_$m", "dis_$m"
        ])

    end

    if CfD_market_active && AO_market_active
        
    elseif Pool_market_active && AO_market_active
        
    elseif CfD_market_active 
        
    elseif Pool_market_active
        
    elseif AO_market_active
        CSV.write(joinpath(results_dir,
        "Scenario_$(scenario_overview_row["scen_number"])_EOMresults_$(sens)_EOM_AO_withrisk.csv"),
        DataFrame(mat_output, headers),
        delim=";")
        # --- Prepare generator capacities ---
        # Capacities: GW -> MW, GWh -> MWh
        gen_caps = [(m, 1000 * results["cap"][m][end]) for m in agents[:Gen]]

        # --- Prepare consumer PV and storage capacities ---
        cons_caps = [(m, 1000 * results["pv_cap"][m][end], 1000 * results["storage_cap"][m][end]) for m in agents[:Cons]]

        # --- Create DataFrames with same columns ---
        
        df_gen = DataFrame(
            Agent = [x[1] for x in gen_caps], 
            Type = "Generator",
            Installed_Capacity = [x[2] for x in gen_caps],
            PV_Capacity = missing,
            Storage_Capacity = missing
        )

        df_cons = DataFrame(
            Agent = [x[1] for x in cons_caps],
            Type = "Consumer",
            Installed_Capacity = missing,
            PV_Capacity = [x[2] for x in cons_caps],
            Storage_Capacity = [x[3] for x in cons_caps]
        )

        # --- Merge and save ---
        df_combined = vcat(df_gen, df_cons)
        CSV.write(joinpath(results_dir,"Scenario_$(scenario_overview_row["scen_number"])_Capacities_$(sens)_EOMAOwithrisk.csv"), df_combined; delim=";")

            # --- AO results ---
        ao_pairs = [(c,g) for c in agents[:Cons], g in agents[:GensAO]]
        df = DataFrame(
            Consumer = String[],
            Generator = String[],
            Premium = Float64[],
            D_AO_con = Float64[],
            D_AO_gen = Float64[],
        )

        for (c, g) in ao_pairs
            # Price: million €/GWh -> €/MWh
            premium = 1000 * results["AO_premium"][(c,g)][end]
            # Quantities: GWh -> MWh
            D_AO_con = 1000 * results["D_AO"][c][(c,g)][end]
            D_AO_gen = 1000 * results["D_AO"][g][(c,g)][end]
            push!(df, (c, g, premium, D_AO_con, D_AO_gen))
        end

        CSV.write(joinpath(results_dir,
                "Scenario_$(scenario_overview_row["scen_number"])_AO_$sens.csv"),
                df; delim=";")

        # --- Average EOM price per scenario (million €/GWh), used for AO payoff ---
        λ_avg = results["λ"]["EOMaveragedforAO"][end]
        df_lam = DataFrame(Scenario = 1:length(λ_avg), avg_lambda_million_eur_per_GWh = Float64.(λ_avg))
        if strike_price !== nothing
            df_lam[!, :strike_price_million_eur_per_GWh] = fill(Float64(strike_price), nrow(df_lam))
        end
        CSV.write(joinpath(results_dir, "Scenario_$(scenario_overview_row["scen_number"])_avg_lambda_$(sens).csv"), df_lam; delim=";")
        
    elseif is_risk
          # --- Save combined CSV ---
        CSV.write(joinpath(results_dir,
        "Scenario_$(scenario_overview_row["scen_number"])_EOMresults_$(sens)_EOMonly_withrisk.csv"),
        DataFrame(mat_output, headers),
        delim=";")
        # --- Prepare generator capacities ---
        # Capacities: GW -> MW, GWh -> MWh
        gen_caps = [(m, 1000 * results["cap"][m][end]) for m in agents[:Gen]]

        # --- Prepare consumer PV and storage capacities ---
        cons_caps = [(m, 1000 * results["pv_cap"][m][end], 1000 * results["storage_cap"][m][end]) for m in agents[:Cons]]

        # --- Create DataFrames with same columns ---
        
        df_gen = DataFrame(
            Agent = [x[1] for x in gen_caps], 
            Type = "Generator",
            Installed_Capacity = [x[2] for x in gen_caps],
            PV_Capacity = missing,
            Storage_Capacity = missing
        )

        df_cons = DataFrame(
            Agent = [x[1] for x in cons_caps],
            Type = "Consumer",
            Installed_Capacity = missing,
            PV_Capacity = [x[2] for x in cons_caps],
            Storage_Capacity = [x[3] for x in cons_caps]
        )

        # --- Merge and save ---
        df_combined = vcat(df_gen, df_cons)
        CSV.write(joinpath(results_dir,"Scenario_$(scenario_overview_row["scen_number"])_Capacities_$(sens)_EOMonlywithrisk.csv"), df_combined; delim=";")

    else 
          # --- Save combined CSV ---
        CSV.write(joinpath(results_dir,
        "Scenario_$(scenario_overview_row["scen_number"])_EOMresults_$(sens)__EOMonlynorisk.csv"),
        DataFrame(mat_output, headers),
        delim=";")
        # --- Prepare generator capacities ---
        # Capacities: GW -> MW, GWh -> MWh
        gen_caps = [(m, 1000 * results["cap"][m][end]) for m in agents[:Gen]]

        # --- Prepare consumer PV and storage capacities ---
        cons_caps = [(m, 1000 * results["pv_cap"][m][end], 1000 * results["storage_cap"][m][end]) for m in agents[:Cons]]

        # --- Create DataFrames with same columns ---
        
        df_gen = DataFrame(
            Agent = [x[1] for x in gen_caps], 
            Type = "Generator",
            Installed_Capacity = [x[2] for x in gen_caps],
            PV_Capacity = missing,
            Storage_Capacity = missing
        )

        df_cons = DataFrame(
            Agent = [x[1] for x in cons_caps],
            Type = "Consumer",
            Installed_Capacity = missing,
            PV_Capacity = [x[2] for x in cons_caps],
            Storage_Capacity = [x[3] for x in cons_caps]
        )

        # --- Merge and save ---
        df_combined = vcat(df_gen, df_cons)
        CSV.write(joinpath(results_dir,"Scenario_$(scenario_overview_row["scen_number"])_Capacities_$(sens)_EOMonlynorisk.csv"), df_combined; delim=";")

    end
  

end
