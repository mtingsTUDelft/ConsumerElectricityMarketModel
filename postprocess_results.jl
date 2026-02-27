# =============================================================================
# postprocess_results.jl — Plot ADMM market results (EOM / EOM+AO, beta sensitivity)
# =============================================================================
# Reads CSVs written by save_results.jl (from MAIN.jl). Run from project root or set
# COPY_ADMM_HOME. Plotting uses Gadfly; config from Input/<POSTPROCESS_CONFIG_FILE>.
#
# Plots produced (enable in run_all() or call individually):
#   1. plot_stacked_capacity()     — Installed capacity (MW) by generator type vs β; EOM and EOM+AO.
#   2. plot_consumer_welfare()     — Consumer welfare per scenario; dots by β and setup.
# =============================================================================
#

using DataFrames, CSV, YAML
using Statistics
using Gadfly
using Colors
import Cairo
import Fontconfig

# Resolve project root: env COPY_ADMM_HOME overrides; else directory of this script; else current directory if Results exists there
function _resolve_home_dir()
    env_home = get(ENV, "COPY_ADMM_HOME", "")
    if !isempty(env_home) && isdir(env_home)
        return abspath(env_home)
    end
    script_dir = @__DIR__
    if isdir(joinpath(script_dir, "Results"))
        return script_dir
    end
    cwd = pwd()
    if isdir(joinpath(cwd, "Results"))
        return cwd
    end
    return script_dir
end
home_dir = _resolve_home_dir()
RESULTS_DIR = joinpath(home_dir, "Results")
@info "Postprocess results directory" home_dir RESULTS_DIR results_exists=isdir(RESULTS_DIR)

# ---------------------------------------------------------------------------
# Configuration: match your results folder (9scen: EOM_only + AO with risk, beta 1.0–0.2)
# Not const so script can be re-included or run after MAIN without redefinition warnings.
# ---------------------------------------------------------------------------
RESULTS_BASE_SUBDIR = "9scen"
BETA_VALUES = [0.2, 0.4, 0.6, 0.8, 1.0]
# Display order: β = 1.0 at the left (descending)
BETA_ORDER_LEFT = sort(BETA_VALUES, rev = true)
SETUPS_CAPACITY = [
    ("EOM only", "EOM_only", "EOMonlywithrisk"),
    ("EOM+AO", "AO_strike_0_1", "EOMAOwithrisk"),
]
GEN_TYPE_ORDER = ["Baseload", "MidMerit", "Peak", "WindOnshore", "SolarCommercial"]
GEN_DISPLAY_NAMES = Dict(
    "Baseload" => "Baseload",
    "MidMerit" => "MidMerit",
    "Peak" => "Peak",
    "WindOnshore" => "Wind",
    "SolarCommercial" => "Solar",
)
SETUPS_EOM_SUFFIX = Dict(
    "EOM_only" => "EOMonly_withrisk",
    "AO_strike_0_1" => "EOM_AO_withrisk",
)
CAPACITY_SUFFIX_BY_FOLDER = Dict(
    "EOM_only" => "EOMonlywithrisk",
    "AO_strike_0_1" => "EOMAOwithrisk",
)
SCEN_NUMBER = 1
POSTPROCESS_CONFIG_FILE = "config_10consumers.yaml"

# White background theme for all Gadfly plots (readable on light backgrounds).
# Function to avoid "redefinition of constant" when script is re-included.
function gadfly_white_theme()
    return Gadfly.Theme(
        panel_fill = colorant"white",
        background_color = colorant"white",
        major_label_color = colorant"black",
        minor_label_color = colorant"black",
        key_title_color = colorant"black",
        key_label_color = colorant"black",
    )
end

# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------
function sens_str(beta::Float64)
    return "beta$(replace(string(beta), '.' => '_'))"
end

"""Return the column Symbol in df whose name matches `name` (case-insensitive), or nothing."""
function _find_column(df::DataFrame, name::String)
    s = lowercase(name)
    for n in names(df)
        lowercase(string(n)) == s && return n
    end
    return nothing
end

"""Normalize DataFrame column names after CSV read: strip BOM from first column, ensure Symbol names for reliable access."""
function fix_csv_columns!(df::DataFrame)
    nms = names(df)
    newnames = [Symbol(replace(string(n), "\ufeff" => "")) for n in nms]
    if newnames != nms
        rename!(df, nms .=> newnames)
    end
    return df
end

"""Read CSV with given delimiter (default semicolon); return DataFrame or rethrow with path in message."""
function safe_csv_read(path::String; delim::String=";")
    try
        df = CSV.read(path, DataFrame; delim=delim)
        return fix_csv_columns!(df)
    catch e
        throw(ArgumentError("Failed to read CSV at $path : $e"))
    end
end

"""Load capacity CSV for one (setup_folder, beta). Returns DataFrame with Agent, Installed_Capacity (MW)."""
function load_capacities(setup_folder::String, capacity_suffix::String, beta::Float64)
    dir = isempty(RESULTS_BASE_SUBDIR) ? joinpath(RESULTS_DIR, setup_folder) : joinpath(RESULTS_DIR, RESULTS_BASE_SUBDIR, setup_folder)
    fname = "Scenario_$(SCEN_NUMBER)_Capacities_$(sens_str(beta))_$(capacity_suffix).csv"
    path = joinpath(dir, fname)
    if !isfile(path)
        @warn "Capacity file not found" path
        return nothing
    end
    return safe_csv_read(path)
end

"""Load EOM results CSV for one (setup_folder, beta). Returns DataFrame with Price, Demand (and Timestep, Day, Scenario)."""
function load_eom_results(setup_folder::String, beta::Float64)
    suffix = get(SETUPS_EOM_SUFFIX, setup_folder, "EOMonly_withrisk")
    dir = isempty(RESULTS_BASE_SUBDIR) ? joinpath(RESULTS_DIR, setup_folder) : joinpath(RESULTS_DIR, RESULTS_BASE_SUBDIR, setup_folder)
    fname = "Scenario_$(SCEN_NUMBER)_EOMresults_$(sens_str(beta))_$(suffix).csv"
    path = joinpath(dir, fname)
    if !isfile(path)
        @warn "EOM results file not found" path
        return nothing
    end
    df = safe_csv_read(path)
    @info "Loaded EOM" path nrow=nrow(df) ncol=ncol(df)
    return df
end

"""Load AO results CSV for one (setup_folder, beta). Returns DataFrame with Consumer, Generator, Premium, D_AO_con, D_AO_gen; or nothing if file missing."""
function load_ao_results(setup_folder::String, beta::Float64)
    dir = isempty(RESULTS_BASE_SUBDIR) ? joinpath(RESULTS_DIR, setup_folder) : joinpath(RESULTS_DIR, RESULTS_BASE_SUBDIR, setup_folder)
    fname = "Scenario_$(SCEN_NUMBER)_AO_$(sens_str(beta)).csv"
    path = joinpath(dir, fname)
    if !isfile(path)
        return nothing
    end
    return safe_csv_read(path)
end

"""Aggregate installed capacity by generator type (only Type == "Generator"). Returns dict gen_type => MW.
CSV Agent must match GEN_TYPE_ORDER (e.g. Baseload, MidMerit, Peak, WindOnshore, SolarCommercial)."""
function capacity_by_type(df::DataFrame)
    out = Dict{String, Float64}(g => 0.0 for g in GEN_TYPE_ORDER)
    for row in eachrow(df)
        if get(row, :Type, missing) == "Generator"
            agent = String(row[:Agent])
            cap = Float64(coalesce(row[:Installed_Capacity], 0.0))
            if haskey(out, agent)
                out[agent] += cap
            else
                out[agent] = cap  # unknown agent; keep in dict but we only read GEN_TYPE_ORDER keys in the plot
            end
        end
    end
    return out
end

# ---------------------------------------------------------------------------
# Plot 1: Stacked bar (Gadfly) – EOM only and EOM+AO at each beta.
# ---------------------------------------------------------------------------
function plot_stacked_capacity(; out_path = nothing)
    out_path = out_path === nothing ? (isempty(RESULTS_BASE_SUBDIR) ? joinpath(RESULTS_DIR, "postprocess_stacked_capacity.png") : joinpath(RESULTS_DIR, RESULTS_BASE_SUBDIR, "postprocess_stacked_capacity.png")) : out_path

    betas_display = sort(BETA_VALUES, rev = true)
    gen_order = reverse(GEN_TYPE_ORDER)
    type_labels = [GEN_DISPLAY_NAMES[g] for g in gen_order]
    palette = ["gold", "purple", "green", "blue", "red"]

    # Two-line setup label so beta (first line) aligns at top: EOM gets trailing \n to match EOM\n+AO height
    setup_short(s) = s == "EOM only" ? "EOM\n" : (s == "EOM+AO" ? "EOM\n+AO" : s)
    bar_label_vec = String[]
    freq_vec = Float64[]
    gen_type_vec = String[]
    for beta in betas_display
        for (label, folder, suffix) in SETUPS_CAPACITY
            bidx = findfirst(==(beta), BETA_VALUES)
            df = load_capacities(folder, suffix, BETA_VALUES[bidx])
            cap = df === nothing ? Dict(g => 0.0 for g in GEN_TYPE_ORDER) : capacity_by_type(df)
            short = setup_short(label)
            for g in gen_order
                push!(bar_label_vec, "$beta\n$short")
                push!(freq_vec, get(cap, g, 0.0))
                push!(gen_type_vec, GEN_DISPLAY_NAMES[g])
            end
        end
    end
    D = DataFrame(Bar = bar_label_vec, Frequency = freq_vec, GenType = gen_type_vec)

    # Use linewidth=0 so segment borders don’t hide thin layers; bar_width so bars are visible.
    bar_levels = [ "$b\n$(setup_short(l))" for b in betas_display for (l, _, _) in SETUPS_CAPACITY ]
    cap_theme = Gadfly.Theme(
        bar_spacing = 4mm, minor_label_font_size = 18pt, major_label_font_size = 26pt,
        key_label_font_size = 18pt,
        panel_fill = colorant"white", background_color = colorant"white",
    )
    Gadfly.set_default_plot_size(24cm, 20cm)
    p = Gadfly.plot(D, gadfly_white_theme(), cap_theme, x = :Bar, y = :Frequency, color = :GenType, Gadfly.Geom.bar(position = :stack),
             Gadfly.Scale.x_discrete(levels = bar_levels),
             Gadfly.Scale.color_discrete_manual(palette..., levels = type_labels),
             Gadfly.Guide.xlabel("β", orientation = :horizontal), Gadfly.Guide.ylabel("Installed capacity (MW)", orientation = :vertical),
             Gadfly.Guide.xticks(orientation = :horizontal),
             Gadfly.Guide.colorkey(title = ""))
    out_path_svg = replace(out_path, r"\.png$" => ".svg")
    Gadfly.draw(Gadfly.SVG(out_path_svg, 24cm, 20cm), p)
    @info "Saved stacked capacity plot to $out_path_svg"
    return p
end


# ---------------------------------------------------------------------------
# Consumer welfare: from EOM results CSV (utility - EOM cost) per scenario
# Welfare_jy = sum over (jh,jd) W[jd,jy] * ( VOLL*(d_ELA+d_VOLL) - (VOLL/(2*d_ELA_max))*d_ELA^2 - λ*(d_ELA+d_VOLL-gpv-dis+ch) )
# ---------------------------------------------------------------------------
function load_weights_and_n_scenarios()
    clustered_dir = joinpath(home_dir, "Input", "clusteredrepresentativedays")
    scenario_folders = sort([d for d in readdir(clustered_dir) if isdir(joinpath(clustered_dir, d))])
    n_scen = length(scenario_folders)
    W = zeros(0, n_scen)
    if n_scen > 0
        path1 = joinpath(clustered_dir, scenario_folders[1], "decision_variables_short.csv")
        if !isfile(path1)
            @warn "Weights file not found; consumer welfare will fail" path=path1
        else
            # decision_variables_short.csv is comma-delimited (periods,weights,selected_periods)
            repr_df = safe_csv_read(path1; delim=",")
            n_days = nrow(repr_df)
            W = zeros(n_days, n_scen)
            weight_col = _find_column(repr_df, "weights")
            if weight_col === nothing
                @warn "Weights column not found in" path=path1 columns=string.(names(repr_df))
            else
                for (jy, folder) in enumerate(scenario_folders)
                    path_j = joinpath(clustered_dir, folder, "decision_variables_short.csv")
                    repr_df_j = isfile(path_j) ? safe_csv_read(path_j; delim=",") : repr_df
                    wcol = _find_column(repr_df_j, "weights")
                    W[:, jy] = wcol !== nothing ? Float64.(repr_df_j[!, wcol]) : (jy == 1 ? Float64.(repr_df[!, weight_col]) : zeros(n_days))
                end
            end
        end
    end
    return W, n_scen
end

"""Consumer IDs that have full EOM columns: derive from CSV column names (d_ELA_<id>)."""
function consumer_ids_from_eom_columns(df_eom::DataFrame)
    colnames = string.(names(df_eom))
    ids = String[]
    for col in colnames
        if startswith(col, "d_ELA_") && !startswith(col, "d_ELA_max_")
            c = replace(col, "d_ELA_" => "")
            push!(ids, c)
        end
    end
    return ids
end

function compute_consumer_welfare_per_scenario(
    df_eom::DataFrame,
    consumer_ids::Vector{String},
    VOLL_by_consumer::Dict{String, Float64},
    W::Matrix{Float64};
    n_timesteps::Int = 24,
)
    n_scen = size(W, 2)
    n_days = size(W, 1)
    welfare_jy = zeros(n_scen)
    colnames_str = Set(string.(names(df_eom)))
    # CSV: Price in €/MWh, quantities (d_ELA, d_VOLL, etc.) in MWh. Config VOLL is €/GWh (see define_consumer_parameters.jl).
    # Convert VOLL to €/MWh so utility = VOLL*(d_ELA+d_VOLL)-... has units €: 1 €/GWh = 0.001 €/MWh.
    for jy in 1:n_scen
        for c in consumer_ids
            voll_eur_per_GWh = get(VOLL_by_consumer, c, 1000.0)
            voll = voll_eur_per_GWh * 1000.0   # €/MWh, to match CSV quantities in MWh and Price in €/MWh
            required = ["d_ELA_$c", "d_VOLL_$c", "d_ELA_max_$c", "gpv_$c", "ch_$c", "dis_$c"]
            missing_cols = [n for n in required if !(n in colnames_str)]
            if !isempty(missing_cols)
                continue
            end
            d_ela_col, d_voll_col, d_ela_max_col, gpv_col, ch_col, dis_col = required
            sub = df_eom[df_eom[!, :Scenario] .== jy, :]
            for row in eachrow(sub)
                jd = Int(row[:Day])
                if jd > n_days
                    continue
                end
                w = W[jd, jy]
                d_ela = Float64(row[Symbol(d_ela_col)])
                d_voll = Float64(row[Symbol(d_voll_col)])
                d_ela_max = max(1e-12, Float64(row[Symbol(d_ela_max_col)]))
                gpv = Float64(row[Symbol(gpv_col)])
                ch = Float64(row[Symbol(ch_col)])
                dis = Float64(row[Symbol(dis_col)])
                utility = voll * (d_ela + d_voll) - (voll / (2 * d_ela_max)) * d_ela^2
                net_demand = d_ela + d_voll - gpv - dis + ch
                cost_eom = Float64(row[:Price]) * net_demand
                welfare_jy[jy] += w * (utility - cost_eom)
            end
        end
    end
    return welfare_jy
end

"""AO contribution to consumer welfare per scenario: payoff*Q - premium*Q with Q = -D_AO_con.
Matches solve_consumer_agent: profit_AO[jy] = sum over (c,g) of (AO_payoff_jy[jy] * (-D_AO) + premium * D_AO).
df_eom has Price in €/MWh; lambda_ao_eur_per_MWh is strike in €/MWh; AO CSV has Premium (€/MWh), D_AO_con (MWh, ≤0)."""
function compute_ao_welfare_per_scenario(
    df_eom::DataFrame,
    df_ao::DataFrame,
    lambda_ao_eur_per_MWh::Float64,
    W::Matrix{Float64},
)
    n_scen = size(W, 2)
    n_days = size(W, 1)
    ao_jy = zeros(n_scen)
    # AO payoff per scenario: weighted average of max(Price - λ_AO, 0) over (jh,jd) for that scenario
    for jy in 1:n_scen
        sub = df_eom[df_eom[!, :Scenario] .== jy, :]
        num = 0.0
        den = 0.0
        for row in eachrow(sub)
            jd = Int(row[:Day])
            if jd > n_days
                continue
            end
            w = W[jd, jy]
            payoff_eur_per_MWh = max(Float64(row[:Price]) - lambda_ao_eur_per_MWh, 0.0)
            num += w * payoff_eur_per_MWh
            den += w
        end
        ao_payoff_jy = (den > 0) ? (num / den) : 0.0
        # Per (c,g): contribution = payoff * (-D_AO_con) + Premium * D_AO_con. D_AO_con is consumer side (≤0 in model, stored as-is in CSV).
        for row in eachrow(df_ao)
            premium = Float64(row[:Premium])
            d_ao_con = Float64(row[:D_AO_con])
            ao_jy[jy] += ao_payoff_jy * (-d_ao_con) + premium * d_ao_con
        end
    end
    return ao_jy
end

function plot_consumer_welfare(;
    config_path = joinpath(home_dir, "Input", POSTPROCESS_CONFIG_FILE),
    out_path = isempty(RESULTS_BASE_SUBDIR) ? joinpath(RESULTS_DIR, "postprocess_consumer_welfare.png") : joinpath(RESULTS_DIR, RESULTS_BASE_SUBDIR, "postprocess_consumer_welfare.png"),
)
    data = YAML.load_file(config_path)
    config_consumers = get(data, "Consumers", Dict())
    VOLL_by_consumer = Dict(String(c) => Float64(get(get(config_consumers, c, Dict()), "VOLL", 1000.0)) for c in keys(config_consumers))
    W, n_scen = load_weights_and_n_scenarios()

    # Collect (beta, setup_label, scenario, welfare). Consumer IDs are taken from the EOM CSV columns.
    records = Tuple{Float64, String, Int, Float64}[]
    lambda_ao_raw = Float64(get(get(data, "General", Dict()), "λ_AO", 0.0))   # model: million €/GWh
    lambda_ao_eur_per_MWh = lambda_ao_raw * 1000.0   # match EOM CSV Price in €/MWh
    for beta in BETA_VALUES
        for (label, folder, _) in SETUPS_CAPACITY
            df_eom = load_eom_results(folder, beta)
            if df_eom === nothing
                continue
            end
            # If no weights were loaded (e.g. Input/clusteredrepresentativedays missing), infer n_scen and n_days from EOM and use equal weights
            if size(W, 2) == 0
                n_scen_eom = Int(maximum(df_eom[!, :Scenario]))
                n_days_eom = Int(maximum(df_eom[!, :Day]))
                W = ones(n_days_eom, n_scen_eom) ./ n_days_eom   # equal weight per day per scenario
                @info "No scenario weights found; using equal weights from EOM" n_scen=n_scen_eom n_days=n_days_eom
            end
            consumer_ids = consumer_ids_from_eom_columns(df_eom)
            welfare_jy = compute_consumer_welfare_per_scenario(df_eom, consumer_ids, VOLL_by_consumer, W)
            df_ao = load_ao_results(folder, beta)
            if df_ao !== nothing
                ao_jy = compute_ao_welfare_per_scenario(df_eom, df_ao, lambda_ao_eur_per_MWh, W)
                welfare_jy .+= ao_jy
            end
            for jy in 1:length(welfare_jy)
                push!(records, (beta, label, jy, welfare_jy[jy]))
            end
        end
    end
    if isempty(records)
        @warn "No EOM result CSVs found. Check RESULTS_BASE_SUBDIR (currently \"$RESULTS_BASE_SUBDIR\") and run MAIN.jl so that EOM/AO results are saved under Results/$RESULTS_BASE_SUBDIR/."
        return
    end

    setup_short(s) = s == "EOM only" ? "EOM" : s
    setup_labels = unique([r[2] for r in records])
    n_setups = length(setup_labels)
    # Discrete beta: index 1..5 (1.0 left, 0.2 right). Two fixed lines per beta: left = EOM, right = EOM+AO.
    x_pos = Float64[]
    y_welfare = Float64[]
    group_setup = String[]
    for (beta, label, jy, w) in records
        beta_idx = findfirst(==(beta), BETA_ORDER_LEFT)   # 1 for 1.0, 5 for 0.2
        si = findfirst(==(label), setup_labels)           # 1 = EOM (left), 2 = EOM+AO (right)
        # EOM at beta_idx - 0.15, EOM+AO at beta_idx + 0.15
        line_offset = (si - (n_setups + 1) / 2) * 0.3
        push!(x_pos, beta_idx + line_offset)
        push!(y_welfare, w)
        push!(group_setup, setup_short(label))
    end
    D_w = DataFrame(Beta_x = x_pos, Welfare = y_welfare, Setup = group_setup)
    beta_levels = string.(BETA_ORDER_LEFT)
    # Tick labels: positions 1,2,3,4,5 show "1.0", "0.8", "0.6", "0.4", "0.2"
    welfare_theme = Gadfly.Theme(
        minor_label_font_size = 20pt, major_label_font_size = 26pt, key_label_font_size = 20pt,
        panel_fill = colorant"white", background_color = colorant"white",
        point_size = 6pt,
    )
    Gadfly.set_default_plot_size(21cm, 10cm)
    p = Gadfly.plot(D_w, gadfly_white_theme(), welfare_theme, x = :Beta_x, y = :Welfare, color = :Setup, Gadfly.Geom.point,
             Gadfly.Scale.x_continuous(minvalue = 0.5, maxvalue = length(BETA_ORDER_LEFT) + 0.5,
                 labels = x -> (i = round(Int, x); i in 1:length(BETA_ORDER_LEFT) ? string(BETA_ORDER_LEFT[i]) : string(x))),
             Gadfly.Scale.y_continuous(labels = x -> string.(round.(x, digits = 1))),
             Gadfly.Guide.xlabel("β", orientation = :horizontal), Gadfly.Guide.ylabel("Consumer welfare (€)", orientation = :vertical),
             Gadfly.Guide.xticks(ticks = 1:length(BETA_ORDER_LEFT)),
             Gadfly.Guide.colorkey(title = ""))
    out_path_svg = replace(out_path, r"\.png$" => ".svg")
    Gadfly.draw(Gadfly.SVG(out_path_svg, 21cm, 12cm), p)
    @info "Saved consumer welfare plot to $out_path_svg"
    return p
end

# ---------------------------------------------------------------------------
# Run all: stacked capacity and consumer welfare only.
# ---------------------------------------------------------------------------
function run_all()
    plot_stacked_capacity()
    plot_consumer_welfare()
end

# When script is run directly (e.g. julia postprocess_results.jl), run_all() is executed.
run_all()
