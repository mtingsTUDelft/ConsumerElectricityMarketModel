using CSV, DataFrames

function annuity(rate, years, Inst_cost)
    A = (1-(1/(1+(rate/100))^years))/(rate/100)
    IC = Inst_cost/A
    return IC
end


function define_generator_parameters!(mod::Model, data::Dict, ts::Dict, global_AF_dict::Dict, gen_name::String, repr_days::Dict, scenarios::Dict, fuel_prices::DataFrame)
    JH = data["nTimesteps"]
    JD = data["nReprDays"]
    JY = length(scenarios)  # Total number of combined scenarios
    
    # Read fuel prices for each scenario
    if isa(data["b"], String)
        b_col = data["b"]
        if b_col in names(fuel_prices)
            # Create B values for each scenario
            B_values = fill(0.0, JY)
            for (scen_idx, scen) in scenarios
                fuel_scen = scen[:fuel_scenario]
                fuel_idx = findfirst(x -> x == fuel_scen, fuel_prices[!, 1])  # First column has scenario names
                if fuel_idx === nothing
                    error("Fuel scenario '$fuel_scen' not found in first column of fuelprices.csv")
                end
                B_val = fuel_prices[fuel_idx, b_col]
                if B_val === missing || !isfinite(Float64(B_val))
                    error("Invalid fuel price for generator '$gen_name': column '$b_col', fuel_scenario='$fuel_scen' (scenario=$scen_idx) => $B_val")
                end
                B_values[scen_idx] = Float64(B_val)
            end
            mod.ext[:parameters][:B] = B_values
        else
            error("Column $b_col not found in fuelprices.csv")
        end
    else
        # If b is a scalar, use it for all scenarios
        mod.ext[:parameters][:B] = fill(data["b"], length(scenarios))
    end
    
    # Handle a parameter similarly if needed
    if isa(data["a"], String)
        # For now, assume a is scalar - you can extend this if needed
        mod.ext[:parameters][:A] = [data["a"]]
    else
        mod.ext[:parameters][:A] = [data["a"]]
    end
    
    mod.ext[:parameters][:C] = data["C"]

    # Initialize timeseries arrays
    mod.ext[:timeseries][:AC] = zeros(JH, JD, JY)
    mod.ext[:timeseries][:AF] = zeros(JH, JD, JY)

    for jy in 1:JY
        # Map scenario index back to year index
        year_idx = scenarios[jy][:year]
        for jd in 1:JD
            for jh in 1:JH
                row = round(Int, JH*(repr_days[year_idx][!,:periods][jd]-1) + jh)
                if haskey(data, "AF")
                    af = ts[year_idx][:, Symbol(data["AF"])][row]
                    mod.ext[:timeseries][:AF][jh,jd,jy] = af
                    mod.ext[:timeseries][:AC][jh,jd,jy] = data["C"] * af
                else
                    mod.ext[:timeseries][:AF][jh,jd,jy] = 1.0
                    mod.ext[:timeseries][:AC][jh,jd,jy] = data["C"]
                end
            end
        end
    end

   # Initialize availability factors [JH, JD, JY]
    AF_array = zeros(JH, JD, JY)

    if haskey(data, "AF")
        af_col = data["AF"]
        for jy in 1:JY
            # Map scenario index back to year index
            year_idx = scenarios[jy][:year]
            for jd in 1:JD
                for jh in 1:JH
                    row = round(Int, JH * (repr_days[year_idx][!, :periods][jd] - 1) + jh)
                    AF_array[jh, jd, jy] = ts[year_idx][row, Symbol(af_col)]
                end
            end
        end
    else
        AF_array .= 1.0   # If no AF column → full availability
    end

    # Store in global dictionary under the generator name
    global_AF_dict[gen_name] = AF_array


    mod.ext[:parameters][:γ] = data["gamma"] # weight of risk measure
    mod.ext[:parameters][:β] = data["beta"] # risk aversion parametrization


    # Initial cost of capacity investment (daily)
    mod.ext[:parameters][:IC] = annuity(data["i"],25,data["IC"])

    return mod
end
