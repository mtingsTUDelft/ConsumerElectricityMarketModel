function calculate_avg_EOM_price(λ, W)
    # λ: (nTimesteps, nReprDays, nScenarios)
    # W: (nReprDays, nScenarios)
    nH, nD, nY = size(λ)
    @assert size(W, 1) == nD && size(W, 2) == nY "W must be (nReprDays, nScenarios)"

    λ_avg = zeros(Float64, nY)  # one scalar per scenario

    for jy in 1:nY
        s = 0.0
        for jd in 1:nD
            day_mean = sum(λ[h, jd, jy] for h in 1:nH) / nH  # average over hours
            s += W[jd, jy] * day_mean                        # weight by repr‑day weight
        end
        λ_avg[jy] = s
    end

    return λ_avg
end