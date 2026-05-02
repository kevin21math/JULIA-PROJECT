using FastGaussQuadrature
using BSplineKit


function galerkin_cross(basis_test::BSplineBasis, basis_trial::BSplineBasis,
                        ops::Tuple{BSplineKit.Derivative, BSplineKit.Derivative};
                        nquad::Int = 8)
    Dtest, Dtrial = ops
    knots1 = unique(BSplineKit.knots(basis_test))
    knots2 = unique(BSplineKit.knots(basis_trial))
    a = min(knots1[1], knots2[1])
    b = max(knots1[end], knots2[end])

    knots = sort(unique(vcat(knots1, knots2)))
    nb_test = length(basis_test)
    nb_trial = length(basis_trial)
    M = zeros(Float64, nb_test, nb_trial)
    ξ_ref, ω_ref = gausslegendre(nquad)

    for e = 1:(length(knots)-1)
        xL, xR = knots[e], knots[e+1]
        if xR <= xL
            continue
        end
        mid = 0.5*(xL + xR)
        half = 0.5*(xR - xL)
        xq = mid .+ half .* ξ_ref
        wq = half .* ω_ref
        nq = length(xq)

        # for q in 1:nq
        #     x = xq[q]; w = wq[q]
        #     vals_test  = [evaluate(basis_test, i, x, Dtest)  for i in 1:nb_test]
        #     vals_trial = [evaluate(basis_trial, j, x, Dtrial) for j in 1:nb_trial]
        #     M .+= w .* (vals_test * transpose(vals_trial))
        # end
        vals_test  = zeros(nb_test)
        vals_trial = zeros(nb_trial)

        for q in 1:nq
            x = xq[q]; w = wq[q]

            @inbounds for i in 1:nb_test
                vals_test[i] = evaluate(basis_test, i, x, Dtest)
            end
            @inbounds for j in 1:nb_trial
                vals_trial[j] = evaluate(basis_trial, j, x, Dtrial)
            end

            @inbounds for i in 1:nb_test, j in 1:nb_trial
                M[i, j] += w * vals_test[i] * vals_trial[j]
            end
        end
    end
    return M
end
