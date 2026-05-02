using SparseArrays, BSplineKit, LinearAlgebra, LinearAlgebra.BLAS, QuadGK, Plots, FastGaussQuadrature, Colors
using BenchmarkTools
using Profile, PProf

include("C:\\Users\\LENOVO\\Downloads\\VS CODE PRG\\julia project\\DFD_Method\\galerkin_cross.jl")
include("C:\\Users\\LENOVO\\Downloads\\VS CODE PRG\\julia project\\DFD_Method\\shifted_knots.jl")

const Gal = BSplineKit.Galerkin

function to_hat(U::AbstractMatrix{<:Real}, LX, LY)
    return LX \ U / LY'
end

function from_hat(U_hat::AbstractMatrix{<:Real}, LX, LY)
    return LX' \ U_hat / LY
end

function project_point_source(xbasis, ybasis, LX1, LY1, x_s, y_s, amplitude)
    nbx = length(xbasis)
    nby = length(ybasis)
    bx = zeros(nbx)
    by = zeros(nby)

    @inbounds for i in 1:nbx
        bx[i] = evaluate(xbasis, i, x_s)
    end
    @inbounds for j in 1:nby
        by[j] = evaluate(ybasis, j, y_s)
    end

    F = zeros(nbx, nby)
    BLAS.ger!(amplitude, bx, by, F)
    return to_hat(F, LX1, LY1)
end

custom_colors = cgrad([RGB(0, 0, 1), RGB(0, 1, 0), RGB(1, 1, 0), RGB(1, 0, 0)], rev = false)

function get_neighbors(ix, iy, nx_dom, ny_dom)
    left   = (ix > 1)      ? (iy - 1) * nx_dom + (ix - 1) : nothing
    right  = (ix < nx_dom) ? (iy - 1) * nx_dom + (ix + 1) : nothing
    bottom = (iy > 1)      ? (iy - 2) * nx_dom + ix       : nothing
    top    = (iy < ny_dom) ? iy * nx_dom + ix             : nothing
    return (left, right, bottom, top)
end

Base.@kwdef mutable struct DomainData
    x1basis::BSplineBasis
    x2basis::BSplineBasis
    y1basis::BSplineBasis
    y2basis::BSplineBasis
    N_ux::Int
    N_sigmax::Int
    N_uy::Int
    N_sigmay::Int

    LX1::Matrix{Float64}
    LX2::Matrix{Float64}
    LY1::Matrix{Float64}
    LY2::Matrix{Float64}

    qx1plus::Vector{Float64}
    qx1minus::Vector{Float64}
    qx2plus::Vector{Float64}
    qx2minus::Vector{Float64}
    qy1plus::Vector{Float64}
    qy1minus::Vector{Float64}
    qy2plus::Vector{Float64}
    qy2minus::Vector{Float64}

    bx1plus::Vector{Float64}
    bx1minus::Vector{Float64}
    bx2plus::Vector{Float64}
    bx2minus::Vector{Float64}
    by1plus::Vector{Float64}
    by1minus::Vector{Float64}
    by2plus::Vector{Float64}
    by2minus::Vector{Float64}

    Dx0::Matrix{Float64}
    Dy0::Matrix{Float64}
    Dx1::Matrix{Float64}
    Dy1::Matrix{Float64}
    Kx::Matrix{Float64}
    Ky::Matrix{Float64}

    Dx1bottom::Matrix{Float64}
    Dx2bottom::Matrix{Float64}
    Dx1top::Matrix{Float64}
    Dx2top::Matrix{Float64}
    Dy1left::Matrix{Float64}
    Dy2left::Matrix{Float64}
    Dy1right::Matrix{Float64}
    Dy2right::Matrix{Float64}

    Ux::Matrix{Float64}
    Uy::Matrix{Float64}

    Uxhat::Matrix{Float64}
    Uyhat::Matrix{Float64}

    Uxhat_old::Matrix{Float64}
    Uyhat_old::Matrix{Float64}

    Sxx::Matrix{Float64}
    Sxy::Matrix{Float64}
    Syx::Matrix{Float64}
    Syy::Matrix{Float64}

    F_hat_x::Matrix{Float64}
    F_hat_y::Matrix{Float64}

    ux_out_minus::Matrix{Float64}
    ux_out_plus::Matrix{Float64}
    uy_out_minus::Matrix{Float64}
    uy_out_plus::Matrix{Float64}
    ux_out_bottom::Matrix{Float64}
    ux_out_top::Matrix{Float64}
    uy_out_bottom::Matrix{Float64}
    uy_out_top::Matrix{Float64}

    sxx_out_minus::Matrix{Float64}
    sxx_out_plus::Matrix{Float64}
    syx_out_minus::Matrix{Float64}
    syx_out_plus::Matrix{Float64}
    sxy_out_bottom::Matrix{Float64}
    sxy_out_top::Matrix{Float64}
    syy_out_bottom::Matrix{Float64}
    syy_out_top::Matrix{Float64}

    ux_in_left::Matrix{Float64}
    ux_in_right::Matrix{Float64}
    uy_in_left::Matrix{Float64}
    uy_in_right::Matrix{Float64}
    ux_in_bottom::Matrix{Float64}
    ux_in_top::Matrix{Float64}
    uy_in_bottom::Matrix{Float64}
    uy_in_top::Matrix{Float64}

    sxx_in_left::Matrix{Float64}
    sxx_in_right::Matrix{Float64}
    syx_in_left::Matrix{Float64}
    syx_in_right::Matrix{Float64}
    sxy_in_bottom::Matrix{Float64}
    sxy_in_top::Matrix{Float64}
    syy_in_bottom::Matrix{Float64}
    syy_in_top::Matrix{Float64}

    x_min::Float64
    x_max::Float64
    y_min::Float64
    y_max::Float64
    ix::Int
    iy::Int
end

Base.@kwdef struct SimulationData
    domains::Vector{DomainData}
    nx_dom::Int
    ny_dom::Int
    nx_local::Int
    ny_local::Int
    Nx_global::Int
    Ny_global::Int
    vp::Float64
    vs::Float64
    dt::Float64
    rho::Float64
    λ::Float64
    μ::Float64
    T::Float64
    n_steps::Int
    f0::Float64
    t0::Float64
    x_s_global::Float64
    y_s_global::Float64
    source_ix_global::Int
    source_iy_global::Int
    custom_colors::Any

    Ux_global_plot::Matrix{Float64}
    Ux_plot_buffer1::Matrix{Float64}
    Ux_plot_buffer2::Matrix{Float64}

    Ustar_workspace_real1::Matrix{Float64}
    Ustar_workspace_real2::Matrix{Float64}
    Ustar_workspace_real3::Matrix{Float64}
    Ustar_workspace_real4::Matrix{Float64}

    Sxx_workspace_real::Matrix{Float64}
    Sxy_workspace_real::Matrix{Float64}
    Syx_workspace_real::Matrix{Float64}
    Syy_workspace_real::Matrix{Float64}

    Uhat_workspace_hat1::Matrix{Float64}
    Uhat_workspace_hat2::Matrix{Float64}
    Uhat_workspace_hat3::Matrix{Float64}
    Uhat_workspace_hat4::Matrix{Float64}

    Sxx10_hat_workspace::Matrix{Float64}
    Sxy01_hat_workspace::Matrix{Float64}
    Syx10_hat_workspace::Matrix{Float64}
    Syy01_hat_workspace::Matrix{Float64}
end

function run_simulation()
    vp  = 3400.0
    vs  = 1963.0
    dt  = 1.18e-7
    rho = 2500.0
    λ   = rho * (vp^2 - 2 * vs^2)
    μ   = rho * vs^2
    T   = 1.4e-4
    n   = Int(round(T / dt))
    

    a, b    = 0.0, 1.0
    order   = 4
    nx_dom  = 10
    ny_dom  = 10
    nx_local = 26
    ny_local = 26
    Nx = nx_dom * (nx_local - 1) + 1
    Ny = ny_dom * (ny_local - 1) + 1

    subdomain_width  = (b - a) / nx_dom
    subdomain_height = (b - a) / ny_dom

    subdomains_geo = []
    for j in 0:(ny_dom - 1)
        for i in 0:(nx_dom - 1)
            x_min = a + i * subdomain_width
            x_max = x_min + subdomain_width
            y_min = a + j * subdomain_height
            y_max = y_min + subdomain_height
            push!(subdomains_geo, (id=j*nx_dom+i+1, ix=i+1, iy=j+1,
                                   x_min=x_min, x_max=x_max,
                                   y_min=y_min, y_max=y_max))
        end
    end
    ndomains = length(subdomains_geo)

    alphaxp = fill(0.5, nx_dom);  alphayp = fill(0.5, ny_dom)
    alphaxm = fill(0.5, nx_dom);  alphaym = fill(0.5, ny_dom)
    alphaxp[end] = 0.0;  alphayp[end] = 0.0
    alphaxm[1]   = 1.0;  alphaym[1]   = 1.0

    c1, d1 = -0.2, 0.0;  v1 = c1 .+ (d1 - c1) .* rand(ndomains)
    c2, d2 =  0.0, 0.2;  v2 = c2 .+ (d2 - c2) .* rand(ndomains)

    D1 = BSplineKit.Derivative(1)
    D0 = BSplineKit.Derivative(0)

    # --- Pre-pass: build all bases so cross-domain Galerkin matrices can reference neighbors ---
    all_x1bases = Vector{BSplineBasis}(undef, ndomains)
    all_x2bases = Vector{BSplineBasis}(undef, ndomains)
    all_y1bases = Vector{BSplineBasis}(undef, ndomains)
    all_y2bases = Vector{BSplineBasis}(undef, ndomains)

    for j in 1:ndomains
        dom = subdomains_geo[j]
        x1k = shifted_knots(dom.x_min, dom.x_max, nx_local, order, v1[j])
        all_x1bases[j] = BSplineBasis(order, x1k[order:end-order+1])
        x2k = shifted_knots(dom.x_min, dom.x_max, nx_local, order, v2[j])
        all_x2bases[j] = BSplineBasis(order, x2k[order:end-order+1])
        y1k = shifted_knots(dom.y_min, dom.y_max, ny_local, order, v1[j])
        all_y1bases[j] = BSplineBasis(order, y1k[order:end-order+1])
        y2k = shifted_knots(dom.y_min, dom.y_max, ny_local, order, v2[j])
        all_y2bases[j] = BSplineBasis(order, y2k[order:end-order+1])
    end

    domain_list = Vector{DomainData}(undef, ndomains)

    for j in 1:ndomains
        dom_info = subdomains_geo[j]
        x_left = dom_info.x_min;  x_right = dom_info.x_max
        y_left = dom_info.y_min;  y_top   = dom_info.y_max

        x1basis = all_x1bases[j];  x2basis = all_x2bases[j]
        y1basis = all_y1bases[j];  y2basis = all_y2bases[j]

        MX1 = galerkin_matrix(x1basis, (D0, D0));  LX1 = cholesky(Hermitian(MX1)).L
        MX2 = galerkin_matrix(x2basis, (D0, D0));  LX2 = cholesky(Hermitian(MX2)).L
        MY1 = galerkin_matrix(y1basis, (D0, D0));  LY1 = cholesky(Hermitian(MY1)).L
        MY2 = galerkin_matrix(y2basis, (D0, D0));  LY2 = cholesky(Hermitian(MY2)).L

        N_ux    = length(x1basis);  N_uy    = length(y1basis)
        N_sigmax = length(x2basis); N_sigmay = length(y2basis)

        qx1plus  = [evaluate(x1basis, i, x_right, D0) for i in 1:N_ux]
        qx1minus = [evaluate(x1basis, i, x_left,  D0) for i in 1:N_ux]
        qx2plus  = [evaluate(x2basis, i, x_right, D0) for i in 1:N_sigmax]
        qx2minus = [evaluate(x2basis, i, x_left,  D0) for i in 1:N_sigmax]
        qy1plus  = [evaluate(y1basis, i, y_top,   D0) for i in 1:N_uy]
        qy1minus = [evaluate(y1basis, i, y_left,  D0) for i in 1:N_uy]
        qy2plus  = [evaluate(y2basis, i, y_top,   D0) for i in 1:N_sigmay]
        qy2minus = [evaluate(y2basis, i, y_left,  D0) for i in 1:N_sigmay]

        idx = dom_info.ix;  idy = dom_info.iy

        bx1minus = (-1) * (1 - alphaxm[idx]) * qx1minus
        bx2minus = -alphaxm[idx] * qx2minus
        by1minus = -(1 - alphaym[idy]) * qy1minus
        by2minus = -alphaym[idy] * qy2minus
        bx1plus  = (1 - alphaxp[idx]) * qx1plus
        bx2plus  = alphaxp[idx] * qx2plus
        by1plus  = (1 - alphayp[idy]) * qy1plus
        by2plus  = alphayp[idy] * qy2plus

        Dx0 = galerkin_cross(x2basis, x1basis, (D0, D0))
        Dy0 = galerkin_cross(y2basis, y1basis, (D0, D0))
        Kx  = galerkin_cross(x2basis, x1basis, (D0, D1))
        Ky  = galerkin_cross(y2basis, y1basis, (D0, D1))

        # FIX 1: Correct signs on Qx_minus / Qy_minus to match original
        Qx_plus  = (+1.0) .* (qx2plus  * qx1plus')
        Qx_minus = (-1.0) .* (qx2minus * qx1minus')   # negative sign — matches original
        Qy_plus  = (+1.0) .* (qy2plus  * qy1plus')
        Qy_minus = (-1.0) .* (qy2minus * qy1minus')   # negative sign — matches original

        Dx1 = Kx - alphaxm[idx] * Qx_minus - alphaxp[idx] * Qx_plus
        Dy1 = Ky - alphaym[idy] * Qy_minus - alphayp[idy] * Qy_plus

        (left, right, bottom, top) = get_neighbors(idx, idy, nx_dom, ny_dom)

        Dx1bottom = (bottom !== nothing) ? galerkin_cross(x1basis, all_x2bases[bottom], (D0, D0)) : zeros(N_ux, N_sigmax)
        Dx2bottom = (bottom !== nothing) ? galerkin_cross(x2basis, all_x1bases[bottom], (D0, D0)) : zeros(N_sigmax, N_ux)
        Dx1top    = (top    !== nothing) ? galerkin_cross(x1basis, all_x2bases[top],    (D0, D0)) : zeros(N_ux, N_sigmax)
        Dx2top    = (top    !== nothing) ? galerkin_cross(x2basis, all_x1bases[top],    (D0, D0)) : zeros(N_sigmax, N_ux)
        Dy1left   = (left   !== nothing) ? galerkin_cross(y1basis, all_y2bases[left],   (D0, D0)) : zeros(N_uy, N_sigmay)
        Dy2left   = (left   !== nothing) ? galerkin_cross(y2basis, all_y1bases[left],   (D0, D0)) : zeros(N_sigmay, N_uy)
        Dy1right  = (right  !== nothing) ? galerkin_cross(y1basis, all_y2bases[right],  (D0, D0)) : zeros(N_uy, N_sigmay)
        Dy2right  = (right  !== nothing) ? galerkin_cross(y2basis, all_y1bases[right],  (D0, D0)) : zeros(N_sigmay, N_uy)

        domain_list[j] = DomainData(
            x1basis=x1basis, x2basis=x2basis, y1basis=y1basis, y2basis=y2basis,
            N_ux=N_ux, N_sigmax=N_sigmax, N_uy=N_uy, N_sigmay=N_sigmay,
            LX1=Matrix(LX1), LX2=Matrix(LX2), LY1=Matrix(LY1), LY2=Matrix(LY2),
            qx1plus=qx1plus, qx1minus=qx1minus, qx2plus=qx2plus, qx2minus=qx2minus,
            qy1plus=qy1plus, qy1minus=qy1minus, qy2plus=qy2plus, qy2minus=qy2minus,
            bx1plus=bx1plus, bx1minus=bx1minus, bx2plus=bx2plus, bx2minus=bx2minus,
            by1plus=by1plus, by1minus=by1minus, by2plus=by2plus, by2minus=by2minus,
            Dx0=Dx0, Dy0=Dy0, Dx1=Dx1, Dy1=Dy1, Kx=Kx, Ky=Ky,
            Dx1bottom=Dx1bottom, Dx2bottom=Dx2bottom, Dx1top=Dx1top, Dx2top=Dx2top,
            Dy1left=Dy1left, Dy2left=Dy2left, Dy1right=Dy1right, Dy2right=Dy2right,
            Ux=zeros(N_ux, N_uy), Uy=zeros(N_ux, N_uy),
            Uxhat=zeros(N_ux, N_uy), Uyhat=zeros(N_uy, N_uy),
            Uxhat_old=zeros(N_ux, N_uy), Uyhat_old=zeros(N_uy, N_uy),
            Sxx=zeros(N_sigmax, N_sigmay), Sxy=zeros(N_sigmax, N_sigmay),
            Syx=zeros(N_sigmax, N_sigmay), Syy=zeros(N_sigmax, N_sigmay),
            F_hat_x=zeros(N_ux, N_uy), F_hat_y=zeros(N_ux, N_uy),

            ux_out_minus=zeros(1, N_uy),  ux_out_plus=zeros(1, N_uy),
            uy_out_minus=zeros(1, N_uy),  uy_out_plus=zeros(1, N_uy),
            ux_out_bottom=zeros(N_ux, 1), ux_out_top=zeros(N_ux, 1),
            uy_out_bottom=zeros(N_ux, 1), uy_out_top=zeros(N_ux, 1),

            sxx_out_minus=zeros(1, N_sigmay),  sxx_out_plus=zeros(1, N_sigmay),
            syx_out_minus=zeros(1, N_sigmay),  syx_out_plus=zeros(1, N_sigmay),
            sxy_out_bottom=zeros(N_sigmax, 1), sxy_out_top=zeros(N_sigmax, 1),
            syy_out_bottom=zeros(N_sigmax, 1), syy_out_top=zeros(N_sigmax, 1),

            ux_in_left=zeros(1, N_uy),   ux_in_right=zeros(1, N_uy),
            uy_in_left=zeros(1, N_uy),   uy_in_right=zeros(1, N_uy),
            ux_in_bottom=zeros(N_ux, 1), ux_in_top=zeros(N_ux, 1),
            uy_in_bottom=zeros(N_ux, 1), uy_in_top=zeros(N_ux, 1),

            sxx_in_left=zeros(1, N_sigmay),   sxx_in_right=zeros(1, N_sigmay),
            syx_in_left=zeros(1, N_sigmay),   syx_in_right=zeros(1, N_sigmay),
            sxy_in_bottom=zeros(N_sigmax, 1), sxy_in_top=zeros(N_sigmax, 1),
            syy_in_bottom=zeros(N_sigmax, 1), syy_in_top=zeros(N_sigmax, 1),

            x_min=dom_info.x_min, x_max=dom_info.x_max,
            y_min=dom_info.y_min, y_max=dom_info.y_max,
            ix=dom_info.ix, iy=dom_info.iy
        )
    end

    x_s_global = 0.5;  y_s_global = 0.5
    source_ix = round(Int, Nx / 2)
    source_iy = round(Int, Ny / 2)
    f0 = 60000.0
    t0 = 1.0 / f0

    function ricker_wavelet(t::Float64, f0::Float64, t0::Float64)
        arg = π * f0 * (t - t0)
        return (1.0 - 2.0 * arg^2) * exp(-arg^2)
    end

    # FIX 2: Proper leapfrog initialisation matching the original code.
    # The original computes Uxhat1 = (dt²/2ρ)*F at t=dt as the first step,
    # setting Uxhat_old = 0, Uxhat = Uxhat1, then entering the loop from i=1.
    # Replicate that here before we allocate SimulationData.
    for j in 1:ndomains
        dom = domain_list[j]
        src_amp_init = ricker_wavelet(dt, f0, t0)   # t = 1*dt, same as original
        if (x_s_global >= dom.x_min && x_s_global <= dom.x_max &&
            y_s_global >= dom.y_min && y_s_global <= dom.y_max)
            dom.F_hat_x .= project_point_source(dom.x1basis, dom.y1basis,
                                                dom.LX1, dom.LY1,
                                                x_s_global, y_s_global, src_amp_init)
        end
        # Uxhat_old = 0  (already zeros)
        dom.Uxhat .= (dt^2 / (2 * rho)) .* dom.F_hat_x   # half-step
        dom.Uyhat .= (dt^2 / (2 * rho)) .* dom.F_hat_y

        dom.Ux .= from_hat(dom.Uxhat, dom.LX1, dom.LY1)
        dom.Uy .= from_hat(dom.Uyhat, dom.LX1, dom.LY1)
    end

    N_local_x = domain_list[1].N_ux
    N_local_y = domain_list[1].N_uy

    sim_data = SimulationData(
        domains=domain_list,
        nx_dom=nx_dom, ny_dom=ny_dom,
        nx_local=nx_local, ny_local=ny_local,
        Nx_global=Nx, Ny_global=Ny,
        vp=vp, vs=vs, dt=dt, rho=rho, λ=λ, μ=μ,
        T=T, n_steps=n, f0=f0, t0=t0,
        x_s_global=x_s_global, y_s_global=y_s_global,
        source_ix_global=source_ix, source_iy_global=source_iy,
        custom_colors=custom_colors,

        Ux_global_plot   = zeros(Nx, Ny),
        Ux_plot_buffer1  = zeros(N_local_x, N_local_y),
        Ux_plot_buffer2  = zeros(N_local_x, N_local_y),

        Ustar_workspace_real1 = zeros(N_local_x, N_local_y),
        Ustar_workspace_real2 = zeros(N_local_x, N_local_y),
        Ustar_workspace_real3 = zeros(N_local_x, N_local_y),
        Ustar_workspace_real4 = zeros(N_local_x, N_local_y),

        Sxx_workspace_real = zeros(N_local_x, N_local_y),
        Sxy_workspace_real = zeros(N_local_x, N_local_y),
        Syx_workspace_real = zeros(N_local_x, N_local_y),
        Syy_workspace_real = zeros(N_local_x, N_local_y),

        Uhat_workspace_hat1 = zeros(N_local_x, N_local_y),
        Uhat_workspace_hat2 = zeros(N_local_x, N_local_y),
        Uhat_workspace_hat3 = zeros(N_local_x, N_local_y),
        Uhat_workspace_hat4 = zeros(N_local_x, N_local_y),

        Sxx10_hat_workspace = zeros(N_local_x, N_local_y),
        Sxy01_hat_workspace = zeros(N_local_x, N_local_y),
        Syx10_hat_workspace = zeros(N_local_x, N_local_y),
        Syy01_hat_workspace = zeros(N_local_x, N_local_y)
    )

    anim        = Animation()
    frame_rate  = 20
    x_global_plot = LinRange(a, b, Nx)
    y_global_plot = LinRange(a, b, Ny)
    

    for i in 1:sim_data.n_steps
        current_t = i * sim_data.dt

        # --- Update source forcing ---
        src_amp = ricker_wavelet(current_t, sim_data.f0, sim_data.t0)
        for j in 1:ndomains
            dom = sim_data.domains[j]
            if (x_s_global >= dom.x_min && x_s_global <= dom.x_max &&
                y_s_global >= dom.y_min && y_s_global <= dom.y_max)
                dom.F_hat_x .= project_point_source(dom.x1basis, dom.y1basis,
                                                    dom.LX1, dom.LY1,
                                                    x_s_global, y_s_global, src_amp)
            else
                fill!(dom.F_hat_x, 0.0)
            end
            fill!(dom.F_hat_y, 0.0)
        end

        # ------------------------------------------------------------------ #
        # STEP A — compute displacement boundary traces and exchange          #
        # ------------------------------------------------------------------ #
        for j in 1:ndomains
            dom = sim_data.domains[j]

            # Left/right traces (row vectors: 1 × N_uy)
            dom.ux_out_minus .= dom.qx1minus' * dom.Ux
            dom.ux_out_plus  .= dom.qx1plus'  * dom.Ux
            dom.uy_out_minus .= dom.qx1minus' * dom.Uy
            dom.uy_out_plus  .= dom.qx1plus'  * dom.Uy

            # Bottom/top traces (column vectors: N_ux × 1)
            dom.ux_out_bottom .= dom.Ux * reshape(dom.qy1minus, :, 1)
            dom.ux_out_top    .= dom.Ux * reshape(dom.qy1plus,  :, 1)
            dom.uy_out_bottom .= dom.Uy * reshape(dom.qy1minus, :, 1)
            dom.uy_out_top    .= dom.Uy * reshape(dom.qy1plus,  :, 1)
        end

        # Exchange: each domain pushes its outgoing trace into its neighbor's incoming slot
        for j in 1:ndomains
            dom = sim_data.domains[j]
            (left, right, bottom, top) = get_neighbors(dom.ix, dom.iy,
                                                        sim_data.nx_dom, sim_data.ny_dom)
            if left   !== nothing
                sim_data.domains[left].ux_in_right .= dom.ux_out_minus
                sim_data.domains[left].uy_in_right .= dom.uy_out_minus
            end
            if right  !== nothing
                sim_data.domains[right].ux_in_left .= dom.ux_out_plus
                sim_data.domains[right].uy_in_left .= dom.uy_out_plus
            end
            # FIX 3: correct bottom/top exchange directions (was swapped in buggy version)
            if bottom !== nothing
                sim_data.domains[bottom].ux_in_top .= dom.ux_out_bottom   # bottom neighbor gets our bottom trace
                sim_data.domains[bottom].uy_in_top .= dom.uy_out_bottom
            end
            if top    !== nothing
                sim_data.domains[top].ux_in_bottom .= dom.ux_out_top      # top neighbor gets our top trace
                sim_data.domains[top].uy_in_bottom .= dom.uy_out_top
            end
        end

        # ------------------------------------------------------------------ #
        # STEP B — compute stress from displacements                         #
        # ------------------------------------------------------------------ #
        for j in 1:ndomains
            dom = sim_data.domains[j]

            Ustarx10 = sim_data.Ustar_workspace_real1
            Ustarx01 = sim_data.Ustar_workspace_real2
            Ustary10 = sim_data.Ustar_workspace_real3
            Ustary01 = sim_data.Ustar_workspace_real4

            Ustarx10 .= dom.Dx1 * dom.Ux * dom.Dy0' .+
                         dom.bx2minus * dom.ux_in_left  * dom.Dy2left'  .+
                         dom.bx2plus  * dom.ux_in_right * dom.Dy2right'
            Ustarx01 .= dom.Dx0 * dom.Ux * dom.Dy1' .+
                         dom.Dx2bottom * dom.ux_in_bottom * dom.by2minus' .+
                         dom.Dx2top    * dom.ux_in_top    * dom.by2plus'
            Ustary10 .= dom.Dx1 * dom.Uy * dom.Dy0' .+
                         dom.bx2minus * dom.uy_in_left  * dom.Dy2left'  .+
                         dom.bx2plus  * dom.uy_in_right * dom.Dy2right'
            Ustary01 .= dom.Dx0 * dom.Uy * dom.Dy1' .+
                         dom.Dx2bottom * dom.uy_in_bottom * dom.by2minus' .+
                         dom.Dx2top    * dom.uy_in_top    * dom.by2plus'

            Uhat_x10 = sim_data.Uhat_workspace_hat1
            Uhat_x01 = sim_data.Uhat_workspace_hat2
            Uhat_y10 = sim_data.Uhat_workspace_hat3
            Uhat_y01 = sim_data.Uhat_workspace_hat4

            Uhat_x10 .= to_hat(Ustarx10, dom.LX2, dom.LY2)
            Uhat_x01 .= to_hat(Ustarx01, dom.LX2, dom.LY2)
            Uhat_y10 .= to_hat(Ustary10, dom.LX2, dom.LY2)
            Uhat_y01 .= to_hat(Ustary01, dom.LX2, dom.LY2)

            σxx_hat = (sim_data.λ + 2*sim_data.μ) * Uhat_x10 .+ sim_data.λ * Uhat_y01
            σyy_hat =  sim_data.λ * Uhat_x10 .+ (sim_data.λ + 2*sim_data.μ) * Uhat_y01
            σxy_hat =  sim_data.μ * (Uhat_x01 .+ Uhat_y10)

            dom.Sxx .= from_hat(σxx_hat, dom.LX2, dom.LY2)
            dom.Sxy .= from_hat(σxy_hat, dom.LX2, dom.LY2)
            dom.Syx .= from_hat(σxy_hat, dom.LX2, dom.LY2)
            dom.Syy .= from_hat(σyy_hat, dom.LX2, dom.LY2)
        end

        # ------------------------------------------------------------------ #
        # STEP C — compute stress boundary traces and exchange               #
        # ------------------------------------------------------------------ #
        for j in 1:ndomains
            dom = sim_data.domains[j]

            dom.sxx_out_minus .= dom.qx2minus' * dom.Sxx
            dom.sxx_out_plus  .= dom.qx2plus'  * dom.Sxx
            dom.syx_out_minus .= dom.qx2minus' * dom.Syx
            dom.syx_out_plus  .= dom.qx2plus'  * dom.Syx

            dom.sxy_out_bottom .= dom.Sxy * reshape(dom.qy2minus, :, 1)
            dom.sxy_out_top    .= dom.Sxy * reshape(dom.qy2plus,  :, 1)
            dom.syy_out_bottom .= dom.Syy * reshape(dom.qy2minus, :, 1)
            dom.syy_out_top    .= dom.Syy * reshape(dom.qy2plus,  :, 1)
        end

        for j in 1:ndomains
            dom = sim_data.domains[j]
            (left, right, bottom, top) = get_neighbors(dom.ix, dom.iy,
                                                        sim_data.nx_dom, sim_data.ny_dom)
            if left   !== nothing
                sim_data.domains[left].sxx_in_right .= dom.sxx_out_minus
                sim_data.domains[left].syx_in_right .= dom.syx_out_minus
            end
            if right  !== nothing
                sim_data.domains[right].sxx_in_left .= dom.sxx_out_plus
                sim_data.domains[right].syx_in_left .= dom.syx_out_plus
            end
            # FIX 4: same corrected direction as displacement exchange
            if bottom !== nothing
                sim_data.domains[bottom].sxy_in_top .= dom.sxy_out_bottom
                sim_data.domains[bottom].syy_in_top .= dom.syy_out_bottom
            end
            if top    !== nothing
                sim_data.domains[top].sxy_in_bottom .= dom.sxy_out_top
                sim_data.domains[top].syy_in_bottom .= dom.syy_out_top
            end
        end

        # ------------------------------------------------------------------ #
        # STEP D — time integration (leapfrog)                               #
        # ------------------------------------------------------------------ #
        for j in 1:ndomains
            dom = sim_data.domains[j]

            Sxx10_star = sim_data.Sxx10_hat_workspace
            Sxy01_star = sim_data.Sxy01_hat_workspace
            Syx10_star = sim_data.Syx10_hat_workspace
            Syy01_star = sim_data.Syy01_hat_workspace

            Sxx10_star .= -(dom.Dx1' * dom.Sxx * dom.Dy0) .+
                            dom.bx1minus * dom.sxx_in_left  * dom.Dy1left'  .+
                            dom.bx1plus  * dom.sxx_in_right * dom.Dy1right'
            Sxy01_star .= -(dom.Dx0' * dom.Sxy * dom.Dy1) .+
                            dom.Dx1bottom * dom.sxy_in_bottom * dom.by1minus' .+
                            dom.Dx1top    * dom.sxy_in_top    * dom.by1plus'
            Syx10_star .= -(dom.Dx1' * dom.Syx * dom.Dy0) .+
                            dom.bx1minus * dom.syx_in_left  * dom.Dy1left'  .+
                            dom.bx1plus  * dom.syx_in_right * dom.Dy1right'
            Syy01_star .= -(dom.Dx0' * dom.Syy * dom.Dy1) .+
                            dom.Dx1bottom * dom.syy_in_bottom * dom.by1minus' .+
                            dom.Dx1top    * dom.syy_in_top    * dom.by1plus'

            Sxx10_hat = to_hat(Sxx10_star, dom.LX1, dom.LY1)
            Sxy01_hat = to_hat(Sxy01_star, dom.LX1, dom.LY1)
            Syx10_hat = to_hat(Syx10_star, dom.LX1, dom.LY1)
            Syy01_hat = to_hat(Syy01_star, dom.LX1, dom.LY1)

            # Save current hat fields before overwriting
            sim_data.Ux_plot_buffer1 .= dom.Uxhat
            sim_data.Ux_plot_buffer2 .= dom.Uyhat

            # Leapfrog update
            dom.Uxhat .= 2 .* sim_data.Ux_plot_buffer1 .- dom.Uxhat_old .+
                          (sim_data.dt^2 / sim_data.rho) .* (Sxx10_hat .+ Sxy01_hat .+ dom.F_hat_x)
            dom.Uyhat .= 2 .* sim_data.Ux_plot_buffer2 .- dom.Uyhat_old .+
                          (sim_data.dt^2 / sim_data.rho) .* (Syx10_hat .+ Syy01_hat .+ dom.F_hat_y)

            dom.Uxhat_old .= sim_data.Ux_plot_buffer1
            dom.Uyhat_old .= sim_data.Ux_plot_buffer2

            dom.Ux .= from_hat(dom.Uxhat, dom.LX1, dom.LY1)
            dom.Uy .= from_hat(dom.Uyhat, dom.LX1, dom.LY1)
        end

        # ------------------------------------------------------------------ #
        # Plotting                                                            #
        # ------------------------------------------------------------------ #
        if i % frame_rate == 0
            Ux_total = sim_data.Ux_global_plot
            fill!(Ux_total, 0.0)

            for j in 1:ndomains
                dom = sim_data.domains[j]
                x_local_pts = LinRange(dom.x_min, dom.x_max, nx_local)
                y_local_pts = LinRange(dom.y_min, dom.y_max, ny_local)

                B_x_vals = zeros(nx_local, dom.N_ux)
                B_y_vals = zeros(ny_local, dom.N_uy)
                for l in 1:dom.N_ux, p in 1:nx_local
                    B_x_vals[p, l] = evaluate(dom.x1basis, l, x_local_pts[p])
                end
                for l in 1:dom.N_uy, p in 1:ny_local
                    B_y_vals[p, l] = evaluate(dom.y1basis, l, y_local_pts[p])
                end

                Ux_grid  = B_x_vals * dom.Ux * B_y_vals'
                ix_start = (dom.ix - 1) * (nx_local - 1) + 1
                ix_end   = ix_start + nx_local - 1
                iy_start = (dom.iy - 1) * (ny_local - 1) + 1
                iy_end   = iy_start + ny_local - 1
                Ux_total[ix_start:ix_end, iy_start:iy_end] .= Ux_grid
            end

            max_abs_val = 5e-13
            p = heatmap(x_global_plot, y_global_plot, Ux_total',
                        aspect_ratio=:equal, c=sim_data.custom_colors,
                        clim=(-max_abs_val, max_abs_val),
                        title="Horizontal Displacement (Ux) | t = $(round(current_t*1e6, digits=2)) μs",
                        xlabel="x (m)", ylabel="y (m)")
            scatter!(p, [x_s_global], [y_s_global],
                     marker=:diamond, markersize=5, markercolor=:red,
                     label="source", legend=:topleft)

            println("Frame $(i÷frame_rate)/$(n÷frame_rate) at t=$(round(current_t*1e6, digits=2)) μs")
            frame(anim, p)
        end
    end

    gif(anim, "wave_simulation_DFDM_2D.gif", fps=15)
    println("Simulation complete. Saved to wave_simulation_DFDM_2D.gif")
end

run_simulation()
#display(@benchmark run_simulation())
