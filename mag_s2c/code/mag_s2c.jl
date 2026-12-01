# ======================================================================================================================
# MAG-S2c. Real pairs W_C and W_D with many nuclei and the electron dipole. Protocol v0.3.
#
#   julia --project=. -t 4 mag_s2c.jl check  OUT     invariants I0-I5 (a few minutes)
#   julia --project=. -t 4 mag_s2c.jl pilot  OUT     time of one trajectory at P9 and P11, alone and on all threads
#   julia --project=. -t 4 mag_s2c.jl run    OUT     the ladder P0 ... P11; rerun the same command to continue
#   julia --project=. -t 4 mag_s2c.jl status OUT     what is done
#
# One-time setup in this folder:   julia --project=. setup.jl
#
# Physics (conventions of RadicalPy as used by MAG-S2b and MAG-S3c, checked by I1):
#   H = |gamma_e| sum_k S.A_k.I_k + |gamma_e| S_A.D.S_B + B0 n.(-gamma_e (S_A + S_B) - sum_k gamma_k I_k)
#   d rho/dt = -i[H, rho] - k_R/2 {P_S, rho} - k_F rho,   rho(0) = P_S / Z
#   forward (signal) yield Phi_F = k_F int Tr rho dt,  recombination yield Phi_R = k_R int Tr P_S rho dt.
# Without relaxation every pure state stays pure: psi(t) = exp(-i H' t) psi(0), H' = H - i k_R/2 P_S, times exp(-k_F t/2).
# The trace over the Z nuclear states is estimated with random states on the whole nuclear space (complex Gaussian,
# normalised), the same states for every direction and every cell of a rung (common random numbers).
# Small rungs (P0, P3) are computed exactly by the dense Sylvester solve.
#
# Layout: a state is a matrix M of size dB x dA (rows: radical B = tryptophan, columns: radical A = flavin; in each
# radical the electron is the slowest index), so that (H_A (x) 1) psi = M H_A^T, (1 (x) H_B) psi = H_B M, and every
# electron-only operator (dipole, P_S) is a 4 x 4 matrix acting on the four electron blocks of M.
#
# Time steps: Chebyshev expansion of exp(-i H' s) over steps of length dt = 40 / a (a the half width of the spectrum),
# the yields integrated inside each step with Q Gauss-Legendre points; the population left at 16 lifetimes 1/k_F is
# split between the channels by the singlet fraction at that time.
# ======================================================================================================================

using LinearAlgebra, SparseArrays, Printf, Dates, SHA
using JSON, SpecialFunctions

BLAS.set_num_threads(1)

const HERE = @__DIR__
const INPUTS = joinpath(HERE, "mag_s2c_inputs.json")
const INPUTS_SHA256 = "d6c8a06bd6a4a9bb7935c7fc9a4b05fd541dd04c43694aed88c8d16214d0c9a6"
const A_DELTA = 40.0            # a * dt of one Chebyshev step
const T_LIFETIMES = 16.0        # integration up to 16 / k_F; the rest is assigned by the singlet fraction
const M_START = 2               # random states per direction, doubled by rule I3 up to M_MAX
const M_MAX = 8

# ---------------------------------------------------------------------------------------------------------------------
# Inputs
# ---------------------------------------------------------------------------------------------------------------------
file_sha(path) = bytes2hex(open(sha256, path))
mat3(x) = [Float64(x[i][j]) for i in 1:3, j in 1:3]

function load_inputs()
    got = file_sha(INPUTS)
    got == INPUTS_SHA256 || error("mag_s2c_inputs.json differs from the frozen file: $got")
    return JSON.parsefile(INPUTS)
end

# ---------------------------------------------------------------------------------------------------------------------
# Spin systems
# ---------------------------------------------------------------------------------------------------------------------
function spin_matrices(mult::Int)
    s = (mult - 1) / 2
    m = [s - j for j in 0:mult-1]
    Sp = zeros(ComplexF64, mult, mult)
    for j in 1:mult-1
        Sp[j, j+1] = sqrt(s * (s + 1) - m[j+1] * (m[j+1] + 1))
    end
    Sm = Matrix(Sp')
    return ((Sp + Sm) / 2, (Sp - Sm) / (2im), Matrix{ComplexF64}(Diagonal(m)))
end

function kron_embed(mults, ops)
    f = [haskey(ops, q) ? sparse(ops[q]) : sparse(ComplexF64(1) * I, mults[q], mults[q]) for q in eachindex(mults)]
    return reduce(kron, f)
end

struct Radical
    d::Int                                  # dimension: 2 x nuclear states
    nn::Int                                 # nuclear states
    Hhf::SparseMatrixCSC{ComplexF64,Int}
    Z::Vector{SparseMatrixCSC{ComplexF64,Int}}
end

function build_radical(nuclei, gamma_e)
    mults = vcat(2, [Int(x["mult"]) for x in nuclei])
    d = prod(mults)
    s2 = spin_matrices(2)
    Z = [(-gamma_e) * kron_embed(mults, Dict(1 => s2[a])) for a in 1:3]
    Hhf = spzeros(ComplexF64, d, d)
    for (j, x) in enumerate(nuclei)
        sn = spin_matrices(Int(x["mult"]))
        A = mat3(x["A"])
        for a in 1:3
            Z[a] = Z[a] + (-Float64(x["gamma"])) * kron_embed(mults, Dict(j + 1 => sn[a]))
            for b in 1:3
                A[a, b] == 0 && continue
                Hhf = Hhf + (abs(gamma_e) * A[a, b]) * kron_embed(mults, Dict(1 => s2[a], j + 1 => sn[b]))
            end
        end
    end
    return Radical(d, div(d, 2), dropzeros(Hhf), [dropzeros(z) for z in Z])
end

radical_H(r::Radical, n, B0) = r.Hhf + B0 * (n[1] * r.Z[1] + n[2] * r.Z[2] + n[3] * r.Z[3])

function electron_ops(D, gamma_e)
    s2 = spin_matrices(2)
    ED = zeros(ComplexF64, 4, 4)
    if D !== nothing
        for a in 1:3, b in 1:3
            ED .+= abs(gamma_e) * D[a, b] * kron(s2[a], s2[b])
        end
    end
    PS = 0.25 * Matrix{ComplexF64}(I, 4, 4) - sum(kron(s2[a], s2[a]) for a in 1:3)
    return ED, PS
end

struct Pair
    A::Radical
    B::Radical
    ED::Matrix{ComplexF64}
    PS::Matrix{ComplexF64}
    B0::Float64
end

"""Pair of a rung: nitrogens and the first n_prot protons of the variant; D included unless with_d is false."""
function make_pair(inp, pairname, n_prot; with_d = true, variant = "main")
    P = inp["pairs"][pairname]
    nuc = vcat(P["nitrogens"], P["protons"][variant][1:n_prot])
    return pair_from(inp, nuc, with_d ? mat3(P["D_mT"]) : nothing)
end

function pair_from(inp, nuc, D)
    ge = Float64(inp["gamma_e"])
    A = build_radical([x for x in nuc if x["radical"] == "A"], ge)
    B = build_radical([x for x in nuc if x["radical"] == "B"], ge)
    ED, PS = electron_ops(D, ge)
    return Pair(A, B, ED, PS, Float64(inp["B0_mT"]))
end

# electron-only 4 x 4 operator O on M (dB x dA): out += O applied to M
function electron_apply!(out, O, M, hB, hA)
    @inbounds for a in 0:1, b in 0:1
        ro = b*hB+1:(b+1)*hB
        co = a*hA+1:(a+1)*hA
        for a2 in 0:1, b2 in 0:1
            c = O[2a+b+1, 2a2+b2+1]
            c == 0 && continue
            ri = b2*hB+1:(b2+1)*hB
            ci = a2*hA+1:(a2+1)*hA
            @views out[ro, co] .+= c .* M[ri, ci]
        end
    end
    return out
end

function expect_electron(O, M, hB, hA)
    s = zero(ComplexF64)
    @inbounds for a in 0:1, b in 0:1, a2 in 0:1, b2 in 0:1
        c = O[2a+b+1, 2a2+b2+1]
        c == 0 && continue
        @views s += c * dot(M[b*hB+1:(b+1)*hB, a*hA+1:(a+1)*hA], M[b2*hB+1:(b2+1)*hB, a2*hA+1:(a2+1)*hA])
    end
    return real(s)
end

# ---------------------------------------------------------------------------------------------------------------------
# Exact dense solver (P0, P3 and the checks)
# ---------------------------------------------------------------------------------------------------------------------
function full_electron(p::Pair, O)
    nA, nB = p.A.nn, p.B.nn
    out = zeros(ComplexF64, p.A.d * p.B.d, p.A.d * p.B.d)
    for i in 1:4, j in 1:4
        O[i, j] == 0 && continue
        a, b, a2, b2 = div(i - 1, 2), (i - 1) % 2, div(j - 1, 2), (j - 1) % 2
        EA = zeros(2, 2); EA[a+1, a2+1] = 1
        EB = zeros(2, 2); EB[b+1, b2+1] = 1
        out .+= O[i, j] .* kron(kron(EA, Matrix(1.0I, nA, nA)), kron(EB, Matrix(1.0I, nB, nB)))
    end
    return out
end

function exact_yields(p::Pair, n, kf, kr)
    H = kron(Matrix(radical_H(p.A, n, p.B0)), Matrix(1.0I, p.B.d, p.B.d)) +
        kron(Matrix(1.0I, p.A.d, p.A.d), Matrix(radical_H(p.B, n, p.B0))) + full_electron(p, p.ED)
    P = full_electron(p, p.PS)
    A = im * H + 0.5kr * P + 0.5kf * I
    rho0 = P / real(tr(P))
    X = sylvester(A, Matrix(A'), -rho0)
    return kf * real(tr(X)), kr * real(tr(P * X))
end

# ---------------------------------------------------------------------------------------------------------------------
# Wavefunction propagator
# ---------------------------------------------------------------------------------------------------------------------
struct Work
    T::Array{ComplexF64,3}                  # Chebyshev vectors, dB x dA x (Kmax + 1)
    Psi::Matrix{ComplexF64}                 # states at the Gauss points, N x Qmax
    M::Matrix{ComplexF64}
end
Work(p::Pair, Kmax, Qmax) = Work(zeros(ComplexF64, p.B.d, p.A.d, Kmax + 1), zeros(ComplexF64, p.B.d * p.A.d, Qmax),
                                 zeros(ComplexF64, p.B.d, p.A.d))

# Chebyshev order: the non-Hermitian part k_R/2 P_S puts the spectrum of H' into a thin ellipse around [-1, 1] after
# scaling, where |T_k| grows like rho^k with rho = 1 + sqrt(2 eps) + eps, eps = (k_R / 2) / a.
function kmax_for(adelta, eps)
    rho = 1 + sqrt(2eps) + eps
    k = ceil(Int, adelta)
    while abs(besselj(k, adelta)) * rho^k > 1e-15 || abs(besselj(k + 1, adelta)) * rho^(k + 1) > 1e-15
        k += 1
    end
    return k + 2
end
const EPS_WORK = 0.05           # workspaces are sized for eps up to 0.05 (all cells have eps < 0.02)
qpoints(adelta) = ceil(Int, 0.6 * adelta) + 12

function gauss_legendre(Q)
    # Golub-Welsch
    beta = [k / sqrt(4k^2 - 1) for k in 1:Q-1]
    F = eigen(SymTridiagonal(zeros(Q), beta))
    return F.values, 2 .* F.vectors[1, :] .^ 2
end

"""Yields (Phi_F, Phi_R) of the pure initial state M0 at field direction n; also the step data."""
function propagate(p::Pair, M0, n, kf, kr, W::Work; adelta = A_DELTA)
    HA = radical_H(p.A, n, p.B0)
    HB = radical_H(p.B, n, p.B0)
    eA = eigvals(Hermitian(Matrix(HA)))
    eB = eigvals(Hermitian(Matrix(HB)))
    eE = eigvals(Hermitian(p.ED))
    lo, hi = eA[1] + eB[1] + eE[1], eA[end] + eB[end] + eE[end]
    a = 0.5 * (hi - lo) * 1.001 + 1.0
    b = 0.5 * (hi + lo)
    HAt = sparse(transpose(HA)) / a
    HBs = HB / a
    Oc = (p.ED - 0.5im * kr * p.PS - b * I) / a
    dt = adelta / a
    K = kmax_for(adelta, 0.5kr / a)
    Q = qpoints(adelta)
    size(W.T, 3) >= K + 1 && size(W.Psi, 2) >= Q || error("workspace too small")
    x, w = gauss_legendre(Q)
    sq = 0.5dt .* (x .+ 1)
    wq = 0.5dt .* w
    Cq = zeros(ComplexF64, K + 1, Q)
    Cend = zeros(ComplexF64, K + 1)
    for k in 0:K
        pref = (k == 0 ? 1.0 : 2.0) * (-im)^k
        for q in 1:Q
            Cq[k+1, q] = pref * besselj(k, a * sq[q]) * cis(-b * sq[q])
        end
        Cend[k+1] = pref * besselj(k, a * dt) * cis(-b * dt)
    end
    nsteps = ceil(Int, T_LIFETIMES / kf / dt)
    dB, dA = p.B.d, p.A.d
    hB, hA = p.B.nn, p.A.nn
    N = dB * dA
    T = W.T
    Tflat = reshape(T, N, size(T, 3))
    Psi = view(W.Psi, :, 1:Q)
    M = W.M
    M .= M0
    phiF = 0.0
    phiR = 0.0
    t0 = 0.0
    for _ in 1:nsteps
        @views T[:, :, 1] .= M
        for k in 1:K
            Tk = view(T, :, :, k)
            out = view(T, :, :, k + 1)
            mul!(out, HBs, Tk)                       # H_B M
            mul!(out, Tk, HAt, 1.0, 1.0)             # + M H_A^T
            electron_apply!(out, Oc, Tk, hB, hA)     # + electron part, all over a, shifted by b
            if k > 1
                @views out .= 2 .* out .- T[:, :, k-1]
            end
        end
        mul!(Psi, view(Tflat, :, 1:K+1), Cq)
        for q in 1:Q
            v = reshape(view(Psi, :, q), dB, dA)
            wt = wq[q] * exp(-kf * (t0 + sq[q]))
            phiF += kf * wt * real(dot(v, v))
            phiR += kr * wt * expect_electron(p.PS, v, hB, hA)
        end
        mul!(vec(M), view(Tflat, :, 1:K+1), Cend)
        t0 += dt
    end
    nrm = real(dot(M, M))
    rem = exp(-kf * t0) * nrm
    s = expect_electron(p.PS, M, hB, hA) / max(nrm, 1e-300)
    phiF += rem * kf / (kf + kr * s)
    phiR += rem * kr * s / (kf + kr * s)
    return phiF, phiR, (a = a, K = K, Q = Q, nsteps = nsteps)
end

# ---------------------------------------------------------------------------------------------------------------------
# Initial states
# ---------------------------------------------------------------------------------------------------------------------
mutable struct SplitMix
    s::UInt64
end
function next!(r::SplitMix)
    r.s += 0x9E3779B97F4A7C15
    z = r.s
    z = (z ⊻ (z >> 30)) * 0xBF58476D1CE4E5B9
    z = (z ⊻ (z >> 27)) * 0x94D049BB133111EB
    return z ⊻ (z >> 31)
end
uniform!(r::SplitMix) = (next!(r) >> 11) * 2.0^-53
function gauss!(r::SplitMix)
    u1 = 1.0 - uniform!(r)
    u2 = uniform!(r)
    return sqrt(-2log(u1)) * cospi(2u2)
end

const RUNG_INDEX = Dict("P0" => 0, "P3" => 3, "P6" => 6, "P9" => 9, "P11" => 11)
"""Random state of sample m (1-based) for a rung: singlet electrons times a complex Gaussian nuclear state."""
function random_state(p::Pair, rung::String, m::Int)
    r = SplitMix(UInt64(0x4D41475332630000) + UInt64(1000 * RUNG_INDEX[rung] + m))
    C = [complex(gauss!(r), gauss!(r)) for _ in 1:p.B.nn, _ in 1:p.A.nn]
    C ./= norm(C)
    return singlet_with(p, C)
end
function basis_state(p::Pair, jB::Int, jA::Int)
    C = zeros(ComplexF64, p.B.nn, p.A.nn)
    C[jB, jA] = 1
    return singlet_with(p, C)
end
function singlet_with(p::Pair, C)
    hB, hA = p.B.nn, p.A.nn
    M = zeros(ComplexF64, p.B.d, p.A.d)
    M[hB+1:2hB, 1:hA] .= C ./ sqrt(2)          # A up, B down
    M[1:hB, hA+1:2hA] .= -C ./ sqrt(2)         # A down, B up
    return M
end

# ---------------------------------------------------------------------------------------------------------------------
# Plan of the run
# ---------------------------------------------------------------------------------------------------------------------
struct Job
    rung::String
    cell::String
    dvar::String          # "D" or "noD"
    variant::String       # "main", "alt_trp", "alt_fad"
    grid::String          # "main" or "check"
    exact::Bool
end
jobname(j::Job) = join((j.rung, j.cell, j.dvar, j.variant, j.grid), "_")

function plan()
    cells = ("C-cry4a", "C-own", "D-cry4a")
    J = Job[]
    for r in ("P0", "P3"), c in cells, dv in ("D", "noD"), g in ("main", "check")
        push!(J, Job(r, c, dv, "main", g, true))
    end
    for c in cells
        push!(J, Job("P3", c, "D", "alt_trp", "main", true))
    end
    for r in ("P6", "P9", "P11"), c in cells                 # hypotheses H1-H3
        push!(J, Job(r, c, "D", "main", "main", false))
    end
    for r in ("P6", "P9", "P11"), c in ("C-cry4a", "D-cry4a")   # E2, without the dipole
        push!(J, Job(r, c, "noD", "main", "main", false))
    end
    push!(J, Job("P9", "C-cry4a", "D", "alt_fad", "main", false))   # E5
    return J
end

pair_of(inp, cell) = inp["cells"][cell]["pair"]
rates_of(inp, cell) = (Float64(inp["cells"][cell]["k_F"]), Float64(inp["cells"][cell]["k_R"]))
dirs_of(inp, g) = [Float64.(d) for d in inp["grids"][g]["dirs"]]
job_pair(inp, j::Job) = make_pair(inp, pair_of(inp, j.cell), RUNG_INDEX[j.rung]; with_d = j.dvar == "D", variant = j.variant)

csvpath(out, j::Job) = joinpath(out, jobname(j) * ".csv")

function done_rows(path)
    rows = Dict{Tuple{Int,Int},Tuple{Float64,Float64}}()
    isfile(path) || return rows
    for line in eachline(path)
        (startswith(line, "#") || startswith(line, "dir")) && continue
        f = split(line, ",")
        length(f) >= 4 || continue
        rows[(parse(Int, f[1]), parse(Int, f[2]))] = (parse(Float64, f[3]), parse(Float64, f[4]))
    end
    return rows
end

function open_csv(path, header_lines)
    new = !isfile(path)
    io = open(path, "a")
    if new
        for h in header_lines
            println(io, "# ", h)
        end
        println(io, "dir,sample,phiF,phiR,seconds,a,K,Q,nsteps")
    end
    return io
end

function header(inp, j::Job)
    return ["MAG-S2c " * jobname(j), "inputs sha256 " * INPUTS_SHA256, "code sha256 " * file_sha(@__FILE__),
            "julia $(VERSION), threads $(Threads.nthreads()), cpu $(Sys.cpu_info()[1].model), BLAS $(BLAS.get_config())",
            "started $(now(UTC)) UTC"]
end

# ---------------------------------------------------------------------------------------------------------------------
# Progress on screen: a bar, the share done, the time left for the job and for the whole plan
# ---------------------------------------------------------------------------------------------------------------------
const DIM = Dict("P0" => 108, "P3" => 864, "P6" => 6912, "P9" => 55296, "P11" => 221184)
const WALL = Dict{String,Float64}()          # measured wall seconds per trajectory with all threads, by rung
const PLAN_REST = Ref{Function}(() -> NaN)   # estimated seconds of the jobs after the current one, recomputed on call
const PLAN_POS = Ref((0, 0))                 # (current job, number of jobs)

function hms(s)
    isfinite(s) || return "?"
    s = round(Int, max(s, 0))
    s < 3600 && return @sprintf("%dm%02ds", div(s, 60), rem(s, 60))
    return @sprintf("%dh%02dm", div(s, 3600), div(rem(s, 3600), 60))
end
bar(frac; width = 30) = (k = clamp(round(Int, frac * width), 0, width); "[" * repeat("#", k) * repeat(".", width - k) * "]")
finish_at(sec) = isfinite(sec) ? Dates.format(now() + Second(round(Int, max(sec, 0))), "dd.mm HH:MM") : "?"

"""Wall seconds per trajectory at a rung: measured if possible, else scaled by dimension from the nearest measured rung."""
function wall_estimate(rung)
    haskey(WALL, rung) && return WALL[rung]
    isempty(WALL) && return NaN
    r0 = argmin(r -> abs(log(DIM[r] / DIM[rung])), collect(keys(WALL)))
    return WALL[r0] * DIM[rung] / DIM[r0]
end

expected_tasks(inp, j::Job) = length(inp["grids"][j.grid]["dirs"]) * (j.exact ? 1 : M_START)
remaining_tasks(inp, out, j::Job) = max(expected_tasks(inp, j) - length(done_rows(csvpath(out, j))), 0)

function plan_seconds(inp, out, jobs)
    total = 0.0
    for j in jobs
        n = remaining_tasks(inp, out, j)
        n == 0 && continue
        w = wall_estimate(j.rung)
        isfinite(w) || return NaN
        total += n * w
    end
    return total
end

function progress_line(j::Job, done_job, total_job, t_session, done_session)
    w = t_session / max(done_session, 1)
    WALL[j.rung] = w
    left_job = (total_job - done_job) * w
    left_all = left_job + PLAN_REST[]()
    k, nj = PLAN_POS[]
    @printf("%s %5.1f%%  job %d/%d %s  %d/%d  this job: ~%s left (%s)  whole plan: ~%s left (%s)\n",
            bar(done_job / total_job), 100 * done_job / total_job, k, nj, jobname(j), done_job, total_job,
            hms(left_job), finish_at(left_job), hms(left_all), finish_at(left_all))
end

# exact rungs: every direction of the grid by the Sylvester solve, sample index 0
function run_exact(inp, out, j::Job)
    path = csvpath(out, j)
    done = done_rows(path)
    p = job_pair(inp, j)
    kf, kr = rates_of(inp, j.cell)
    dirs = dirs_of(inp, j.grid)
    todo = [i for i in eachindex(dirs) if !haskey(done, (i, 0))]
    isempty(todo) && return
    io = open_csv(path, header(inp, j))
    lk = ReentrantLock()
    total_job = length(dirs)
    done0 = total_job - length(todo)
    nsess = Ref(0)
    t0 = time()
    Threads.@threads :dynamic for i in todo
        t = @elapsed (f, r) = exact_yields(p, dirs[i], kf, kr)
        lock(lk) do
            @printf(io, "%d,0,%.17g,%.17g,%.3f,0,0,0,0\n", i, f, r, t)
            flush(io)
            nsess[] += 1
            (nsess[] % 8 == 0 || nsess[] == length(todo)) &&
                progress_line(j, done0 + nsess[], total_job, time() - t0, nsess[])
        end
    end
    close(io)
end

# stochastic rungs: directions x samples m_lo..m_hi in a pool of workers, one workspace per worker
function run_sampled(inp, out, j::Job, m_lo, m_hi)
    path = csvpath(out, j)
    done = done_rows(path)
    p = job_pair(inp, j)
    kf, kr = rates_of(inp, j.cell)
    dirs = dirs_of(inp, j.grid)
    tasks = [(i, m) for m in m_lo:m_hi for i in eachindex(dirs) if !haskey(done, (i, m))]
    isempty(tasks) && return
    states = Dict(m => random_state(p, j.rung, m) for m in m_lo:m_hi)
    io = open_csv(path, header(inp, j))
    lk = ReentrantLock()
    ch = Channel{Tuple{Int,Int}}(length(tasks))
    foreach(t -> put!(ch, t), tasks)
    close(ch)
    K, Q = kmax_for(A_DELTA, EPS_WORK), qpoints(A_DELTA)
    total_job = length(dirs) * (m_hi - m_lo + 1)
    done0 = total_job - length(tasks)
    nsess = Ref(0)
    t0 = time()
    @printf("   %s: %d trajectories to go, dimension %d, %d threads; the first estimate comes after the first trajectories\n",
            jobname(j), length(tasks), p.A.d * p.B.d, Threads.nthreads())
    @sync for _ in 1:Threads.nthreads()
        Threads.@spawn begin
            W = Work(p, K, Q)
            for (i, m) in ch
                t = @elapsed (f, r, info) = propagate(p, states[m], dirs[i], kf, kr, W)
                lock(lk) do
                    @printf(io, "%d,%d,%.17g,%.17g,%.1f,%.6g,%d,%d,%d\n", i, m, f, r, t, info.a, info.K, info.Q, info.nsteps)
                    flush(io)
                    nsess[] += 1
                    progress_line(j, done0 + nsess[], total_job, time() - t0, nsess[])
                    abs(f + r - 1) > 1e-8 && @printf("   warning: dir %d sample %d, Phi_F + Phi_R - 1 = %.1e\n", i, m, f + r - 1)
                end
            end
        end
    end
    close(io)
end

# rule I3: pattern noise against the range, from the samples written so far
function pattern_noise(inp, path, grid)
    rows = done_rows(path)
    ms = sort(unique(k[2] for k in keys(rows)))
    nd = length(inp["grids"][grid]["dirs"])
    V = fill(NaN, length(ms), nd)
    for ((i, m), (f, _)) in rows
        V[findfirst(==(m), ms), i] = f
    end
    any(isnan, V) && return (NaN, NaN, length(ms))
    w = repeat(Float64.(inp["grids"][grid]["weights"]), inner = inp["grids"][grid]["n_phi"])
    pats = V .- (V * w) ./ sum(w)                       # each sample's map minus its weighted mean
    meanpat = vec(sum(pats, dims = 1)) ./ length(ms)
    se = sqrt(sum(w .* vec(sum((pats .- meanpat') .^ 2, dims = 1)) ./ (length(ms) - 1) ./ length(ms)) / sum(w))
    return se, maximum(meanpat) - minimum(meanpat), length(ms)
end

function run_job(inp, out, j::Job)
    if j.exact
        run_exact(inp, out, j)
        return
    end
    m_hi = M_START
    while true
        run_sampled(inp, out, j, 1, m_hi)
        se, rng, nm = pattern_noise(inp, csvpath(out, j), j.grid)
        ok = se <= rng / 10
        @printf("%s: M = %d, pattern SE %.3e, range %.3e, rule I3 %s\n", jobname(j), nm, se, rng, ok ? "met" : "not met")
        open(joinpath(out, "rule_I3.log"), "a") do io
            @printf(io, "%s %s M=%d SE=%.6e range=%.6e %s\n", now(UTC), jobname(j), nm, se, rng, ok ? "met" : "not met")
        end
        (ok || m_hi >= M_MAX) && break
        m_hi *= 2
    end
end

# ---------------------------------------------------------------------------------------------------------------------
# Checks
# ---------------------------------------------------------------------------------------------------------------------
function report(io, name, ok, msg)
    s = @sprintf("%-6s %s  %s", name, ok ? "ok  " : "FAIL", msg)
    println(s)
    println(io, s)
    return ok
end

function exact_trace_propagator(p, n, kf, kr, W)
    sF = 0.0
    sR = 0.0
    for jA in 1:p.A.nn, jB in 1:p.B.nn
        f, r, _ = propagate(p, basis_state(p, jB, jA), n, kf, kr, W)
        sF += f
        sR += r
    end
    return sF / (p.A.nn * p.B.nn), sR / (p.A.nn * p.B.nn)
end

function checks(out)
    mkpath(out)
    io = open(joinpath(out, "checks.log"), "w")
    println(io, "MAG-S2c checks, $(now(UTC)) UTC, julia $(VERSION), threads $(Threads.nthreads()), $(Sys.cpu_info()[1].model)")
    allok = true
    inp = try
        load_inputs()
    catch e
        report(io, "I0", false, sprint(showerror, e))
        close(io)
        return false
    end
    allok &= report(io, "I0", true, "inputs sha256 " * INPUTS_SHA256 * ", code sha256 " * file_sha(@__FILE__))
    K, Q = kmax_for(A_DELTA, EPS_WORK), qpoints(A_DELTA)
    c = inp["checks"]
    # I1: P0 against MAG-S3c, by the dense solve and by the propagator over all 27 nuclear basis states
    worst_d = 0.0
    worst_p = 0.0
    for t in ("W_C", "W_D"), tag in ("", "_noD")
        ref = c["I1"][t*tag]
        p = make_pair(inp, t, 0; with_d = tag == "")
        W = Work(p, K, Q)
        for (n, y) in zip(ref["dirs"], ref["forward"])
            n = Float64.(n)
            worst_d = max(worst_d, abs(exact_yields(p, n, 5e6, 3.4e5)[1] - y))
        end
        n = Float64.(ref["dirs"][1])
        worst_p = max(worst_p, abs(exact_trace_propagator(p, n, 5e6, 3.4e5, W)[1] - ref["forward"][1]))
    end
    allok &= report(io, "I1", worst_d <= 1e-9 && worst_p <= 1e-9,
                    @sprintf("P0 vs MAG-S3c: dense %.2e, propagator %.2e (limit 1e-9)", worst_d, worst_p))
    # I2: P3 against the Python reference
    worst_d = 0.0
    for (cell, ref) in c["I2"]
        p = make_pair(inp, pair_of(inp, cell), 3)
        kf, kr = rates_of(inp, cell)
        for (n, y) in zip(ref["dirs"], ref["forward"])
            worst_d = max(worst_d, abs(exact_yields(p, Float64.(n), kf, kr)[1] - y))
        end
    end
    p3 = make_pair(inp, "W_C", 3)
    W3 = Work(p3, K, Q)
    n0 = Float64.(c["I2"]["C-own"]["dirs"][1])
    fprop = exact_trace_propagator(p3, n0, 5e6, 1.2e7, W3)[1]
    worst_p = abs(fprop - c["I2"]["C-own"]["forward"][1])
    allok &= report(io, "I2", worst_d <= 1e-9 && worst_p <= 1e-9,
                    @sprintf("P3 vs Python reference: dense %.2e, propagator (C-own, 216 states) %.2e", worst_d, worst_p))
    # I3a: random states are unbiased: P3, 8 states, C-cry4a, three directions
    ref = c["I2"]["C-cry4a"]
    zs = Float64[]
    for (n, y) in zip(ref["dirs"], ref["forward"])
        v = [propagate(p3, random_state(p3, "P3", m), Float64.(n), 5e6, 3.4e5, W3)[1] for m in 1:8]
        se = std8(v)
        push!(zs, abs(sum(v) / 8 - y) / se)
    end
    allok &= report(io, "I3a", maximum(zs) <= 4, "P3, 8 random states: |mean - exact| / SE = " * join([@sprintf("%.2f", z) for z in zs], ", "))
    # I4: step size and sum rule, P6 C-cry4a, one direction
    p6 = make_pair(inp, "W_C", 6)
    K2 = kmax_for(20.0, EPS_WORK)
    W6 = Work(p6, max(K, K2), max(Q, qpoints(20.0)))
    psi = random_state(p6, "P6", 1)
    n = Float64.(inp["grids"]["main"]["dirs"][1])
    f40, r40, i40 = propagate(p6, psi, n, 5e6, 3.4e5, W6)
    f20, r20, _ = propagate(p6, psi, n, 5e6, 3.4e5, W6; adelta = 20.0)
    allok &= report(io, "I4", abs(f40 - f20) <= 1e-10 && abs(f40 + r40 - 1) <= 1e-9,
                    @sprintf("P6: a dt 40 vs 20 differ by %.2e; Phi_F + Phi_R - 1 = %.2e; K = %d, Q = %d, steps %d", abs(f40 - f20), f40 + r40 - 1, i40.K, i40.Q, i40.nsteps))
    # I5: step 0b
    s0 = inp["step0b"]
    allok &= report(io, "I5", s0["passed"], @sprintf("largest residual angle of the tensor rotations %.2f deg (limit 10)", s0["max_residual_deg"]))
    println(io, allok ? "ALL CHECKS PASSED" : "SOME CHECKS FAILED")
    println(allok ? "ALL CHECKS PASSED" : "SOME CHECKS FAILED")
    close(io)
    return allok
end
std8(v) = sqrt(sum((v .- sum(v) / length(v)) .^ 2) / (length(v) - 1)) / sqrt(length(v))

# ---------------------------------------------------------------------------------------------------------------------
# Pilot
# ---------------------------------------------------------------------------------------------------------------------
function pilot(out)
    mkpath(out)
    inp = load_inputs()
    K, Q = kmax_for(A_DELTA, EPS_WORK), qpoints(A_DELTA)
    io = open(joinpath(out, "pilot.log"), "w")
    n = Float64.(inp["grids"]["main"]["dirs"][1])
    nd = length(inp["grids"]["main"]["dirs"])
    for rung in ("P9", "P11")
        p = make_pair(inp, "W_C", RUNG_INDEX[rung])
        W = Work(p, K, Q)
        psi = random_state(p, rung, 1)
        propagate(p, psi, n, 5e6, 3.4e5, W)                      # compile and warm up
        t = @elapsed (f, r, info) = propagate(p, psi, n, 5e6, 3.4e5, W)
        # all threads at once, to see how the memory bandwidth scales
        tt = Threads.nthreads()
        Ws = [Work(p, K, Q) for _ in 1:tt]
        tpar = @elapsed begin
            @sync for k in 1:tt
                Threads.@spawn propagate(p, psi, n, 5e6, 3.4e5, Ws[k])
            end
        end
        per = tpar / tt
        cell_h = nd * M_START * per / 3600
        s = @sprintf("%s: dimension %d, one trajectory %.1f s alone, %.1f s each with %d threads at once; one cell at M = %d: about %.1f h; Phi_F = %.10f, sum-1 = %.1e, K = %d, Q = %d, steps %d",
                     rung, p.A.d * p.B.d, t, tpar, tt, M_START, cell_h, f, f + r - 1, info.K, info.Q, info.nsteps)
        println(s)
        println(io, s)
        Ws = nothing
        GC.gc()
    end
    close(io)
end

# ---------------------------------------------------------------------------------------------------------------------
"""Wall seconds per trajectory by rung, from the seconds column of the CSV files and the thread count in their header."""
function measured_walls!(out, jobs)
    for j in jobs
        path = csvpath(out, j)
        isfile(path) || continue
        thr = 4
        secs = Float64[]
        for line in eachline(path)
            if startswith(line, "#")
                m = match(r"threads (\d+)", line)
                m === nothing || (thr = parse(Int, m[1]))
                continue
            end
            startswith(line, "dir") && continue
            f = split(line, ",")
            length(f) >= 5 && push!(secs, parse(Float64, f[5]))
        end
        isempty(secs) || (WALL[j.rung] = sum(secs) / length(secs) / thr)
    end
end

function status(out)
    inp = load_inputs()
    jobs = plan()
    measured_walls!(out, jobs)
    ndone = 0
    for j in jobs
        n = length(done_rows(csvpath(out, j)))
        e = expected_tasks(inp, j)
        ndone += n >= e
        @printf("%s %5.1f%%  %-36s %4d/%d\n", bar(min(n / e, 1.0); width = 20), 100 * min(n / e, 1.0), jobname(j), n, e)
    end
    rest = plan_seconds(inp, out, jobs)
    @printf("\n%d of %d jobs done; about %s left, finish around %s (rough)\n", ndone, length(jobs), hms(rest), finish_at(rest))
end

function main(args)
    length(args) == 2 || (println("usage: julia --project=. -t 4 mag_s2c.jl check|pilot|run|status OUT"); return 1)
    mode, out = args
    mkpath(out)
    if mode == "check"
        return checks(out) ? 0 : 1
    elseif mode == "pilot"
        pilot(out)
    elseif mode == "run"
        clog = joinpath(out, "checks.log")
        ctext = isfile(clog) ? read(clog, String) : ""
        occursin("ALL CHECKS PASSED", ctext) && occursin(file_sha(@__FILE__), ctext) ||
            (println("run the checks with this code first: julia --project=. -t 4 mag_s2c.jl check $out"); return 1)
        inp = load_inputs()
        jobs = plan()
        for (k, j) in enumerate(jobs)
            PLAN_POS[] = (k, length(jobs))
            later = jobs[k+1:end]
            PLAN_REST[] = () -> plan_seconds(inp, out, later)
            ndone = count(x -> remaining_tasks(inp, out, x) == 0, jobs)
            rest = plan_seconds(inp, out, jobs[k:end])
            println()
            @printf("== job %d/%d  %s  (%s)\n", k, length(jobs), jobname(j), Dates.format(now(), "dd.mm HH:MM"))
            @printf("   plan: %d of %d jobs done; about %s left, finish around %s (rough, improves as it runs)\n",
                    ndone, length(jobs), hms(rest), finish_at(rest))
            run_job(inp, out, j)
        end
        println("== done ", Dates.format(now(), "dd.mm HH:MM"))
    elseif mode == "status"
        status(out)
    else
        println("unknown mode $mode")
        return 1
    end
    return 0
end

exit(main(ARGS))
