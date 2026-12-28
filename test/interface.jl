using Test, TestExtras,
    SciMLExpectations, OrdinaryDiffEq, Distributions,
    StaticArrays, ComponentArrays, Random, ForwardDiff

const DEU = SciMLExpectations
include("shared/setup.jl")

@testset "GenericDistribution" begin
    dists = (Uniform(1, 2), Uniform(3, 4), Normal(0, 1), truncated(Normal(0, 1), -3, 3))
    x = [mean(d) for d in dists]

    pdf_f = let dists = dists
        x -> mapreduce(pdf, *, dists, x)
    end
    rand_f = let dists = dists
        () -> [rand(d) for d in dists]
    end
    lb = [minimum.(dists)...]
    ub = [maximum.(dists)...]

    P = product_distribution([dists...])
    gd_ind = @constinferred GenericDistribution(dists...)
    gd_raw = @constinferred GenericDistribution(pdf_f, rand_f, lb, ub)
    @constinferred GenericDistribution(pdf_f, rand_f, lb, ub)

    for gd in (gd_ind, gd_raw)
        @test minimum(gd) == minimum(P)
        @test maximum(gd) == maximum(P)
        @test extrema(gd) == extrema(P)
        @test pdf(gd, x) ≈ pdf(P, x)
        @constinferred pdf(gd, x)

        Random.seed!(0)
        @test rand(gd) == begin
            Random.seed!(0)
            rand(P)
        end
        @constinferred rand(gd)
    end

    @testset "Sampler return types" begin
        for (dists, sample_type) in (
                ((Uniform(-1, 1),), Vector{Float64}),
                ((Uniform(-1, 1), truncated(Normal(), 0, 1)), Vector{Float64}),
                ((Bernoulli(0.5), Uniform(-1, 1)), Vector{Real}),
            )
            gd = GenericDistribution(dists...)
            @test (@inferred rand(gd)) isa sample_type
        end
    end

    @testset "Wide sampler" begin
        for n in (31, 32, 64)
            dists = ntuple(_ -> Uniform(-1, 1), n)
            gd = GenericDistribution(dists...)

            Random.seed!(0)
            sample = rand(gd)
            next_draw = rand()

            Random.seed!(0)
            @test sample == [rand(d) for d in dists]
            @test next_draw == rand()
            @test (@inferred rand(gd)) isa Vector{Float64}
        end
    end

    @testset "Mixed-precision sampler allocations" begin
        mix = MixtureModel(
            ContinuousUnivariateDistribution[Normal(0.0f0, 1.0f0), Normal(0.0, 1.0)]
        )
        dists = ntuple(_ -> mix, 8)
        observe(x, _) = Float64(first(x)) + Float64(last(x))
        prob = ExpectationProblem(observe, GenericDistribution(dists...), nothing)
        trajectories = 128
        alg = MonteCarlo(trajectories)

        function trial(prob, alg, seed)
            Random.seed!(seed)
            return solve(prob, alg).u
        end

        trial(prob, alg, 378)
        warm = @timed trial(prob, alg, 378)
        fresh = @timed trial(prob, alg, 553)

        Random.seed!(553)
        expected = mean(observe([rand(d) for d in dists], nothing) for _ in 1:trajectories)
        @test fresh.value == expected
        @test fresh.bytes <= 2^20 + 8 * warm.bytes
    end
end

@testset "SystemMap" begin
    for (f, u, p) in zip(eoms, u0s, ps)
        prob = ODEProblem(f, u, tspan, p)
        sm = @constinferred SystemMap(prob, Tsit5(); saveat = 1.0)
        sm_soln = @constinferred sm(u, p)
        soln = solve(prob, Tsit5(); saveat = 1.0)
        @test sm_soln.t == soln.t
        @test sm_soln.u == soln.u
    end
end

@testset "ExpectationProblem" begin
    @testset "Interface" begin
        getters = (
            DEU.distribution, DEU.mapping, DEU.observable, DEU.input_cov,
            DEU.parameters,
        )
        dists = (Uniform(1, 2), Uniform(3, 4), truncated(Normal(0, 1), -5, 5))
        gd = GenericDistribution(dists...)
        x = [mean(d) for d in dists]
        @testset "DiffEq" begin
            h(x, u, p) = x, p
            prob = ODEProblem(eoms[1], u0s[1], tspan, ps[1])
            sm = SystemMap(prob, Tsit5(); saveat = 1.0)

            # nout = 1
            g(soln, p) = soln[1, end]
            ep = @constinferred ExpectationProblem(sm, g, h, gd)
            for foo in getters
                @constinferred foo(ep)
            end
            f = @constinferred build_integrand(
                ep, Koopman(), x, DEU.parameters(ep), nothing
            )
            @constinferred f(x, DEU.parameters(ep))

            fbatch = #= @constinferred =# build_integrand(
                ep, Koopman(), x, DEU.parameters(ep), 10
            )
            y = reshape(repeat(x, outer = 5), :, 5)
            dy = similar(y[1, :])
            @constinferred fbatch(dy, y, DEU.parameters(ep))

            # nout > 1
            g2(soln, p) = [soln[1, end], soln[2, end]]
            ep = @constinferred ExpectationProblem(sm, g2, h, gd)
            f = @constinferred build_integrand(
                ep, Koopman(), x, DEU.parameters(ep), nothing
            )
            @constinferred f(x, DEU.parameters(ep))

            fbatch = #= @constinferred =# build_integrand(
                ep, Koopman(), x, DEU.parameters(ep), 10
            )
            y = reshape(repeat(x, outer = 5), :, 5)
            dy = similar(y[1:2, :])
            @constinferred fbatch(dy, y, DEU.parameters(ep))
        end
        @testset "General Map" begin
            f(x, p) = sum(p .* sin.(x))
            ep = @constinferred ExpectationProblem(f, gd, [1.0, 1.0, 2.0])
            for foo in getters
                @constinferred foo(ep)
            end
            f = @constinferred build_integrand(
                ep, Koopman(), x, DEU.parameters(ep), nothing
            )
            @constinferred f([0.0, 1.0, 2.0], DEU.parameters(ep))
        end
    end
end
