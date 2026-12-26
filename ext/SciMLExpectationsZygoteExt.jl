module SciMLExpectationsZygoteExt

using SciMLExpectations: SciMLExpectations, NonfusedAD, PostfusedAD, PrefusedAD, integrate
using SciMLBase: IntegralFunction
using LinearAlgebra: norm
using Zygote: Zygote, @adjoint

# defines adjoint via ∫∂/∂p f(x,p) dx
@adjoint function integrate(
        quadalg, adalg::NonfusedAD, f::F, domain,
        params::P;
        #    norm = norm,
        kwargs...
    ) where {F, P}
    primal = integrate(
        quadalg, adalg, f, domain, params;
        #    norm = norm,
        kwargs...
    )

    function integrate_pullbacks(Δ)
        function dfdp(x, params)
            _, back = Zygote.pullback(p -> f(x, p), params)
            back(Δ)[1]
        end
        ∂p = integrate(
            quadalg, adalg, dfdp, domain, params;
            #    norm = norm,
            kwargs...
        )
        # ∂lb = -f(lb,params)  #needs correct for dim > 1
        # ∂ub = f(ub,params)
        return nothing, nothing, nothing, nothing, nothing, ∂p
    end
    primal, integrate_pullbacks
end

# defines adjoint via ∫[f(x,p; ∂/∂p f(x,p)] dx, ie it fuses the primal, post the primal calculation
# has flag to only compute quad norm with respect to only the primal in the pull-back. Gives same quadrature points as doing forwarddiff
@adjoint function integrate(
        quadalg, adalg::PostfusedAD, f::F, domain,
        params::P;
        #    norm = norm,
        kwargs...
    ) where {F, P}
    @assert f isa IntegralFunction{false} "adjoint doesn't support in-place or batching"
    primal = integrate(
        quadalg, adalg, f, domain, params;
        norm = norm,
        kwargs...
    )

    nout = length(primal)
    # _norm = adalg.norm_partials ? norm : primalnorm(nout, norm)

    function integrate_pullbacks(Δ)
        function dfdp(x, params)
            y, back = Zygote.pullback(p -> f(x, p), params)
            [y; back(Δ)[1]]   #TODO need to match proper array type? promote_type???
        end
        ∂p = integrate(
            quadalg, adalg, dfdp, domain, params;
            #    norm = _norm,
            kwargs...
        )
        return nothing, nothing, nothing, nothing, nothing, @view ∂p[(nout + 1):end]
    end
    primal, integrate_pullbacks
end

# Fuses primal and partials prior to pullback, I doubt this will stick around based on required system evals.
@adjoint function integrate(
        quadalg, adalg::PrefusedAD, f::F, domain,
        params::P;
        #    norm = norm,
        kwargs...
    ) where {F, P}
    @assert f isa IntegralFunction{false} "adjoint doesn't support in-place or batching"
    # from Seth Axen via Slack
    # Does not work w/ ArrayPartition unless with following hack
    # Base.similar(A::ArrayPartition, ::Type{T}, dims::NTuple{N,Int}) where {T,N} = similar(Array(A), T, dims)
    # TODO add ArrayPartition similar fix upstream, see https://github.com/SciML/RecursiveArrayTools.jl/issues/135
    ∂f_∂params(x, params) = only(Zygote.jacobian(p -> f(x, p), params))
    f_augmented(x, params) = [f(x, params); ∂f_∂params(x, params)...] #TODO need to match proper array type? promote_type???
    nout = length(f(sum(domain) / 2, params))
    # _norm = adalg.norm_partials ? norm : primalnorm(nout, norm)

    res = integrate(
        quadalg, adalg, f_augmented, domain, params;
        # norm = _norm,
        kwargs...
    )
    primal = first(res)
    function integrate_pullback(Δy)
        ∂params = Δy .* conj.(@view(res[(nout + 1):end]))
        return nothing, nothing, nothing, nothing, nothing, ∂params
    end
    primal, integrate_pullback
end
end
