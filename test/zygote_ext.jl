using Test, SciMLExpectations, Zygote

@testset "Zygote extension" begin
    ext = Base.get_extension(SciMLExpectations, :SciMLExpectationsZygoteExt)
    @test ext !== nothing

    # `integrate` has a custom Zygote adjoint for each AD algorithm, defined by the extension
    for sensealg in (NonfusedAD(), PrefusedAD(), PostfusedAD())
        m = which(
            Zygote._pullback,
            Tuple{
                Zygote.AContext, typeof(SciMLExpectations.integrate), Any,
                typeof(sensealg), Any, Any, Any,
            }
        )
        @test parentmodule(m) === ext
    end
end
