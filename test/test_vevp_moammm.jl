using Test
using FerriteSolidMechanics
using LinearAlgebra
using Tensors

const MOAMMM_PS_PARAMETERS = (
    6,
    0.09605586538793617,
    0.01149941865749751,
    1.456717433663277,
    0.4718147714205928,
    32137.993933639074,
    0.4126095516646112,
    0.003738070010274405,
    2.698134173638945e-7,
    0.0004674566376406561,
    59.60627021411051,
    0.003059543778409501,
    0.00297568804223494,
    0.001037663703434189,
    149.4060318043542,
    0.0003597293779083073,
    8.21687486730579e-5,
    0.01207329356558055,
    [0.08644329135513497, 0.03070092588323832, 0.0],
    [1391.554147764068, 32339.370616058888, 1.0e7],
    [0.01731487742923534, 0.006231489489493008, 0.02721135546296509],
    [6971.722919662932, 123459.90014734019, 5.695817708007494e6],
)

function _moammm_fd_tangent(mat, F, state, dt; h=1.0e-7)
    dP_fd = Array{Float64,4}(undef, 3, 3, 3, 3)
    for r in 1:3, s in 1:3
        Ers = Tensor{2,3}((i, j) -> (i == r && j == s ? 1.0 : 0.0))
        Pp = FerriteSolidMechanics.compute_PK1_3D(mat, F + h * Ers, dt, state)
        Pm = FerriteSolidMechanics.compute_PK1_3D(mat, F - h * Ers, dt, state)
        dP_rs = (Pp - Pm) / (2h)
        for i in 1:3, j in 1:3
            dP_fd[i, j, r, s] = dP_rs[i, j]
        end
    end
    return dP_fd
end

function _moammm_tangent_relerr(mat, F, state, dt; h=1.0e-7)
    P, dP_ad, upd = material_response(mat, F, state, dt)
    dP_fd = _moammm_fd_tangent(mat, F, state, dt; h=h)
    dP_ad_arr = [dP_ad[i, j, r, s] for i in 1:3, j in 1:3, r in 1:3, s in 1:3]
    return P, dP_ad, upd, norm(dP_ad_arr - dP_fd) / norm(dP_fd)
end

@testset "VEVP_MOAMMM local plastic solver and AD tangent" begin
    mat = VEVP_MOAMMM(MOAMMM_PS_PARAMETERS...)

    # Includes compressive hydrostatic + shear states where Df > 0 at G = 0 (hht >> hhc, p_exp < 1)
    # and a near-yield tensile state with ft ≈ 1e-9 above the 1e-11 threshold.
    cases = (
        ("tension 5%", Tensor{2,3}((1.05, 0.0, 0.0, 0.0, 0.98, 0.0, 0.0, 0.0, 0.98)), 500.0, true),
        ("compression 5%", Tensor{2,3}((0.95, 0.0, 0.0, 0.0, 1.02, 0.0, 0.0, 0.0, 1.02)), 500.0, true),
        ("hydrostatic comp 4% + shear 8%", Tensor{2,3}((0.96, 0.08, 0.0, 0.0, 0.96, 0.0, 0.0, 0.0, 0.96)), 500.0, false),
        ("hydrostatic comp 2% + shear 10%", Tensor{2,3}((0.98, 0.10, 0.0, 0.0, 0.98, 0.0, 0.0, 0.0, 0.98)), 500.0, true),
        ("pure shear 10%", Tensor{2,3}((1.0, 0.10, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 1.0)), 500.0, true),
        ("triaxial comp 3% + shear 15%", Tensor{2,3}((0.97, 0.15, 0.0, 0.0, 0.97, 0.0, 0.0, 0.0, 0.97)), 500.0, true),
        ("tiny overstress", Tensor{2,3}((1.0184077325448433, 0.0, 0.0, 0.0, 1 / sqrt(1.0184077325448433), 0.0, 0.0, 0.0, 1 / sqrt(1.0184077325448433))), 500.0, true),
        ("comp+shear dt=1e-4", Tensor{2,3}((0.97, 0.15, 0.0, 0.0, 0.97, 0.0, 0.0, 0.0, 0.97)), 1.0e-4, true),
        ("comp+shear dt=1e7", Tensor{2,3}((0.97, 0.15, 0.0, 0.0, 0.97, 0.0, 0.0, 0.0, 0.97)), 1.0e7, true),
    )

    for (name, F, dt, expect_plastic) in cases
        @testset "$name" begin
            state = create_state(mat)
            P, dP, upd, rel_err = _moammm_tangent_relerr(mat, F, state, dt)
            @test all(isfinite, P)
            @test all(isfinite, dP)
            @test isfinite(upd.gma)
            @test (upd.gma > 0.0) == expect_plastic
            @test rel_err < 1.0e-6
        end
    end

    @testset "multi-step compressive shear history and tangent" begin
        state = create_state(mat)
        for step in 1:5
            F = Tensor{2,3}((
                1.0 - 0.008 * step, 0.04 * step, 0.01 * step,
                0.0, 1.0 - 0.006 * step, 0.02 * step,
                0.0, 0.0, 1.0 - 0.006 * step,
            ))
            P, dP, upd, rel_err = _moammm_tangent_relerr(mat, F, state, 500.0)
            @test all(isfinite, P)
            @test all(isfinite, dP)
            @test upd.gma >= state.previous_gma
            @test rel_err < 1.0e-6
            FerriteSolidMechanics.set_trial!(state, upd)
            update_state!(state)
        end
        @test state.previous_gma > 0.0
    end

    @testset "pure isotropic states and AD tangent" begin
        for (name, scale, expect_plastic) in (("identity", 1.0, false), ("hydrostatic ten 2%", 1.02, true), ("hydrostatic ten 5%", 1.05, true))
            @testset "$name" begin
                F = scale * one(Tensor{2,3})
                state = create_state(mat)
                P, dP, upd, rel_err = _moammm_tangent_relerr(mat, F, state, 500.0)
                @test all(isfinite, P)
                @test all(isfinite, dP)
                @test isfinite(upd.gma)
                @test (upd.gma > 0.0) == expect_plastic
                @test rel_err < 1.0e-6
            end
        end
    end

    @testset "VEVP_MOAMMM_VarsN matches VEVP_MOAMMM" begin
        varsn = FerriteSolidMechanics.Experimental.VEVP_MOAMMM_VarsN(MOAMMM_PS_PARAMETERS...)
        for (name, F, dt) in (
            ("hydrostatic comp 2% + shear 10%", Tensor{2,3}((0.98, 0.10, 0.0, 0.0, 0.98, 0.0, 0.0, 0.0, 0.98)), 500.0),
            ("triaxial comp 3% + shear 15%", Tensor{2,3}((0.97, 0.15, 0.0, 0.0, 0.97, 0.0, 0.0, 0.0, 0.97)), 500.0),
            ("tiny overstress", Tensor{2,3}((1.0184077325448433, 0.0, 0.0, 0.0, 1 / sqrt(1.0184077325448433), 0.0, 0.0, 0.0, 1 / sqrt(1.0184077325448433))), 500.0),
            ("identity", one(Tensor{2,3}), 500.0),
            ("hydrostatic ten 5%", 1.05 * one(Tensor{2,3}), 500.0),
        )
            @testset "$name" begin
                st_m = create_state(mat)
                st_v = create_state(varsn)
                P_m, dP_m, upd_m = material_response(mat, F, st_m, dt)
                P_v = FerriteSolidMechanics.compute_PK1_3D(varsn, F, dt, st_v)
                dP_v = Tensors.gradient(F_ -> FerriteSolidMechanics.compute_PK1_3D(varsn, F_, dt, st_v), F)
                FerriteSolidMechanics.update_state_from_3D!(st_v, varsn, F, dt)
                @test all(isfinite, P_v)
                @test all(isfinite, dP_v)
                @test P_v ≈ P_m atol=1.0e-14 rtol=1.0e-13
                @test dP_v ≈ dP_m atol=1.0e-13 rtol=1.0e-12
                @test st_v.vars[19] ≈ upd_m.gma atol=1.0e-15 rtol=1.0e-13
            end
        end
    end

    @testset "3D deformation-gradient sweep" begin
        for eps_v in (-0.08, -0.04, -0.02, 0.0, 0.02, 0.05)
            for gamma in (0.02, 0.08, 0.15, 0.25)
                for dt in (1.0e-4, 1.0, 500.0, 1.0e5)
                    F = Tensor{2,3}((
                        1.0 + eps_v, gamma, 0.3 * gamma,
                        0.0, 1.0 + eps_v, -0.2 * gamma,
                        0.0, 0.0, 1.0 + eps_v,
                    ))
                    state = create_state(mat)
                    P, dP, upd = material_response(mat, F, state, dt)
                    @test all(isfinite, P)
                    @test all(isfinite, dP)
                    @test isfinite(upd.gma)
                end
            end
        end
    end
end
