using Test
using Random
using MySRCore

@testset "CSV snapshots preserve bytes and avoid duplicate writes" begin
    SR = MySRCore.SymbolicRegression
    SU = SR.SearchUtilsModule
    mktempdir() do directory
        path = joinpath(directory, "frontier.csv")
        contents = "Complexity,Loss,Equation\n1,0.0,\"α + \\\"x\\\"\"\n"
        @test SU._write_csv_snapshot(path, contents)
        @test read(path, String) == contents
        before = stat(path)
        @test !SU._write_csv_snapshot(path, contents)
        @test stat(path).mtime == before.mtime
        @test stat(path).ctime == before.ctime
        @test stat(path).inode == before.inode
        for text in (contents * "extra\n", "short\n", "", contents)
            @test SU._write_csv_snapshot(path, text)
            @test read(path, String) == text
            @test !SU._write_csv_snapshot(path, text)
        end
        write(path, repeat("z", sizeof(contents)))
        @test SU._write_csv_snapshot(path, contents)
        @test read(path, String) == contents
        rm(path)
        @test SU._write_csv_snapshot(path, contents)
        @test read(path, String) == contents
        @test_throws SystemError SU._write_csv_snapshot(directory, contents)
        @test_throws SystemError SU._write_csv_snapshot(joinpath(directory, "missing", "x"), contents)
        if Sys.isunix() && ccall(:getuid, Cuint, ()) != 0
            chmod(path, 0o400)
            try
                @test_throws SystemError SU._write_csv_snapshot(path, contents)
            finally
                chmod(path, 0o600)
            end
            chmod(path, 0o200)
            try
                @test SU._write_csv_snapshot(path, contents)
            finally
                chmod(path, 0o600)
            end
            @test read(path, String) == contents
        end

        options = SR.Options(binary_operators=(+,), unary_operators=(),
                             output_directory=directory, deterministic=true)
        dataset = SR.Dataset(reshape(collect(-2.0:2.0), 1, :), collect(-2.0:2.0))
        tree = SR.parse_expression("x1"; operators=options.operators,
                                   variable_names=["x1"], node_type=SR.Node{Float64,2})
        member = SR.PopMember(dataset, tree, options; deterministic=true)
        runtime = SR.RuntimeOptions(parallelism=:serial, run_id="multi", verbosity=0,
                                     progress=false)
        rng_after = []
        for _ in 1:2
            Random.seed!(712)
            SU.save_to_file([member], 2, 1, dataset, options, runtime)
            push!(rng_after, rand(UInt64, 8))
        end
        @test rng_after[1] == rng_after[2]
        main = joinpath(directory, "multi", "hall_of_fame_output1.csv")
        backup = main * ".bak"
        expected = read(main, String)
        @test read(backup, String) == expected
        write(main, "external edit")
        rm(backup)
        SU.save_to_file([member], 2, 1, dataset, options, runtime)
        @test read(main, String) == read(backup, String) == expected
        SU.save_to_file([member], 2, 2, dataset, options, runtime)
        other = joinpath(directory, "multi", "hall_of_fame_output2.csv")
        @test read(other, String) == read(other * ".bak", String) == expected
        empty_frontier = typeof(member)[]
        SU.save_to_file(empty_frontier, 2, 1, dataset, options, runtime)
        @test read(main, String) == "Complexity,Loss,Equation\n"
        @test read(backup, String) == read(main, String)
        @test read(other, String) == expected
    end
end
