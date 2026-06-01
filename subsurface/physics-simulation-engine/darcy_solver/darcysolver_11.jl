using PreCICE

# during compilation added these
# import Pkg; Pkg.add("StructArrays")
# using StructArrays


# load the Darcy solver code
include("darcysolver_base11.jl")
n_controls = n_wells_prod +  n_wells_inj # corresponds to number of wells # numberOfVertices

commRank = 0
commSize = 1

# # speedup loading
# using PackageCompiler
# create_sysimage([:JutulDarcy, :Jutul]; sysimage_path="darcy_sysimage.so", precompile_execution_file="darcysolver_6.jl")
# julia --sysimage darcy_sysimage.so
# 09042024: before compilation, I removed GLMakie 
# using Pkg
# Pkg.rm("GLMakie")

# # Directly specify or simulate the configuration needed for precompilation
# configFileName = "../precice-config.xml"

if size(ARGS, 1) < 1
    @error(
        "ERROR: pass config path and solver name, example: julia solverdummy.jl ./precice-config.xml",
    )
    exit(1)
end

configFileName = ARGS[1]


solverName = "Fluid"
meshName = "Fluid-Mesh"
dataReadName = "control-values"


println(
    """DUMMY: Running solver dummy with preCICE config file "$configFileName", participant name "$solverName", and mesh name "$meshName" """,
)
PreCICE.createSolverInterface(solverName, configFileName, commRank, commSize)

meshID = PreCICE.getMeshID(meshName)
dimensions = PreCICE.getDimensions()

readDataID = PreCICE.getDataID(dataReadName, meshID)
readData = zeros(Float64, n_controls)

vertices = Array{Float64,2}(undef, n_controls, dimensions)

for i = 1:n_controls, j = 1:dimensions
    vertices[i, j] = i
end

vertexIDs = PreCICE.setMeshVertices(meshID, vertices)


model, sim, state0, config, total_pore_volume = define_model()
println("Finished model setup: total pore volume $total_pore_volume")
prev_end_timestep = 0
#reward = mean(state0[:Reservoir][:Saturations][2, :])
#println("initial reward: $reward")  # no water at all
control_vec_inj = Array{Float64}(undef, n_wells_inj)
# control_vec_inj[:] .= 1

control_vec_prod = Array{Float64}(undef, n_wells_prod)

n_timesteps_total = 12*4*30  # in month

let # setting local scope for dt outside of the while loop
    t_total = 0
    episode_reward = 0
    episode_length = 0
    dt = PreCICE.initialize()
    while PreCICE.isCouplingOngoing()

        if PreCICE.isActionRequired(PreCICE.actionWriteIterationCheckpoint())
            println("DUMMY: Writing iteration checkpoint")
            PreCICE.markActionFulfilled(PreCICE.actionWriteIterationCheckpoint())
        end

        # wait for the data until it arrives
        if PreCICE.isReadDataAvailable() && solverName == "Fluid"
            readData = PreCICE.readBlockScalarData(readDataID, vertexIDs)
            println("currently in solver $solverName readData $readData")
        end

        # advance the darcy solver in time with new controls
        n_timesteps = 90
        control_vec_inj = readData[1:n_wells_inj]
        control_vec_prod = readData[n_wells_inj+1:end]
        # control_vec_prod = readData

        wells_states, states, report_time = simulate_period(
            control_vec_inj, control_vec_prod, 
            n_timesteps, n_timesteps_total, total_pore_volume,
            model, sim, config;
            restart=false,
            doplot=false,
            plot_filename="$(Int((t_total+dt)*1.0)).pdf");

        # max_injection_well_rate = total_pore_volume/(1.0*day*n_timesteps_total)/n_wells_inj
        # relative_rate_producer_well = get_relative_production(wells_states, max_injection_well_rate)
        rate_production_wells = get_production_rates(wells_states)
        bhp_injection_wells = get_bhp_wells(wells_states)
        
        current_timesteps = repeat([1.0]*day, n_timesteps)
        current_timesteps = cumsum(current_timesteps)/day
        current_timesteps .+= prev_end_timestep
        global prev_end_timestep = current_timesteps[end]

        observations = hcat(rate_production_wells, bhp_injection_wells)
        write_and_append(obs_file_name, current_timesteps, observations, overwrite=false)

        field_production_rates = sum(rate_production_wells[:, 1:2:end], dims=2)
        field_production_rates_water = sum(rate_production_wells[:, 2:2:end], dims=2)
        field_injection_rate_water = sum(rate_production_wells, dims=2)
        reward = mean(field_production_rates ./ field_injection_rate_water)
        # println(field_injection_rate)
        # println(field_production_rates)
        # println(field_production_rates_water)
        reward2 = sum(field_production_rates) - 0.3*sum(field_production_rates_water) - 0.1*sum(field_injection_rate_water)
        # reward2 = sum(field_production_rates) - 0.3*sum(field_production_rates_water)
        # reward2 /= 1.0005^t_total
        # reward2 *= (1.0*day/1e6)
        # reward2 *= 100 
        # println("$(sum(field_production_rates)), $(sum(field_production_rates_water)), $(sum(field_injection_rate_water))")
        println("Julia println -- current rewards: $reward, $reward2")
        episode_length += 1
        t_total += dt
        episode_reward += reward2 

        # # write the rewards and observation to a file
        # open(rewards_file_name, "a") do file
        #     write(file, "$t_total, $reward\n")
        # end

        dt = PreCICE.advance(dt)

        # # because of a bug in now to deal with the last step do this
        # if t_total == 3600
        #     dt = PreCICE.advance(dt)
        # end

        if PreCICE.isActionRequired(PreCICE.actionReadIterationCheckpoint())
            println("DUMMY: Reading iteration checkpoint")
            PreCICE.markActionFulfilled(PreCICE.actionReadIterationCheckpoint())
        else
            println("DUMMY: Advancing in time with step of $dt reaching: $t_total")
        end
    end # while
    println("DUMMY: Episode reward $(episode_reward/episode_length)")

end # let

PreCICE.finalize()
println("DUMMY: Closing Julia solver dummy...")

