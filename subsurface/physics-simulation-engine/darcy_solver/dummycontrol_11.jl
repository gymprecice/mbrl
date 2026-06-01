using PreCICE
using Statistics

n_wells_prod = 6
n_wells_inj = 2

function read_observations(filename, start_pos, end_time)
    # println("Trying to read observations till $end_time")
    file_last_pos = -1
    # data = Tuple{Float64, Float64, Float64, Float64, Float64, Float64}[]
    data = Tuple{ntuple(x -> Float64, 3*n_wells_prod+n_wells_inj+1)...}[]

    open(filename, "r") do file
        if start_pos == 0
            # Skip the first line
            line = readline(file)
            println("Skipping: $line")
        else
            seek(file, start_pos)
        end

        while true
            pos = position(file) # Save current position
            line = readline(file) # Read next line
            
            try
                parts = split(line, ",")
                # println(length(parts))
                # Parsing values
                timeindex = parse(Float64, parts[1])
                # Process the rest of your data...
                # relative_rate = parse(Float64, parts[2])
                prod_rate = [parse(Float64, parts[i]) for i in 2:2*n_wells_prod+1]
                wells_bhp = [parse(Float64, parts[i]) for i in 2*n_wells_prod+2:3*n_wells_prod+n_wells_inj+1]
                # println("$timeindex,  $prod_rate, $wells_bhp")

                # println("$timeindex,  $relative_rate, $bhp1, $bhp2, $bhp3")
                push!(data, (timeindex, prod_rate..., wells_bhp...))
                # printlin("$timeindex, $relative_rate, $injectors_bhp")

                if isapprox(end_time*1, timeindex; atol=1e-8, rtol=0)
                    # instead of if end_time == timeindex
                    println("Reached end_time: $timeindex")
                    # update the file position after reading the last tile
                    pos = position(file)
                    file_last_pos = pos
                    break
                else
                    sleep(0.01)
                    # println("current end time is $end_time, only read till $timeindex")
                end
    
                
            catch e
                # println("Error parsing line, will retry after 0.1 seconds: $e")
                sleep(0.1)
                seek(file, pos) # Move back to the start of the problematic line
            end
        end
    end
    # println(data)
    return file_last_pos, data
end

commRank = 0
commSize = 1

if size(ARGS, 1) < 1
    @error(
        "ERROR: pass config path and solver name, example: julia solverdummy.jl ./precice-config.xml",
    )
    exit(1)
end

obs_filename = "observations.txt"
obs_file_last_pos = 0

configFileName = ARGS[1]
solverName = "Controller"
numberOfVertices = n_wells_prod +  n_wells_inj # corresponds to number of wells
meshName = "Controller-Mesh"
dataWriteName = "control-values"
n_timesteps = 30


println(
    """DUMMY: Running solver dummy with preCICE config file "$configFileName", participant name "$solverName", and mesh name "$meshName" """,
)
PreCICE.createSolverInterface(solverName, configFileName, commRank, commSize)

meshID = PreCICE.getMeshID(meshName)
dimensions = PreCICE.getDimensions()

writeDataID = PreCICE.getDataID(dataWriteName, meshID)
writeData = zeros(Float64, numberOfVertices)


vertices = Array{Float64,2}(undef, numberOfVertices, dimensions)

for i = 1:numberOfVertices, j = 1:dimensions
    vertices[i, j] = i
end


vertexIDs = PreCICE.setMeshVertices(meshID, vertices)
data_all = nothing
let # setting local scope for dt outside of the while loop
    dt = PreCICE.initialize()
    t_total = 0
    step_counter = 1
    total_reward = 0
    while PreCICE.isCouplingOngoing()

        if PreCICE.isActionRequired(PreCICE.actionWriteIterationCheckpoint())
            println("DUMMY: Writing iteration checkpoint")
            PreCICE.markActionFulfilled(PreCICE.actionWriteIterationCheckpoint())
        end
        
        # TODO: wait until the observation is calucated -- 
        # read it from a file for consistency with the rest of the experiment

        # if PreCICE.isReadDataAvailable()
        #     readData = PreCICE.readBlockScalarData(readDataID, vertexIDs)
        #     println("currenting in solver $solverName readData $readData")
        # end

        if PreCICE.isWriteDataRequired(dt)
            # writeData[:] .= 0
            # writeData[step_counter] = 1
            writeData[:] .= 1
            # writeData[:] .= rand(numberOfVertices)
            # control_vec_prod = [1.0, 0.0, 0.0, 1.0, 1.0, 0.0, 0.0, 1.0]
            # writeData[n_wells_inj+1:n_wells_inj+n_wells_prod] = control_vec_prod

            println("currently in solver $solverName writeData $writeData")
            PreCICE.writeBlockScalarData(writeDataID, vertexIDs, writeData)
        end

        dt = PreCICE.advance(dt)

        if PreCICE.isActionRequired(PreCICE.actionReadIterationCheckpoint())
            println("DUMMY: Reading iteration checkpoint")
            PreCICE.markActionFulfilled(PreCICE.actionReadIterationCheckpoint())
        else
            println("DUMMY: Advancing in time")
        end
        t_total += dt
        step_counter += 1
        println("$t_total, $step_counter")
        # # reset
        # if step_counter > numberOfVertices
        #     step_counter =  1
        # end
        # println("just before reading observations")
        file_last_pos, data = read_observations(obs_filename, obs_file_last_pos, t_total)
        # println(data)
        global obs_file_last_pos = file_last_pos
        println("DUMMY controler: Observations file jump to location $obs_file_last_pos")
        println("DUMMY controler: Observations till $(data[end][1])")
        
        global data_all
        if isnothing(data_all)
            data_all = data
        else
            data_all = vcat(data_all, data)
        end
        # println(data_all)
        last_n_records = data_all[end-n_timesteps+1:end]  # --> similar to the one reported by the solver
        
        # relative_rate_producer_well = [record[1:n_wells_prod] for record in last_n_records]
        # relative_rate_producer_well = transpose(hcat(relative_rate_producer_well...))

        rate_production_wells = vcat([collect(record[2:2*n_wells_prod+1])' for record in last_n_records]...)

        field_production_rates = sum(rate_production_wells[:, 1:2:end], dims=2)
        field_production_rates_water = sum(rate_production_wells[:, 2:2:end], dims=2)
        field_injection_rate_water = sum(rate_production_wells, dims=2)
        reward = mean(field_production_rates ./ field_injection_rate_water)
        # println(field_injection_rate)
        # println(field_production_rates)
        # println(field_production_rates_water)
        # day = 86400
        reward2 = sum(field_production_rates) - 0.3*sum(field_production_rates_water) - 0.1*sum(field_injection_rate_water)
        reward2 /= 1.0005^t_total
        # reward2 *= (1.0*day/1e6)
    
        println("current reward: $reward, $reward2")
        total_reward += reward2
    end # while
    println("Final episod reward: $total_reward")
end # let

PreCICE.finalize()
println("DUMMY: Closing Julia solver dummy...")

