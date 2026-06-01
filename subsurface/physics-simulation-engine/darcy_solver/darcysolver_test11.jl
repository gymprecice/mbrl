
using DelimitedFiles

# # speedup loading
# # using PackageCompiler
# # create_sysimage(:JutulDarcy; sysimage_path="JutulDarcy.so")
# using PackageCompiler
# create_sysimage([:JutulDarcy, :Jutul]; sysimage_path="darcy_sysimage.so", precompile_execution_file="darcysolver_test6.jl")
# julia --sysimage darcy_sysimage.so
# 09042024: before compilation, I removed GLMakie 
# using Pkg
# Pkg.rm("GLMakie")

# load the Darcy solver code
include("darcysolver_base11.jl")


model, sim, state0, config, total_pore_volume = define_model()
println("Finished model setup: total pore volume $total_pore_volume")
prev_end_timestep = 0
#reward = mean(state0[:Reservoir][:Saturations][2, :])
#println("initial reward: $reward")  # no water at all
control_vec_inj = Array{Float64}(undef, n_wells_inj)
control_vec_prod = Array{Float64}(undef, n_wells_prod)

n_timesteps_total = 12*4*30  # in month

dt = 90 # 3 months
n_timesteps = 90
t_total = 0
total_reward = 0

rewards_vect = []
while t_total < 2*n_timesteps_total

    # advance the darcy solver in time with new controls
    # if t_total == 0
    #     control_vec_inj[:] .= 1 # rand(n_wells_inj)
    #     control_vec_prod[:] .= 1 # rand(n_wells_prod)
    # else
    #     control_vec_inj[:] =  [1, 0., 0., 1] # rand(n_wells_inj)
    #     control_vec_prod[:] = [1, 1.0, 0.1, 1]
    # end
    # control_vec_inj[:] =  [1.0, 1.0] # rand(n_wells_inj)
    # # control_vec_prod[:] = [1.0, 0.0, 0.0, 0.0]
    # # control_vec_prod[:] .= 1
    # control_vec_prod[:] = [1.0, 0.0, 0.0, 1.0, 1.0, 0.0, 0.0, 1.0]
    
    control_vec_inj[:] .= 1.0
    control_vec_prod[:] .= 1.0

    println("control_vec_inj: $control_vec_inj")
    println("control_vec_prod: $control_vec_prod")
    
    # implicit assumption: 
    # max single well injection rate = 2 * total_pore_volume/n_timesteps_total
    wells_states, states, report_time = simulate_period(
            control_vec_inj, control_vec_prod, 
            n_timesteps, n_timesteps_total, total_pore_volume,
            model, sim, config;
            restart=false,
            doplot=false,
            plot_filename="$((t_total+dt)*1).pdf");
    println("Finished simulation till $n_timesteps, $prev_end_timestep")
    # println("$report_time, $(sum(control_vec_inj))")

    rate_production_wells = get_production_rates(wells_states)
    bhp_injection_wells = get_bhp_wells(wells_states)
    
    current_timesteps = repeat([1.0]*day, n_timesteps)
    current_timesteps = cumsum(current_timesteps)/day
    current_timesteps .+= prev_end_timestep
    global prev_end_timestep = current_timesteps[end]

    observations = hcat(rate_production_wells, bhp_injection_wells)
    write_and_append(obs_file_name, current_timesteps, observations, overwrite=false)

    # sum(relative_rate_producer_well[1:2:end], dims=2)

    # reward = mean(sum(rate_production_wells[1:2:end], dims=2) ./ sum(rate_production_wells, dims=2))
    field_production_rates = sum(rate_production_wells[:, 1:2:end], dims=2)
    field_production_rates_water = sum(rate_production_wells[:, 2:2:end], dims=2)
    field_injection_rate_water = sum(rate_production_wells, dims=2)
    # println(field_production_rates)
    # println(field_production_rates_water)
    # println(field_injection_rate_water)

    reward = mean(field_production_rates ./ field_injection_rate_water)
    # println(field_injection_rate)
    # println(field_production_rates)
    # println(field_production_rates_water)
    reward2 = sum(field_production_rates) - 0.3*sum(field_production_rates_water) - 0.1*sum(field_injection_rate_water)
    # reward2 *= (1.0*day/1e6)
    # reward2 /= 1.0005^t_total

    global t_total += dt
    global total_reward += reward2 
    push!(rewards_vect, reward2) 

    println("current reward: $reward, $reward2")

end

writedlm("vanilla_rewards.csv", rewards_vect, ',')

println("DUMMY: Closing Julia solver dummy... avrg reward: $(total_reward*dt/t_total)")

