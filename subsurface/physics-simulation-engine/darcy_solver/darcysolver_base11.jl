# now we define the Darcy solver
using JutulDarcy, Jutul
using NPZ # loading the permeability from python npz file
using Statistics
using CairoMakie

# # speedup loading
# # using PackageCompiler
# # create_sysimage(:JutulDarcy; sysimage_path="JutulDarcy.so")
# using PackageCompiler
# create_sysimage(["JutulDarcy", "Jutul", "NPZ", "CairoMakie", "PreCICE"]; sysimage_path="darcysysimage_p.so", precompile_execution_file="darcysolver_7.jl")

# # julia --sysimage JutulDarcy.so


Darcy, bar, kg, meter, day = si_units(:darcy, :bar, :kilogram, :meter, :day)
# problem dimesions
nx = ny = 60
nz = 1
perm_filename = "permfield_5.npz"

Dx = Dy = 2000.0 * meter
Dz = 10.0 * meter
porosity = 0.2

n_wells_prod = 6
n_wells_inj = 2
# helper functions for plotting
to_2d(x, nx) = reshape(vec(x), nx, nx)
get_sat(state, nx) = to_2d(state[:Saturations][2, :], nx)
get_pressure(state, nx) = to_2d(state[:Pressure], nx)

# initialize the observations exchange file
obs_file_name = "observations.txt"
open(obs_file_name, "w") do file
    write(file, "# Observations: relative rate at production well, then bhp at all injection wells.\n")
    # initial state is 200 bar = 200 * 1e5
    # if we have 2 wells then 1
    values = [0, fill(1.0, 2*n_wells_prod)..., fill(2.0e7, n_wells_inj)..., fill(2.0e7, n_wells_prod)...]
    line = join(values, ", ") * "\n"
    write(file, line)
end

# See https://sintefmath.github.io/JutulDarcy.jl/dev/examples/five_spot_ensemble/
function define_model(doplot=false)

    mesh = CartesianMesh((nx, ny, nz), (Dx, Dy, Dz))
    # K = perm_kozeny_carman.(porosity)
    # K = (npzread(perm_filename)["data"] .- 1.0) / 4.0  .+ 6.5
    K = (npzread(perm_filename)["data"] .- 1.0) / 3.0  .+ 5.5

    K = K[1:nx, 1:ny]

    # K = exp.(K) .* 10 .- 8
    if doplot
        fig = Figure(size=(400, 300))
        h = nothing
        ax = Axis(fig[1, 1])
        h = contourf!(ax, K) # to_2d(K))
        xlims!(ax, 1, nx)
        ylims!(ax, 1, ny) 

        Colorbar(fig[1, end+1], h; label="log-Permeability (mD)")
        # display(fig)
        plot_file_name = "perm_plot.pdf"
        save(plot_file_name, fig)
    end
    K = vec(exp.(K)*Darcy./1000) 

    domain = reservoir_domain(mesh, permeability = K, porosity = porosity)

    inj_wells_vector = Vector{Any}()
    for i_idx in 1: n_wells_inj
        well_name = Symbol("Injector$i_idx")
        well_cell_idx = 1 + (i_idx-1) * cld(nx-1, (n_wells_inj-1))
        if well_cell_idx > nx
            well_cell_idx = nx
        end
        # inj_well = setup_vertical_well(domain, well_cell_idx, ny, name = well_name);  # function perforates all layers in the model
        inj_well = setup_well(domain, [(well_cell_idx, div(ny,2), 1)], name = well_name);
        push!(inj_wells_vector, inj_well)
    end

    inj_wells_vector = Vector{Any}()
    well_name = Symbol("Injector1")
    inj_well = setup_well(domain, [(15, 30, 1)], name = well_name);
    push!(inj_wells_vector, inj_well)

    well_name = Symbol("Injector2")
    inj_well = setup_well(domain, [(45, 30, 1)], name = well_name);
    push!(inj_wells_vector, inj_well)

    prod_wells_vector = Vector{Any}()
    n_wells_per_edge = div(n_wells_prod, 2)
    for p_idx in 1:n_wells_per_edge
        well_name = Symbol("Producer$p_idx")
        well_cell_idx = 1 + (p_idx-1) * cld(nx-1, (n_wells_per_edge-1))
        if well_cell_idx > nx
            well_cell_idx = nx
        end
        # prod_well = setup_vertical_well(domain, well_cell_idx, 1, name = well_name); #  function perforates all layers in the model
        prod_well = setup_well(domain, [(well_cell_idx, 1, 1)], name = well_name);
        println("$well_cell_idx")
        push!(prod_wells_vector, prod_well)
    end
    
    for p_idx in 1:n_wells_per_edge
        well_name = Symbol("Producer$(p_idx+n_wells_per_edge)")
        well_cell_idx = 1 + (p_idx-1) * cld(nx-1, (n_wells_per_edge-1))
        if well_cell_idx > nx
            well_cell_idx = nx
        end
        # prod_well = setup_vertical_well(domain, well_cell_idx, 1, name = well_name); #  function perforates all layers in the model
        prod_well = setup_well(domain, [(well_cell_idx, ny, 1)], name = well_name);
        println("$well_cell_idx")
        push!(prod_wells_vector, prod_well)
    end
    # println(prod_wells_vector)


    # println(prod_wells_vector)


    phases = (LiquidPhase(), AqueousPhase())
    rhoL = 850.0
    rhoW = 1020.0
    rhoS = [rhoL, rhoW] .* kg/meter^3
    sys = ImmiscibleSystem(phases, reference_densities = rhoS)
    # ### Creating the model
    # The same fluid system can be used for both flow inside the wells and the
    # reservoir. JutulDarcy treats wells as first-class citizens and models flow
    # inside the well bore using the same fluid description as the reservoir, with
    # modified equations to account for the non-Darcy velocities. We call the
    # utility function that sets up all of this for us:
    visL = 3.2e-3 # Pascal second 1 cp = 0.001 Pa.s
    visW = 0.4e-3 # 1 cp = 0.001 Pa.s (Pascal second)
    parameters = Dict(:Reservoir=>Dict(:PhaseViscosities=>[visL, visW]))
    model, parameters = setup_reservoir_model(domain, sys, wells = [inj_wells_vector..., prod_wells_vector...], parameters=parameters)
    # model, parameters = setup_reservoir_model(domain, sys, wells = [inj_wells_vector..., prod_wells_vector...])

    c = [1e-6/bar, 1e-6/bar] # 1e-4/bar]
    ρ = ConstantCompressibilityDensities(p_ref = 1*bar, density_ref = rhoS, compressibility = c)
    kr = BrooksCoreyRelativePermeabilities(sys, [2.0, 2.0])
    replace_variables!(model, PhaseMassDensities = ρ, RelativePermeabilities = kr);

    state0 = setup_reservoir_state(model, Pressure = 350*bar, Saturations = [1.0, 0.0])

    total_pore_volume = Dx*Dx*Dz*porosity # 1 PVI if average porosity is 0.2
    sim, config = setup_reservoir_simulator(model, state0, parameters)
    
    return model, sim, state0, config, total_pore_volume
end


function simulate_period(
        control_vec_inj, control_vec_prod, 
        n_timesteps, n_timesteps_total, total_pore_volume,
        model, sim, config; 
        restart=false,
        doplot=false,
        plot_filename=nothing)
    
    @assert length(control_vec_inj) == n_wells_inj "The size of control_vec_inj must be equal to n_wells_inj."
    @assert length(control_vec_prod) == n_wells_prod "The size of control_vec_inj must be equal to n_wells_prod."

    controls = Dict()
    rhoW = model[:Reservoir].system.rho_ref[2]
    
    max_injection_well_rate = 2 * total_pore_volume/(1.0*day*n_timesteps_total)/n_wells_inj

    for i in eachindex(control_vec_inj)
        injector_name = Symbol("Injector$i")
        if control_vec_inj[i] == 0
            controls[injector_name] = DisabledControl() # I_ctrl_close
        elseif control_vec_inj[i] > 0 && control_vec_inj[i] <= 1
            rate_target_open = TotalRateTarget(control_vec_inj[i]*max_injection_well_rate)
            I_ctrl_partial_open = InjectorControl(rate_target_open, [0.0, 1.0], density = rhoW)
            controls[injector_name] = I_ctrl_partial_open
        else
            throw(ErrorException("Injector controls should be between 0 or 1 $(control_vec_inj[i])"))
        end
    end

    max_production_rate = sum(control_vec_inj)*max_injection_well_rate

    if isapprox(sum(control_vec_prod), 0; atol=1e-8, rtol=0)
        control_vec_prod .+= 1e-6
    end
    control_vec_prod ./= sum(control_vec_prod)

    for i in eachindex(control_vec_prod)
        producer_name = Symbol("Producer$i")

        if control_vec_prod[i] < 1e-16
            controls[producer_name] = DisabledControl() # I_ctrl_close
        elseif control_vec_prod[i] > 0 && control_vec_prod[i] <= 1
            rate_target_open = TotalRateTarget(-control_vec_prod[i]*max_production_rate)
            I_ctrl_partial_open = ProducerControl(rate_target_open)
            controls[producer_name] = I_ctrl_partial_open
        else
            throw(ErrorException("Injector controls should be between 0 or 1 $(control_vec_prod[i])"))
        end

        # if control_vec_prod[i] >= 0 && control_vec_prod[i] <= 1
        #     # target is between (50 bar and 100 bars), and the reserviour is at 200 bar initially
        #     # scaled_bhp_control = (290 + control_vec_prod[i]*50)*bar
        #     scaled_bhp_control = (350 - control_vec_prod[i]*100)*bar # min pressure for 1 control value

        #     # println(scaled_bhp_control)
        #     bhp_target = BottomHolePressureTarget(scaled_bhp_control)
        #     controls[producer_name] = ProducerControl(bhp_target)
        # else
        #     throw(ErrorException("Producer input controls should be between 0 or 1 $(control_vec_prod[i])"))
        # end

    end

    forces = setup_reservoir_forces(model, control = controls)
    println("Finished setup_reservoir_forces call")
    dt = repeat([1.0]*day, n_timesteps)
    # augment smaller timesteps at the start to aid convergence
    dt = vcat([0.1, 0.2, 0.5] .* day, dt)
    dt[4] -= sum(dt[1:3])

    result = simulate!(sim, dt, forces = forces, config = config, restart = restart, info_level=-1);
    println(result)
    ws, states, report_time = ReservoirSimResult(model, result, forces);
    if doplot == true
        sat_plot_filename = "saturations_" * plot_filename
        nt = length(report_time)
        fig = Figure(size=(1400, 330))
        clim_global = (0, 1)  # Replace with your desired color limits

        ax1 = Axis(fig[1, 1])
        contourf!(ax1, get_sat(states[1], nx); levels=0:0.1:1)
        tightlimits!(ax1)

        ax2 = Axis(fig[1, 2])
        contourf!(ax2, get_sat(states[nt÷2], nx); levels=0:0.1:1)
        tightlimits!(ax2)

        ax3 = Axis(fig[1, 3])
        contourf!(ax3, get_sat(states[nt], nx); levels=0:0.1:1)
        tightlimits!(ax3)

        ax4 = Axis(fig[1, 4])
        h = contourf!(ax4, get_pressure(states[nt], nx)./bar)
        tightlimits!(ax4)
        Colorbar(fig[1, end+1], h; label="pressure")


        # Colorbar(fig[1, end+1]; label="Saturation", limits=clim_global)
        # display(fig)
        save(sat_plot_filename, fig)
    
        fig = Figure(size=(500, n_wells_prod*300))
        x = report_time/day
        for i_idx in 1: n_wells_prod
            well_name = Symbol("Producer$i_idx")
            qw = ws[well_name][:wrat]
            qt = ws[well_name][:rate]
            ql = qt - qw
            ax = Axis(fig[i_idx, 1],
                xlabel = "Time (days)",
                ylabel = "Rate (m³/day)",
                title = "Well production rates")
            lines!(ax, x, abs.(qw).*day, label = "Water")
            lines!(ax, x, abs.(ql).*day, label = "Liquid")
            lines!(ax, x, abs.(qt).*day, label = "Total")
            axislegend(position = :rb)
        end
        prod_plot_filename = "prod_" * plot_filename
        save(prod_plot_filename, fig)
    
    end
    return ws, states, report_time
end

function write_and_append(filename, time_vec, data_vec; overwrite::Bool=false)
    # Ensure the vectors x and qo are of the same length
    if size(time_vec, 1) != size(data_vec, 1)
        error("Error: The length of time_vec (", size(time_vec, 1), ") does not match the length of data_vec (", size(data_vec, 1), "). Both vectors must have the same length.")
    end

    # Determine the mode: overwrite the file if overwrite is true and the file exists
    mode = overwrite && isfile(filename) ? "w" : "a"

    # Open the file in the determined mode
    open(filename, mode) do file
        # Loop through the elements of the vectors
        for idx_ in eachindex(time_vec)
            # Write the ith elements of x and qo to the file, separated by a comma
            # and followed by a newline character
            # write(file, "$(time_vec[idx_]), $(data_vec[idx_, :])\n")
            formatted_data = "$(time_vec[idx_]), " * join(data_vec[idx_, :], ", ")
            write(file, "$formatted_data\n")
        end
        flush(file)  # Ensures that the data is written to the file immediately.
    end
end

# function get_relative_production(ws, max_injection_well_rate)
#     all_outputs = []
#     for p_idx in 1:n_wells_prod
#         # Dynamically generate the producer symbol name
#         producer_symbol = Symbol("Producer$p_idx")
        
#         # Extract the gas and oil rates for the current producer
#         qw = ws[producer_symbol][:wrat]
#         qo = ws[producer_symbol][:lrat]
        
#         # Remove the ramp up steps
#         qw = qw[4:end]
#         qo = qo[4:end]
        
#         # Calculate the output for the current producer
#         # output = qo ./ (qg .+ qo)
#         output = -qo ./ max_injection_well_rate
#         # Append the current output to the list of all outputs
#         push!(all_outputs, output)
#     end
#     return hcat(all_outputs...) # size n_timesteps, n_wells
# end

function get_production_rates(ws)
    # all_outputs = []
    all_outputs = Vector{Any}()

    for p_idx in 1:n_wells_prod
        # Dynamically generate the producer symbol name
        producer_symbol = Symbol("Producer$p_idx")
        
        # Extract the gas and oil rates for the current producer
        qw = -ws[producer_symbol][:wrat]
        ql = -ws[producer_symbol][:lrat]
        qo = ql - qw

        # Remove the ramp up steps
        qw = qw[4:end]
        # ql = ql[4:end]
        qo = qo[4:end]

        # Calculate the output for the current producer
        # output = qo ./ (qw .+ qo)
        # output = -qo ./ max_injection_well_rate
        # output = hcat(-qo, -qg)
        # Append the current output to the list of all outputs
        push!(all_outputs, hcat(qo, qw))
    end
    return hcat(all_outputs...) # size n_timesteps, n_wells
end

function get_bhp_wells(ws)
    wells_bhp = Vector{Any}()
    for i_idx in 1: n_wells_inj
        well_name = Symbol("Injector$i_idx")
        bh = ws[well_name][:bhp]
        push!(wells_bhp, bh[4:end])
    end

    for i_idx in 1: n_wells_prod
        well_name = Symbol("Producer$i_idx")
        bh = ws[well_name][:bhp]
        push!(wells_bhp, bh[4:end])
    end

    return hcat(wells_bhp...)
end
