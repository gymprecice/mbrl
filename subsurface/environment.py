import logging
import math
from os.path import join
from typing import Dict, List, Optional, Tuple, TypeVar

import gymnasium as gym
import numpy as np
from time import sleep
from gymprecice.utils.constants import FILE_ACCESS_SLEEP_TIME
from gymprecice.core import Adapter
from gymprecice.utils.fileutils import open_file
import precice
from precice import (
    action_read_iteration_checkpoint,
    action_write_initial_data,
    action_write_iteration_checkpoint,
)

logger = logging.getLogger(__name__)
logger.setLevel(level=logging.INFO)


def _parse_obs_lines(line_string):
    if len(line_string) == 0:
        # print('line of length zero')
        return False, None, 0, None
    if line_string[0] == "#" or line_string.split()[0] == "Time":
        is_comment = True
        return is_comment, None, 0, None

    is_comment = False

    floats_list = []
    for value in line_string.split(','):
        try:
            floats_list.append(float(value))
        except ValueError:
            # Here you can decide what to do with the value that can't be converted
            # For example, you could append a default value or just skip it
            print(f"Skipping invalid value: {value}")

    # ensure we have a time stamp and at least a list for [1:]
    if len(floats_list) <= 2:
        return False, None, 0, None

    num_obs = len(floats_list) - 1
    # comment or not, time idx, number of probes, probe values
    return is_comment, floats_list[0], num_obs, floats_list[1:]


def _read_obs_line(filehandler, n_expected):
    """Read the latest line from a dynamic file written by solver

    Args:
        filehandler (TextIO): file handler to an OpenFOAM function object file.
        n_expected (int): number of data columns (excluding the time column) written by solver.
    """
    file_pos = filehandler.tell()
    line_text = filehandler.readline()
    is_comment, time_idx, n_obs, obs_data = _parse_obs_lines(line_text.strip())
    if not is_comment and n_obs != n_expected and line_text != "\n":
        filehandler.seek(file_pos)
        sleep(FILE_ACCESS_SLEEP_TIME)
    return is_comment, time_idx, n_obs, obs_data


class Darcy2DEnv(Adapter):
    r"""An AFC environment for jet cylinder control.

    ## Description
    This environment corresponds to the DRL-based control case described by Rabault, Jean, et al. in
    ["Artificial neural networks trained through deep reinforcement learning discover control strategies for active flow control"](https://doi.org/10.1017/jfm.2019.62).
    We control flow rate of a synthetic jet attached to the poles of a rigid cylinder immersed in a two-dimensional incompressible channel flow.
    The goal is to reduce drag forces acting on the cylinder.

    ## Action Space
    The action is a `ndarray` with shape `(1,)` which can take values in the range of `[-2.5e-4, 2.5e-4]` with the value corresponding to
    the control flow rate of the synthetic jet.
    **Note**: Each control action (flow rate of the synthetic jet) is smoothly and linearly distributed over `self.action_interval` simulation time steps.

    ## Observation Space
    The observation is a `ndarray` with shape `(151,)` which can take values in the range of `[-Inf, Inf]` with the values corresponding to
    pressure sensor probes allocated within the flow filed.

    ## Rewards
    Since the goal is to keep the drag forces acting on the cylinder as minimum as possible, a reward is defined based on the following relation:
    reward = <Cd> - 0.2 * |<Cl>|, where <Cd> and <Cl> are respectively drag and lift coefficients of the cylinder averaged over the latest 0.335 s simulation time.
    including the termination step, is allotted. The threshold for rewards is 500 for v1 and 200 for v0.

    ## Episode End
    The episode ends after two seconds of flow field simulation.

    Args:
        Adapter: gymprecice adapter super-class
    """

    def __init__(self, options: dict = None, idx: int = 0) -> None:
        """Environment constructor.

        Args:
            options: a dictionary containing the information within gymprecice-config.json. It is a return of `gymprecice.utils.fileutils.make_result_dir` method called within the controller algorithm.
            idx: environment index.
        """
        super().__init__(options, idx)

        self._min_jet_rate = 0
        self._max_jet_rate = 1
        self.n_wells_inj = 2
        self.n_wells_prod = 6
        self._n_obs = 3 * self.n_wells_prod + 1 * self.n_wells_inj
        self._n_controlled_wells = self.n_wells_prod + self.n_wells_inj
        self._previous_action = None
        self._latest_available_sim_time = 0
        self._reward_lookback_len = 90
        # use the data her to normalize the rewards
        # self._vanillarewards_array = np.loadtxt("darcy_solver/vanilla_rewards.csv")
        self.action_space = gym.spaces.Box(
            low=self._min_jet_rate,
            high=self._max_jet_rate,
            shape=(self._n_controlled_wells,),
            dtype=np.float32,
        )

        self.observation_space = gym.spaces.Box(
            low=-np.inf, high=np.inf, shape=(self._n_obs,), dtype=np.float32
        )

        self._observation_info = {
            "n_obs": self._n_obs,  # number of fields to read
            "file_path": f"/observations.txt",
            "file_handler": None,
            "data": None,  # live data for the controlled period (t > self._latest_available_sim_time)
        }

        self._reward_info = {
            "file_path": "",
            "file_handler": None,
            "data": None,  # live data for the controlled period (t > self._latest_available_sim_time)
        }

        self._darcy_solver_path = join(self._env_path, 'darcy_solver')

        # sending actions over three virtual vertices
        numberOfVertices = self._n_controlled_wells  # specify the number of vertices

        # usually we obtain the dimensions by calling PreCICE.getDimensions()
        # but we call the precice init much later
        dimensions = 2  # specify the dimensions
        # Creating an uninitialized array. In Python, we typically initialize arrays for clarity.
        vertices = np.empty((numberOfVertices, dimensions))

        for i in range(numberOfVertices):  # Python uses 0-based indexing
            for j in range(dimensions):
                vertices[i, j] = i + 1  # Adding 1 to match Julia's 1-based indexing behavior

        solver_interface_patches = ["wells"]

        action_patch = []
        self.action_patch_geometric_data = {}
        for interface in self._controller_config["write_to"]:
            if interface in solver_interface_patches:
                action_patch.append(interface)

        action_patch_coords = {}
        action_patch_coords["wells"] = vertices

        observation_patch = []
        observation_patch_coords = {}

        patch_coords = {
            "read_from": observation_patch_coords,
            "write_to": action_patch_coords,
        }

        self._set_precice_vectices(patch_coords)
        # use these values to substract avrg reward

    @property
    def n_obs(self):
        """Get the number of pressure probes."""
        return self._n_obs

    @n_obs.setter
    def n_obs(self, value):
        """Set the number of pressure probes."""
        self._n_obs = value
        self._observation_info["_n_obs"] = value
        self.observation_space = gym.spaces.Box(
            low=-np.inf, high=np.inf, shape=(value,), dtype=np.float32
        )

    @property
    def min_jet_rate(self):
        """Get the minimum flow rate of the synthetic jet."""
        return self._min_jet_rate

    @min_jet_rate.setter
    def min_jet_rate(self, value):
        """Set the minimum flow rate of the synthetic jet."""
        self._min_jet_rate = value
        self.action_space = gym.spaces.Box(
            low=value, high=self._max_jet_rate, shape=(1,), dtype=np.float32
        )

    @property
    def max_jet_rate(self):
        """Get the maximum flow rate of the synthetic jet."""
        return self._max_jet_rate

    @max_jet_rate.setter
    def max_jet_rate(self, value):
        """Set the maximum flow rate of the synthetic jet."""
        self._max_jet_rate = value
        self.action_space = gym.spaces.Box(
            low=self._min_jet_rate, high=value, shape=(1,), dtype=np.float32
        )

    @property
    def latest_available_sim_time(self):
        """Get the starting time of the flow field simulation."""
        return self._latest_available_sim_time

    @latest_available_sim_time.setter
    def latest_available_sim_time(self, value):
        """Set the starting time of the flow field simulation."""
        if value == 0.0:
            value = int(value)

    def _get_action(self, action, write_var_list):
        write_data = {'control-values-wells': action}
        return write_data

    def _close_external_resources(self):
        # close probes and forces files
        try:
            if self._observation_info["file_handler"] is not None:
                self._observation_info["file_handler"].close()
                self._observation_info["file_handler"] = None
            if self._reward_info["file_handler"] is not None:
                self._reward_info["file_handler"].close()
                self._reward_info["file_handler"] = None
        except Exception as err:
            logger.error("Can't close probes/forces file")
            raise err

    def _get_observation(self, read_data, read_var_list):
        self._read_obs_from_file()

        assert self._observation_info["data"], "obs-data is empty!"
        obs_data = self._observation_info["data"]

        latest_time_data = np.array(
            obs_data[-1][2]
        )  # only the last timestep and remove the time and size columns

        return np.stack(latest_time_data, axis=0)

    def _get_reward(self):

        assert self._observation_info["data"], "observations is empty!"
        obs_data = self._observation_info["data"]
        # print(obs_data)
        time_indices = np.array([sublist[0] for sublist in obs_data])
        obs_data_np = np.array([sublist[2] for sublist in obs_data])

        # print(obs_data_np)
        # all_obs = np.array(self._reward_info["data"])
        # simply we either want to have higher produced contaminant saturations over the last control step
        # sum over all production wells and then avrg over time
        # reward = np.mean(obs_data_np[-self._reward_lookback_len:, :self.n_wells_prod].sum(axis=-1))
        # print(obs_data_np[-self._reward_lookback_len:, :2*self.n_wells_prod])
        rate_production_wells = obs_data_np[-self._reward_lookback_len:, :2 * self.n_wells_prod]

        field_production_rates = rate_production_wells[:, 0::2].sum(axis=-1)
        field_production_rates_water = rate_production_wells[:, 1::2].sum(axis=-1)
        field_injection_rate_water = rate_production_wells.sum(axis=-1)
        # print(time_indices[-self._reward_lookback_len:], field_production_rates, field_production_rates_water, field_injection_rate_water)

        reward = np.mean(field_production_rates / field_injection_rate_water)
        # println(field_injection_rate)
        # println(field_production_rates)
        # println(field_production_rates_water)
        # day = 86400
        reward2 = np.sum(field_production_rates) - 0.3 * np.sum(field_production_rates_water) - 0.1 * np.sum(
            field_injection_rate_water)
        # reward2 *= (1.0*day/1e6)
        # print(f"{np.sum(field_production_rates)}, {np.sum(field_production_rates_water)}, {np.sum(field_injection_rate_water)}")
        # print(f"Python env print -- current rewards: {reward}, {reward2}")
        print(f"Python env print -- self._time_window: {self._time_window}")
        # print(f"Python env print -- _vanillarewards_array at current time: {self._vanillarewards_array[self._time_window-1]}")

        # new_reward = 100*(reward2 - self._vanillarewards_array[self._time_window-1])
        t_total = self._dt * (self._time_window - 1)
        # new_reward = reward2 / (1.0005**t_total)
        new_reward = reward2

        print(f"Python env print -- new reward {new_reward}")

        return new_reward

    # read probes and read_rewards are very similar -- eliminate redundancy
    def _read_obs_from_file(self):
        # sequential read of a single line (last line) of probes file at each RL-Gym step
        data_path = f"{self._darcy_solver_path}{self._observation_info['file_path']}"

        logger.debug(f"reading obs from: {data_path}")

        if self._observation_info["file_handler"] is None:
            file_object = open_file(data_path)
            self._observation_info["file_handler"] = file_object
            self._observation_info["data"] = []

        new_time_stamp = True
        latest_time_stamp = self._t + self._latest_available_sim_time
        if self._observation_info["data"]:
            new_time_stamp = self._observation_info["data"][-1][0] != latest_time_stamp

        if new_time_stamp:
            time_stamp = -1  # changed from 0 to -1, to allow for reading obs at time 0
            while not math.isclose(
                    time_stamp, 1.0 * latest_time_stamp
            ):  # read till the end of a time-window
                while True:
                    is_comment, time_stamp, n_probes, probes_data = _read_obs_line(
                        self._observation_info["file_handler"],
                        self._observation_info["n_obs"],
                    )
                    # print(is_comment, time_stamp, n_probes, probes_data)
                    # print(time_stamp, 1.0*latest_time_stamp)
                    # print(n_probes, self._observation_info["n_obs"])
                    if (
                            not is_comment
                            and n_probes == self._observation_info["n_obs"]
                    ):
                        break
                self._observation_info["data"].append(
                    [time_stamp, n_probes, probes_data]
                )
            assert math.isclose(
                time_stamp, 1.0 * latest_time_stamp
            ), f"Mismatched time data: {time_stamp} vs {self._t}"

    # redefine this function to avoid first uncontrolled time-step forward
    def _init_precice(self) -> None:
        """Couple the physics simulation engine and the controller via preCICE, and runs the physics simulation engine one-step forward."""
        assert self._interface is None, "preCICE-interface re-initialisation attempt!"
        assert self._controller is not None, "Can't find the controller name!"
        assert (
                self._read_var_list is not None
        ), "Can't find list of variables to be read!"
        assert (
                self._write_var_list is not None
        ), "Can't find list of variables to be written!"
        assert (
                self._vertex_coords_np is not None
        ), "Can't find vertecies of controlled boundaries (actuators)!"

        self._time_window = 0
        self._mesh_id = {}
        self._vertex_coords = {}
        self._vertex_ids = {}
        self._read_ids = {}
        self._write_ids = {}
        mesh_name = self._controller["mesh_name"]

        self._interface = precice.Interface("Controller", self._precice_config, 0, 1)

        # (1) set spatial mesh coupling data
        mesh_id = self._interface.get_mesh_id(mesh_name)
        self._mesh_id[mesh_name] = mesh_id

        for (
                key,
                value,
        ) in self._vertex_coords_np.items():
            vertex_ids = self._interface.set_mesh_vertices(mesh_id, value)
            self._vertex_ids[key] = vertex_ids
            self._vertex_coords[key] = value

        # (2) establish connection with physics simulation engine
        self._dt = self._interface.initialize()

        # (3) set read/write coupling data
        mesh_name = self._controller["mesh_name"]
        for read_var in self._read_var_list:
            self._read_ids[read_var.rpartition("-")[0]] = self._interface.get_data_id(
                read_var.rpartition("-")[0], self._mesh_id[mesh_name]
            )
        for write_var in self._write_var_list:
            self._write_ids[write_var.rpartition("-")[0]] = self._interface.get_data_id(
                write_var.rpartition("-")[0], self._mesh_id[mesh_name]
            )
        if self._interface.is_action_required(action_write_initial_data()):
            self._interface.mark_action_fulfilled(action_write_initial_data())

        # (4) start the first time-window by taking an uncontrolled time-step forward
        # TODO: add a condition instead of commenting the line below
        # self._t = self._dt
        # self._interface.initialize_data()
        self._t = 0  # because we are not taking a uncontrolled time-step

        self._is_reset = True

        return self._read()

    def _advance(self, write_data: List[str]) -> None:
        """Communicate boundary field values (obtained from mapping the controller action) with the physics simulation engine, and advances its dynamics one step forwards in time.

        Args:
            write_data (List[str]): list of variable names that their values need to be communicated with the physics simulation engine via preCICE.
        """
        assert self._interface is not None, "Set preCICE interface!"
        read_data = {}
        if self._interface.is_action_required(action_write_iteration_checkpoint()):
            while True:
                self._interface.mark_action_fulfilled(
                    action_write_iteration_checkpoint()
                )
                self._write(write_data)
                print(f"dt before advance {self._dt}")
                self._dt = self._interface.advance(self._dt)
                print(f"dt after advance {self._dt}")

                read_data = self._read()
                self._interface.mark_action_fulfilled(
                    action_read_iteration_checkpoint()
                )
                if self._interface.is_time_window_complete():
                    break
        else:
            self._write(write_data)
            self._dt = self._interface.advance(self._dt)
            read_data = self._read()

        # increase the time before reading the probes/forces for internal consistency checks
        if self._interface.is_time_window_complete():
            self._time_window += 1
            self._t += self._dt  # increment to be able to read the last timestep

        # if self._interface.is_coupling_ongoing():
        #     self._t += self._dt

        # dummy advance to finalize time-window and coupling status
        if (
                math.isclose(self._t, self._episode_end_time)
                and self._interface.is_coupling_ongoing()
        ):
            if self._interface.is_action_required(action_write_iteration_checkpoint()):
                while True:
                    self._interface.mark_action_fulfilled(
                        action_write_iteration_checkpoint()
                    )
                    self._interface.advance(self._dt)
                    self._interface.mark_action_fulfilled(
                        action_read_iteration_checkpoint()
                    )

                    if self._interface.is_time_window_complete():
                        break
            else:
                self._interface.advance(self._dt)

        return read_data    