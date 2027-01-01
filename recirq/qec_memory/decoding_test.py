# Copyright 2026 Google
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     https://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.

from collections.abc import Sequence

import cirq
import numpy as np
import pandas as pd
import pytest
import stim
import stimcirq

import recirq.qec_memory.decoding as qec_decoding

_REPETITION_CODE_KEYS = (
    "0",
    "1",
    "2[0]",
    "2[1]",
    "2[2]",
    "2[3]",
    "3[0]",
    "3[1]",
    "3[2]",
    "3[3]",
    "10",
    "11",
    "12",
)


def _generate_fake_qec_data(
    keys: Sequence[str], error_rate: float, shots: int, rng: np.random.Generator
) -> pd.DataFrame:
    """Generate fake QEC data for testing.

    Args:
        keys: The measurement keys.
        error_rate: The probability with which to add noise.
        shots: The number of shots to use.
        rng: The psueodrandom number generator

    Returns:
        A dataframe of the format returned by Cirq.
    """
    return pd.DataFrame.from_dict(
        {
            key: dict(
                zip(
                    np.arange(shots),
                    rng.choice([0, 1], size=shots, p=[1 - error_rate, error_rate]),
                )
            )
            for key in keys
        }
    )


def test_get_pre_loop_key():
    keys = ["0", "1", "2", "3[0]", "3[1]", "3[2]", "4[0]", "4[1]", "4[2]", "5", "6"]
    assert qec_decoding._get_pre_loop_key(keys) == 2


@pytest.mark.skipif(
    not hasattr(cirq.transformers, "apply_lazy_args_on_circuit_operation"),
    reason="Requires pre-release version of Cirq",
)
def test_get_logical_error_probability():
    rng = np.random.default_rng(0)
    shots = 10
    stim_circuit = stim.Circuit.generated(
        "repetition_code:memory", rounds=5, distance=3
    )
    circuit = stimcirq.stim_circuit_to_cirq_circuit(stim_circuit)
    for error_rate, expected_lep_false, expected_lep_true in zip(
        [0.0, 0.01, 0.1, 0.5],
        [0.0, 0.0, 0.0, 0.7],
        [0.0, 0.0, 0.0, 0.6],
    ):
        data = _generate_fake_qec_data(_REPETITION_CODE_KEYS, error_rate, shots, rng)
        assert (
            qec_decoding.get_logical_error_probability(data, circuit, 0.001)
            == expected_lep_false
        )
        assert (
            qec_decoding.get_logical_error_probability(
                data, circuit, 0.001, decompose_errors=False
            )
            == expected_lep_false
        )
        assert (
            qec_decoding.get_logical_error_probability(
                data, circuit, 0.001, decompose_errors=True
            )
            == expected_lep_true
        )
        per_obs_lep = qec_decoding.get_logical_error_probability(
            data, circuit, 0.001, per_observable=True
        )
        assert isinstance(per_obs_lep, np.ndarray)
        assert per_obs_lep.shape == (1,)
        np.testing.assert_array_equal(per_obs_lep, np.array([expected_lep_false]))


@pytest.mark.skipif(
    not hasattr(cirq.transformers, "apply_lazy_args_on_circuit_operation"),
    reason="Requires pre-release version of Cirq",
)
def test_get_logical_error_probability_no_observables():
    rng = np.random.default_rng(0)
    shots = 10
    stim_circuit = stim.Circuit.generated(
        "repetition_code:memory", rounds=5, distance=3
    )
    stim_circuit_no_obs = stim.Circuit()
    for inst in stim_circuit:
        if inst.name != "OBSERVABLE_INCLUDE":
            stim_circuit_no_obs.append(inst)
    circuit_no_obs = stimcirq.stim_circuit_to_cirq_circuit(stim_circuit_no_obs)
    data = _generate_fake_qec_data(_REPETITION_CODE_KEYS, 0.1, shots, rng)

    hardware_stim_circuit = qec_decoding.cirq_to_stim_hardware_circuit(circuit_no_obs)
    _, obs_arr = qec_decoding.extract_detection_events(data, hardware_stim_circuit)
    assert obs_arr.shape == (shots, 0)

    with pytest.raises(ValueError, match="at least one observable"):
        qec_decoding.get_logical_error_probability(data, circuit_no_obs, 0.001)
    with pytest.raises(ValueError, match="at least one observable"):
        qec_decoding.get_logical_error_probability(
            data, circuit_no_obs, 0.001, per_observable=True
        )


@pytest.mark.skipif(
    not hasattr(cirq.transformers, "apply_lazy_args_on_circuit_operation"),
    reason="Requires pre-release version of Cirq",
)
def test_get_logical_error_probability_multi_observable():
    # Combine the distance-3 repetition code (observable 0, final data keys
    # "10", "11", "12") with an independent 3-qubit repetition block
    # (observable 1, data keys "13", "14", "15") so the two logical observables
    # can fail independently.
    keys = [*_REPETITION_CODE_KEYS, "13", "14", "15"]
    stim_circuit = stim.Circuit.generated(
        "repetition_code:memory", rounds=5, distance=3
    )
    stim_circuit.append("R", [5, 6, 7])
    stim_circuit.append("M", [5, 6, 7])
    stim_circuit.append("DETECTOR", [stim.target_rec(-3), stim.target_rec(-2)])
    stim_circuit.append("DETECTOR", [stim.target_rec(-2), stim.target_rec(-1)])
    stim_circuit.append("OBSERVABLE_INCLUDE", [stim.target_rec(-1)], 1)
    circuit = stimcirq.stim_circuit_to_cirq_circuit(stim_circuit)

    shots = 5
    data_noiseless = pd.DataFrame(0, index=np.arange(shots), columns=keys)
    assert (
        qec_decoding.get_logical_error_probability(data_noiseless, circuit, 0.001)
        == 0.0
    )
    np.testing.assert_array_equal(
        qec_decoding.get_logical_error_probability(
            data_noiseless, circuit, 0.001, per_observable=True
        ),
        np.array([0.0, 0.0]),
    )

    # Construct 5 deterministic shots covering all combinations of logical errors
    # as well as correctable single-qubit errors on each observable's qubit:
    #   shot 0: no errors -> decoded [0, 0]
    #   shot 1: logical flip on obs 0 + correctable single error on obs 1 -> [1, 0]
    #   shot 2: logical flip on obs 1 -> [0, 1]
    #   shot 3: correctable single error on obs 0 + logical flip on obs 1 -> [0, 1]
    #   shot 4: logical flip on both -> [1, 1]
    data = data_noiseless.copy()
    data.loc[1, ["10", "11", "12", "15"]] = 1
    data.loc[2, ["13", "14", "15"]] = 1
    data.loc[3, ["12", "13", "14", "15"]] = 1
    data.loc[4, ["10", "11", "12", "13", "14", "15"]] = 1

    joint_lep = qec_decoding.get_logical_error_probability(data, circuit, 0.001)
    per_obs_lep = qec_decoding.get_logical_error_probability(
        data, circuit, 0.001, per_observable=True
    )
    assert isinstance(joint_lep, float)
    assert joint_lep == 0.8
    assert isinstance(per_obs_lep, np.ndarray)
    assert per_obs_lep.shape == (2,)
    np.testing.assert_array_equal(per_obs_lep, np.array([0.4, 0.6]))
