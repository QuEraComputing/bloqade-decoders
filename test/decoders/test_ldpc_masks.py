import stim
import numpy as np
import pytest

from bloqade.decoders import BpLsdDecoder, BpOsdDecoder, BeliefFindDecoder


@pytest.mark.parametrize("decoder_cls", [BeliefFindDecoder, BpLsdDecoder, BpOsdDecoder])
def test_ldpc_corrections_select_shots(decoder_cls):
    dem = stim.DetectorErrorModel("error(0.1) D0 L1\nerror(0.1) D1 L0 L1")
    decoder = decoder_cls(dem)
    shots = np.array([[0, 1], [0, 0], [1, 1], [1, 0]], dtype=bool)

    corrections = decoder.decode(shots)
    np.testing.assert_array_equal(np.arange(4)[corrections[:, 0]], [0, 2])
    np.testing.assert_array_equal(np.arange(4)[corrections[:, 1]], [0, 3])
    assert corrections.dtype == np.bool_
    np.testing.assert_array_equal(decoder.decode(shots[2]), [True, False], strict=True)
    np.testing.assert_array_equal(
        decoder.decode(shots[:0]), np.empty((0, 2), dtype=bool), strict=True
    )
