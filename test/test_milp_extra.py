"""Test for an installation with only the milp extra."""

import stim
import numpy as np

from bloqade.decoders import MILPDecoder


def test_milp_extra_decodes_with_default_solver():
    dem = stim.DetectorErrorModel("error(0.2) D0 L0")
    decoder = MILPDecoder(dem)

    # The only possible error flips D0 and L0 together.
    predictions = decoder.decode(np.array([[False], [True]]))
    assert predictions.tolist() == [[False], [True]]
