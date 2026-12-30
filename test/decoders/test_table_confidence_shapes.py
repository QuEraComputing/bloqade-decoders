import stim
import numpy as np
import pytest

from bloqade.decoders import TableDecoder

from .conftest import simple_dem


def test_table_confidence_single_empty_syndrome():
    decoder = TableDecoder(stim.DetectorErrorModel("error(1) L0"), num_shots=4)
    correction, score = decoder.decode_confidence(np.empty(0, dtype=bool))

    np.testing.assert_array_equal(correction, [True])
    assert isinstance(score, float)
    assert score == 1.0


@pytest.mark.parametrize("shots", [0, 1, 3])
def test_table_confidence_zero_detector_batch(shots):
    decoder = TableDecoder(stim.DetectorErrorModel("error(1) L0"), num_shots=4)
    corrections, scores = decoder.decode_confidence(np.empty((shots, 0), dtype=bool))

    np.testing.assert_array_equal(corrections, np.ones((shots, 1), dtype=bool))
    np.testing.assert_array_equal(scores, np.ones(shots))


@pytest.mark.parametrize("shape", [(4,), (2, 1), (2, 3), (0, 1), (), (1, 1, 2)])
@pytest.mark.parametrize(
    "decode", [TableDecoder.decode, TableDecoder.decode_confidence]
)
def test_table_rejects_invalid_detector_shape(decode, shape):
    decoder = TableDecoder.instantiate(simple_dem())
    bits = np.zeros(shape, dtype=bool)

    with pytest.raises(ValueError, match="2 detector bits per shot"):
        decode(decoder, bits)


def test_table_confidence_preserves_nonempty_syndromes():
    decoder = TableDecoder.instantiate(simple_dem())
    decoder.update_det_obs_counts(
        np.array([[1, 0, 1], [1, 0, 1], [1, 0, 0], [0, 0, 0]], dtype=bool)
    )
    bits = np.array([[0, 0], [1, 0], [0, 1], [1, 0]], dtype=bool)
    corrections, scores = decoder.decode_confidence(bits)

    np.testing.assert_array_equal(corrections, [[False], [True], [False], [True]])
    np.testing.assert_allclose(scores, [1.0, 2 / 3, 0.0, 2 / 3])

    empty_corrections, empty_scores = decoder.decode_confidence(bits[:0])
    assert empty_corrections.shape == (0, 1)
    assert empty_scores.shape == (0,)
