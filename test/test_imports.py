def test_decoder_exports():
    from bloqade import decoders

    assert hasattr(decoders, "BaseDecoder")
    assert hasattr(decoders, "TesseractDecoder")
    assert hasattr(decoders, "BeliefFindDecoder")
    assert hasattr(decoders, "BpLsdDecoder")
    assert hasattr(decoders, "BpOsdDecoder")
    assert hasattr(decoders, "MWPFDecoder")
    assert hasattr(decoders, "GurobiDecoder")
    assert hasattr(decoders, "TableDecoder")
    assert hasattr(decoders, "dialects")

    assert hasattr(decoders, "Detector")
    assert hasattr(decoders, "DetectorType")
    assert hasattr(decoders, "Observable")
    assert hasattr(decoders, "ObservableType")
    assert hasattr(decoders, "MeasurementResult")
    assert hasattr(decoders, "MeasurementResultType")
    assert hasattr(decoders, "MeasurementResultValue")


def test_direct_imports():
    from bloqade.decoders import (
        Detector,
        Observable,
        MeasurementResult,
        MeasurementResultValue,
    )

    assert Detector is not None
    assert Observable is not None
    assert MeasurementResult is not None
    assert MeasurementResultValue is not None


def test_annotate_exports():
    from bloqade.decoders.dialects import annotate

    assert hasattr(annotate, "stmts")
    assert hasattr(annotate, "types")

    assert hasattr(annotate.stmts, "SetDetector")
    assert hasattr(annotate.stmts, "SetObservable")

    assert hasattr(annotate.types, "MeasurementResult")
    assert hasattr(annotate.types, "MeasurementResultType")
    assert hasattr(annotate.types, "MeasurementResultValue")
    assert hasattr(annotate.types, "Detector")
    assert hasattr(annotate.types, "DetectorType")
    assert hasattr(annotate.types, "Observable")
    assert hasattr(annotate.types, "ObservableType")

    assert hasattr(annotate, "dialect")

    assert hasattr(annotate, "set_detector")
    assert hasattr(annotate, "set_observable")

    assert callable(annotate.set_detector)
    assert callable(annotate.set_observable)


def test_immediate_loop_exports():
    from bloqade.decoders.dialects import immediate_loop

    assert hasattr(immediate_loop, "stmts")
    assert hasattr(immediate_loop, "typeinfer")
    assert hasattr(immediate_loop, "dialect")

    assert hasattr(immediate_loop.stmts, "Repeat")

    assert hasattr(immediate_loop, "repeat")
    assert callable(immediate_loop.repeat)


def test_sinter_interface_imports():
    import sinter

    from bloqade.decoders.sinter_interface import (
        SinterTableDecoder,
        SinterGurobiDecoder,
    )

    assert issubclass(SinterTableDecoder, sinter.Decoder)
    assert issubclass(SinterGurobiDecoder, sinter.Decoder)


def test_measurement_result_value_enum():
    """Test MeasurementResultValue enum values."""
    from bloqade.decoders.dialects.annotate.types import MeasurementResultValue

    assert MeasurementResultValue.Zero == 0
    assert MeasurementResultValue.One == 1
    assert MeasurementResultValue.Lost == 2


def test_ldpc_dependency_matches_decoder_imports():
    from importlib.metadata import requires

    from packaging.requirements import Requirement

    # The decoder wrappers import submodules removed in LDPC 3.
    dependencies = map(Requirement, requires("bloqade-decoders") or [])
    ldpc = next(req for req in dependencies if req.name == "ldpc")
    assert "2.4.1" in ldpc.specifier
    assert "3.0.0" not in ldpc.specifier
