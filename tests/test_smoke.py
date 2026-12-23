from src.data.constants import CLASS_TO_IDX, CLASSES, NUM_CLASSES


def test_classes():
    assert NUM_CLASSES == 9
    assert len(set(CLASSES)) == NUM_CLASSES
    assert CLASS_TO_IDX["500000"] == 8
