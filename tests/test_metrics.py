import pytest

from scenetext.recognition.metrics import character_error_rate, edit_distance, sequence_accuracy


def test_edit_distance_and_rates():
    assert edit_distance("kitten", "sitting") == 3
    assert edit_distance("", "abc") == 3 and edit_distance("abc", "abc") == 0
    assert character_error_rate(["abc"], ["abd"]) == pytest.approx(1 / 3)
    assert sequence_accuracy(["a", "b"], ["a", "c"]) == 0.5
