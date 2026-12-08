from src.generate_data import make_data
from src.drift_check import check_drift


def test_no_drift_on_same_distribution():
    report = check_drift(make_data(seed=1), make_data(seed=2))
    assert not report["drift"].any()


def test_drift_detected_on_shifted_data():
    report = check_drift(make_data(seed=1), make_data(seed=2, drift=True))
    assert report["drift"].any()
