import pandas as pd

from src.loader import DataLoader


def test_loader_initial_state():

    loader = DataLoader()

    assert loader.data is None
    assert loader.file_name is None