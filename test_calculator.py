import pytest
from calculator import divide

def test_divide_zero():
    # Wir erwarten laut Issue, dass bei Division durch 0 eine 0 zurückgegeben wird
    assert divide(10, 0) == 0
