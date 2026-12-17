import pytest
from src.preprocessing.text import clean_text, encode_text

def test_clean_text():
    assert clean_text('GREAT Movie!!!') == 'great movie!!!'

def test_encode_padding():
    assert encode_text('great film', {'great':4,'film':5}, 4) == [4,5,0,0]

def test_invalid_length():
    with pytest.raises(ValueError): encode_text('hi', {}, 0)
