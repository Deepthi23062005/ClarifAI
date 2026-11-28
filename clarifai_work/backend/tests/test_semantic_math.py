
from app.semantic import cosine

def test_cosine_identical():
    assert abs(cosine([1.0,0.0],[1.0,0.0])-1.0)<1e-8

def test_cosine_orthogonal():
    assert abs(cosine([1.0,0.0],[0.0,1.0]))<1e-8
