import math
import pytest
from value import Value

def test_initialization():
    v = Value(5.0, label="v")
    assert v.data == 5.0
    assert v.grad == 0.0
    assert v.label == "v"
    assert len(v._prev) == 0

def test_add():
    a = Value(2.0)
    b = Value(3.0)
    c = a + b
    assert c.data == 5.0
    
    # Test radd
    d = 4.0 + a
    assert d.data == 6.0

def test_mul():
    a = Value(2.0)
    b = Value(3.0)
    c = a * b
    assert c.data == 6.0
    
    # Test rmul
    d = 4.0 * a
    assert d.data == 8.0

def test_sub():
    a = Value(5.0)
    b = Value(3.0)
    c = a - b
    assert c.data == 2.0
    
    # Test rsub
    d = 10.0 - a
    assert d.data == 5.0

def test_truediv():
    a = Value(6.0)
    b = Value(2.0)
    c = a / b
    assert c.data == 3.0
    
    # Test rtruediv
    d = 12.0 / a
    assert d.data == 2.0

def test_pow():
    a = Value(2.0)
    b = a ** 3
    assert b.data == 8.0
    
    with pytest.raises(AssertionError):
        # Value doesn't support Power with another Value currently
        c = a ** Value(2.0)

def test_tanh():
    a = Value(0.0)
    b = a.tanh()
    assert math.isclose(b.data, 0.0)
    
    c = Value(1.0)
    d = c.tanh()
    expected = (math.exp(2) - 1) / (math.exp(2) + 1)
    assert math.isclose(d.data, expected)

def test_backward_simple():
    x = Value(2.0)
    y = Value(3.0)
    z = x * y + x
    z.backward()
    
    assert z.grad == 1.0
    # dz/dx = y + 1 = 4.0
    assert x.grad == 4.0
    # dz/dy = x = 2.0
    assert y.grad == 2.0

def test_gradient_accumulation_reused_node():
    """Edge case: Node is used multiple times in the graph. Gradients must accumulate (+="), not overwrite."""
    a = Value(3.0)
    b = a + a + a # b = 3a, db/da = 3
    b.backward()
    assert a.grad == 3.0
    
    a2 = Value(3.0)
    b2 = a2 * a2 # b2 = a2^2, db2/da2 = 2*a2 = 6
    b2.backward()
    assert a2.grad == 6.0

def test_more_complex_graph():
    x1 = Value(2.0, label="x1")
    x2 = Value(0.0, label="x2")
    w1 = Value(-3.0, label="w1")
    w2 = Value(1.0, label="w2")
    b =  Value(6.8813785870195432, label="b")
    
    x1w1 = x1 * w1
    x2w2 = x2 * w2
    x1w1x2w2 = x1w1 + x2w2
    n = x1w1x2w2 + b
    o = n.tanh()
    o.backward()
    
    assert math.isclose(o.data, 0.7071067, abs_tol=1e-4)
    assert math.isclose(w1.grad, 1.0, abs_tol=1e-4) # x1 * (1 - tanh^2) = 2.0 * 0.5 = 1.0
    assert math.isclose(w2.grad, 0.0, abs_tol=1e-4)
    assert math.isclose(x1.grad, -1.5, abs_tol=1e-4)
    assert math.isclose(x2.grad, 0.5, abs_tol=1e-4)

def test_division_edge_case():
    """Edge case: Test backward pass for division explicitly with zero division handling where applicable."""
    a = Value(4.0)
    b = Value(2.0)
    c = a / b # c = 2.0
    c.backward()
    # dc/da = 1/b = 0.5
    assert a.grad == 0.5
    # dc/db = -a/b^2 = -4/4 = -1.0
    assert b.grad == -1.0
    
    with pytest.raises(ZeroDivisionError):
        z = Value(4.0) / Value(0.0)

def test_power_edge_case():
    """Edge case: 0 to the power of a fraction or negative."""
    a = Value(0.0)
    b = a ** 2
    b.backward()
    assert a.grad == 0.0 # 2 * 0^1 = 0.0
    
    # 0^0 might be tricky, let's test power of negative
    c = Value(-2.0)
    d = c ** 2
    d.backward()
    assert c.grad == -4.0

def test_subtraction_non_commutative_backward():
    """Edge case: Make sure backward pass of subtraction respects operand order."""
    a = Value(5.0)
    b = Value(3.0)
    c = a - b
    c.backward()
    assert a.grad == 1.0
    assert b.grad == -1.0

    a2 = Value(5.0)
    c2 = 10.0 - a2
    c2.backward()
    # c2 = 10.0 - a2 --> dc2/da2 = -1.0
    assert a2.grad == -1.0
