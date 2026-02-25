import math



class Value():
    def __init__(self, data, _children=(), _op=(), label=""):
        self.data = data
        self._prev = set(_children)
        self._op  = _op
        self.label = label
        self.grad = 0.0
        self._backward = lambda: None

        '''
        context to understand _backward() method
        _backward is helper function for backpropagation
            x1 = Value(2.0, label="x1")
            x2 = Value(0.0, label="x2")
            w1 = Value(-3.0, label="w1")
            w2 = Value(1.0, label="w2")
            b =  Value(6.8813785870195432, label='b')

            i1 = x1 * w1; i1.label="i1"
            i2 = x2 * w2; i2.label="i2"

            i = i1 + i2; i.label="i"
            ib = i + b; ib.label ='ib'

            z = ib.tanh(); z.label='z'
        '''

    def __add__(self, other):
        other = other if isinstance(other, Value) else Value(other)
        out = Value(self.data + other.data, (self, other), "+")

        def _backward():
            self.grad += out.grad * 1.0 # e.g. dz/di = dz/ib * dib/di; 
            other.grad += out.grad * 1.0 # e.g. dz/db = dz/ib * dib/db
        out._backward = _backward
        return out

    def __mul__(self, other):
        other = other if isinstance(other, Value) else Value(other)
        out = Value(self.data * other.data, (self, other), "*")

        def _backward():
            self.grad += other.data * out.grad # e.g dz/dx1 = di1/dx1 * dz/di1 = w1(other.data) * dz/di1(out.grad)
            other.grad += self.data * out.grad # e.g dz/dw1 = di1/dw1 * dz/di1 = x1(other.data) * dz/di1(out.grad)
        out._backward = _backward
        return out

    def __sub__(self, other):
        other = other if isinstance(other, Value) else Value(other)
        out = Value(self.data - other.data, (self, other), "-")

        def _backward():
            self.grad += out.grad * 1.0 # e.g. dz/di = dz/ib * dib/di; 
            other.grad += out.grad * (-1.0) # e.g. dz/db = dz/ib * -dib/db
        out._backward = _backward
        return out

    def __truediv__(self, other):
        other = other if isinstance(other, Value) else Value(other)
        out  = Value(self.data / other.data,(self, other), "/")

        def _backward():
            # If z= a / b
            #  then, dz/da(self) is: 1 / b
            self.grad += (1 / other.data) * out.grad
            # dz/db(other) = -a / b ** 2
            other.grad += (-self.data / (other.data)**2) * out.grad
        out._backward = _backward  
        return out

    def __pow__(self, other):
        assert isinstance(other, (int, float)), "only supporting int/float powers for now"
        out = Value(self.data**other, (self,), f'**{other}')

        def _backward():
            self.grad += (other * self.data**(other-1)) * out.grad
        out._backward = _backward

        return out


    def tanh(self):
        x = self.data
        tnh = (math.exp(2*x) - 1)/(math.exp(2*x)+ 1)
        out = Value(tnh, (self, ), "tanh")

        def _backward():
            self.grad += out.grad * (1 - (tnh**2)) #e.g dz/ib = dz/dz * dz/dib = 1(local derivative of z) * (1 - (tanh(ib))**2)
        out._backward = _backward 
        return out
  
    def backward(self):

          # topological order all of the children in the graph
        topo = []
        visited = set()
        def build_topo(v):
            if v not in visited:
                visited.add(v)
                for child in v._prev:
                    build_topo(child)
                topo.append(v)
        build_topo(self)

        # go one variable at a time and apply the chain rule to get its gradient
        self.grad = 1
        for v in reversed(topo):
            v._backward()

    def __radd__(self, other):
        return self + other

    def __rmul__(self, other):
        return self * other

    def __rsub__(self, other):
        return Value(other) - self
    def __rtruediv__(self, other):
        return Value(other)/ self
    def __repr__(self):
        return f"Value(data={self.data}, grad={self.grad})"