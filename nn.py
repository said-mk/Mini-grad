from value import Value
import random

class Module:

    def zero_grad(self):
        for p in self.parameters():
            p.grad = 0

    def parameters(self):
        return []
    
class Neuron(Module):

    def __init__(self, nin, nonlin=True):
        # nin ---> no. of neuron input
        self.weights = [Value(random.uniform(-1,1), label=f"W{i}") for i in range(nin)]
        self.bias = Value(random.uniform(-1,1), label ="b")
        self.nonlin = nonlin

    def __call__(self, x):
        # input shape validation
        assert len(x) == len(self.weights), f"Input size {len(x)} does not match {len(self.weights)} weights!"

        # convert inputs to Value type if not a Value object
        x_values = []
        for i, xi in enumerate(x):
            v = xi if isinstance(xi,Value) else Value(xi)
            v.label=f"x{i}"
            x_values.append(v)

        # wx + b
        activation= sum((wi*xi for wi, xi in zip(self.weights, x_values)),self.bias)
        activation.label="act"

        out = activation
        out.label="out"
        return out.tanh() if self.nonlin else out 

    def parameters(self):
        return self.weights + [self.bias]
    
    def __repr__(self):
        return f"{'Tanh' if self.nonlin else 'Linear'}Neuron({len(self.weights)})"


class Layer(Module):

    def __init__(self, nin, nout):
        # nout ---> no. of neurons in layer
        self.neurons = [Neuron(nin) for _ in range(nout)]

    def __call__(self,x):
        outs = [n(x) for n in self.neurons]
        return outs[0] if len(outs) == 1 else outs

    def parameters(self):
        # Collect parameters from all neurons in this layer into a single list
        return [p for neuron in self.neurons for p in neuron.parameters()]
    def __repr__(self):
        return f"Layer of [{', '.join(str(n) for n in self.neurons)}]"


class MLP(Module):

    def __init__(self, nin, nout):
        size = [nin] + nout # concat; nout is a list
        self.layers = [Layer(size[i], size[i+1]) for i in range(len(nout))]

    def __call__(self, x):
        for layer in self.layers:
            x = layer(x)
        return x

    def parameters(self):
        # Collect parameters from all layers into a single list
        return [p for layer in self.layers for p in layer.parameters()]
    def __repr__(self):
        return f"MLP of [{', '.join(str(layer) for layer in self.layers)}]"
