# Mini-grad

A minimal, educational autograd engine and neural network library, heavily inspired by Andrej Karpathy's `micrograd`.

Mini-grad implements backpropagation (reverse-mode autodiff) over a dynamically built computational graph. It supports basic scalar operations and provides a simple neural network API (MLP) built on top of the engine.

## Features
* **Reverse-mode Autodiff Engine**: A minimal scalar-valued computational graph (`value.py`) tracing arithmetic operations.
* **Neural Networks Layer**: Simple modular components (Neurons, Layers, MLPs) built entirely upon the autograd engine (`nn.py`).
* **Visualizations**: Examples and Jupyter Notebook demos covering training loops on toy datasets.

## Examples
See `demo.ipynb` for a walkthrough of training a multi-layer perceptron on a synthetic dataset (useful for understanding how the computation graph constructs the gradients and updates weights).

```python
from value import Value

# Example graph tracing and gradient backpropagation
x = Value(2.0)
y = Value(-3.0)
z = x * y + x
z.backward()
print(f"Gradient of z with respect to x: {x.grad}")
```

## Running tests
We provide test suites using `pytest`.
```bash
pytest test_value.py -v
```

## License
MIT License
