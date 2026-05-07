
import math
import random


class Value():
    """A container for a single scalar value, its gradient and the methods to perform backpropagation."""
    def __init__(self, data, children = (), op = "", label = ""):
        self.data = data
        self.grad = 0
        self.label = label
        self.children = children
        self.op = op
        self._backward = lambda: None

    def __repr__(self):
        return f"Value(data={self.data},grad={self.grad})"

    def __add__(self,other):
        other = other if isinstance(other,Value) else Value(other)
        out = Value(self.data + other.data, (self,other),'+')
        def backward():
            self.grad += 1 * out.grad 
            other.grad += 1 * out.grad 
        out._backward = backward
        return out
    
    def __radd__(self,other):
        return self + other
    
    def __neg__(self):
        return self*(-1)

    def __sub__(self,other):
        return self+(-other)

    def __rsub__(self,other):
        return (-self)+other

    def __mul__(self,other):
        other = other if isinstance(other,Value) else Value(other)
        out = Value(self.data * other.data, (self,other),'*')
        def backward():
            self.grad += other.data * out.grad 
            other.grad += self.data * out.grad 
        out._backward = backward
        return out
    
    def __rmul__(self,other):
        return self * other
    
    def __pow__(self,other):
        assert isinstance(other,(int,float)), "only int,float are supported"
        out = Value(self.data**other, (self,), f'**{other}')
        def backward():
            self.grad += other*(self.data**(other-1)) * out.grad
        out._backward = backward
        return out

    def __truediv__(self,other):
        return self * other**(-1)

    def exp(self):
        out_data = math.exp(self.data)
        out = Value(out_data,(self,),"exp")
        def backward():
            self.grad += out_data * out.grad
        out._backward = backward
        return out

    def tanh(self):
        try:
            out_data = (1-math.exp(-2*self.data))/(1+math.exp(-2*self.data))
        except OverflowError:
            out_data = 1.0 if self.data > 0 else -1.0

        out = Value(out_data,(self,),"tanh")
        def backward():
            self.grad += (1-out.data**2) * out.grad
        out._backward = backward
        return out

    def backward(self):
        queue = []
        visited = set()
        def topological_sort(node):
            nonlocal visited, queue
            if node not in visited:
                visited.add(node)
                for child in node.children:
                    topological_sort(child)
                queue.append(node)
        
        topological_sort(self)
        queue.reverse()

        self.grad = 1.0
        for node in queue:
            node._backward()
        return


class Neuron:
    def __init__(self,nin):
        self.w = [Value(random.uniform(-1,1)) for _ in range(nin)]
        self.b = Value(random.uniform(-1,1))
    
    def __call__(self,x):
        o = sum((wi*xi for wi,xi in zip(self.w,x)),self.b)
        out = o.tanh()
        return out
    
    def parameters(self):
        return self.w + [self.b]


class Layer:
    def __init__(self,nin,nout):
        self.neurons = [Neuron(nin) for _ in range(nout)]
    
    def __call__(self,x):
        out = [n(x) for n in self.neurons]
        return out[0] if len(out) == 1 else out
    
    def parameters(self):
        return [p for n in self.neurons for p in n.parameters()]
 

class MLP:
    def __init__(self,nin,nouts):
        sz = [nin]+nouts
        self.layers = [Layer(sz[i],sz[i+1]) for i in range(len(nouts))]
    
    def __call__(self,x):
        u = x
        for layer in self.layers:
            u = layer(u)
        return u
    
    def parameters(self):
        return [p for layer in self.layers for p in layer.parameters()]


def softmax(x:list[Value]):
    exps = [xi.exp() for xi in x]
    sum_exps = sum(exps)
    return [e/sum_exps for e in exps]


def zero_grad(parameters):
    for p in parameters:
        p.grad = 0.0


def mse_loss(predicted: Value|list[Value], target: Value|list[Value]):
    if isinstance(predicted,Value):
        predicted = [predicted]
    if isinstance(target,Value):
        target = [target]
    if  len(predicted) != len(target):
        raise ValueError("predicted and target must have the same length")

    # assert len(predicted) == len(target), "predicted and target must have the same length"
    loss = sum((p-t)**2 for p,t in zip(predicted,target))
    return loss