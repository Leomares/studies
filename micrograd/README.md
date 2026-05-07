This is a toy implementation of a computational graph engine with a PyTorch-like interface, following the corresponding Andrej Karpathy tutorial.

# Resources
- Keeps track of addition, multiplication and exponentiation operations applied to the datatype Value, as well as gradient computation for each value on the graph
- Implements tanh activation function
- Implements MSE loss
- Implements softmax output function

# Ideas
Neural networks are a composition of functions, loosely modelling neurons/perceptrons with a bias and an activation function, with the purpose of reaching some required output. Given an input, the network would activate its neurons in such a way to produce the desired outcome. How good this output is depends on the loss function value, which measures some type of distance between the desired output (ground truth) and the current output of the network for the corresponding data. By that distance, we can track the performance of the model.

By differentianting the loss function through an autograd engine, we can compute the gradients of all the parameters of the model, and then stride towards the direction minimimzing that loss. Thats called training the model with a gradient descent approach.
