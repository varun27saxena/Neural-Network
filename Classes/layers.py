import sys, os
sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import numpy as np
from Datasets.spiral_data import create_data
np.random.seed(0)

X,y = create_data(100,3)


class Dense:
    def __init__(self,n_inputs,n_neurons):
        self.weights = 0.10 * np.random.randn(n_inputs,n_neurons)
        self.biases = np.zeros((1,n_neurons))
    def forward(self,inputs):
        self.output = np.dot(inputs,self.weights) + self.biases
    def backward(self):
        pass

class ReLU:
    def forward(self,inputs):
        self.output = np.maximum(0,inputs)

layer1 = Dense(2,5) 
activation1 = ReLU(layer1)
layer1.forward(X)  
activation1.forward(layer1.output)
