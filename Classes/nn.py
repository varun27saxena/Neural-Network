import sys, os
sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import numpy as np
from Datasets.spiral_data import create_data
np.random.seed(0)


class Dense:
    def __init__(self,n_inputs,n_neurons):
        self.weights = 0.10 * np.random.randn(n_inputs,n_neurons)
        self.biases = np.zeros((1,n_neurons))
    
    def forward(self,inputs):
        self.inputs = inputs
        self.output = np.dot(inputs,self.weights) + self.biases
    
    def backward(self,dvalues):
        self.dweights = np.dot(self.inputs.T, dvalues)
        self.dbiases = np.sum(dvalues, axis=0, keepdims=True)
        self.dinputs = np.dot(dvalues, self.weights.T)

class ReLU:
    def forward(self,inputs):
        self.inputs = inputs
        self.output = np.maximum(0,inputs)

    def backward(self,dvalues):
        self.dinputs = dvalues.copy()
        self.dinputs[self.inputs <= 0] = 0

class Softmax:
    def forward(self,inputs):
        exp_values = np.exp(inputs - np.max(inputs,axis=1,keepdims=True))
        probabilities = exp_values / np.sum(exp_values,axis = 1,keepdims=True)
        self.output = probabilities

class Loss:
    def calculate(self,output,y):
        sample_loss = self.forward(output,y)
        data_loss = np.mean(sample_loss)
        return data_loss

class LossCategoricalCrossEntropy(Loss):
    def forward(self,y_pred,y_true): 
        samples = len(y_pred)
        y_pred_clipped = np.clip(y_pred,1e-7,1-1e-7)
        
        if len(y_true.shape) == 1:
            correct_confidences = y_pred_clipped[range(samples),y_true]
        else:
            correct_confidences = np.sum(y_pred_clipped*y_true,axis=1)

        negative_log_likehoods = - np.log(correct_confidences)
        return negative_log_likehoods

class SoftmaxCrossEntropy:
    def backward(self,y_pred,y_true):
        samples = len(y_pred)
        self.dinputs = y_pred.copy()
        self.dinputs[range(samples),y_true] -= 1     # p - y
        self.dinputs = self.dinputs / samples        # loss is a mean over samples

class SGD:
    def __init__(self,learning_rate=0.05):
        self.learning_rate = learning_rate

    def update(self,layer):
        layer.weights -= self.learning_rate * layer.dweights
        layer.biases -= self.learning_rate * layer.dbiases

if __name__ == "__main__":
    X,y = create_data(100,3)

    layer1 = Dense(2,64)
    activation1 = ReLU()
    layer2 = Dense(64,3)
    activation2 = Softmax()

    loss_function = LossCategoricalCrossEntropy()
    loss_grad = SoftmaxCrossEntropy()
    optimizer = SGD(learning_rate=1.0)

    for epoch in range(10001):
        # 1. forward
        layer1.forward(X)
        activation1.forward(layer1.output)
        layer2.forward(activation1.output)
        activation2.forward(layer2.output)

        # 2. loss and accuracy
        loss = loss_function.calculate(activation2.output,y)
        predictions = np.argmax(activation2.output,axis=1)
        accuracy = np.mean(predictions == y)

        if epoch % 1000 == 0:
            print(f"epoch {epoch}, loss {loss:.3f}, accuracy {accuracy:.3f}")

        # 3. backward
        loss_grad.backward(activation2.output,y)
        layer2.backward(loss_grad.dinputs)
        activation1.backward(layer2.dinputs)
        layer1.backward(activation1.dinputs)

        # 4. update
        optimizer.update(layer1)
        optimizer.update(layer2)
