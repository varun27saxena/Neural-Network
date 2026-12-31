import numpy as np
from Classes.nn import Dense, ReLU, Softmax, LossCategoricalCrossEntropy, SoftmaxCrossEntropy, SGD
from Datasets.mnist_data import load_mnist

X_train, y_train, X_test, y_test = load_mnist()

layer1 = Dense(784,128)
activation1 = ReLU()
layer2 = Dense(128,10)
activation2 = Softmax()

loss_function = LossCategoricalCrossEntropy()
loss_grad = SoftmaxCrossEntropy()
optimizer = SGD(learning_rate=0.1)

def forward(X):
    layer1.forward(X)
    activation1.forward(layer1.output)
    layer2.forward(activation1.output)
    activation2.forward(layer2.output)
    return activation2.output

def evaluate(X,y):
    output = forward(X)
    loss = loss_function.calculate(output,y)
    accuracy = np.mean(np.argmax(output,axis=1) == y)
    return loss, accuracy

batch_size = 256
history = []    # (epoch, train accuracy, test accuracy)

for epoch in range(1,11):
    order = np.random.permutation(len(X_train))    # new random order every epoch

    for start in range(0,len(X_train),batch_size):
        batch = order[start:start+batch_size]
        X, y = X_train[batch], y_train[batch]

        output = forward(X)

        loss_grad.backward(output,y)
        layer2.backward(loss_grad.dinputs)
        activation1.backward(layer2.dinputs)
        layer1.backward(activation1.dinputs)

        optimizer.update(layer1)
        optimizer.update(layer2)

    train_loss, train_accuracy = evaluate(X_train,y_train)
    test_loss, test_accuracy = evaluate(X_test,y_test)
    history.append((epoch,train_accuracy,test_accuracy))
    print(f"epoch {epoch}, train loss {train_loss:.3f}, train accuracy {train_accuracy:.3f}, test accuracy {test_accuracy:.3f}")
