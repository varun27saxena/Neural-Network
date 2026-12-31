import numpy as np

# input = [1.2,5.1,2.1,2.5]
# weights = [0.1,0.67,0.7,-0.5] 
# bias = 3

inputs = [1.2,5.1,2.1,2.5]

weights = [[0.1,0.67,0.7,-0.5],
           [0.5,0.15,-0.7,1.4],
           [-0.2,1.8,0.8,0.27]]

biases = [3,1,0.5]

output = np.dot(weights,inputs) + biases
print(output)