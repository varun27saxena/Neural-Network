import math
import numpy as np

E = math.e
layer_output = [4.8,1.21,2.385]

exp_value = np.exp(layer_output)
'''
for i in layer_output:
    exp_value.append(E ** i)
'''  
 
print(exp_value)  

norm_output = (exp_value)/np.sum(exp_value)
'''
for i in exp_value:
    norm_output.append(i/sum(exp_value))  
'''
print(norm_output)    