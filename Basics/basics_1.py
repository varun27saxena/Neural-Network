inputs = [1.2,5.1,2.1,2.5]

weights = [[0.1,0.67,0.7,-0.5],
           [0.5,0.15,-0.7,1.4],
           [-0.2,1.8,0.8,0.27]]

biases = [3,1,0.5]

layer__output = []
for neuron_weights,neuron_bias in zip(weights,biases):
    neuron_output = 0
    for n_input,weight in zip(inputs,neuron_weights):
        neuron_output += n_input*weight
    neuron_output += neuron_bias
    layer__output.append(neuron_output)   

print(layer__output)     