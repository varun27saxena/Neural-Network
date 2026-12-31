inputs = [1.2,5.1,2.1,2.5]
weights1 = [0.1,0.67,0.7,-0.5]
weights2 = [0.5,0.15,-0.7,1.4]
weights3 = [-0.2,1.8,0.8,0.27]
bias1 = 3
bias2 = 1
bias3 = 0.5

output = [inputs[0] * weights1[0] + inputs[1] * weights1[1] + inputs[2] * weights1[2] + inputs[3] * weights1[3] + bias1,
          inputs[0] * weights2[0] + inputs[1] * weights2[1] + inputs[2] * weights2[2] + inputs[3] * weights2[3] + bias2,
          inputs[0] * weights3[0] + inputs[1] * weights3[1] + inputs[2] * weights3[2] + inputs[3] * weights3[3] + bias3]

print(output)