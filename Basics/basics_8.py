import numpy as np

x = np.array([1.0, -2.0, 3.0])
w = np.array([-3.0, -1.0, 2.0])
b = 1.0
target = 4.0

# forward
z = np.dot(x, w) + b
a = max(0, z)
loss = (a - target) ** 2
print("loss before:", loss)

# backward
dloss_da = 2 * (a - target)
da_dz = 1 if z > 0 else 0
dz = dloss_da * da_dz    # gradient that has reached z

dw = dz * x
db = dz * 1
print("dw:", dw, "db:", db)

# update: small step against the gradient
lr = 0.01
w = w - lr * dw
b = b - lr * db

# forward again
a = max(0, np.dot(x, w) + b)
print("loss after:", (a - target) ** 2)