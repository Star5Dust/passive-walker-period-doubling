import numpy as np
from walker_numeric import stride
x=np.array([0.2441,-0.2387])
for g in [0.01818]:
    for i in range(1200): x=stride(x,g)
    pts=[]
    for i in range(16): x=stride(x,g); pts.append(x[0])
    print(g, np.round(pts,7))
