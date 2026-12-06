import numpy as np, sys
sys.path.insert(0,'.')
from walker_numeric import stride
from scipy.optimize import fsolve
x=np.array([0.2578,-0.2487])
for g in [0.0178,0.01785]:
    for i in range(400): x=stride(x,g)
    pts=[]
    for i in range(8): x=stride(x,g); pts.append(x.copy())
    print(g, np.array(pts))
