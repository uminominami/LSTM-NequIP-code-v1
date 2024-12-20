import numpy as np
import matplotlib.pyplot as plt
import pandas as pd

with open("./lcurve.out") as f:
    headers = f.readline().split()[1:]
lcurve = pd.DataFrame(np.loadtxt("./lcurve.out"), columns=headers)
legends = ["rmse_e_val",  "rmse_f_val" ]

for legend in legends:
    plt.plot(lcurve["step"], lcurve[legend], label = legend )
plt.legend()
plt.xlabel("Training steps")
plt.ylabel("Loss")
plt.ylim(0, 3.0)  
plt.savefig("../training_loss.png")