# %% 0. Import the libraries
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from scipy.integrate import odeint
from scipy.optimize import curve_fit

# %% 1. Load and Prepare Data
url = 'http://people.whitman.edu/~hundledr/courses/M250F03/LynxHare.txt'
df = pd.read_csv(url, delim_whitespace=True, header=None, index_col=None)
ts, H, L = df.values.T
np.savetxt('lynx_hare_data.csv', df.values, delimiter=',')
# %%
fig, ax = plt.subplots()

ax.plot(ts, H, label='Hares')
ax.plot(ts, L, label='Lynxes')
ax.set_xlabel('Time (years)')
ax.set_ylabel('Population')
ax.legend()
# %%
