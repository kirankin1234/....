import numpy as np
import matplotlib.pyplot as plt
from scipy.stats import powerlaw, geom,rankdata

# number of samples
n = 10000

# 1. Gaussian distribution
B = np.random.normal(loc=5, scale=2, size=n)

# 2. Power law distribution
I = powerlaw.rvs(a=0.3, size=n)

# 3. Geometric distribution
H = geom.rvs(p=0.005, size=n)

# Plot histograms
plt.figure()
plt.hist(B, bins=50)
plt.title("Gaussian Distribution (mean=5, sd=2)")
plt.show()

plt.figure()
plt.hist(I, bins=50)
plt.title("Power Law Distribution (a=0.3)")
plt.show()

plt.figure()
plt.hist(H, bins=50)
plt.title("Geometric Distribution (p=0.005)")
plt.show()



# Single box plot comparison
plt.figure()
plt.boxplot([B, I, H], labels=['Gaussian (B)', 'Power Law (I)', 'Geometric (H)'])
plt.title("Box Plot Comparison of B, I and H")
plt.ylabel("Values")
plt.show()


B_max = B / np.max(B)
I_max = I / np.max(I)
H_max = H / np.max(H)





B_sum = B / np.sum(B)
I_sum = I / np.sum(I)
H_sum = H / np.sum(H)



B_z = (B - np.mean(B)) / np.std(B)
I_z = (I - np.mean(I)) / np.std(I)
H_z = (H - np.mean(H)) / np.std(H)



med_B = np.median(B)
med_I = np.median(I)
med_H = np.median(H)


m1 = np.mean([med_B, med_I, med_H])

mul_B = m1 / med_B
mul_I = m1 / med_I
mul_H = m1 / med_H



plt.figure()
plt.hist(B, bins=50, alpha=0.5, label='Original')
plt.hist(B_max, bins=50, alpha=0.5, label='Max Normalized')
plt.title("Gaussian: Original vs Max Normalized")
plt.legend()
plt.show()