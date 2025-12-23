import numpy as np
import statsmodels.api as sm

n = 1000

x = np.random.uniform(0, 10, n)

b0 = 5
b1 = 3

y_ideal = b1 * x + b0

def run_experiment(noise_std):
    noise = np.random.normal(0, noise_std, n)

    y_noisy = y_ideal + noise

    x_with_const = sm.add_constant(x)  
    model = sm.OLS(y_noisy, x_with_const).fit()

    
    b0new = model.params[0]
    b1new = model.params[1]
    p_values = model.pvalues
    r_squared = model.rsquared

    print("Noise STD:", noise_std)
    print("Estimated intercept b0:", b0new, "p-value:", p_values[0])
    print("Estimated coefficient b1:", b1new, "p-value:", p_values[1])
    print("R-squared:", r_squared)


noise_levels = [0, 0.5, 1, 2, 5, 10,100]

for std in noise_levels:
    run_experiment(std)
