import numpy as np
from matplotlib import pyplot as plt

predFeet = np.float64([200, 1250, 2710, 5100])
cost = np.float64([0, 0, 0, 0])
hsf = np.float64([250, 500, 1000, 2000, 3000, 4000])
prices = np.float64([50000, 100000, 200000, 400000, 600000, 800000])
arr = np.ones(len(hsf))
pricesmean = np.mean(prices)

noise = np.random.normal(0.0, 1.0, 6) * 30000
prices2 = prices + noise

#Normal Ymodel
w1 = ((np.mean(hsf*prices)) - (np.mean(hsf) * np.mean(prices))) / ((np.mean(hsf**2)) - (np.mean(hsf)**2))
w0 = np.mean(prices) - (w1*np.mean(hsf))
Ymodel = w0 + (w1 * hsf)

#Y model with noise
w1N = ((np.mean(hsf*prices2)) - (np.mean(hsf) * np.mean(prices2))) / ((np.mean(hsf**2)) - (np.mean(hsf)**2))
w0N = np.mean(prices2) - (w1*np.mean(hsf))
YmodelN = w0N + (w1N * hsf)


SSE = np.sum((prices - Ymodel) ** 2)
SST = np.sum((prices - pricesmean) ** 2)
correlationCoeff = (1-SSE/SST)**.5
print('The SSE is: ', SSE, ' and the Correlation Coefficient is: ', correlationCoeff, '\n')


sum = 0
sum2 = 0
for i in range(6):
    sum += ((hsf[i]-np.mean(hsf)) * (prices2[i] - np.mean(prices2)))
    sum2 += (hsf[i] - np.mean(hsf))**2
slopeN = sum/sum2
interceptN = np.mean(prices2) - slopeN * np.mean(hsf)

for i in range(len(predFeet)):
    cost[i] = slopeN * predFeet[i] + interceptN
    print(f'\nEstimated cost of a home of {predFeet[i]} sqft is: {cost[i]:.2f}')

#Plotting
plt.scatter(hsf, Ymodel, color='g', label='Before noise')
plt.scatter(hsf, YmodelN, color='r', label='After noise')
plt.plot(hsf, Ymodel, color='g', label=f'Regression Line before Noise')
plt.plot(hsf, YmodelN, color='r', label=f'Regression Line after Noise')
plt.xlabel('x-axis')
plt.ylabel('y-axis')
plt.title('Linear Regression with and without noise')
plt.legend()
plt.show()