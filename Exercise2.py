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


x2 = np.vstack((arr, hsf))
x3 = x2.transpose()
m1 = np.matmul(x2, x3)
inv = np.linalg.inv(m1)
m2 = np.matmul(x2, prices)
result = np.matmul(inv, m2)

#Normal Ymodel
w1 = []
w0 = result[0]
for i in range(len(hsf)):
    w1.append(result[1] * hsf[i])
Ymodel = w1+w0

#Y model with noise
m2N = np.matmul(x2, prices2)
resultN = np.matmul(inv, m2N)
w1N = []
w0N = resultN[0]
for i in range(len(hsf)):
    w1.append(resultN[1] * hsf[i])
YmodelN = resultN[0] + (resultN[1] * hsf)


SSE = np.sum((prices - Ymodel) ** 2)
SST = np.sum((prices - pricesmean) ** 2)
correlationCoeff = (1-SSE/SST)**.5
print('The SSE is: ', SSE, ' and the Correlation Coefficient is: ', correlationCoeff, '\n')

for i in range(len(predFeet)):
    cost[i] = result[0] + (result[1] * predFeet[i])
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