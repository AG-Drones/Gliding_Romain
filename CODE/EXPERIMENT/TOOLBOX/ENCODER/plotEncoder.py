import matplotlib.pyplot as plt
import numpy as np

rawEncoder_list = np.load('rawEncoder_list.npy')


print(len(rawEncoder_list))
print(rawEncoder_list)

plt.figure()
plt.plot(rawEncoder_list)
plt.xlabel('Sample')
plt.ylabel('Raw data')
plt.show()
