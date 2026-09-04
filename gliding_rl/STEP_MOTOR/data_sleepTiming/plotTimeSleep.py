import time
import matplotlib.pyplot as plt
import numpy as np


tList_elapse_0_001   = np.load('timing_list_elapse_meth_0.001.npy')
tList_elapse_0_0005  = np.load('timing_list_elapse_meth_0.0005.npy')
tList_elapse_0_0001  = np.load('timing_list_elapse_meth_0.0001.npy')
tList_elapse_0_00005 = np.load('timing_list_elapse_meth_5e-05.npy')
tList_elapse_0_00001 = np.load('timing_list_elapse_meth_1e-05.npy')
tList_elapse = [np.mean(tList_elapse_0_001), np.mean(tList_elapse_0_0005), np.mean(tList_elapse_0_0001), np.mean(tList_elapse_0_00005), np.mean(tList_elapse_0_00001)]

tList_sleep_0_001   = np.load('timing_list_sleep_meth_0.001.npy')
tList_sleep_0_0005  = np.load('timing_list_sleep_meth_0.0005.npy')
tList_sleep_0_0001  = np.load('timing_list_sleep_meth_0.0001.npy')
tList_sleep_0_00005 = np.load('timing_list_sleep_meth_5e-05.npy')
tList_sleep_0_00001 = np.load('timing_list_sleep_meth_1e-05.npy')
tList_sleep = [np.mean(tList_sleep_0_001), np.mean(tList_sleep_0_0005), np.mean(tList_sleep_0_0001), np.mean(tList_sleep_0_00005), np.mean(tList_sleep_0_00001)]

t_list = [0.001,0.0005,0.0001,0.00005,0.00001]

plt.figure()
plt.plot(t_list,tList_elapse,'-ob',label='elapse meth')
plt.plot(t_list,tList_sleep,'-or',label='sleep meth')
plt.xlabel('Expected elaspe time (s)')
plt.ylabel('Measured elaspe time (s)')
plt.legend()
plt.show()

	
