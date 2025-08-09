#Using a python implementation of PESQ Tool
!pip3 install https://github.com/ludlows/python-pesq/archive/master.zip
!pip install wavfile
!pip install git+https://github.com/aliutkus/speechmetrics#egg=speechmetrics[cpu]

from scipy.io import wavfile
from pesq import pesq
import matplotlib.pyplot as plt
import speechmetrics

"""We take the wav files which we get from DNN code to check for various quality metrics

## Spectrogram Visualization
"""

rate, deg = wavfile.read("timit5noise.wav")
rate, ref = wavfile.read("timit5noise_DNNenh.wav")
print('Noisy Waveform spectogram')
plt.specgram(deg,Fs=rate)
plt.show()
print('Our DNN Output Waveform Spectogram')
plt.specgram(ref,Fs=rate)
plt.show()

rate2, deg2 = wavfile.read("noisy_real_life.wav")
rate2, ref2 = wavfile.read("noisy_real_life_DNNenh.wav")
print('Noisy Waveform spectogram')
plt.specgram(deg2,Fs=rate2)
plt.show()
print('Our DNN Output Waveform Spectogram')
plt.specgram(ref2,Fs=rate2)
plt.show()

"""##PESQ metric

For TIMIT noisy speech
"""

print(pesq(rate, ref, deg, 'wb'))#wideband
print(pesq(rate, ref, deg, 'nb'))#narrowband

"""For Real Life noisy speech

"""

print(pesq(rate2, ref2, deg2, 'wb'))#wideband
print(pesq(rate2, ref2, deg2, 'nb'))#narrowband

"""##Short Term Objective Intelligibility(STOI) metric"""

metrics = speechmetrics.load(['stoi'], 2)
scores = metrics("timit5noise_DNNenh.wav", "timit5noise.wav")

print(scores)

metrics2 = speechmetrics.load(['stoi'], 2)
scores2 = metrics("noisy_real_life_DNNenh.wav", "noisy_real_life.wav")

print(scores2['stoi'][1])

"""We have achieved a score of 0.75 for timit and 0.87 for real-life speech where 1 is determined to be perfect and 0 to be worst in the scale. Hence, we can see that the speech is enhanced in our method

## Scale-invariant SDR(SISDR) metric
"""

metrics = speechmetrics.load('sisdr', 2)
scores = metrics("timit5noise_DNNenh.wav", "timit5noise.wav")

print(scores)

metrics2 = speechmetrics.load('sisdr', 2)
scores2 = metrics("noisy_real_life_DNNenh.wav", "noisy_real_life.wav")

print(scores2['sisdr'][2])

"""This metric evalutes the result and outputs in terms of Db. We have achieved 7 Db enchancement for TIMIT and 10DB enchancement compared to the original noisy speech."""