import numpy as np
import matplotlib.pyplot as plt
from numpy.fft import fft, fftshift
from scipy.signal.windows import hann, flattop

# --- 1. Parameter definitions ---
f1 = 300     
f2 = 300.25 
f3 = 299.75 
A  = 2      
fs = 400    
N  = 2000   

# index vector
k = np.arange(N)

# --- 2. Signal generation ---
# Note multiplication by A = 2
x1 = A * np.sin(2 * np.pi * f1 / fs * k)
x2 = A * np.sin(2 * np.pi * f2 / fs * k)
x3 = A * np.sin(2 * np.pi * f3 / fs * k)

# --- 3. Window generation ---
# sym=False for spectral analysis (periodic windows)
w_rect = np.ones(N)
w_hann = hann(N, sym=False)
w_flattop = flattop(N, sym=False)

# --- 4. Helper functions ---
def fft2db(X):
    N = X.size
    Xtmp = 2/N * X 
    Xtmp[0] *= 1/2 
    if N % 2 == 0:
        Xtmp[N//2] = Xtmp[N//2] / 2
    
    return 20 * np.log10(np.abs(Xtmp) + 1e-10)

def winDTFTdB(w):
    N = w.size
    Nz = 100 * N 
    W = np.zeros(Nz)
    W[0:N] = w
    W = np.abs(fftshift(fft(W)))
    W /= np.max(W) 
    W = 20 * np.log10(W + 1e-10)
    Omega = 2 * np.pi / Nz * np.arange(Nz) - np.pi
    
    return Omega, W

# --- 5. DFT computation (Task 6.1) ---
# Frequency axis
df = fs / N
f = np.arange(N) * df

# FFT for all signal–window combinations
# Signal 1 (f1 = 300 Hz)
X1_rect = fft(x1 * w_rect)
X1_hann = fft(x1 * w_hann)
X1_flattop = fft(x1 * w_flattop)

# Signal 2 (f2 = 300.25 Hz)
X2_rect = fft(x2 * w_rect)
X2_hann = fft(x2 * w_hann)
X2_flattop = fft(x2 * w_flattop)

# Signal 3 (f3 = 299.75 Hz) - optional comparison
X3_rect = fft(x3 * w_rect)

# --- 6. Plotting ---

# PLOT 1: Normalized DFT spectra (based on Fig. 6)
plt.figure(figsize=(12, 10))

# Frequency range around 300 Hz
# Note: With fs=400 Hz, f=300 Hz aliases to -100 Hz,
# but in DFT 0..fs it appears at index 300.
f_lim_min, f_lim_max = 290, 310

# Subplot 1: Rectangular
plt.subplot(3, 1, 1)
plt.title('DFT Spectra - Rectangular Window')
plt.plot(f, fft2db(X1_rect), 'C0o-', ms=4, label=f'Best Case (f={f1}Hz)')
plt.plot(f, fft2db(X2_rect), 'C3o-', ms=4, label=f'Worst Case (f={f2}Hz)')
plt.xlim(f_lim_min, f_lim_max)
plt.ylim(-80, 10) 
plt.grid(True)
plt.ylabel('Amplitude [dB]')
plt.legend()

# Subplot 2: Hann
plt.subplot(3, 1, 2)
plt.title('DFT Spectra - Hann Window')
plt.plot(f, fft2db(X1_hann), 'C0o-', ms=4, label=f'Best Case (f={f1}Hz)')
plt.plot(f, fft2db(X2_hann), 'C3o-', ms=4, label=f'Worst Case (f={f2}Hz)')
plt.xlim(f_lim_min, f_lim_max)
plt.ylim(-80, 10)
plt.grid(True)
plt.ylabel('Amplitude [dB]')
plt.legend()

# Subplot 3: Flat Top
plt.subplot(3, 1, 3)
plt.title('DFT Spectra - Flat Top Window')
plt.plot(f, fft2db(X1_flattop), 'C0o-', ms=4, label=f'Best Case (f={f1}Hz)')
plt.plot(f, fft2db(X2_flattop), 'C3o-', ms=4, label=f'Worst Case (f={f2}Hz)')
plt.xlim(f_lim_min, f_lim_max)
plt.ylim(-80, 10)
plt.grid(True)
plt.ylabel('Amplitude [dB]')
plt.xlabel('Frequency f [Hz]')
plt.legend()

plt.tight_layout()
plt.show()

# PLOT 2: DTFT of windows (based on Fig. 7)
plt.figure(figsize=(12, 6))

# DTFT generation
Omega_rect, W_rect_dtft = winDTFTdB(w_rect)
Omega_hann, W_hann_dtft = winDTFTdB(w_hann)
Omega_flat, W_flat_dtft = winDTFTdB(w_flattop)

plt.plot(Omega_rect, W_rect_dtft, label='Rectangular')
plt.plot(Omega_hann, W_hann_dtft, label='Hann')
plt.plot(Omega_flat, W_flat_dtft, label='Flat Top')

# Reference lines (side lobes)
plt.axhline(-13.3, color='gray', linestyle='--', alpha=0.5, label='Rect Max Sidelobe (-13.3 dB)')
plt.axhline(-31.5, color='gray', linestyle='--', alpha=0.5, label='Hann Max Sidelobe (-31.5 dB)')

# Zoom on the main lobe
plt.xlim(-np.pi/20, np.pi/20) 
plt.ylim(-100, 5)
plt.xlabel(r'Digital frequency $\Omega$ [rad]')
plt.ylabel(r'Normalized magnitude [dB]')
plt.title('Normalized DTFT Window Spectra (Zoom on Main Lobe)')
plt.legend()
plt.grid(True)
plt.show()