import streamlit as st
import numpy as np
import matplotlib.pyplot as plt
from scipy.signal import butter, filtfilt, signaltools

# ==========================================
# 1. CẤU HÌNH TRANG WEB STREAMLIT
# ==========================================
st.set_page_config(
    page_title="Mô phỏng Xử lý Tín hiệu: ADC - Anti-Aliasing - DAC",
    layout="wide"
)

st.title("🔬 BTL Xử Lý Tín Hiệu: Mô Phỏng Lấy Mẫu, Aliasing & Khôi Phục Tín Hiệu")
st.markdown("---")

# ==========================================
# 2. THANH THAO TÁC (SIDEBAR - SLIDERS)
# ==========================================
st.sidebar.header("⚙️ Cấu hình Tín hiệu & Lấy mẫu")

# Tần số các thành phần sóng sin ngõ vào
f1 = st.sidebar.slider("Tần số thành phần 1 (f1 - Hz)", min_value=1, max_value=50, value=10)
f2 = st.sidebar.slider("Tần số thành phần 2 (f2 - Hz)", min_value=1, max_value=50, value=30)

# Công tắc Bật/Tắt bộ lọc Anti-Aliasing trước ADC
use_antialiasing = st.sidebar.checkbox("Bật Bộ Lọc Anti-Aliasing (Analog LPF)", value=True)
fc_anti = st.sidebar.slider("Tần số cắt Anti-Aliasing (fc - Hz)", min_value=5, max_value=50, value=25)

# Tần số lấy mẫu của ADC
fs = st.sidebar.slider("Tần số lấy mẫu (fs - Hz)", min_value=5, max_value=100, value=40)

# Tần số cắt của bộ lọc khôi phục DAC
fc_recon = st.sidebar.slider("Tần số cắt Khôi phục (Reconstruction fc - Hz)", min_value=5, max_value=50, value=20)


# ==========================================
# 3. MÔ PHỎNG TÍN HIỆU ANALOG BAN ĐẦU (KHỐI 1)
# ==========================================
# Tạo trục thời gian liên tục với độ phân giải rất cao (giả lập Analog t_continuous)
t_max = 1.0  # Xét trong khoảng 1 giây
fs_analog = 2000  # Tần số lấy mẫu giả lập tín hiệu liên tục (2000 Hz)
t = np.linspace(0, t_max, int(fs_analog * t_max), endpoint=False)

# Tín hiệu Analog ngõ vào: tổng của 2 sóng sin
x_analog = np.sin(2 * np.pi * f1 * t) + np.sin(2 * np.pi * f2 * t)


# ==========================================
# 4. KHỐI LỌC ANTI-ALIASING (ANALOG LPF - KHỐI 2)
# ==========================================
if use_antialiasing:
    # Thiết kế bộ lọc Butterworth hạ đèo (Lowpass Filter) bậc 4
    # Wn là tần số cắt chuẩn hóa theo tần số Nyquist của tín hiệu giả lập analog
    nyq_analog = 0.5 * fs_analog
    b, a = butter(N=4, Wn=fc_anti / nyq_analog, btype='low')
    
    # Lọc tín hiệu ngõ vào (filtfilt giúp tránh lệch pha)
    x_filtered = filtfilt(b, a, x_analog)
else:
    # Nếu tắt bộ lọc, tín hiệu đưa vào ADC nguyên bản như tín hiệu gốc
    x_filtered = x_analog.copy()


# ==========================================
# 5. KHỐI LẤY MẪU ADC (SAMPLER - KHỐI 3)
# ==========================================
# Tạo thời gian rời rạc n*Ts dựa trên tần số lấy mẫu fs chọn từ Slider
Ts = 1.0 / fs
n = np.arange(0, t_max, Ts)

# Lấy mẫu tín hiệu (sau lọc) tại các thời điểm n*Ts
if use_antialiasing:
    # Lấy giá trị tương ứng từ tín hiệu đã lọc
    indices = (n * fs_analog).astype(int)
    x_sampled = x_filtered[indices]
else:
    # Lấy giá trị từ tín hiệu chưa lọc
    x_sampled = np.sin(2 * np.pi * f1 * n) + np.sin(2 * np.pi * f2 * n)


# ==========================================
# 6. KHỐI KHÔI PHỤC DAC: ZOH & RECONSTRUCTION (KHỐI 4 & 5)
# ==========================================
# Giữ mẫu bậc không (Zero-Order Hold - ZOH): tạo sóng bậc thang
t_zoh = np.repeat(n, 2)[1:]
t_zoh = np.append(t_zoh, t_max)
x_zoh = np.repeat(x_sampled, 2)

# Khôi phục liên tục bằng Bộ lọc hạ đèo (Reconstruction LPF)
# Lọc lại tín hiệu ZOH qua bộ lọc với tần số cắt fc_recon
nyq_adc = 0.5 * fs_analog
b_rec, a_rec = butter(N=4, Wn=fc_recon / nyq_adc, btype='low')

# Tạo tín hiệu ZOH trên trục thời gian liên tục để lọc
x_zoh_continuous = np.interp(t, n, x_sampled)
x_reconstructed = filtfilt(b_rec, a_rec, x_zoh_continuous)


# ==========================================
# 7. VẼ ĐỒ THỊ TRÊN STREAMLIT (MATPLOTLIB)
# ==========================================
fig, axs = plt.subplots(4, 1, figsize=(12, 10), sharex=True)
plt.subplots_adjust(hspace=0.4)

# Đồ thị 1: Tín hiệu Analog VÀO & Sau Lọc Anti-Aliasing
axs[0].plot(t, x_analog, 'k--', alpha=0.4, label='Tín hiệu gốc')
axs[0].plot(t, x_filtered, 'b-', label='Tín hiệu sau Anti-Aliasing LPF')
axs[0].set_title('Khối 1 & 2: Tín hiệu Analog VÀO & Sau Lọc Anti-Aliasing')
axs[0].set_ylabel('Biên độ')
axs[0].grid(True)
axs[0].legend(loc='upper right')

# Đồ thị 2: Quá trình Lấy mẫu ADC (Discrete Stems)
axs[1].stem(n, x_sampled, linefmt='r-', markerfmt='ro', basefmt='r-', label=f'Mẫu ADC (fs = {fs} Hz)')
axs[1].plot(t, x_filtered, 'k:', alpha=0.3)
axs[1].set_title('Khối 3: Quá trình Lấy mẫu Tín hiệu (Sampler/ADC)')
axs[1].set_ylabel('Biên độ')
axs[1].grid(True)
axs[1].legend(loc='upper right')

# Đồ thị 3: Giữ mẫu Bậc không (ZOH - Khối 4)
axs[2].plot(t_zoh, x_zoh, 'g-', label='Tín hiệu giữ bậc 0 (ZOH)')
axs[2].set_title('Khối 4: Giữ mẫu Bậc không (Zero-Order Hold - ZOH)')
axs[2].set_ylabel('Biên độ')
axs[2].grid(True)
axs[2].legend(loc='upper right')

# Đồ thị 4: Tín hiệu Khôi phục hoàn chỉnh (DAC - Khối 5)
axs[3].plot(t, x_analog, 'k--', alpha=0.3, label='Tín hiệu gốc ban đầu')
axs[3].plot(t, x_reconstructed, 'm-', linewidth=2, label=f'Tín hiệu khôi phục (fc = {fc_recon} Hz)')
axs[3].set_title('Khối 5: Tín hiệu ngõ ra DAC sau Bộ lọc Khôi phục (Reconstruction LPF)')
axs[3].set_xlabel('Thời gian (giây)')
axs[3].set_ylabel('Biên độ')
axs[3].grid(True)
axs[3].legend(loc='upper right')

# Hiển thị figure lên giao diện Streamlit
st.pyplot(fig)