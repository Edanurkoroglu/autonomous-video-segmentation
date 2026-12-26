import matplotlib.pyplot as plt
import numpy as np

# Örnek Veriler (Gemini V2 Çıktılarından)
labels = ['01_glove_cam1', '01_noglove_cam1', '01_noglove_cam2']
zero_shot = [0.32, 0.47, 0.39]
few_shot = [0.46, 0.30, 0.39]
temp_cot = [0.24, 0.26, 0.46]

x = np.arange(len(labels))
width = 0.25

fig, ax = plt.subplots(figsize=(10, 6))

# Renkler ve Çubuklar
rects1 = ax.bar(x - width, zero_shot, width, label='Gemini 2.5 (Zero-Shot)', color='#4a90e2', edgecolor='black')
rects2 = ax.bar(x, few_shot, width, label='Gemini 2.5 (Few-Shot)', color='#f5a623', edgecolor='black')
rects3 = ax.bar(x + width, temp_cot, width, label='Gemini 2.5 (Temporal CoT)', color='#50e3c2', edgecolor='black')

ax.set_ylabel('mIoU (Kesişim Üzeri Birleşim) Skoru', fontsize=12, fontweight='bold')
ax.set_title('Multimodal YZ Prompt Stratejilerinin Segmentasyon Performansı', fontsize=14, fontweight='bold', pad=20)
ax.set_xticks(x)
ax.set_xticklabels(labels, fontsize=11)
ax.legend(loc='upper right', fontsize=10)
ax.grid(axis='y', linestyle='--', alpha=0.7)
ax.set_ylim(0, 0.6)

# Üstüne değerleri yazma
def autolabel(rects):
    for rect in rects:
        height = rect.get_height()
        ax.annotate(f'{height:.2f}',
                    xy=(rect.get_x() + rect.get_width() / 2, height),
                    xytext=(0, 3),  
                    textcoords="offset points",
                    ha='center', va='bottom', fontsize=9)

autolabel(rects1)
autolabel(rects2)
autolabel(rects3)

plt.tight_layout()
plt.savefig('miou_grafik.png', dpi=300)
print("Grafik olusturuldu.")
