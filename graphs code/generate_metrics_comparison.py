import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np
import os

OUTPUT_DIR = "/home/rakib/Desktop/OFFICE/Projects/Nestle/figures"
os.makedirs(OUTPUT_DIR, exist_ok=True)

# Metrics from comparison_report.md (best epoch values)
metrics = ['mAP@50', 'mAP@50-95', 'Precision', 'Recall', 'F1-Score']
prev_vals = [0.605, 0.412, 0.621, 0.592, 0.606]   # F1 ≈ 2*P*R/(P+R)
curr_vals = [0.663, 0.446, 0.654, 0.679, 0.666]

x = np.arange(len(metrics))
width = 0.32

fig, ax = plt.subplots(figsize=(11, 5.5))

bars1 = ax.bar(x - width/2, prev_vals, width, label='Previous Run (3.6K images)',
               color='#FF6B6B', edgecolor='white', linewidth=0.8)
bars2 = ax.bar(x + width/2, curr_vals, width, label='Current Run (9.3K images)',
               color='#4ECDC4', edgecolor='white', linewidth=0.8)

# Value labels on bars
for bar in bars1:
    h = bar.get_height()
    ax.text(bar.get_x() + bar.get_width()/2., h + 0.008,
            f'{h:.3f}', ha='center', va='bottom', fontsize=10, fontweight='bold', color='#CC3333')
for bar in bars2:
    h = bar.get_height()
    ax.text(bar.get_x() + bar.get_width()/2., h + 0.008,
            f'{h:.3f}', ha='center', va='bottom', fontsize=10, fontweight='bold', color='#009999')

ax.set_xlabel('Metric', fontsize=12, fontweight='bold')
ax.set_ylabel('Score', fontsize=12, fontweight='bold')
ax.set_title('Performance Metrics Comparison: Previous vs Current Run', fontsize=14, fontweight='bold')
ax.set_xticks(x)
ax.set_xticklabels(metrics, fontsize=11)
ax.set_ylim(0, 0.82)
ax.legend(fontsize=11, loc='upper left')
ax.grid(axis='y', alpha=0.3, linestyle='--')
ax.set_axisbelow(True)

plt.tight_layout()
plt.savefig(os.path.join(OUTPUT_DIR, 'metrics_comparison.png'), dpi=200, bbox_inches='tight')
plt.close()
print("Saved metrics_comparison.png")
