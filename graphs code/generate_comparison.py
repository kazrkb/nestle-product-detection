import pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import os

OUTPUT_DIR = "/home/rakib/Desktop/OFFICE/Projects/Nestle/figures"
os.makedirs(OUTPUT_DIR, exist_ok=True)

# Paths to CSV files
prev_csv = "/home/rakib/Downloads/training_results/nestle-yolo26m-b8/results.csv"
curr_csv = "/home/rakib/Desktop/OFFICE/Projects/Nestle/output/train_results/yolo26m-run/results.csv"

# Load data
df_prev = pd.read_csv(prev_csv)
df_curr = pd.read_csv(curr_csv)

# Clean column names
df_prev.columns = [c.strip() for c in df_prev.columns]
df_curr.columns = [c.strip() for c in df_curr.columns]

# Extract metrics
epochs_prev = df_prev.iloc[:, 0]
epochs_curr = df_curr.iloc[:, 0]

map50_prev = df_prev['metrics/mAP50(B)'] if 'metrics/mAP50(B)' in df_prev.columns else df_prev.iloc[:, 6]
map50_curr = df_curr['metrics/mAP50(B)'] if 'metrics/mAP50(B)' in df_curr.columns else df_curr.iloc[:, 6]

# Plot 1: mAP50 Comparison
fig, ax = plt.subplots(figsize=(10, 5))
ax.plot(epochs_prev, map50_prev, label='Previous Run (b8, 3.6K images)', color='#FF6B6B', linewidth=2)
ax.plot(epochs_curr, map50_curr, label='Current Run (9.3K images)', color='#4ECDC4', linewidth=2)

ax.set_xlabel('Epochs', fontsize=12, fontweight='bold')
ax.set_ylabel('mAP@50', fontsize=12, fontweight='bold')
ax.set_title('Training Progress: mAP@50 Comparison', fontsize=14, fontweight='bold')
ax.grid(True, linestyle='--', alpha=0.6)
ax.legend(fontsize=11)

# Highlight best points
best_prev_idx = map50_prev.idxmax()
best_curr_idx = map50_curr.idxmax()
ax.scatter(epochs_prev[best_prev_idx], map50_prev[best_prev_idx], color='#CC0000', s=100, zorder=5)
ax.scatter(epochs_curr[best_curr_idx], map50_curr[best_curr_idx], color='#009999', s=100, zorder=5)

ax.text(epochs_prev[best_prev_idx], map50_prev[best_prev_idx] + 0.015, f'{map50_prev[best_prev_idx]:.3f}', ha='center', fontsize=10, fontweight='bold', color='#CC0000')
ax.text(epochs_curr[best_curr_idx], map50_curr[best_curr_idx] + 0.015, f'{map50_curr[best_curr_idx]:.3f}', ha='center', fontsize=10, fontweight='bold', color='#009999')

plt.tight_layout()
plt.savefig(os.path.join(OUTPUT_DIR, 'compare_map50.png'), dpi=200, bbox_inches='tight')
plt.close()

# Plot 2: Validation Class Loss Comparison
if 'val/cls_loss' in df_prev.columns:
    val_loss_prev = df_prev['val/cls_loss']
    val_loss_curr = df_curr['val/cls_loss']
else:
    val_loss_prev = df_prev.iloc[:, 9]
    val_loss_curr = df_curr.iloc[:, 9]

fig, ax = plt.subplots(figsize=(10, 5))
ax.plot(epochs_prev, val_loss_prev, label='Previous Run (b8, 3.6K images)', color='#FF6B6B', linewidth=2)
ax.plot(epochs_curr, val_loss_curr, label='Current Run (9.3K images)', color='#4ECDC4', linewidth=2)

ax.set_xlabel('Epochs', fontsize=12, fontweight='bold')
ax.set_ylabel('Validation Class Loss', fontsize=12, fontweight='bold')
ax.set_title('Training Progress: Validation Class Loss Comparison', fontsize=14, fontweight='bold')
ax.grid(True, linestyle='--', alpha=0.6)
ax.legend(fontsize=11)

plt.tight_layout()
plt.savefig(os.path.join(OUTPUT_DIR, 'compare_val_loss.png'), dpi=200, bbox_inches='tight')
plt.close()

print("Saved compare_map50.png and compare_val_loss.png to figures/")
