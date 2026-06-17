import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np
import os

OUTPUT_DIR = "/home/rakib/Desktop/OFFICE/Projects/Nestle/figures"
os.makedirs(OUTPUT_DIR, exist_ok=True)

COLORS = [
    '#FF6B6B', '#4ECDC4', '#45B7D1', '#96CEB4', '#FFEAA7',
    '#DDA0DD', '#98D8C8', '#F7DC6F', '#BB8FCE', '#85C1E9',
    '#F0B27A', '#AED6F1', '#A3E4D7'
]

# All labels use two-line format for consistency
DISPLAY_NAMES = [
    'Maggi\nNoodles', 'Mr.\nNoodles', 'Chopstick\nNoodles',
    'Nido Milk\nPacket', 'Dano Milk\nPacket', 'Diploma Milk\nPacket',
    'Marks Milk\nPacket', 'Nescafe\nCoffee', 'AMA\nCoffee',
    'Diploma Milk\nBox', 'Nido Milk\nBox', 'Dano Milk\nBox', 'Marks Milk\nBox'
]

# Actual counts from the project DATASET (all splits combined), class 0-12
all_counts = {
    0: 13920,   # magi_noodles
    1: 24916,   # mr_noodles
    2: 4273,    # chopstick_noodles
    3: 2070,    # nido_milk_packet
    4: 23718,   # dano_milk_packet
    5: 7404,    # diploma_milk_packet
    6: 3245,    # marks_milk_packet
    7: 12499,   # nescafe_coffee_single
    8: 5303,    # ama_coffee_single
    9: 2820,    # diploma_milk_box
    10: 7956,   # nido_milk_box
    11: 2077,   # dano_milk_box
    12: 2351,   # marks_milk_box
}

# Train split counts per class
train_counts = {
    0: 11851, 1: 20674, 2: 3738, 3: 2054, 4: 18874,
    5: 6535, 6: 3068, 7: 10158, 8: 4303, 9: 2653,
    10: 7381, 11: 2049, 12: 2293
}

# Derive val+test from total - train
val_test_counts = {k: all_counts[k] - train_counts[k] for k in all_counts}

vals = [all_counts[i] for i in range(13)]

# --- PLOT 1: Overall annotation distribution ---
fig, ax = plt.subplots(figsize=(13, 6.5))
bars = ax.bar(DISPLAY_NAMES, vals, color=COLORS, edgecolor='white', linewidth=0.8, width=0.7)

ax.set_xlabel('Product Class', fontsize=12, fontweight='bold')
ax.set_ylabel('Number of Annotations', fontsize=12, fontweight='bold')
ax.set_title('Dataset Annotation Distribution by Product Class', fontsize=14, fontweight='bold')
ax.grid(axis='y', alpha=0.3, linestyle='--')
ax.set_axisbelow(True)

for bar in bars:
    h = bar.get_height()
    ax.text(bar.get_x() + bar.get_width()/2., h + 200,
            f'{int(h):,}', ha='center', va='bottom', fontsize=8, fontweight='bold')

ax.set_ylim(0, max(vals) * 1.12)
plt.tight_layout()
plt.savefig(os.path.join(OUTPUT_DIR, 'dataset_distribution.png'), dpi=200, bbox_inches='tight')
plt.close()
print("Saved dataset_distribution.png")

# --- PLOT 2: Train/Val+Test split stacked bar chart ---
fig, ax = plt.subplots(figsize=(13, 6.5))
x = np.arange(13)
train_vals = [train_counts[i] for i in range(13)]
valtest_vals = [val_test_counts[i] for i in range(13)]

bars1 = ax.bar(x, train_vals, color='#4ECDC4', edgecolor='white', linewidth=0.5,
               label='Train (9,390 images)', width=0.65)
bars2 = ax.bar(x, valtest_vals, bottom=train_vals, color='#FF6B6B', edgecolor='white',
               linewidth=0.5, label='Val + Test (2,491 images)', width=0.65)

ax.set_xlabel('Product Class', fontsize=12, fontweight='bold')
ax.set_ylabel('Number of Annotations', fontsize=12, fontweight='bold')
ax.set_title('Annotation Distribution by Train / Val+Test Split', fontsize=14, fontweight='bold')
ax.set_xticks(x)
ax.set_xticklabels(DISPLAY_NAMES, fontsize=8)
ax.legend(fontsize=10, loc='upper right')
ax.grid(axis='y', alpha=0.3, linestyle='--')
ax.set_axisbelow(True)

for i, bar in enumerate(bars2):
    total = train_vals[i] + valtest_vals[i]
    ax.text(bar.get_x() + bar.get_width()/2., total + 200,
            f'{total:,}', ha='center', va='bottom', fontsize=7, fontweight='bold')

ax.set_ylim(0, max(vals) * 1.12)
plt.tight_layout()
plt.savefig(os.path.join(OUTPUT_DIR, 'split_distribution.png'), dpi=200, bbox_inches='tight')
plt.close()
print("Saved split_distribution.png")

print("\nDataset: 11,881 total images | 112,552 total annotations")
print("Split: Train 9,390 | Val 1,300 | Test 1,191")
