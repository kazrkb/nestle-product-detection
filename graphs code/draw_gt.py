import cv2
import os

images = [
    "00YGgU00QfczSih5Qi0L.jpg",
    "02XzDPXxd5KRCIH1V9az.jpg",
    "03CwVkNL3Acg2nwqcZBI.jpg"
]

images_dir = "DATASET/test/images"
labels_dir = "DATASET/test/labels"
output_dir = "figures"

os.makedirs(output_dir, exist_ok=True)

# Colors matching YOLO roughly
colors = [(0, 0, 255), (0, 255, 0), (255, 0, 0), (0, 255, 255), (255, 0, 255), (255, 255, 0), (128, 0, 128), (0, 128, 128), (128, 128, 0)]

for img_name in images:
    img_path = os.path.join(images_dir, img_name)
    lbl_path = os.path.join(labels_dir, img_name.replace('.jpg', '.txt').replace('.jpeg', '.txt'))
    
    img = cv2.imread(img_path)
    if img is None:
        continue
    h, w, _ = img.shape
    
    if os.path.exists(lbl_path):
        with open(lbl_path, 'r') as f:
            for line in f:
                parts = line.strip().split()
                if len(parts) >= 5:
                    cls_id = int(parts[0])
                    x_c, y_c, w_b, h_b = map(float, parts[1:5])
                    
                    x1 = int((x_c - w_b / 2) * w)
                    y1 = int((y_c - h_b / 2) * h)
                    x2 = int((x_c + w_b / 2) * w)
                    y2 = int((y_c + h_b / 2) * h)
                    
                    color = colors[cls_id % len(colors)]
                    cv2.rectangle(img, (x1, y1), (x2, y2), color, 3)
                    cv2.putText(img, str(cls_id), (x1, y1 - 5), cv2.FONT_HERSHEY_SIMPLEX, 0.8, color, 2)
                    
    cv2.imwrite(os.path.join(output_dir, "gt_" + img_name), img)
    print(f"Saved gt_{img_name}")
