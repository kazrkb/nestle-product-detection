import os
from ultralytics import YOLO

PROJECT   = "/home/rakib/Desktop/OFFICE/Projects/Nestle"
WEIGHTS   = os.path.join(PROJECT, "output/train_results/yolo26m-run/weights/best.pt")
IMG_DIR   = os.path.join(PROJECT, "DATASET/test/images")
LBL_DIR   = os.path.join(PROJECT, "DATASET/test/labels")

model = YOLO(WEIGHTS)

for img_name in os.listdir(IMG_DIR):
    if not img_name.endswith('.jpg'): continue
    img_path = os.path.join(IMG_DIR, img_name)
    lbl_path = os.path.join(LBL_DIR, img_name.rsplit(".", 1)[0] + ".txt")
    
    gt_count = 0
    if os.path.exists(lbl_path):
        with open(lbl_path) as f:
            gt_count = sum(1 for line in f if len(line.strip()) > 0)
            
    if gt_count < 10:
        continue # Skip images with few objects
        
    results = model.predict(img_path, imgsz=832, conf=0.25, verbose=False)
    pred_count = len(results[0].boxes)
    
    # We want an image where the model missed several objects (suggesting congestion/merging)
    if gt_count > pred_count + 5:
        print(f"Candidate: {img_name} | GT: {gt_count} | Pred: {pred_count}")
        
