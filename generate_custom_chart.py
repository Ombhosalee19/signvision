import os
import cv2
import numpy as np
import mediapipe as mp
import string

def create_asl_chart(dataset_dir="ml/data/custom_dataset", output_path="static/images/asl_alphabet.png"):
    print(f"Creating custom ASL chart from {dataset_dir}...")
    
    mp_hands = mp.solutions.hands
    mp_drawing = mp.solutions.drawing_utils
    mp_drawing_styles = mp.solutions.drawing_styles
    hands = mp_hands.Hands(static_image_mode=True, max_num_hands=1, min_detection_confidence=0.5)
    
    # Grid settings
    cols = 7
    rows = 4
    cell_w = 200
    cell_h = 240
    padding = 20
    
    # Dark theme background (#1f1f24 is BGR: 36, 31, 31)
    bg_color = (36, 31, 31) 
    text_color = (255, 193, 192) # #c0c1ff in BGR
    
    # Canvas
    chart_w = cols * cell_w
    chart_h = rows * cell_h
    canvas = np.full((chart_h, chart_w, 3), bg_color, dtype=np.uint8)
    
    letters = list(string.ascii_uppercase)
    
    for idx, letter in enumerate(letters):
        letter_dir = os.path.join(dataset_dir, letter)
        if not os.path.exists(letter_dir):
            continue
            
        images = [f for f in os.listdir(letter_dir) if f.endswith(('.png', '.jpg', '.jpeg'))]
        if not images:
            continue
            
        # Try to find an image where a hand is successfully detected
        best_crop = None
        for img_name in images[:10]: # Try up to 10 images
            img_path = os.path.join(letter_dir, img_name)
            img = cv2.imread(img_path)
            if img is None:
                continue
                
            img_rgb = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
            results = hands.process(img_rgb)
            
            if results.multi_hand_landmarks:
                # Draw landmarks
                annotated_img = img.copy()
                for hand_landmarks in results.multi_hand_landmarks:
                    mp_drawing.draw_landmarks(
                        annotated_img,
                        hand_landmarks,
                        mp_hands.HAND_CONNECTIONS,
                        mp_drawing_styles.get_default_hand_landmarks_style(),
                        mp_drawing_styles.get_default_hand_connections_style())
                
                # Calculate bounding box
                h, w, _ = annotated_img.shape
                x_min, y_min = w, h
                x_max, y_max = 0, 0
                
                for lm in results.multi_hand_landmarks[0].landmark:
                    x, y = int(lm.x * w), int(lm.y * h)
                    x_min = min(x_min, x)
                    y_min = min(y_min, y)
                    x_max = max(x_max, x)
                    y_max = max(y_max, y)
                    
                # Add padding to bounding box
                pad = 40
                x_min = max(0, x_min - pad)
                y_min = max(0, y_min - pad)
                x_max = min(w, x_max + pad)
                y_max = min(h, y_max + pad)
                
                # Crop
                crop = annotated_img[y_min:y_max, x_min:x_max]
                
                # Resize keeping aspect ratio, pad to fit cell
                crop_h, crop_w = crop.shape[:2]
                if crop_h > 0 and crop_w > 0:
                    scale = min((cell_w - 40) / crop_w, (cell_h - 80) / crop_h)
                    new_w = int(crop_w * scale)
                    new_h = int(crop_h * scale)
                    resized = cv2.resize(crop, (new_w, new_h))
                    
                    # Create empty cell background
                    cell = np.full((cell_h - 40, cell_w - 40, 3), bg_color, dtype=np.uint8)
                    
                    # Center the image
                    y_off = (cell_h - 40 - new_h) // 2
                    x_off = (cell_w - 40 - new_w) // 2
                    cell[y_off:y_off+new_h, x_off:x_off+new_w] = resized
                    
                    best_crop = cell
                    break # Found a good one!
        
        if best_crop is not None:
            # Calculate grid position
            row = idx // cols
            col = idx % cols
            
            x_start = col * cell_w + 20
            y_start = row * cell_h + 20
            
            # Place image
            canvas[y_start:y_start+(cell_h-40), x_start:x_start+(cell_w-40)] = best_crop
            
            # Draw letter
            text_size = cv2.getTextSize(letter, cv2.FONT_HERSHEY_DUPLEX, 1.5, 2)[0]
            text_x = col * cell_w + (cell_w - text_size[0]) // 2
            text_y = row * cell_h + cell_h - 10
            cv2.putText(canvas, letter, (text_x, text_y), cv2.FONT_HERSHEY_DUPLEX, 1.5, text_color, 2)
            print(f"Processed {letter}")

    # Add rounded corners to the whole image
    radius = 30
    mask = np.zeros(canvas.shape[:2], dtype=np.uint8)
    cv2.rectangle(mask, (radius, 0), (chart_w - radius, chart_h), 255, -1)
    cv2.rectangle(mask, (0, radius), (chart_w, chart_h - radius), 255, -1)
    cv2.circle(mask, (radius, radius), radius, 255, -1)
    cv2.circle(mask, (chart_w - radius, radius), radius, 255, -1)
    cv2.circle(mask, (radius, chart_h - radius), radius, 255, -1)
    cv2.circle(mask, (chart_w - radius, chart_h - radius), radius, 255, -1)
    
    # Optional: Save with transparency if desired, but JPEG/PNG without alpha is fine
    # Let's just save it
    os.makedirs(os.path.dirname(output_path), exist_ok=True)
    cv2.imwrite(output_path, canvas)
    print(f"Chart saved successfully to {output_path}")

if __name__ == "__main__":
    create_asl_chart()
