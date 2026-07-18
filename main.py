import cv2 as cv
import os
import time
import numpy as np 
import math

# Maximum pixel distance between consecutive frames to consider it the same vehicle
# Increased to 80 to maintain track stability at lower processing frame rates
MAX_DISTANCE = 80  
FOLDER_OUTPUT = "folder_images"
LINEA_X  = 200
# Expanded activation strip width to ensure fast-moving vehicles are captured
LINE_TOLERANCE = 50 

# Load the COCO class names from the configuration file
with open('input/object_detection_classes_coco.txt', 'r') as f:
    class_names = f.read().split('\n')

# Generate a unique color array for each class for visualization purposes
COLORS = np.random.uniform(0, 255, size=(len(class_names), 3))

# Load the pre-trained DNN model using the TensorFlow framework
model = cv.dnn.readNet(model='input/frozen_inference_graph.pb',
                        config='input/ssd_mobilenet_v2_coco_2018_03_29.pbtxt.txt', framework='TensorFlow')

# Initialize the MOG2 Background Subtractor to isolate moving objects
backSub = cv.createBackgroundSubtractorMOG2(history=500, varThreshold=25, detectShadows=True)

# Open the source video file
cap = cv.VideoCapture('strada_campagna2.mp4')

# Verify if the video file opened successfully
if not cap.isOpened():
    print("Error: Cannot open video file ")
    exit()

# Ensure the output folder exists, create it if it doesn't
if not os.path.exists(FOLDER_OUTPUT):
    os.makedirs(FOLDER_OUTPUT)

# --- TRACKING AND COUNTING DATA STRUCTURES ---
# Dictionary to store tracked targets: { car_id: (center_x, center_y, missing_frame_count) }
tracked_cars = {}  
# Incremental counter to assign unique IDs to new vehicles
next_car_id = 1    
# Counter for unique cars crossing the threshold line
counter = 0                 
# Set registry to prevent counting the same vehicle ID multiple times
already_counted_cars = set()    

# Retrieve video properties for the output video configuration
frame_width = int(cap.get(3))
frame_height = int(cap.get(4))
# Initialize the VideoWriter object to save the output analytics video
out = cv.VideoWriter('../../outputs/video_result.mp4', cv.VideoWriter_fourcc(*'mp4v'), 30, (frame_width, frame_height))

# Main processing loop across all video frames
while cap.isOpened():
    ret, frame = cap.read()
    if not ret:
        break

    image_height, image_width, _ = frame.shape
    start = time.time()
    
    # Apply background subtraction to obtain the initial motion mask
    fg_mask = backSub.apply(frame)
    # Threshold the mask to eliminate detected shadows (gray pixels) and keep only solid motion
    _, fg_mask = cv.threshold(fg_mask, 254, 255, cv.THRESH_BINARY)
    
    # Detect contours within the binary motion mask
    contours, _ = cv.findContours(fg_mask, cv.RETR_EXTERNAL, cv.CHAIN_APPROX_SIMPLE)

    # Draw the counting gate line on the frame
    cv.line(frame, (LINEA_X, 0), (LINEA_X, image_height), (0, 255, 255), 2)

    # Temporary list to store verified cars detected within the CURRENT frame
    current_frame_cars = []

    for contour in contours:
        # Lowered to 800 to detect smaller or more distant vehicles further up the country road
        if cv.contourArea(contour) < 800:  
            continue
            
        x, y, w, h = cv.boundingRect(contour)
        
        # --- PRE-DNN GEOMETRIC FILTER ---
        # Lowered to 0.4 to accommodate vehicles moving directly towards or away from the camera 
        # where the bounding box geometry approaches a square or vertical aspect ratio.
        aspect_ratio = float(w) / h
        if aspect_ratio < 0.4: 
            continue  
            
        # Extract the color Region of Interest (ROI) from the current frame
        roi = frame[y:y+h, x:x+w]
        if roi.size == 0:
            continue
            
        # Standardized to 300x300 pixels to match the native design configuration of MobileNet SSD v2
        blob = cv.dnn.blobFromImage(image=roi, size=(300, 300), mean=(104, 117, 123), swapRB=True, crop=False)
        model.setInput(blob)
        output = model.forward()

        # Parse deep learning inferences for the current ROI
        for detection in output[0, 0, :, :]:
            confidence = detection[2]
            
            # Lowered confidence threshold to 0.20 to catch partially obscured or distant targets
            if confidence > 0.20:
                class_id = int(detection[1])
                class_name = class_names[class_id - 1]
                
                # --- STRICT CAR-ONLY FILTER ---
                if class_name == 'car':
                    # Compute the geometric center (centroid) of the validated bounding box
                    cX = int(x + w / 2)
                    cY = int(y + h / 2)
                    
                    # Store the detection data for tracking processing
                    current_frame_cars.append((cX, cY, x, y, w, h, class_id))
                    # Exit detection loop for this contour once a car is confirmed
                    break 

    # --- ID ASSIGNMENT AND TRACKING LOGIC ---
    new_tracked_cars = {}

    for (cX, cY, x, y, w, h, class_id) in current_frame_cars:
        assigned_id = None
        min_dist = 999999.0 
        
        # Match current centroid against active targets from the previous frame using Pure Euclidean Distance
        for car_id, (old_cX, old_cY, missing_count) in tracked_cars.items():
            dist = math.hypot(cX - old_cX, cY - old_cY)
            if dist < min_dist and dist < MAX_DISTANCE: 
                min_dist = dist
                assigned_id = car_id
        
        # If no match is close enough, initialize a brand new target track with a unique ID
        if assigned_id is None:
            assigned_id = next_car_id
            next_car_id += 1
            
        # Register the updated spatial coordinates and reset the missing frame count to 0
        new_tracked_cars[assigned_id] = (cX, cY, 0) 
        
        # --- COUNTING LOGIC WITH SPATIAL BOUNDING FILTER (VIRTUAL PHOTOCELL) ---
        # Check if the vehicle's centroid falls inside the narrow activation strip past the line
        if (LINEA_X - LINE_TOLERANCE) <= cX <= (LINEA_X + LINE_TOLERANCE):
            if assigned_id not in already_counted_cars:
                already_counted_cars.add(assigned_id)
                counter += 1
                print(f"Car ID {assigned_id} crossed the line! Total count: {counter}")

        # Dynamic visualization: Draw bounding boxes and individual tracking labels
        color = COLORS[class_id % len(COLORS)]
        cv.rectangle(frame, (x, y), (x + w, y + h), color, thickness=2)
        cv.putText(frame, f"ID {assigned_id}", (x, y - 5), cv.FONT_HERSHEY_SIMPLEX, 0.6, color, 2)

    # Handle lost tracks: Keep objects in memory for up to 5 consecutive missing frames
    # This prevents ID switches due to brief occlusions (e.g., passing behind poles or trees)
    for car_id, (old_cX, old_cY, missing_count) in tracked_cars.items():
        if car_id not in new_tracked_cars and missing_count < 5:
            new_tracked_cars[car_id] = (old_cX, old_cY, missing_count + 1)

    # Update the global tracking registry with the new frame states
    tracked_cars = new_tracked_cars

    # Performance monitoring & Analytics UI overlay
    cv.putText(frame, f"Total Cars: {counter}", (20, 70), cv.FONT_HERSHEY_SIMPLEX, 1, (0, 0, 255), 2)

    end = time.time()
    fps = 1 / (end - start)
    cv.putText(frame, f"{fps:.2f} FPS", (20, 30), cv.FONT_HERSHEY_SIMPLEX, 1, (0, 255, 0), 2) 
    
    # Render UI and save output stream
    cv.imshow('Exclusive Car Analysis', frame)
    out.write(frame)
    
    # Gracefully exit when the 'q' key is triggered
    if cv.waitKey(10) & 0xFF == ord('q'):
        break

print("Total number of unique cars that crossed the line:", counter)
# Resource cleanup and deallocation
cap.release()
out.release()
cv.destroyAllWindows()