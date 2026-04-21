from ultralytics import YOLO

# Load the Medium model 
model = YOLO("runs/detect/train/weights/best.pt")

if __name__ == '__main__':
    print("Starting GPU-Accelerated Training on RTX 3050...")
    
    results = model.train(
        data="data.yaml",
        epochs=50,         
        imgsz=640,         
        batch=8,           # Good for RTX 3050
        device=0,          # 0 = Use NVIDIA GPU
        workers=4,         # Uses more threads for faster data loading

        rect=True,         # FIX: Prevents the "pixel stretching"
        cos_lr=True,       # Helps the model learn more smoothly
        overlap_mask=False,# Better for distinct objects like parcels
        
        mosaic=0.0,        # small or partially off-screen parcels
        mixup=0.0,         # Disables blending images
        copy_paste=0.0,    # Disables copy-pasting objects
        degrees=0.0,       # Slight rotation only
        perspective=0.0,   # Disables 3D perspective distortion
        flipud=0.0,        # Disables vertical flips 
        fliplr=0.5         # Horizontal flip is okay for symmetry
    )
    
    print("Training Complete! The Medium brain is ready.")