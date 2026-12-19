#!/usr/bin/env python3
import argparse
import cv2
import time
import sys
import csv
import os
import numpy as np
import tensorrt as trt
import pycuda.driver as cuda
import pycuda.autoinit

# ==========================================
# CONFIGURATION
# ==========================================
MODEL_PATH = os.path.join(os.path.dirname(__file__), "optimized_pcb_model_max.engine")

# MODEL SETTINGS
TILE_SIZE = 1024       # Must match training 'input_size'
STRIDE = 768           # Step size. Overlap = 1024 - 768 = 256px.
                       # 256px overlap ensures dots on seams are detected.

CONFIDENCE_THRESHOLD = 0.5

# NORMALIZATION (Critical for ResNet34)
MEAN = np.array([0.485, 0.456, 0.406], dtype=np.float32)
STD  = np.array([0.229, 0.224, 0.225], dtype=np.float32)

TRT_LOGGER = trt.Logger(trt.Logger.WARNING)

class PCBDetector:
    def __init__(self, model_path):
        print(f"--- LOADING AI: {model_path} ---")
        try:
            with open(model_path, 'rb') as f:
                engine_data = f.read()
            runtime = trt.Runtime(TRT_LOGGER)
            self.engine = runtime.deserialize_cuda_engine(engine_data)
            self.context = self.engine.create_execution_context()
            self.stream = cuda.Stream()
            self._allocate_buffers()
            print("✅ TensorRT Engine Loaded")
        except Exception as e:
            print(f"❌ Error: {e}")
            sys.exit(1)

    def _allocate_buffers(self):
        """Allocates pinned host and device memory for all engine I/O tensors."""
        self.h_inputs, self.d_inputs, self.input_names = [], [], []
        self.h_outputs, self.d_outputs, self.output_names = [], [], []

        for i in range(self.engine.num_io_tensors):
            name  = self.engine.get_tensor_name(i)
            shape = tuple(self.engine.get_tensor_shape(name))
            dtype = trt.nptype(self.engine.get_tensor_dtype(name))
            size  = int(np.prod(shape))
            host_buf   = cuda.pagelocked_empty(size, dtype)
            device_buf = cuda.mem_alloc(host_buf.nbytes)
            self.context.set_tensor_address(name, int(device_buf))
            if self.engine.get_tensor_mode(name) == trt.TensorIOMode.INPUT:
                self.h_inputs.append((host_buf, shape))
                self.d_inputs.append(device_buf)
                self.input_names.append(name)
            else:
                self.h_outputs.append((host_buf, shape))
                self.d_outputs.append(device_buf)
                self.output_names.append(name)

    def _infer(self, input_tensor):
        """Runs synchronous TensorRT inference. input_tensor: np.ndarray (1,3,H,W)"""
        host_in, _ = self.h_inputs[0]
        np.copyto(host_in, input_tensor.ravel())
        cuda.memcpy_htod_async(self.d_inputs[0], host_in, self.stream)
        self.context.execute_async_v3(self.stream.handle)
        host_out, out_shape = self.h_outputs[0]
        cuda.memcpy_dtoh_async(host_out, self.d_outputs[0], self.stream)
        self.stream.synchronize()
        return host_out.reshape(out_shape)

    def preprocess(self, img_bgr):
        """Prepares a 1024x1024 BGR tile for the model"""
        img = cv2.cvtColor(img_bgr, cv2.COLOR_BGR2RGB)
        img = img.astype(np.float32) / 255.0
        img = (img - MEAN) / STD
        img = img.transpose(2, 0, 1)
        return np.expand_dims(img, axis=0)

    def scan_large_image(self, full_img):
        """
        SLIDING WINDOW INFERENCE
        Scans a 3000x4000 image using 1024x1024 tiles.
        """
        H, W = full_img.shape[:2]
        
        # Output Heatmaps (2 channels: Circles, Squares)
        full_heatmap = np.zeros((2, H, W), dtype=np.float32)
        
        # Calculate grid coordinates
        x_points = list(range(0, W - TILE_SIZE, STRIDE))
        if W > TILE_SIZE: x_points.append(W - TILE_SIZE)
        
        y_points = list(range(0, H - TILE_SIZE, STRIDE))
        if H > TILE_SIZE: y_points.append(H - TILE_SIZE)

        total_tiles = len(x_points) * len(y_points)
        print(f"📷 Image Size: {W}x{H}")
        print(f"🧩 Processing {total_tiles} tiles (Size: {TILE_SIZE}, Stride: {STRIDE})...")

        count = 0
        t0 = time.time()

        for y in y_points:
            for x in x_points:
                count += 1
                
                # 1. Extract Tile
                tile = full_img[y:y+TILE_SIZE, x:x+TILE_SIZE]
                
                # 2. Run Inference
                input_tensor = self.preprocess(tile)
                output = self._infer(input_tensor)  # (1, 2, 1024, 1024)
                
                # 3. Merge Prediction
                # We use MAX merging. If a dot is detected in two overlapping 
                # tiles, we keep the stronger detection.
                full_heatmap[:, y:y+TILE_SIZE, x:x+TILE_SIZE] = np.maximum(
                    full_heatmap[:, y:y+TILE_SIZE, x:x+TILE_SIZE],
                    output[0]
                )
                
                # Optional: Print progress
                sys.stdout.write(f"\r   -> Tile {count}/{total_tiles} processed...")
                sys.stdout.flush()

        print(f"\n✅ Scan complete in {time.time()-t0:.2f}s")
        return full_heatmap

    def find_dots(self, heatmap):
        # Threshold
        mask = heatmap > CONFIDENCE_THRESHOLD
        
        # Local Maxima (Find peak pixel of each dot)
        kernel = np.ones((5,5), np.uint8)
        dilated = cv2.dilate(heatmap, kernel)
        peaks = (heatmap == dilated) & mask
        
        y_coords, x_coords = np.where(peaks)
        return list(zip(x_coords, y_coords))
    

# ==========================================
# MAIN
# ==========================================
def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="PCB dot detector — runs sliding-window TensorRT inference on an image."
    )
    parser.add_argument(
        "image",
        help="Path to the input image (e.g. board.jpg)",
    )
    parser.add_argument(
        "-o", "--output",
        default=None,
        help="Output CSV path. Defaults to <image_basename>_coordinates.csv next to the input image.",
    )
    parser.add_argument(
        "--model",
        default=MODEL_PATH,
        help=f"Path to the TensorRT .engine file (default: {MODEL_PATH})",
    )
    parser.add_argument(
        "--confidence",
        type=float,
        default=CONFIDENCE_THRESHOLD,
        help=f"Detection confidence threshold (default: {CONFIDENCE_THRESHOLD})",
    )
    return parser.parse_args()


def main() -> None:
    args = parse_args()

    # Resolve output path
    img_path: str = args.image
    if not os.path.isfile(img_path):
        print(f"Error: image not found: {img_path}", file=sys.stderr)
        sys.exit(1)

    if args.output:
        out_csv: str = args.output
    else:
        base = os.path.splitext(img_path)[0]
        out_csv = f"{base}_coordinates.csv"

    # Load image
    frame = cv2.imread(img_path)
    if frame is None:
        print(f"Error: could not read image: {img_path}", file=sys.stderr)
        sys.exit(1)

    global CONFIDENCE_THRESHOLD
    CONFIDENCE_THRESHOLD = args.confidence

    # Run detection
    detector = PCBDetector(args.model)
    heatmaps = detector.scan_large_image(frame)

    circles = detector.find_dots(heatmaps[0])
    squares = detector.find_dots(heatmaps[1])

    print(f"Results: {len(circles)} circles, {len(squares)} squares")

    # Write CSV
    os.makedirs(os.path.dirname(os.path.abspath(out_csv)), exist_ok=True)
    with open(out_csv, "w", newline="") as csvfile:
        writer = csv.writer(csvfile)
        writer.writerow(["Type", "X", "Y"])
        for cx, cy in circles:
            writer.writerow(["circle", cx, cy])
        for sx, sy in squares:
            writer.writerow(["square", sx, sy])

    print(f"Saved coordinates -> {out_csv}")


if __name__ == "__main__":
    main()
