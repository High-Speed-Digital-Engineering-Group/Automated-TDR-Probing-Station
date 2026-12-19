import csv
import os
import subprocess
import time
import numpy as np
import cv2 as cv
from typing import Tuple

#X_PIXEL_MAX = 3120
#Y_PIXEL_MAX = 4208

# Jetson's CUDA/TensorRT allocations come out of a small, fixed-size NvMap/CMA
# carveout that is shared with the desktop compositor and camera pipeline. Under
# memory pressure cuMemAlloc intermittently fails ("out of memory") even though
# system RAM looks fine, and it tends to succeed a few seconds later once the
# carveout frees back up. Retry a few times with a growing delay instead of
# failing the whole workflow outright.
# Interpreter that has tensorrt and pycuda (JetPack system Python by default)
CNN_PYTHON = os.environ.get("CNN_PYTHON", "python3.10")
CNN_MODEL_MAX_ATTEMPTS = 5
CNN_MODEL_RETRY_DELAY_S = 5


def _aruco_marker_side_length_px(marker_corners: np.ndarray) -> float:
    """Mean side length (px) of one detected ArUco marker's quad, used to spot
    a same-size-every-time non-marker feature that fools the ID decoder (see
    CNNHandler.aruco_size_outlier_tolerance)."""
    pts = marker_corners.reshape(4, 2)
    sides = [float(np.hypot(*(pts[i] - pts[(i + 1) % 4]))) for i in range(4)]
    return sum(sides) / len(sides)


class CNNHandler:
    def __init__(self, path_to_cnn_file : str):
        """Initialize CNNHandler with path to CNN model
        Args:
            path_to_cnn_file: Path to the CNN model executable
        """
        self.cnn_file_path : str = path_to_cnn_file
        self.undistored_image : str
        self.pixel_coords_csv : str
        self.ground_holes : list[Tuple[float, float]] = []
        self.trans_holes : list[Tuple[float, float]] = []
        # Set on the last process_csv_output()/main_workflow() failure so a
        # caller (e.g. a capture retry loop) can tell an ArUco/homography
        # problem -- which needs a fresh photo, since detection is
        # deterministic on the same pixels -- apart from a CNN-inference
        # problem, which just needs the model re-run.
        self.last_failure_stage : str | None = None
        # ArUco detections whose apparent side length (px) differs from the
        # per-photo median by more than this fraction are rejected before ID
        # assignment. The rig has a fixed-size, fixed-area non-marker feature
        # that the detector intermittently misreads as a genuine tag (seen
        # both as a stray extra ID and as a same-ID duplicate); real markers
        # share one physical size and working distance, so they cluster
        # tightly in pixel size while this artifact stands out.
        self.aruco_size_outlier_tolerance : float = 0.25
        self.known_marker_ids : list[int] = [0, 1, 2, 3, 4, 5]
        self.known_camera_points : list[Tuple[float, float]] = [(2914, 3969), (2886, 993), (769, 893), (798, 3859), (1500, 2000), (2300, 2000)]
        
        # Thick probe points
        self.known_movement_points : list[Tuple[float, float]] = [(24.60, 24.10), (194.40, 33.25), (194.10, 188.6), (24.25, 213.80), (24.40, 121.00), (194.40, 125.10)]
        
        # Pointy probe points
        # self.known_movement_points : list[Tuple[float, float]] = [(24.50, 24.30), (194.30, 33.60), (194.20, 188.70), (24.25, 214), (24.40, 121.20), (194.40, 125.40)]
        
        # self.known_camera_points : list[Tuple[float, float]] = []
        # self.known_movement_points : list[Tuple[float, float]] = [
        #     (20.7, 21.5),   # marker ID 0 center
        #     (30.5, 190.8),  # marker ID 1 center
        #     (190.7, 185.6), # marker ID 2 center
        #     (20.8, 210.8),  # marker ID 3 center
        #     ]
        #The x and y of these coordinates might be switches
        
        
    def call_cnn_model(self) -> bool:
        """Call the CNN model to process images and detect holes.

        Retries on failure since GPU allocation failures (cuMemAlloc OOM from the
        Jetson's shared NvMap/CMA carveout) are usually transient and clear up
        within a few seconds without any other intervention.
        Returns:
            True if successful, False otherwise
        """
        for attempt in range(1, CNN_MODEL_MAX_ATTEMPTS + 1):
            result = subprocess.run(
                [CNN_PYTHON, self.cnn_file_path, "-o", self.pixel_coords_csv, self.undistored_image],
                capture_output=True,
                text=True,
            )
            print(result.stdout, end="")
            print(result.stderr, end="")
            print(f"CNN model return code: {result.returncode} (attempt {attempt}/{CNN_MODEL_MAX_ATTEMPTS})")

            if result.returncode == 0:
                return True

            if attempt < CNN_MODEL_MAX_ATTEMPTS:
                delay = CNN_MODEL_RETRY_DELAY_S * attempt
                print(f"CNN model call failed, retrying in {delay}s...")
                time.sleep(delay)

        return False

    def compute_homography(self, cam_pts : list[Tuple[float, float]], move_pts : list[Tuple[float, float]]) -> np.ndarray:
        """Compute homography matrix from camera points to movement coordinates
        Args:
            cam_pts: List of camera pixel coordinates (at least 4 points)
            move_pts: List of movement coordinates (at least 4 points)
        Returns:
            3x3 homography matrix as numpy array
        """
        A = []

        for (x, y), (X, Y) in zip(cam_pts, move_pts):
            A.append([-x, -y, -1, 0, 0, 0, x*X, y*X, X])
            A.append([0, 0, 0, -x, -y, -1, x*Y, y*Y, Y])

        A = np.array(A)

        # Solve Ah = 0 using SVD
        U, S, Vt = np.linalg.svd(A)
        H = Vt[-1].reshape(3, 3)

        return H / H[2,2]


    def camera_to_movement(self, homo_graph : np.ndarray, cam_point : Tuple[float, float]) -> Tuple[float, float]:
        """Convert camera pixel coordinates to movement coordinates using homography
        Args:
            homo_graph: 3x3 homography matrix
            cam_point: Tuple of (x, y) pixel coordinates
        Returns:
            Tuple of (X, Y) movement coordinates
        """
        x, y = cam_point
        p = np.array([x, y, 1.0])

        mapped = homo_graph @ p
        mapped /= mapped[2]

        return (mapped[0], mapped[1])

    def compute_aruco_calibration_transform(self) -> np.ndarray | None:
        """Compute camera->movement transform from ArUco-updated correspondences using OpenCV.
        Returns:
            3x3 homography matrix if successful, else None
        """
        if len(self.known_camera_points) < 4 or len(self.known_movement_points) < 4:
            print("Need at least 4 point pairs for ArUco calibration transform")
            return None

        cam_pts = np.array(self.known_camera_points, dtype=np.float32)
        move_pts = np.array(self.known_movement_points, dtype=np.float32)

        H, _ = cv.findHomography(cam_pts, move_pts, method=0)
        if H is None:
            print("OpenCV homography calibration failed")
            return None

        return H
    
    def process_csv_output(self) -> bool:
        """Process the CSV output from the CNN model to extract hole coordinates
        Returns:
            True if successful, False otherwise
        """
        self.ground_holes = []
        self.trans_holes = []
        self.last_failure_stage = None

        if not self.pixel_coords_csv:
            print("No CSV file provided")
            self.last_failure_stage = "csv_missing"
            return False

        if not self.update_known_camera_points_from_aruco(self.undistored_image):
            print("Failed to update known camera points from ArUco markers")
            self.last_failure_stage = "aruco_calibration"
            return False

        # homo_graph = self.compute_homography(self.known_camera_points, self.known_movement_points)
        homo_graph = self.compute_aruco_calibration_transform()
        if homo_graph is None:
            print("ArUco calibration transform failed")
            self.last_failure_stage = "aruco_calibration"
            return False

        with open(self.pixel_coords_csv, newline='') as csvfile:
            reader = csv.reader(csvfile)
            print(f"Processing CSV file: {self.pixel_coords_csv}")
            next(reader)  # Skip header row
            for row in reader:
                holetype, x, y = row[0], float(row[1]), float(row[2])
                newx, newy = self.camera_to_movement(homo_graph, (x, y))
                newx = round(newx, 2)
                newy = round(newy, 2)

                if holetype == "square":
                    self.ground_holes.append((newx, newy))
                elif holetype == "circle":
                    self.trans_holes.append((newx, newy))

        if(len(self.ground_holes) == 0):
            print("No ground holes detected in CSV")
            self.last_failure_stage = "no_ground_holes"
            return False
        if(len(self.trans_holes) == 0):
            print("No transmission holes detected in CSV")
            self.last_failure_stage = "no_trans_holes"
            return False
        return True

    def main_workflow(self, undistored_image_path: str, pixel_coords_csv: str | None = None) -> bool:
        """Main workflow for CNN handling
        Returns:
            True if successful, False otherwise
        """
        self.undistored_image = undistored_image_path
        if pixel_coords_csv:
            self.pixel_coords_csv = pixel_coords_csv
        else:
            self.pixel_coords_csv = "cnn_output.csv" #will most definitely fail if not provided, but just in case the CNN model has a default output path

        self.last_failure_stage = None
        if not self.call_cnn_model():
            print("CNN model call failed")
            self.last_failure_stage = "cnn_model"
            return False

        if not self.process_csv_output():
            print("CSV processing failed")
            return False
        
        return True
    
    def get_hole_lists(self) -> Tuple[list[Tuple[float, float]], list[Tuple[float, float]]]:
        """Get the lists of detected holes
        Returns:
            Tuple containing two lists: (ground_holes, trans_holes)
        """
        return self.ground_holes, self.trans_holes
    
    def get_ground_holes(self) -> list[Tuple[float, float]]:
        """Get the list of detected ground holes
        Returns:
            List of tuples representing ground hole coordinates
        """
        return self.ground_holes
    
    def get_trans_holes(self) -> list[Tuple[float, float]]:
        """Get the list of detected transmission holes
        Returns:
            List of tuples representing transmission hole coordinates
        """
        return self.trans_holes
    
    def update_known_camera_points_from_aruco(self, aruco_image_path: str) -> bool:
        """Detect ArUco markers and update self.known_camera_points in the same
        order as self.known_movement_points.

        Marker ID mapping is defined by self.known_marker_ids:
            known_marker_ids[i] -> known_movement_points[i]

        Args:
            aruco_image_path: Path to image containing required ArUco markers

        Returns:
            True if all required markers were found, False otherwise
        """
        image = cv.imread(aruco_image_path)
        if image is None:
            print(f"Could not read image: {aruco_image_path}")
            return False

        if len(self.known_marker_ids) != len(self.known_movement_points):
            print("known_marker_ids length must match known_movement_points length")
            return False

        required_ids_ordered = list(self.known_marker_ids)
        if len(required_ids_ordered) < 4:
            print("Need at least 4 known movement points to calibrate from ArUco markers")
            return False

        gray = cv.cvtColor(image, cv.COLOR_BGR2GRAY)

        aruco_dict = cv.aruco.getPredefinedDictionary(cv.aruco.DICT_4X4_50)
        detector_params = cv.aruco.DetectorParameters()
        detector_params.cornerRefinementMethod = cv.aruco.CORNER_REFINE_SUBPIX
        detector_params.adaptiveThreshWinSizeMin = 3
        detector_params.adaptiveThreshWinSizeMax = 53
        detector_params.adaptiveThreshWinSizeStep = 4

        detector = cv.aruco.ArucoDetector(aruco_dict, detector_params)

        image_variants = [
            ("gray", gray),
            ("equalized", cv.equalizeHist(gray)),
            ("gaussian_blur", cv.GaussianBlur(gray, (5, 5), 0)),
        ]

        best_corners = None
        best_ids = None
        best_variant_name = ""
        best_required_count = -1

        required_ids = set(required_ids_ordered)
        for variant_name, variant_image in image_variants:
            corners, ids, _ = detector.detectMarkers(variant_image)
            if ids is None:
                found_set: set[int] = set()
            else:
                found_set = {int(marker_id) for marker_id in ids.flatten()}

            required_count = len(required_ids.intersection(found_set))
            if required_count > best_required_count:
                best_required_count = required_count
                best_corners = corners
                best_ids = ids
                best_variant_name = variant_name
            if required_count == len(required_ids):
                break

        corners = best_corners
        ids = best_ids

        if ids is None:
            print("No ArUco markers detected")
            return False

        ids = ids.flatten()
        print(f"ArUco detection variant '{best_variant_name}' found IDs: {sorted(int(x) for x in ids)}")

        # Reject detections whose apparent size is an outlier vs. this photo's
        # median -- see aruco_size_outlier_tolerance. This is what actually
        # filters the fake marker: it does not matter whether it happens to
        # decode as a duplicate of a real ID or as a stray extra one, either
        # way its size gives it away.
        side_lengths_px = [_aruco_marker_side_length_px(c) for c in corners]
        median_side_px = float(np.median(side_lengths_px)) if side_lengths_px else 0.0
        keep_idx = [
            i for i, side in enumerate(side_lengths_px)
            if median_side_px > 0
            and abs(side - median_side_px) <= self.aruco_size_outlier_tolerance * median_side_px
        ]
        if len(keep_idx) < len(ids):
            rejected_ids = sorted(int(ids[i]) for i in range(len(ids)) if i not in keep_idx)
            print(
                f"[WARN] Rejected {len(ids) - len(keep_idx)} ArUco detection(s) as size outlier(s) "
                f"(median side {median_side_px:.1f}px, tolerance +/-{self.aruco_size_outlier_tolerance:.0%}): "
                f"ID(s) {rejected_ids}"
            )
        corners = [corners[i] for i in keep_idx]
        ids = ids[keep_idx]

        detected_top_left: dict[int, Tuple[float, float]] = {}
        duplicate_required_ids: set[int] = set()

        for marker_corners, marker_id in zip(corners, ids):
            marker_id = int(marker_id)
            if marker_id in detected_top_left:
                if marker_id in required_ids:
                    duplicate_required_ids.add(marker_id)
                continue
            pts = marker_corners.reshape(4, 2)
            top_left_x = float(pts[0][0])
            top_left_y = float(pts[0][1])
            detected_top_left[marker_id] = (top_left_x, top_left_y)

        if duplicate_required_ids:
            print(
                f"[ERROR] Ambiguous ArUco detection: required marker ID(s) "
                f"{sorted(duplicate_required_ids)} detected more than once even after size "
                "filtering -- refusing to guess which one is genuine."
            )
            return False

        if not all(marker_id in detected_top_left for marker_id in required_ids_ordered):
            print(f"Did not detect all required markers. Found IDs: {sorted(detected_top_left.keys())}")
            return False

        self.known_camera_points = [detected_top_left[marker_id] for marker_id in required_ids_ordered]

        print("Updated known_camera_points from ArUco top-left corners:")
        for marker_id, cam_pt, move_pt in zip(self.known_marker_ids, self.known_camera_points, self.known_movement_points):
            print(f"ID {marker_id} -> camera point {cam_pt} -> movement point {move_pt}")

        return True
