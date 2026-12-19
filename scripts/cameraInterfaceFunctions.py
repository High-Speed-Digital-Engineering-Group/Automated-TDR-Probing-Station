from .printerInterfaceFunctions import PrinterInterface

import cv2 as cv
import time
from typing import Tuple

class CameraInterface:
    def __init__(self):
        """Initialize CameraInterface with camera parameters
        """
        self.CAMERA_POSITION_X = 117.5
        self.CAMERA_POSITION_Y = 180
        self.CAMERA_POSITION_Z = 140
        self.CAMERA_RESOLUTION_X = 4208
        self.CAMERA_RESOLUTION_Y = 3120 
        self.focus_min_score = 350.0
        self.focus_peak_margin = 20.0
        self.focus_score_jitter_limit = 220.0
        self.focus_scan_min = 0
        self.focus_scan_max = 255
        self.focus_scan_steps = 18
        self.focus_fine_window = 24
        self.focus_fine_steps = 9
        self.focus_settle_seconds = 0.08
        self.focus_frame_samples = 3
        self.focus_verify_samples = 5
        self.max_marker_attempts = 15
        self.max_consecutive_read_failures = 10
        self.focus_roi_center: Tuple[int, int] | None = (3000, 2924)
        self.focus_roi_half_size = 180
        self.camera_warmup_seconds = 1.2
        self.camera_warmup_frames = 20
        self.required_aruco_ids = {0, 1, 2, 3}
        self.default_photo_path = "dataFiles/images/default_photo.png"
        self.printer : PrinterInterface = PrinterInterface()

    def _compute_sharpness(self, frame) -> float:
        gray = cv.cvtColor(frame, cv.COLOR_BGR2GRAY)
        if self.focus_roi_center is None:
            return float(cv.Laplacian(gray, cv.CV_64F).var())

        x_center, y_center = self.focus_roi_center
        half_size = self.focus_roi_half_size

        x_min = max(0, x_center - half_size)
        x_max = min(gray.shape[1], x_center + half_size)
        y_min = max(0, y_center - half_size)
        y_max = min(gray.shape[0], y_center + half_size)

        roi = gray[y_min:y_max, x_min:x_max]
        if roi.size == 0:
            return float(cv.Laplacian(gray, cv.CV_64F).var())
        return float(cv.Laplacian(roi, cv.CV_64F).var())

    def _generate_focus_values(self, start: int, stop: int, steps: int) -> list[int]:
        if steps <= 1:
            return [int(start)]
        raw_values = [
            int(round(start + ((stop - start) * idx) / (steps - 1)))
            for idx in range(steps)
        ]
        unique_values: list[int] = []
        for value in raw_values:
            if not unique_values or value != unique_values[-1]:
                unique_values.append(value)
        return unique_values

    def _set_focus_value(self, camera, focus_value: int) -> bool:
        camera.set(cv.CAP_PROP_AUTOFOCUS, 0)
        if not camera.set(cv.CAP_PROP_FOCUS, float(focus_value)):
            return False
        time.sleep(self.focus_settle_seconds)
        return True

    def _sample_focus_score(self, camera, sample_count: int) -> Tuple[bool, float, object | None]:
        scores: list[float] = []
        best_frame = None
        best_score = -1.0

        for _ in range(sample_count):
            ret, frame = camera.read()
            if not ret or frame is None:
                continue
            score = self._compute_sharpness(frame)
            scores.append(score)
            if score > best_score:
                best_score = score
                best_frame = frame.copy()

        if not scores:
            return False, -1.0, None

        return True, sum(scores) / len(scores), best_frame

    def _scan_focus_values(self, camera, focus_values: list[int]) -> Tuple[bool, int, float, object | None]:
        best_focus = -1
        best_score = -1.0
        best_frame = None

        for focus_value in focus_values:
            if not self._set_focus_value(camera, focus_value):
                continue

            ok, avg_score, frame = self._sample_focus_score(camera, self.focus_frame_samples)
            if not ok:
                continue

            print(f"Focus scan value {focus_value} -> avg sharpness {avg_score:.2f}")
            if avg_score > best_score:
                best_score = avg_score
                best_focus = focus_value
                best_frame = frame

        if best_focus < 0:
            return False, -1, -1.0, None

        return True, best_focus, best_score, best_frame

    def _focus_camera(self, camera) -> Tuple[bool, float, object | None]:
        camera.set(cv.CAP_PROP_AUTOFOCUS, 0)

        coarse_values = self._generate_focus_values(
            self.focus_scan_min,
            self.focus_scan_max,
            self.focus_scan_steps,
        )
        coarse_ok, coarse_focus, coarse_score, coarse_frame = self._scan_focus_values(camera, coarse_values)
        if not coarse_ok:
            print("Focus scan failed: no valid frames in coarse scan")
            return False, -1.0, None

        fine_start = max(self.focus_scan_min, coarse_focus - self.focus_fine_window)
        fine_stop = min(self.focus_scan_max, coarse_focus + self.focus_fine_window)
        fine_values = self._generate_focus_values(fine_start, fine_stop, self.focus_fine_steps)
        fine_ok, fine_focus, fine_score, fine_frame = self._scan_focus_values(camera, fine_values)

        if fine_ok and fine_score >= coarse_score:
            best_focus = fine_focus
            best_score = fine_score
            best_frame = fine_frame
        else:
            best_focus = coarse_focus
            best_score = coarse_score
            best_frame = coarse_frame

        if not self._set_focus_value(camera, best_focus):
            print("Failed to set final focus value")
            return False, -1.0, None

        verify_scores: list[float] = []
        for _ in range(self.focus_verify_samples):
            ok, score, frame = self._sample_focus_score(camera, 1)
            if not ok:
                continue
            verify_scores.append(score)
            if frame is not None and score >= best_score:
                best_score = score
                best_frame = frame

        if not verify_scores:
            print("Focus verify failed: could not read frames at locked focus")
            return False, -1.0, None

        verify_mean = sum(verify_scores) / len(verify_scores)
        verify_min = min(verify_scores)
        verify_max = max(verify_scores)

        print(
            f"Focus locked at value {best_focus}: mean {verify_mean:.2f}, "
            f"min {verify_min:.2f}, max {verify_max:.2f}"
        )

        if verify_mean < self.focus_min_score:
            print(
                f"Focus verify mean below threshold: {verify_mean:.2f} < {self.focus_min_score:.2f}"
            )
            return False, -1.0, None

        if (verify_max - verify_min) > self.focus_score_jitter_limit:
            print(
                f"Focus verify jitter too high: {(verify_max - verify_min):.2f} > "
                f"{self.focus_score_jitter_limit:.2f}"
            )
            return False, -1.0, None

        if (best_score - verify_mean) < self.focus_peak_margin:
            print(
                f"Focus peak margin too small: {(best_score - verify_mean):.2f} < "
                f"{self.focus_peak_margin:.2f}"
            )
            return False, -1.0, None

        return True, verify_mean, best_frame

    def _open_camera(self):
        camera = cv.VideoCapture(0)
        if not camera.isOpened():
            return None

        camera.set(cv.CAP_PROP_FRAME_WIDTH, self.CAMERA_RESOLUTION_X)
        camera.set(cv.CAP_PROP_FRAME_HEIGHT, self.CAMERA_RESOLUTION_Y)
        camera.set(cv.CAP_PROP_BUFFERSIZE, 1)
        camera.set(cv.CAP_PROP_AUTOFOCUS, 1)
        return camera

    def _warmup_camera(self, camera) -> None:
        time.sleep(self.camera_warmup_seconds)
        for _ in range(self.camera_warmup_frames):
            camera.read()

    def _save_capture_outputs(self, frame, photo_path: str) -> bool:
        if cv.imwrite(self.default_photo_path, frame): #type: ignore
            print(f"Updated default photo at {self.default_photo_path}")
        else:
            print(f"Failed to update default photo at {self.default_photo_path}")

        if not cv.imwrite(photo_path, frame): #type: ignore
            print(f"Failed to save photo to {photo_path}")
            return False

        print(f"Photo saved successfully to {photo_path}")
        return True

    def _detect_aruco_ids(self, frame) -> set[int]:
        gray = cv.cvtColor(frame, cv.COLOR_BGR2GRAY)
        detector_params = cv.aruco.DetectorParameters()
        detector_params.cornerRefinementMethod = cv.aruco.CORNER_REFINE_SUBPIX
        detector_params.adaptiveThreshWinSizeMin = 3
        detector_params.adaptiveThreshWinSizeMax = 53
        detector_params.adaptiveThreshWinSizeStep = 4
        aruco_dict = cv.aruco.getPredefinedDictionary(cv.aruco.DICT_4X4_50)
        detector = cv.aruco.ArucoDetector(aruco_dict, detector_params)

        best_ids: set[int] = set()
        for variant in (gray, cv.equalizeHist(gray)):
            _, ids, _ = detector.detectMarkers(variant)
            found = set() if ids is None else {int(v) for v in ids.flatten()}
            if len(found.intersection(self.required_aruco_ids)) > len(best_ids.intersection(self.required_aruco_ids)):
                best_ids = found
            if self.required_aruco_ids.issubset(found):
                break
        return best_ids

    def photoPosition(self) -> bool:
        """Reposition the camera to picture taking position
        Returns:
            True if successful, False otherwise
        """
        if not self.printer.send_gcode_to_moonraker(f"G1 Z{self.CAMERA_POSITION_Z} F6000").success:
            print("Failed to move camera to photo position")
            return False
    
        if not self.printer.send_gcode_to_moonraker(f"G1 X{self.CAMERA_POSITION_X} Y{self.CAMERA_POSITION_Y} F6000").success:
            print("Failed to move camera to photo position")
            return False
        return True
    
    def takePhoto(self, photo_path: str) -> bool:
        """Take a photo using the camera at the current position
        Args:
            photo_path: Path where the photo will be saved
        Returns:
            True if successful, False otherwise
        """
        if not self.photoPosition():
            return False

        camera = self._open_camera()
        if camera is None:
            print("Failed to open camera /dev/video0")
            return False

        # Warm up and flush startup/stale frames
        self._warmup_camera(camera)

        focus_ok, focus_score, focused_frame = self._focus_camera(camera)
        if not focus_ok:
            print("Focus failed; falling back to standard single-frame capture")
            ret, frame = camera.read()
            camera.release()
            if not ret or frame is None:
                print("Fallback capture failed: could not read frame")
                return False
            return self._save_capture_outputs(frame, photo_path)

        if focused_frame is not None and cv.imwrite(self.default_photo_path, focused_frame): #type: ignore
            print(f"Saved focused debug frame to {self.default_photo_path} (score {focus_score:.2f})")
        elif focused_frame is not None:
            print(f"Failed to save focused debug frame to {self.default_photo_path}")

        validated_frame = None
        marker_attempt = 0
        consecutive_read_failures = 0
        while marker_attempt < self.max_marker_attempts and validated_frame is None:
            ret, frame = camera.read()
            marker_attempt += 1

            if not ret or frame is None:
                consecutive_read_failures += 1
                print(f"Failed to capture frame during marker check (attempt {marker_attempt})")

                if consecutive_read_failures >= self.max_consecutive_read_failures:
                    print("Too many consecutive frame read failures during marker check. Reinitializing camera...")
                    camera.release()
                    camera = self._open_camera()
                    if camera is None:
                        print("Camera reinitialization failed")
                        return False
                    self._warmup_camera(camera)

                    focus_ok, focus_score, focused_frame = self._focus_camera(camera)
                    if not focus_ok:
                        camera.release()
                        return False
                    print(f"Focus reacquired after camera reset (score {focus_score:.2f})")
                    consecutive_read_failures = 0

                time.sleep(0.1)
                continue

            consecutive_read_failures = 0
            detected_ids = self._detect_aruco_ids(frame)
            missing_ids = sorted(self.required_aruco_ids - detected_ids)
            print(
                f"Marker attempt {marker_attempt} - IDs: {sorted(detected_ids)}; "
                f"missing required IDs: {missing_ids}"
            )

            if not missing_ids:
                validated_frame = frame.copy()
                print(
                    f"ArUco validated at locked focus on marker attempt {marker_attempt}"
                )
            else:
                self.printer.send_gcode_to_moonraker("G90") #set to absolute positioning mode for corrective move
                self.printer.move(x=self.CAMERA_POSITION_X, y=self.CAMERA_POSITION_Y, z=self.CAMERA_POSITION_Z, speed=3000)
                time.sleep(0.1)

        if validated_frame is None:
            print(
                f"Could not detect all required ArUco markers {sorted(self.required_aruco_ids)} "
                f"after {self.max_marker_attempts} marker attempts at locked focus"
            )
            camera.release()
            return False

        camera.release()

        if cv.imwrite(self.default_photo_path, validated_frame): #type: ignore
            print(f"Updated default photo with validated frame at {self.default_photo_path}")
        else:
            print(f"Failed to update default photo at {self.default_photo_path}")

        return self._save_capture_outputs(validated_frame, photo_path)


if __name__ == "__main__":
    camera = CameraInterface()
    photo_path = "captured_photo.png"
    
    if camera.takePhoto(photo_path):
        print(f"Successfully captured photo at {photo_path}")
    else:
        print("Failed to capture photo")