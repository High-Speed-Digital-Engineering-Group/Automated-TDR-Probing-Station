from concurrent.futures import ThreadPoolExecutor, Future
from typing import Tuple
from PIL import Image, ImageDraw, ImageFont

# Visualization color definitions
RED = (255, 0, 0)  # Red
WHITE = (255, 255, 255)  # White

# Hole and image rendering parameters
IMAGE_ZERO_OFFSET_Y = 4410 # Y-axis offset in pixels for the image origin
IMAGE_ZERO_OFFSET_X = 3130  # X-axis offset in pixels for the image origin
IMAGE_SCALE_X = 15  # Scale factor to convert mm coordinates to image pixels
IMAGE_SCALE_Y = 15  # Scale factor to convert mm coordinates to image pixels

# Text and label rendering parameters
TRANSMISSION_DECIMAL_PLACES = 2  # Number of decimal places to round impedance values in visualization
TEXT_BUFFER = 5  # Buffer space in pixels between the hole circle and impedance text labels
TEXT_BACKGROUND_PADDING = 6  # Padding (px) around text for the white background box

class DataVisualizer:
    def __init__(self, image_path: str = "visualization.png"):
        """Initialize DataVisualizer with image output path
        Args:
            image_path: Path where visualization images will be saved
        """
        self.image_file_path: str = image_path
        self.image: Image.Image | None = None
        self.font = ImageFont.load_default(size=48)
        self.probe_points: list[Tuple[float, float]] = []
        self.impedance_values: list[float] = []
        # Single worker keeps disk writes in submission order while letting the
        # trail runner move on to the next touchdown instead of blocking on PNG encode.
        self._save_executor = ThreadPoolExecutor(max_workers=1, thread_name_prefix="viz-save")
        self._pending_save: Future | None = None

    def wait_for_pending_saves(self):
        """Block until the most recently submitted background image save has finished.
        Call this before a caller relies on the on-disk image being fully up to date
        (e.g. once a probe run completes and the frontend is told to fetch it).
        """
        if self._pending_save is not None:
            self._pending_save.result()
            self._pending_save = None

    def reset_lists(self):
        """Reset the probe points and impedance values lists
        """
        self.image = None
        self.probe_points = []
        self.impedance_values = []

    def attach_image(self, image_path: str):
        """Attach an existing image for visualization and drawing
        Args:
            image_path: Path to the existing image file to attach
        """
        self.image_file_path = image_path
        self.image = Image.open(image_path).convert("RGB")

    def input_probe_points(self, points: list[Tuple[float, float]]):
        """Set probe point coordinates for visualization
        Args:
            points: List of (x, y) coordinates in mm for ground probe points
        """
        self.probe_points = points
        self.impedance_values = []

    def draw_new_impedance_value(self, impedance_value: float) -> bool:
        """Draw a new impedance value on the existing visualization and add to existing data set
        Args:
            impedance_value: Impedance value in ohms corresponding to the most recently added probe point
        Returns:
            True if successful, False otherwise
        """
        if self.image is None:
            print("No existing image to draw on")
            return False
        
        draw = ImageDraw.Draw(self.image)

        index_num = len(self.impedance_values)

        if index_num >= len(self.probe_points):
            print("No corresponding probe point for the new impedance value")
            return False

        self.impedance_values.append(round(impedance_value, TRANSMISSION_DECIMAL_PLACES))

        #X and Y are swapped for the actual pixels on the image
        text_y = IMAGE_ZERO_OFFSET_X - (self.probe_points[index_num][0] * IMAGE_SCALE_X) 
        text_x = IMAGE_ZERO_OFFSET_Y - (self.probe_points[index_num][1] * IMAGE_SCALE_Y) + TEXT_BUFFER

        print(f"Drawing impedance value {self.impedance_values[index_num]} at pixel coordinates ({text_x}, {text_y})")

        text_value = "(" + str(index_num + 1) + ") " + str(self.impedance_values[index_num])

        # Draw a white background behind the text for readability.
        # Prefer textbbox when available; fall back to textsize for older Pillow.
        if hasattr(draw, "textbbox"):
            left, top, right, bottom = draw.textbbox((text_x, text_y), text_value, font=self.font)
            bg_box = (
                left - TEXT_BACKGROUND_PADDING,
                top - TEXT_BACKGROUND_PADDING,
                right + TEXT_BACKGROUND_PADDING,
                bottom + TEXT_BACKGROUND_PADDING,
            )
        else:
            if hasattr(self.font, "getbbox"):
                font_left, font_top, font_right, font_bottom = self.font.getbbox(text_value)
                width = font_right - font_left
                height = font_bottom - font_top
            else:
                width, height = self.font.getmask(text_value).size
            bg_box = (
                text_x - TEXT_BACKGROUND_PADDING,
                text_y - TEXT_BACKGROUND_PADDING,
                text_x + width + TEXT_BACKGROUND_PADDING,
                text_y + height + TEXT_BACKGROUND_PADDING,
            )

        draw.rectangle(bg_box, fill=WHITE)
        draw.text((text_x, text_y), text_value, font=self.font, fill=RED)
        # Save a snapshot in the background so the trail runner can send the next
        # gcode command instead of blocking on PNG encode (still the dominant cost
        # per touchdown even at compress_level=1). Copying first means the next
        # draw_new_impedance_value() call can safely mutate self.image while this
        # snapshot is still being written to disk. The single-worker executor keeps
        # writes ordered even if a later call outpaces an earlier save.
        snapshot = self.image.copy()
        self._pending_save = self._save_executor.submit(
            snapshot.save, self.image_file_path, compress_level=1
        )
        return True
