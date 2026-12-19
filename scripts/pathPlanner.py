import csv
from typing import Tuple
from .trailRunner import TrailRunner
from .dataVisualizer import DataVisualizer

PIN_SPACING_MM = 2.54  # Fixed spacing between probe pins in mm
PIN_Tolerance_MM = 0.5  # Tolerance for matching hole spacing

# 0,0 ground pin is to 27 mm, 10.5 mm
XOFFSET_GERBER_MM = 26.2
YOFFSET_GERBER_MM = 25.19

XOFFSET_CNN_MM = -7
YOFFSET_CNN_MM = 0

class Plan2Path:
    def __init__(self):
        """Initialize Plan2Path with default motion and probe parameters
        """
        self.sperated_holes: bool = False
        self.safe_z_height: float = 25.0
        self.probe_z_depth: float = 1.0
        self.fly_speed: float = 6000.0
        self.probe_speed: float = 600.0
        self.dwell_time_ms: int = 500
        self.holes_main: list[Tuple[float, float]] = []
        self.holes_transmission: list[Tuple[float, float]] = []
        self.hole_pairs: list[Tuple[float, float]] = []
        self.gcode: list[str] = []
        self.end_z: float = 150.0
        self.end_y: float = 200.0
        self.end_x: float = 117.5


    def load_holes_from_csv(self, csv_path: str) -> bool:
        """Load hole coordinates from CSV file(s)
        Args:
            csv_path: Path to main CSV file with hole coordinates
        Returns:
            True if successful, False otherwise
        """

        self.holes_main = []

        with open(csv_path, newline='') as csvfile:
            reader = csv.reader(csvfile)
            next(reader)  # Skip header row
            for row in reader:
                x, y = float(row[0]), float(row[1])
                self.holes_main.append((x, y))
        
        if(len(self.holes_main) == 0):
            print("No main holes loaded from CSV!")
            return False
        else:
            print(f"Loaded {len(self.holes_main)} main holes from {csv_path}")
            return True
        
    def trim_holes_and_path(self) -> bool:
        unique_pairs = []
        for pair in self.hole_pairs:
            if not unique_pairs:
                unique_pairs.append(pair)
            else:
                prev = unique_pairs[-1]
                if abs(pair[0] - prev[0]) >= PIN_Tolerance_MM or abs(pair[1] - prev[1]) >= PIN_Tolerance_MM:
                    unique_pairs.append(pair)
        self.hole_pairs[:] = unique_pairs

        result_num = len(self.hole_pairs)
        print(f"Found {result_num} unique hole pairs")

        # Shortest path sort (greedy nearest neighbor)
        if self.hole_pairs:
            sorted_pairs = [self.hole_pairs[0]]
            used = set()
            used.add(0)
            from math import hypot
            for _ in range(1, result_num):
                last = sorted_pairs[-1]
                # Find the unused point closest to last
                min_dist = float('inf')
                min_idx = -1
                for idx, pair in enumerate(self.hole_pairs):
                    if idx in used:
                        continue
                    dist = hypot(pair[0] - last[0], pair[1] - last[1])
                    if dist < min_dist:
                        min_dist = dist
                        min_idx = idx
                sorted_pairs.append(self.hole_pairs[min_idx])
                used.add(min_idx)
            self.hole_pairs[:] = sorted_pairs
        return True

    def calculate_pairs(self) -> bool:
        """Find pairs of holes that match the probe spacing and add them to hole_pairs
        Returns:
            True if successful, False otherwise
        """
        self.hole_pairs = []

        if not self.sperated_holes:
            self.holes_main.sort()              
            for i in range(len(self.holes_main)-1):
                x1, y1 = self.holes_main[i]
                for j in range(i+1, len(self.holes_main)):
                    x2, y2 = self.holes_main[j]
                    if(abs(x1 + PIN_SPACING_MM - x2) < PIN_Tolerance_MM and abs(y1 - y2) < PIN_Tolerance_MM):
                        self.hole_pairs.append((x1 + XOFFSET_GERBER_MM , y1 + YOFFSET_GERBER_MM))
        else:
            for x1, y1 in self.holes_main:
                for x2, y2 in self.holes_transmission:
                    if(abs(x1 + PIN_SPACING_MM - x2) < PIN_Tolerance_MM and abs(y1 - y2) < PIN_Tolerance_MM):
                        self.hole_pairs.append((x1 + XOFFSET_CNN_MM, y1 +  YOFFSET_CNN_MM))
        
        result_num = len(self.hole_pairs)
        if(result_num == 0):
            print("No valid hole pairs found!")
            return False
        else:
            print(f"Found {result_num} valid hole pairs for probing")
            if not self.trim_holes_and_path():
                print("Failed to trim holes and path")
                return False
            return True
            

    def points_2_gcode(self) -> bool:
        """Convert hole pairs to G-code commands
        Returns:
            True if successful, False otherwise
        """
        self.gcode = []

        #top of file commands
        if not self.sperated_holes:
            self.gcode.append("G28") #already homed from camera position
        self.gcode.append("G90")
        self.gcode.append("G21")
        self.gcode.append(f"G1 Z{self.safe_z_height} F{self.probe_speed}")
        self.gcode.append("")

        for x,y in self.hole_pairs:
            self.gcode.append(f"G1 X{x:.2f} Y{y:.2f} F{self.fly_speed}")
            self.gcode.append(f"G1 Z{self.probe_z_depth} F{self.probe_speed}")
            self.gcode.append(f"G4 P{self.dwell_time_ms}")
            self.gcode.append(f"G1 Z{self.safe_z_height} F{self.probe_speed}")
            self.gcode.append("")

        self.gcode.append(f"G1 X{self.end_x} Y{self.end_y} Z{self.end_z} F{self.fly_speed}")
        
        print(f"Generated G-code for {len(self.hole_pairs)} hole pairs and {len(self.gcode)} total commands")
        return True

    def gcode_2_file(self, filename: str) -> bool:
        """Save G-code commands to file
        Args:
            filename: Path to output G-code file
        Returns:
            True if successful, False otherwise
        """
        try:
            with open(filename, 'w') as file:
                for command in self.gcode:
                    file.write(command + '\n')
        except Exception as e:
            print(f"Failed to save G-code to {filename}: {e}")
            return False
        print(f"G-code saved to {filename}")
        return True
        

    def master_workflow(self, main_holes: str | list[Tuple[float, float]], transmission_holes: list[Tuple[float, float]]| None = None, output_gcode: str | None = None) -> bool:
        """Master workflow for path planning
        Args:
            main_holes: Path to CSV file with hole coordinates or list of groudn hole coordinates
            transmission_holes: list of transmission hole coordinates (optional)
            output_gcode: Path to output G-code file (optional)
        
        Returns:
            True if successful, False otherwise
        """
        print("Starting path planning")
        if isinstance(main_holes, str):
            self.sperated_holes = False
            if not self.load_holes_from_csv(main_holes):
                print("Failed to load main holes")
                return False
        else:
            self.holes_main = main_holes
            if transmission_holes is not None:
                print("Sperate Transmission and Ground holes detected")
                self.sperated_holes = True
                self.holes_transmission = transmission_holes
            else:
                print("no transmission holes detected when main holes are provided as list")
                return False
        
        if not self.calculate_pairs():
            print("Failed to calculate pairs")
            return False

        if not self.points_2_gcode():
            print("Failed to convert points to G-code")
            return False
        
        if output_gcode is not None:
            if not self.gcode_2_file(output_gcode):
                print("Failed to save G-code to file")
                return False

        print("Path planning completed successfully")
        return True
    
    def get_gcode(self) -> list[str]:
        """Get the list of G-code commands
        Returns:
            List of G-code commands
        """
        return self.gcode

    def load_points(self, dataV: DataVisualizer):
        """Load hole pairs into DataVisualizer for visualization
        Args:
            dataV: DataVisualizer instance to load points into
        """
        dataV.input_probe_points(self.hole_pairs)
        print(f"Loaded {len(self.hole_pairs)} hole pairs into DataVisualizer")

    def load_gcode(self, bigT: TrailRunner) -> bool:
        """Load G-code commands into a TrailRunner instance
        Args:
            bigT: TrailRunner instance to load G-code into
        Returns:
            True if successful, False otherwise
        """
        if not bigT:
            print("Invalid TrailRunner instance")
            return False
        
        bigT.set_trail(self.gcode)
        print(f"Loaded {len(self.gcode)} G-code commands into TrailRunner")
        return True