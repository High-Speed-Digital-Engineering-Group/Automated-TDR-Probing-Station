import requests

class PrinterReturn:
    def __init__(self, success: bool, response: requests.Response | None = None, log_output_str: str | None = None):
        """Initialize PrinterReturn with command result information
        Args:
            success: Boolean indicating if the command executed successfully
            response: Optional HTTP response object from the Moonraker API
            log_output_str: Optional log/output string with additional information
        """
        self.success = success
        self.response = response
        self.logoutput = log_output_str

class PrinterInterface:
    XMIN = 0
    XMAX = 235
    YMIN = 0
    YMAX = 225
    ZMIN = -4
    ZMAX = 235
    SPEEDMIN = 500
    SPEEDMAX = 6000

    def __init__(self, moonraker_url : str = "http://localhost:7125/printer/gcode/script", status_url : str = "http://localhost:7125/printer/objects/query?toolhead=homed_axes"):
        """Initialize PrinterInterface with Moonraker API endpoints
        Args:
            moonraker_url: URL for sending G-code commands to Moonraker API
            status_url: URL for querying printer status
        """
        self.moonraker_url = moonraker_url
        self.status_url = status_url

    def force_home(self) -> PrinterReturn:
        """Force the printer to home all axes by sending G28 command
        Returns:
            PrinterReturn object with homing result
        """
        return self.send_gcode_to_moonraker("G28")
    
    def check_for_home(self) -> PrinterReturn:
        """Check if the printer's axes are homed. If not, home them
        Returns:
            PrinterReturn object with homing status
        """
        # Query the printer's status to check if it is homed
        print("Checking if printer is homed...")
        response : requests.Response = requests.get(self.status_url, timeout=30)
        print(f"Status response: {response.status_code} - {response.text}")

        if response.status_code == 200:
            data = response.json()
            # The homed_axes field is nested under status -> toolhead
            homed_axes = data.get("result", {}).get("status", {}).get("toolhead", {}).get("homed_axes", "")

            print(f"Homed axes: {homed_axes}")
            # Convert to lowercase for case-insensitive comparison
            homed_axes_lower = homed_axes.lower()
            
            # If homed_axes is empty, the printer is not homed
            if homed_axes_lower == "":
                return self.send_gcode_to_moonraker("G28")
            # If homed_axes is partial homed
            if len(homed_axes_lower) < 3:
                return self.send_gcode_to_moonraker("G28")
            # If homed_axes contains 'x', 'y', and 'z', the printer is fully homed
            if set(homed_axes_lower) == {"x", "y", "z"}:
                return PrinterReturn(True, None, "Printer is already homed")
            else:
                return self.send_gcode_to_moonraker("G28")

        else:
            return PrinterReturn(False, response, "Error occured when attempt to check if axis have been homed")

    def send_gcode_to_moonraker(self, gcode_command: str) -> PrinterReturn:
        """Send a G-code command to the Moonraker API
        Args:
            gcode_command: G-code command string to send to the printer
        Returns:
            PrinterReturn object with command execution result
        """
        print(f"Sending G-code command: {gcode_command}")
        # Only check homing for movement commands (G0, G1) and not for G28
        gcode_upper = gcode_command.strip().upper()
        if gcode_upper != "G28" and (gcode_upper.startswith("G0 ") or gcode_upper.startswith("G1 ")):
            test : PrinterReturn = self.check_for_home()
            if not test.success:
                print(f"Error details: {test.logoutput}")
                return test

        response : requests.Response = requests.post(
            self.moonraker_url,
            json={"script": gcode_command},
            timeout=60  # Timeout for the request
        )
        if(response.status_code == 200):
            return PrinterReturn(True, response, f"Success: {gcode_command}")
        else:
            return PrinterReturn(False, response, f"Fail: {response.text}")

    def move(self, x: float | None = None, y: float | None = None, z: float | None = None, speed: float = 6000) -> PrinterReturn:
        """Move the printer's toolhead to specified coordinates
        Args:
            x: X coordinate in mm (optional, must be within bounds)
            y: Y coordinate in mm (optional, must be within bounds)
            z: Z coordinate in mm (optional, must be within bounds)
            speed: Movement speed in mm/min (default 6000, must be within bounds)
        Returns:
            PrinterReturn object with movement result
        """

        gcode_command = "G1"
        if x is not None:
            if x < self.XMIN or x > self.XMAX:
                return PrinterReturn(False, None, f"X coordinate {x} is out of bounds ({self.XMIN} to {self.XMAX})")
            gcode_command += f" X{x}"
        if y is not None:
            if y < self.YMIN or y > self.YMAX:
                return PrinterReturn(False, None, f"Y coordinate {y} is out of bounds ({self.YMIN} to {self.YMAX})")
            gcode_command += f" Y{y}"
        if z is not None:
            if z < self.ZMIN or z > self.ZMAX:
                return PrinterReturn(False, None, f"Z coordinate {z} is out of bounds ({self.ZMIN} to {self.ZMAX})")
            gcode_command += f" Z{z}"
        
        if speed < self.SPEEDMIN or speed > self.SPEEDMAX:
            return PrinterReturn(False, None, f"Speed {speed} is out of bounds ({self.SPEEDMIN} to {self.SPEEDMAX})")
        gcode_command += f" F{speed}"

        return self.send_gcode_to_moonraker(gcode_command)