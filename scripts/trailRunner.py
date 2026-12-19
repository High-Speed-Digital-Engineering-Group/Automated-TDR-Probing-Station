from .tdr_handler import TDRHandler
from .dataVisualizer import DataVisualizer
from .printerInterfaceFunctions import PrinterInterface, PrinterReturn

TDR_MEASURE_START_TIME = 9000
TDR_MEASURE_END_TIME = 9100

class TrailRunner:
    def __init__(self, tdr_handler : TDRHandler, visualizer : DataVisualizer, trail_arr: list[str] | None = None,):
        """Initialize TrailRunner with optional trail array
        Args:
            trail_arr: Optional list of G-code commands to execute
        """
        self.lineNum : int = 0
        self.arrTrail : list[str] = trail_arr if trail_arr is not None else []
        self.tdr_handler : TDRHandler = tdr_handler
        self.visualizer : DataVisualizer = visualizer
        self.printer : PrinterInterface = PrinterInterface()

    def nextCommand(self) -> PrinterReturn | float:
        """Execute the next G-code command in the trail array
        Returns:
            PrinterReturn object with success status and response information
        """
        if self.lineNum < len(self.arrTrail):
            line = self.arrTrail[self.lineNum].strip()
            while line == "" or line.startswith(";"):
                self.lineNum += 1
                if self.lineNum >= len(self.arrTrail):
                    return PrinterReturn(False, None, "No more commands to execute")
                line = self.arrTrail[self.lineNum].strip()
            print(f"Executing: {line}")
            result = self.printer.send_gcode_to_moonraker(line)
            if line.startswith("G4"):
                print("Getting TDR reading instead of sending wait command")
                result = self.tdr_handler.get_fresh_reading(TDR_MEASURE_START_TIME, TDR_MEASURE_END_TIME)
                if not self.visualizer.draw_new_impedance_value(result):
                    print("Failed to draw new impedance value on visualization")
                    return PrinterReturn(False, None, "Failed to update visualization with new impedance value")
            self.lineNum += 1  # Increment line number after execution
            return result
        return PrinterReturn(False, None, "No more commands to execute")

    def arrTrailRun(self):
        """Run through the array of G-code commands and execute them sequentially
        """
        while(self.lineNum < len(self.arrTrail)):
            result = self.nextCommand()
            if isinstance(result, PrinterReturn):
                 if not result.success:
                    print(f"Error executing command: {self.arrTrail[self.lineNum]}")
                    print(f"Response: {result.response.text if result.response else 'No response'}")
                    break
            else:
                 print(f"Average TDR reading between {TDR_MEASURE_START_TIME} and {TDR_MEASURE_END_TIME} picoseconds: {result}")

    def fileTrailRun(self, file_path: str):
        """Read G-code commands from a file and execute them sequentially
        Args:
            file_path: Path to the G-code file to execute
        """
        with open(file_path, 'r') as file:
            for line in file:
                line = line.strip()
                if line:  # Skip empty lines and comments
                    print(f"Executing: {line}")
                    result = self.printer.send_gcode_to_moonraker(line)
                    if not result.success:
                        print(f"Error executing command: {line}")
                        print(f"Response: {result.response.text if result.response else 'No response'}")
                        break
    
    def set_trail(self, trail_arr: list[str]):
        """Set a new trail array for execution
        Args:
            trail_arr: List of G-code commands to set as the trail
        """
        if not trail_arr:
            print("Provided trail array is empty")
            return
        self.arrTrail = trail_arr.copy()
        self.lineNum = 0