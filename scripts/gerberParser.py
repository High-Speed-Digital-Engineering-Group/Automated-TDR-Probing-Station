import os
import zipfile
import tempfile
import pandas as pd

NUM2ROUND = 2  # Number of decimal places to round hole coordinates to

class Gerber2Holes:
    def __init__(self):
        """Initialize Gerber2Holes parser
        """
        self.zip_file : str = ""
        self.zip_parsed : bool = False
        self.hole_positions : list[tuple[float, float]] = []
    
    def new_gerber_path(self, zip_path: str):
        """Set a new gerber ZIP file path
        Args:
            zip_path: Path to the Gerber ZIP file to process
        """
        self.zip_file = zip_path
        self.zip_parsed = False
        self.hole_positions = []

    class gerber_header_formats:
        def __init__(self) -> None:
            """Initialize gerber header format information
            """
            self.metric : bool | None = None #false if imperial, true if metric
            self.Zsupression : bool | None = None #false if leading zero not suppressed, true if trailing not suppressed
            self.dbefore : int  = 0 #digits before the decimal point
            self.dafter : int  = 0 #digits after the decimal point
            self.decimal : bool | None = None #true if decimal point is used, false if not used

        def is_valid(self) -> bool:
            """Check if the header format is valid
            Returns:
                True if valid, False otherwise
            """
            return (self.metric is not None) and ((self.decimal is not None) or (self.dbefore != 0 and self.dafter != 0 and self.Zsupression is not None))

        def point_translation(self, val: str) -> float:
            """Translate point from drill file format to mm coordinates
            Args:
                val: Value as string from drill file
            Returns:
                value in mm as float
            """
            result : float = 0
            if self.decimal: #Decimal point is used, just convert to float  
                result = float(val)
            elif not self.Zsupression: #LZ
                front = val[:self.dbefore]
                back = val[self.dbefore:]
                if front and (len(back) >= self.dafter):
                    result = float(front) + float(back) / (10 ** self.dafter)
                elif front and back:
                    result = float(front) + float(back) / (10 ** len(back))
                elif front:
                    result = float(front)
            else: #TZ
                back = val[-self.dafter:]
                front = val[:-self.dafter]
                if front and back:
                    result = float(front) + float(back) / (10 ** len(back))
                elif back:
                    result = float(back) / (10 ** len(back))

            if not self.metric:
                result *= 25.4  # Convert inches to mm

            return result
    
    def parse_drill_file(self, drill_file_path: str) -> bool:
        """Parse the drill file and extract hole positions
        Args:
            drill_file_path: Path to the drill file
        Returns:
            True if successful, False otherwise
        """

        if(not os.path.isfile(drill_file_path)):
            print(f"Drill file not found: {drill_file_path}")
            return False

        with open(drill_file_path, "r") as file:
            first = file.readline().strip()
            if(first != "M48"):
                print(f"Incorrect Header start in drill file: {drill_file_path}, first line: {first}")
                return False
            
            header = True
            format = self.gerber_header_formats()

            Xcoord : float = 0
            Ycoord : float = 0

            for line in file:
                line = line.strip()

                if(header):
                    if "FILE_FORMAT" in line:
                        form_rat : list[str] = line.split('=')[1].split(':')
                        format.dbefore = int(form_rat[0])
                        format.dafter = int(form_rat[1])
                    elif "FORMAT" in line:
                        rat_of_form : str = line.split('=')[1]
                        left = rat_of_form.split(':')[0][-1:]
                        if(left == "-"):
                            format.decimal = True
                            if "metric" in line:
                                format.metric = True
                                header = False
                            elif "inch" in line:
                                format.metric = False
                                header = False
                            continue
                        else:
                            format.dbefore = int(left)
                            format.dafter = int(rat_of_form.split(':')[1][0])
                    
                    if "METRIC" in line:
                        format.metric = True
                    elif "INCH" in line:
                        format.metric = False
                    
                    if "LZ" in line:
                        format.Zsupression = False
                    elif "TZ" in line:
                        format.Zsupression = True

                    if "M95" in line or "%" in line:
                        if format.dbefore == 0 and format.dafter == 0 and format.Zsupression is None:
                            format.decimal = True
                        header = False
                        if not format.is_valid():
                            print(f"Incomplete Header in drill file: {drill_file_path}, header: {format.dbefore}:{format.dafter}, Metric: {format.metric}, Z-supression: {format.Zsupression}, decimal: {format.decimal}")
                            return False

                else:
                    if line.startswith('X') and 'Y' in line:
                        x_part = format.point_translation(line.split('X')[1].split('Y')[0])
                        y_part = format.point_translation(line.split('Y')[1])
                        Xcoord = round(x_part, NUM2ROUND)
                        Ycoord = round(y_part, NUM2ROUND)

                    elif line.startswith('X'):
                        x_part = format.point_translation(line.split('X')[1])
                        Xcoord = round(x_part, NUM2ROUND)

                    elif line.startswith('Y'):
                        y_part = format.point_translation(line.split('Y')[1])
                        Ycoord = round(y_part, NUM2ROUND)

                    elif "M30" in line:
                        break

                    else:
                        continue

                    self.hole_positions.append((Xcoord, Ycoord))

        if self.hole_positions:
            print(f"Extracted {len(self.hole_positions)} hole positions from drill file: {drill_file_path}")
            return True
        else:
            print(f"No hole positions found in drill file: {drill_file_path}")
            return False
        
    def find_gerber_outline(self) -> bool:
        """Find and parse gerber outline from drill file
        Returns:
            True if successful, False otherwise
        """
        return False

    def zip_file_handler(self) -> bool:
        """Handle ZIP file containing gerber and drill files
        Returns:
            True if successful, False otherwise
        """
        if(not os.path.isfile(self.zip_file)):
            print(f"ZIP file not found: {self.zip_file}")
            return False

        self.temp_dir = tempfile.mkdtemp()
        with zipfile.ZipFile(self.zip_file, 'r') as zip_ref:
            zip_ref.extractall(self.temp_dir)

        self.hole_positions = [] # Reset hole positions before processing new ZIP file

        # Iterate through all files in the temp directory
        for root, dirs, files in os.walk(self.temp_dir):
            for file in files:
                filepath = os.path.join(root, file)

                lower_file = file.lower()
                
                if (lower_file.endswith('.drl') or 
                    lower_file.endswith('.xln') or 
                    lower_file.endswith('.txt')):
                    if self.parse_drill_file(filepath):
                        print(f"Successfully parsed drill file: {file}")
                    else:
                        print(f"Failed to parse potential drill file: {file}")
                elif (lower_file.endswith('.gko') or
                      lower_file.endswith('.outline')):
                    if self.find_gerber_outline():
                        print(f"Successfully found gerber outline in file: {file}")
                    else:
                        print(f"Failed to find gerber outline in file: {file}")

        if self.hole_positions:
            print(f"Successfully extracted hole positions from ZIP file: {self.zip_file}")
            return True
        else:
            print(f"No hole positions extracted from ZIP file: {self.zip_file}")
            return False
    
    def output_holes_to_csv(self, output_path: str) -> bool:
        """ Output hole positions to CSV file
        Args:
            output_path: Path to the output CSV file
        Returns:
            True if successful, False otherwise
        """
        if not self.hole_positions:
            print("No hole positions to output")
            return False
        
        try:
            df = pd.DataFrame(self.hole_positions, columns=['X_mm', 'Y_mm'])
            df.to_csv(output_path, index=False)
            print(f"Successfully exported hole positions to CSV: {output_path}")
            return True
        except Exception as e:
            print(f"Error exporting to CSV: {e}")
            return False
        
    def rotate_holes(self, rotate_num: int) -> bool:
        """ Rotate hole positions by 90 degrees increments
        Args:
            rotate_num: Number of 90-degree rotations to apply (1 = 90 degrees, 2 = 180 degrees, etc.)
        Returns:
            True if successful, False otherwise
        """
        if not self.hole_positions:
            print("No hole positions to rotate")
            return False
        
        rotate_num = rotate_num & 0x11  # Normalize to range [0, 3]
        if rotate_num == 0:
            return True  # No rotation needed

        rotated_positions = []
        for x, y in self.hole_positions:
            if rotate_num == 1:  # 90 degrees
                rotated_positions.append((-y, x))
            elif rotate_num == 2:  # 180 degrees
                rotated_positions.append((-x, -y))
            elif rotate_num == 3:  # 270 degrees
                rotated_positions.append((y, -x))

        self.hole_positions = rotated_positions
        print(f"Rotated hole positions by {rotate_num * 90} degrees")
        return True


    def master_workflow(self, zip_path: str, rotate_num :int, output_csv: str | None = None) -> bool:
        """ Master workflow to process gerber ZIP file
        Args:
            zip_path: Path to the gerber ZIP file
            rotate_num: Number of 90-degree rotations to apply to hole coordinates
            output_csv: Optional path for output CSV file
        Returns:
            True if successful, False otherwise
        """
        self.zip_file = zip_path
        self.zip_parsed = False
        if not self.zip_file_handler():
            return False
        
        if not self.rotate_holes(rotate_num):
            return False

        if output_csv is not None:
            if not self.output_holes_to_csv(output_csv):
                return False

        return True
