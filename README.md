# Resistor Colour Code Decoder

A Python-based application that detects resistor colour bands from images using OpenCV and calculates the resistance and tolerance values.

The application provides a graphical interface built with Tkinter, allowing users to select a resistor region, detect its colour bands and manually correct any incorrectly identified colours.

## Features

- Supports **3-band, 4-band and 5-band resistors**.
- Detects resistor colour bands using image processing.
- Allows users to select the resistor body manually.
- Provides manual colour correction through dropdown menus.
- Calculates resistance in Ω, kΩ, MΩ and GΩ.
- Displays tolerance percentage.
- Calculates the minimum and maximum resistance range.
- Provides a graphical resistor preview.
- Supports image rotation and detected-region preview.

## Technologies Used

- **Python** – Main programming language.
- **OpenCV** – Image processing and colour detection.
- **NumPy** – Image data processing and numerical calculations.
- **Tkinter** – Graphical user interface.
- **Pillow (PIL)** – Image display in the GUI.

## How It Works

1. Load an image of a resistor.
2. Select the resistor body using the mouse.
3. Press the **Decode** button.
4. The program processes the selected region and identifies the colour bands.
5. Detected colours appear in dropdown menus.
6. Incorrectly detected colours can be corrected manually.
7. The application calculates and displays the resistance and tolerance values.

## Installation

### 1. Clone the repository

```bash
git clone https://github.com/milanrbinu-ship-itresistor-colour-code-decoder.git
```

### 2. Navigate to the project folder

```bash
cd resistor-colour-code-decoder
```

### 3. Install dependencies

```bash
pip install numpy opencv-python pillow
```

On Kali Linux or Debian-based systems, Tkinter may need to be installed separately:

```bash
sudo apt install python3-tk
```

## Usage

Run the application:

```bash
python3 resistor_decoder.py
```

### Instructions

- Click **Open Image** to select a resistor photograph.
- Use the mouse to select the resistor body.
- Click **Decode** to detect the colour bands.
- Correct any incorrect colours using the dropdown menus.
- View the calculated resistance and tolerance in the results section.

## Supported Resistor Colour Codes

The decoder includes the standard colour values used for resistor digits, multipliers and tolerances.

| Colour | Digit | Multiplier |
|---|---:|---:|
| Black | 0 | ×1 |
| Brown | 1 | ×10 |
| Red | 2 | ×100 |
| Orange | 3 | ×1,000 |
| Yellow | 4 | ×10,000 |
| Green | 5 | ×100,000 |
| Blue | 6 | ×1,000,000 |
| Violet | 7 | ×10,000,000 |
| Grey | 8 | ×100,000,000 |
| White | 9 | ×1,000,000,000 |
| Gold | — | ×0.1 |
| Silver | — | ×0.01 |

## Future Improvements

- Improve colour detection under different lighting conditions.
- Improve automatic identification of resistor orientation.
- Add real-time camera-based resistor detection.
- Develop an Android application.
- Improve detection accuracy for reflective colour bands.

## Author

Developed as a Python project for resistor identification and resistance calculation.

## License

No license has been specified yet.
<img width="2992" height="1934" alt="Image 03-12-26 at 11 28 AM" src="https://github.com/user-attachments/assets/0349359e-a0ad-48f6-9a58-25ad6e32c40d" />
