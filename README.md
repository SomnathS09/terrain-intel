# IPB Automation System (Soil Intelligence & Mission Planning)

## Overview

The **IPB (Intelligence Preparation of the Battlefield) Automation System** is a geospatial analysis tool designed to assist in mission planning and tactical decision-making. It combines terrain analysis, soil intelligence, and least-cost path algorithms to provide actionable insights for mobility and operations.

This application is built with **Streamlit** and integrates powerful geospatial libraries like `rasterio`, `osmnx`, and `folium`.

## Key Features

### 1. 🗺️ Mission Planning
*   **Terrain Analysis**: Automatically fetches and processes SRTM Elevation Data and OpenStreetMap (OSM) vector features for a specified Area of Interest (AOI).
*   **Least Cost Path Analysis**: Calculates optimal routes between two points based on terrain slope, land cover, and tactical constraints.
    *   **Fastest Route**: Prioritizes speed and flat terrain.
    *   **Stealth Route**: Prioritizes cover and concealment (e.g., forests, shadows).
    *   **Balanced Route**: A compromise between speed and safety.
*   **3D Visualization**: Provides a 3D profile view of the terrain and generated paths.

### 2. 🌱 Soil Intelligence
*   **Real-time Analysis**: Interactive map interface to query soil properties at specific locations.
*   **Mobility Assessment**: Provides immediate feedback on soil composition and vehicle trafficability (Go/No-Go).
*   **Contextual Data**: Fetches nearby terrain features (roads, water bodies) to give context to the soil data.

## Installation

### Prerequisites
*   Python 3.8 or higher
*   Git

### 1. Clone the Repository
```bash
git clone https://github.com/SomnathS09/terrain-intel
cd terrain-intel
```

### 2. Set up a Virtual Environment (Recommended)
```bash
# Windows
python -m venv venv
venv\Scripts\activate

# macOS/Linux
python3 -m venv venv
source venv/bin/activate
```

### 3. Install Dependencies
**Note:** This project depends on geospatial libraries (GDAL, Rasterio, Fiona) which may require binary dependencies installed on your system.

```bash
pip install -r requirements.txt
```

> **Troubleshooting Windows Installation:**
> If you encounter errors installing `rasterio` or `fiona`, it is recommended to download the pre-compiled wheel files from [Christoph Gohlke's library](https://www.lfd.uci.edu/~gohlke/pythonlibs/) matches your Python version and architecture, or use `conda` if available.

## Usage

1.  **Start the Application**:
    ```bash
    streamlit run app.py
    ```

2.  **Access the Dashboard**:
    The app will open automatically in your browser (usually at `http://localhost:8501`).

3.  **Workflow**:
    *   **Configuration**: Use the sidebar to set the Target Latitude/Longitude and AOI Radius.
    *   **Load Data**: Click "Load Terrain Data" to fetch elevation and vector data.
    *   **Plan Mission**: Go to the "Mission Planning" tab, set Start/End points, and click "Generate Routes".
    *   **Check Soil**: Switch to "Soil Intelligence" tab and click anywhere on the map for instant analysis.

## Project Structure

```
├── app.py                  # Main Streamlit Application entry point
├── requirements.txt        # Python dependencies
├── src/                    # Core source code modules
│   ├── analyst.py          # Pathfinding and cost analysis logic
│   ├── data_manager.py     # Data fetching (SRTM, OSM)
│   ├── soil_intel.py       # Soil data fetching and processing
│   ├── terrain_processor.py# DEM processing and cost surface generation
│   └── visualizer.py       # Map and 3D visualization tools
├── cache/                  # (Ignored) Stores cached elevation/OSM data
└── ipb_data/               # (Ignored) Stores processed geospatial files
```

## Contributing
1.  Fork the repository.
2.  Create your feature branch (`git checkout -b feature/AmazingFeature`).
3.  Commit your changes (`git commit -m 'Add some AmazingFeature'`).
4.  Push to the branch (`git push origin feature/AmazingFeature`).
5.  Open a Pull Request.

## License
[AGPL-3.0]
