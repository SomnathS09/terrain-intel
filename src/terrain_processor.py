import numpy as np
import rasterio
import pandas as pd
from rasterio.features import rasterize

class TerrainProcessor:
    """Converts raw Geospatial data into MCOO Raster Layers"""

    def __init__(self, dem_path, features):
        self.dem_path = dem_path
        self.features = features
        self.raster_shape = None
        self.transform = None
        self.elevation = None
        self.slope = None
        self.cost_surface = None

    def process_dem(self):
        """Reads DEM and calculates Slope"""
        try:
            with rasterio.open(self.dem_path) as src:
                self.elevation = src.read(1)
                self.transform = src.transform
                self.raster_shape = self.elevation.shape
                px, py = np.gradient(self.elevation, src.res[0], src.res[1])
                slope = np.sqrt(px**2 + py**2)
                self.slope = np.degrees(np.arctan(slope))
                self.slope[self.slope < 0] = 0
            return True
        except Exception as e:
            print(f"Error processing DEM: {e}")
            return False

    def _burn_vectors_to_raster(self, gdf, burn_value, base_raster):
        """Rasterizes vector data onto the grid"""
        if gdf is None or gdf.empty:
            return base_raster

        geom = [(x.geometry, burn_value) for i, x in gdf.iterrows()]

        burned = rasterize(
            shapes=geom,
            out_shape=self.raster_shape,
            transform=self.transform,
            fill=0,
            default_value=burn_value,
            dtype=rasterio.float32,
            all_touched=True
        )
        return np.maximum(base_raster, burned)

    def analyze_road_network(self):
        """
        Analyzes road widths based on OSM tags (width, lanes, highway type).
        Returns a classification summary.
        """
        if 'roads' not in self.features or self.features['roads'].empty:
            return "No Road Data Available", None

        edges = self.features['roads'].copy()
        
        def get_width(row):
            if 'width' in row and not pd.isna(row['width']):
                try:
                    w_str = str(row['width']).replace('m','').split(';')[0].strip()
                    return float(w_str)
                except: pass
            if 'lanes' in row and not pd.isna(row['lanes']):
                try:
                    l_str = str(row['lanes']).split(';')[0].strip()
                    return float(l_str) * 3.5
                except: pass
            h_type = row.get('highway', 'unclassified')
            if isinstance(h_type, list): h_type = h_type[0]
            defaults = {
                'motorway': 15, 'trunk': 12, 'primary': 10,
                'secondary': 8, 'tertiary': 6, 'residential': 5,
                'unclassified': 4, 'service': 4, 'track': 2.5, 'path': 1
            }
            return defaults.get(h_type, 4)

        edges['est_width'] = edges.apply(get_width, axis=1)
        wide = edges[edges['est_width'] >= 7].length.sum() / 1000.0
        medium = edges[(edges['est_width'] >= 4) & (edges['est_width'] < 7)].length.sum() / 1000.0
        narrow = edges[edges['est_width'] < 4].length.sum() / 1000.0

        stats = {
            'wide_km': wide,
            'medium_km': medium,
            'narrow_km': narrow
        }
        return stats, edges

    def generate_cost_surface(self, profile='balanced'):
        """
        Creates a 'Traversability Cost' map based on tactical profile.
        profile: 'balanced', 'fast' (Road bias), 'stealth' (Forest bias)
        """
        rows, cols = self.raster_shape
        cost_map = np.ones((rows, cols), dtype=np.float32)
        road_cost = 5
        forest_cost = 150
        open_cost = 50

        if profile == 'fast':
            road_cost = 1
            forest_cost = 300
            open_cost = 60
        elif profile == 'stealth':
            road_cost = 300
            forest_cost = 10
            open_cost = 150
            
        cost_map *= open_cost
        
        # Slope Cost
        slope_cost = (self.slope / 30.0) * 100
        cost_map += slope_cost
        cost_map[self.slope > 35] = 9999
        
        # Water
        water_mask = np.zeros((rows, cols), dtype=np.float32)
        if 'water' in self.features:
            water_mask = self._burn_vectors_to_raster(self.features['water'], 5000, water_mask)
        cost_map = np.maximum(cost_map, water_mask)
        
        # Forest
        forest_mask = np.zeros((rows, cols), dtype=np.float32)
        if 'forest' in self.features:
            forest_mask = self._burn_vectors_to_raster(self.features['forest'], forest_cost, forest_mask)
            
        if profile == 'stealth' and 'forest' in self.features:
             is_forest = forest_mask > 0
             cost_map[is_forest] = forest_cost
        else:
             cost_map += forest_mask
             
        # Roads
        road_mask = np.zeros((rows, cols), dtype=np.float32)
        if 'roads' in self.features:
            road_mask = self._burn_vectors_to_raster(self.features['roads'], 1, road_mask)
        is_road = road_mask > 0
        if not (profile == 'stealth'):
             cost_map[is_road] = road_cost
        else:
             cost_map[is_road] += road_cost
             
        self.cost_surface = cost_map
        return cost_map
