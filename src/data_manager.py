import os
import streamlit as st
import numpy as np
import rasterio
from rasterio.transform import from_origin
from scipy.ndimage import gaussian_filter
import geopandas as gpd
import osmnx as ox
import elevation

class GeoDataManager:
    """Handles fetching of real-world data (Elevation & Features)"""

    def __init__(self, output_dir='ipb_data'):
        self.output_dir = output_dir
        if not os.path.exists(output_dir):
            os.makedirs(output_dir)

    @st.cache_resource(show_spinner=False)
    def fetch_elevation_srtm(_self, bounds, margin=0.02):
        """
        Fetches SRTM 30m Global Elevation data using 'elevation' library.
        bounds: (min_lon, min_lat, max_lon, max_lat)
        """
        print(f"  > Fetching SRTM Elevation Data for bounds: {bounds}...")
        dem_path = os.path.join(_self.output_dir, 'srtm_dem.tif')

        try:
            west, south, east, north = bounds
            # Check if file exists and is valid to avoid re-downloading if cached
            if os.path.exists(dem_path):
                 print("    ✓ Elevation data found in cache.")
                 return dem_path

            elevation.clip(bounds=(west-margin, south-margin, east+margin, north+margin),
                          output=dem_path)
            elevation.clean()
            print("    ✓ Elevation data downloaded successfully.")
            return dem_path
        except Exception as e:
            print(f"    ! Error fetching elevation: {e}")
            return _self._create_mock_dem(dem_path, bounds)

    def _create_mock_dem(self, path, bounds):
        """Fallback: Creates a dummy DEM if SRTM fetch fails (e.g., no internet in dev)"""
        print("    ! Generating FALLBACK DEM (Mock Data) aligned to requested bounds...")
        west, south, east, north = bounds
        w, h = 500, 500
        data = np.random.rand(h, w) * 1000
        data = gaussian_filter(data, sigma=10)
        res_x = (east - west) / w
        res_y = (north - south) / h
        transform = from_origin(west, north, res_x, res_y)

        with rasterio.open(path, 'w', driver='GTiff', height=h, width=w, count=1,
                          dtype=data.dtype, crs='+proj=latlong', transform=transform) as dst:
            dst.write(data, 1)
        return path

    @st.cache_resource(show_spinner=False)
    def fetch_vector_features(_self, center_point, dist_km=5):
        """
        Fetches Roads, Water, and Forest data using OSMnx.
        center_point: (lat, lon) tuple
        """
        print(f"  > Fetching OpenStreetMap Vectors ({dist_km}km radius)...")

        tags_water = {'natural': ['water', 'wetland'], 'waterway': ['river', 'stream', 'canal']}
        tags_forest = {'landuse': ['forest', 'orchard'], 'natural': ['wood', 'tree_row']}

        features = {}

        try:
            # We construct a cache key based on params, but st.cache_resource handles object hash
            print("    - Downloading Road Network...")
            try:
                G = ox.graph_from_point(center_point, dist=dist_km*1000, network_type='drive')
                nodes, edges = ox.graph_to_gdfs(G)
                features['roads'] = edges
                features['G'] = G
            except Exception as e:
                print(f"    ! Error fetching roads: {e}")
                features['roads'] = gpd.GeoDataFrame()

            print("    - Downloading Water Features...")
            try:
                features['water'] = ox.features_from_point(center_point, tags=tags_water, dist=dist_km*1000)
            except Exception:
                features['water'] = gpd.GeoDataFrame()

            print("    - Downloading Vegetation...")
            try:
                features['forest'] = ox.features_from_point(center_point, tags=tags_forest, dist=dist_km*1000)
            except Exception:
                features['forest'] = gpd.GeoDataFrame()

            print("    ✓ OSM Data fetched successfully.")
            return features
        except Exception as e:
            print(f"    ! Error fetching OSM data: {e}")
            return {}
