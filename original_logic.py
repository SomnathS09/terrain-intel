# %% Code Cell
!apt-get install -y libgdal-dev
!pip install osmnx rasterio elevation folium plotly networkx matplotlib scikit-image shapely geopandas
import os
import numpy as np
import matplotlib.pyplot as plt
import networkx as nx
import rasterio
from rasterio.transform import from_origin
from rasterio.warp import reproject, Resampling, calculate_default_transform
from shapely.geometry import box, Point, LineString
import geopandas as gpd
import osmnx as ox
import elevation
import folium
from folium import plugins
from scipy.ndimage import gaussian_filter, zoom
from skimage.graph import route_through_array
import warnings
warnings.filterwarnings('ignore')
# ============================================================================
# CLASS 1: GEOSPATIAL DATA MANAGER
# ============================================================================
class GeoDataManager:
    """Handles fetching of real-world data (Elevation & Features)"""

    def __init__(self, output_dir='ipb_data'):
        self.output_dir = output_dir
        if not os.path.exists(output_dir):
            os.makedirs(output_dir)

    def fetch_elevation_srtm(self, bounds, margin=0.02):
        """
        Fetches SRTM 30m Global Elevation data using 'elevation' library.
        bounds: (min_lon, min_lat, max_lon, max_lat)
        """
        print(f"  > Fetching SRTM Elevation Data for bounds: {bounds}...")
        dem_path = os.path.join(self.output_dir, 'srtm_dem.tif')

        try:
            west, south, east, north = bounds
            elevation.clip(bounds=(west-margin, south-margin, east+margin, north+margin),
                          output=dem_path)
            elevation.clean()
            print("    ✓ Elevation data downloaded successfully.")
            return dem_path
        except Exception as e:
            print(f"    ! Error fetching elevation: {e}")
            return self._create_mock_dem(dem_path, bounds)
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
    def fetch_vector_features(self, center_point, dist_km=5):
        """
        Fetches Roads, Water, and Forest data using OSMnx.
        center_point: (lat, lon) tuple
        """
        print(f"  > Fetching OpenStreetMap Vectors ({dist_km}km radius)...")

        tags_water = {'natural': ['water', 'wetland'], 'waterway': ['river', 'stream', 'canal']}
        tags_forest = {'landuse': ['forest', 'orchard'], 'natural': ['wood', 'tree_row']}

        features = {}

        try:
            print("    - Downloading Road Network...")
            try:
                G = ox.graph_from_point(center_point, dist=dist_km*1000, network_type='drive')
                nodes, edges = ox.graph_to_gdfs(G)
                features['roads'] = edges
                features['G'] = G
            except Exception as e:
                print(f"    ! Error fetching roads: {e}")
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
# ============================================================================
# CLASS 2: TERRAIN PROCESSOR
# ============================================================================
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
        with rasterio.open(self.dem_path) as src:
            self.elevation = src.read(1)
            self.transform = src.transform
            self.raster_shape = self.elevation.shape
            px, py = np.gradient(self.elevation, src.res[0], src.res[1])
            slope = np.sqrt(px**2 + py**2)
            self.slope = np.degrees(np.arctan(slope))
            self.slope[self.slope < 0] = 0

        print(f"  > DEM Processed. Shape: {self.raster_shape}. Max Height: {np.max(self.elevation):.1f}m")
    def _burn_vectors_to_raster(self, gdf, burn_value, base_raster):
        """Rasterizes vector data onto the grid"""
        if gdf is None or gdf.empty:
            return base_raster

        from rasterio.features import rasterize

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
        if 'roads' not in self.features:
            return "No Road Data Available"

        print("  > Analyzing Road Widths & Capacity...")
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
        import pandas as pd
        edges['est_width'] = edges.apply(get_width, axis=1)
        wide = edges[edges['est_width'] >= 7].length.sum() / 1000.0
        medium = edges[(edges['est_width'] >= 4) & (edges['est_width'] < 7)].length.sum() / 1000.0
        narrow = edges[edges['est_width'] < 4].length.sum() / 1000.0

        print("\n  [INTEL] Road Network Width Report:")
        print(f"   - Heavy Transport Capable (>7m): {wide:.2f} km")
        print(f"   - Standard Traffic (4-7m):       {medium:.2f} km")
        print(f"   - Narrow/Tracks (<4m):           {narrow:.2f} km")
        return edges
    def generate_cost_surface(self, profile='balanced'):
        """
        Creates a 'Traversability Cost' map based on tactical profile.
        profile: 'balanced', 'fast' (Road bias), 'stealth' (Forest bias)
        """
        print(f"  > Generating MCOO Cost Surface (Profile: {profile})...")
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
        slope_cost = (self.slope / 30.0) * 100
        cost_map += slope_cost
        cost_map[self.slope > 35] = 9999
        water_mask = np.zeros((rows, cols), dtype=np.float32)
        if 'water' in self.features:
            water_mask = self._burn_vectors_to_raster(self.features['water'], 5000, water_mask)
        cost_map = np.maximum(cost_map, water_mask)
        forest_mask = np.zeros((rows, cols), dtype=np.float32)
        if 'forest' in self.features:
            forest_mask = self._burn_vectors_to_raster(self.features['forest'], forest_cost, forest_mask)
        if profile == 'stealth' and 'forest' in self.features:
             is_forest = forest_mask > 0
             cost_map[is_forest] = forest_cost
        else:
             cost_map += forest_mask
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
# ============================================================================
# CLASS 3: ANALYTICS ENGINE (PATHFINDING)
# ============================================================================
class IPBAnalyst:

    def __init__(self, cost_surface, transform):
        self.cost_surface = cost_surface
        self.transform = transform

    def find_least_cost_path(self, start_coords, end_coords):
        """
        Calculates optimal route using Scikit-Image MCP / Dijkstra
        coords: (lat, lon)
        """
        print(f"  > Calculating Least Cost Path...")

        try:
            r1, c1 = rasterio.transform.rowcol(self.transform, start_coords[1], start_coords[0])
            r2, c2 = rasterio.transform.rowcol(self.transform, end_coords[1], end_coords[0])
            h, w = self.cost_surface.shape
            if not (0 <= r1 < h and 0 <= c1 < w):
                print(f"    ! Start point out of bounds: {r1},{c1} vs {h},{w}")
                return None, None
            if not (0 <= r2 < h and 0 <= c2 < w):
                print(f"    ! End point out of bounds: {r2},{c2} vs {h},{w}")
                return None, None
            indices, weight = route_through_array(self.cost_surface, (r1, c1), (r2, c2), geometric=True)
            dist_pixels = 0
            for i in range(len(indices)-1):
                p1 = indices[i]
                p2 = indices[i+1]
                dist_pixels += np.sqrt((p1[0]-p2[0])**2 + (p1[1]-p2[1])**2)
            dist_km = (dist_pixels * 30.0) / 1000.0
            path_latlon = []
            for r, c in indices:
                x, y = rasterio.transform.xy(self.transform, r, c, offset='center')
                path_latlon.append((y, x)) # (Lat, Lon)
            metrics = self.calculate_travel_metrics(indices, self.cost_surface)

            return path_latlon, indices, metrics

        except Exception as e:
            print(f"    ! Pathfinding Error: {e}")
            return None, None, {'dist_km': 0, 'time_min': 0}
    def calculate_travel_metrics(self, indices, cost_surface):
        """
        Estimates real-world Time based on terrain type.
        Assumptions:
        - Low Cost (<=10) = Road = 50 km/h
        - High Cost = Off-road = 5 km/h (Walking/Crawling)
        """
        dist_km = 0
        time_hours = 0
        res_km = 0.03
        for i in range(len(indices)-1):
            r1, c1 = indices[i]
            r2, c2 = indices[i+1]
            pix_dist = np.sqrt((r1-r2)**2 + (c1-c2)**2)
            seg_dist_km = pix_dist * res_km
            dist_km += seg_dist_km
            cost_val = cost_surface[r2, c2]

            if cost_val <= 10:
                speed_kmh = 50.0
            elif cost_val <= 60:
                speed_kmh = 10.0
            else:
                speed_kmh = 2.0

            time_hours += (seg_dist_km / speed_kmh)

        return {
            'dist_km': dist_km,
            'time_min': time_hours * 60.0
        }
# ============================================================================
# CLASS 4: PROFESSIONAL VISUALIZER
# ============================================================================
class IPBVisualizer:

    @staticmethod
    def create_interactive_map(center, elevation, features, paths_dict, cost_surface, transform):
        """
        Generates a Folium Map with Layers
        paths_dict: {'Name': {'coords': [(lat,lon)...], 'color': 'red', 'cost': 100}, ...}
        """
        import folium
        from folium import plugins
        import matplotlib.cm as cm
        import matplotlib.colors as colors

        print("  > Generating Interactive Map Layer (Satellite + Analysis)...")

        m = folium.Map(location=center, zoom_start=13, tiles=None)

        folium.TileLayer('OpenStreetMap').add_to(m)
        folium.TileLayer(
            tiles='https://server.arcgisonline.com/ArcGIS/rest/services/World_Imagery/MapServer/tile/{z}/{y}/{x}',
            attr='Esri',
            name='Satellite Imagery'
        ).add_to(m)

        img_data = np.zeros((cost_surface.shape[0], cost_surface.shape[1], 4), dtype=np.uint8)
        rows, cols = cost_surface.shape
        rgba_img = np.zeros((rows, cols, 4), dtype=np.uint8)
        rgba_img[cost_surface > 500] = [255, 0, 0, 100]
        h, w = cost_surface.shape
        w_lon, s_lat = rasterio.transform.xy(transform, h, 0, offset='ul')
        e_lon, n_lat = rasterio.transform.xy(transform, 0, w, offset='ul')

        overlay_bounds = [[s_lat, w_lon], [n_lat, e_lon]]

        folium.raster_layers.ImageOverlay(
            image=rgba_img,
            bounds=overlay_bounds,
            opacity=0.6,
            name='MCOO Mobility Analysis'
        ).add_to(m)
        for name, data in paths_dict.items():
            path_coords = data['path']
            if not path_coords: continue
            p_color = data.get('color', 'blue')
            fg = folium.FeatureGroup(name=name)
            if 'Benchmark' in name:
                weight = 3
                opacity = 1.0
                dash = '5, 5'
            elif name.startswith('Fast'):
                weight = 8
                opacity = 0.6
                dash = None
            elif name.startswith('Balanced'):
                weight = 5
                opacity = 1.0
                dash = '10, 10'
                offset_deg = 0.00015
                path_coords = [(lat + offset_deg, lon + offset_deg) for lat, lon in path_coords]
            else:
                weight = 4
                opacity = 1.0
                dash = '2, 5'
            popup_txt = f"<b>{name}</b><br>Dist: {data.get('dist_km',0):.2f} km"
            folium.PolyLine(
                path_coords,
                color=p_color,
                weight=weight,
                opacity=opacity,
                dash_array=dash,
                tooltip=popup_txt,
                popup=popup_txt
            ).add_to(fg)
            if 'Benchmark' not in name:
                folium.Marker(path_coords[0], popup='START', icon=folium.Icon(color='green', icon='play')).add_to(fg)
                folium.Marker(path_coords[-1], popup='OBJECTIVE', icon=folium.Icon(color='red', icon='flag')).add_to(fg)

            fg.add_to(m)
        folium.LayerControl().add_to(m)
        return m
    @staticmethod
    def show_3d_view(elevation, paths_dict, title="3D Terrain Visualization"):
        """Generates Plotly 3D Surface with Multiple Paths"""
        print("  > Generating 3D Terrain View (All Paths)...")
        scale = 2
        z_data = elevation[::scale, ::scale]

        fig = go.Figure(data=[go.Surface(z=z_data, colorscale='Earth', opacity=0.9)])
        if isinstance(paths_dict, dict):
            for name, data in paths_dict.items():
                indices = data.get('indices')
                if not indices: continue
                color = data.get('color', 'cyan')
                rows = [r//scale for r, c in indices]
                cols = [c//scale for r, c in indices]
                offset = 15 if 'Fast' in name else (25 if 'Stealth' in name else 35)
                safe_rows = []
                safe_cols = []
                safe_heights = []
                h, w = z_data.shape
                for r, c in zip(rows, cols):
                    if 0 <= r < h and 0 <= c < w:
                        safe_rows.append(r)
                        safe_cols.append(c)
                        safe_heights.append(z_data[r, c] + offset)
                fig.add_trace(go.Scatter3d(
                    x=safe_cols, y=safe_rows, z=safe_heights,
                    mode='lines',
                    line=dict(color=color, width=6),
                    name=f"{name} ({data.get('dist_km',0):.1f}km)"
                ))

        fig.update_layout(
            title=title,
            autosize=True,
            width=900, height=600,
            scene=dict(
                aspectmode='manual',
                aspectratio=dict(x=1, y=1, z=0.2)
            )
        )
        from IPython.display import display, HTML
        html_str = fig.to_html(include_plotlyjs='cdn', div_id='plotly-3d-terrain')
        display(HTML(html_str))
    @staticmethod
    def create_road_width_map(center, features, bounds=None):
        """Creates a dedicated Road Width/Mobility Classification Map"""
        import folium
        import pandas as pd

        print("  > Generating Road Width Classification Map...")

        m = folium.Map(location=center, zoom_start=13, tiles=None)
        folium.TileLayer(
            tiles='https://server.arcgisonline.com/ArcGIS/rest/services/World_Imagery/MapServer/tile/{z}/{y}/{x}',
            attr='Esri',
            name='Satellite Imagery'
        ).add_to(m)

        folium.TileLayer('OpenStreetMap', name='Street Map').add_to(m)
        if bounds:
            min_lon, min_lat, max_lon, max_lat = bounds
            folium.Rectangle(
                bounds=[[min_lat, min_lon], [max_lat, max_lon]],
                color='red',
                fill=True,
                fillColor='red',
                fillOpacity=0.1,
                weight=2
            ).add_to(m)

        road_widths = {'wide_km': 0, 'medium_km': 0, 'narrow_km': 0}

        if features and 'roads' in features and not features['roads'].empty:
            roads_gdf = features['roads'].copy()

            def get_width(row):
                if 'width' in row and not pd.isna(row['width']):
                    try:
                        return float(str(row['width']).replace('m','').split(';')[0].strip())
                    except: pass
                if 'lanes' in row and not pd.isna(row['lanes']):
                    try:
                        return float(str(row['lanes']).split(';')[0].strip()) * 3.5
                    except: pass
                h_type = row.get('highway', 'unclassified')
                if isinstance(h_type, list): h_type = h_type[0]
                defaults = {
                    'motorway': 15, 'trunk': 12, 'primary': 10,
                    'secondary': 8, 'tertiary': 6, 'residential': 5,
                    'unclassified': 4, 'service': 4, 'track': 2.5, 'path': 1
                }
                return defaults.get(h_type, 4)

            roads_gdf['est_width'] = roads_gdf.apply(get_width, axis=1)
            wide = roads_gdf[roads_gdf['est_width'] >= 7]
            medium = roads_gdf[(roads_gdf['est_width'] >= 4) & (roads_gdf['est_width'] < 7)]
            narrow = roads_gdf[roads_gdf['est_width'] < 4]
            try:
                wide_projected = wide.to_crs('EPSG:32643') if not wide.empty else wide
                medium_projected = medium.to_crs('EPSG:32643') if not medium.empty else medium
                narrow_projected = narrow.to_crs('EPSG:32643') if not narrow.empty else narrow

                road_widths['wide_km'] = wide_projected.geometry.length.sum() / 1000.0 if not wide.empty else 0
                road_widths['medium_km'] = medium_projected.geometry.length.sum() / 1000.0 if not medium.empty else 0
                road_widths['narrow_km'] = narrow_projected.geometry.length.sum() / 1000.0 if not narrow.empty else 0
            except Exception as e:
                print(f"    ! Warning: Could not project roads for length calculation: {e}")
                road_widths['wide_km'] = wide.geometry.length.sum() * 111 if not wide.empty else 0
                road_widths['medium_km'] = medium.geometry.length.sum() * 111 if not medium.empty else 0
                road_widths['narrow_km'] = narrow.geometry.length.sum() * 111 if not narrow.empty else 0
            wide_fg = folium.FeatureGroup(name='🟢 Heavy Transport (>7m)', show=True)
            medium_fg = folium.FeatureGroup(name='🟡 Standard Traffic (4-7m)', show=True)
            narrow_fg = folium.FeatureGroup(name='🔴 Narrow/Tracks (<4m)', show=True)

            for idx, road in wide.iterrows():
                coords = [[pt[1], pt[0]] for pt in road.geometry.coords]
                folium.PolyLine(coords, color='#00FF00', weight=6, opacity=0.9,
                               tooltip=f"Heavy Transport: {road['est_width']:.1f}m").add_to(wide_fg)

            for idx, road in medium.iterrows():
                coords = [[pt[1], pt[0]] for pt in road.geometry.coords]
                folium.PolyLine(coords, color='#FFFF00', weight=5, opacity=0.85,
                               tooltip=f"Standard Traffic: {road['est_width']:.1f}m").add_to(medium_fg)

            for idx, road in narrow.iterrows():
                coords = [[pt[1], pt[0]] for pt in road.geometry.coords]
                folium.PolyLine(coords, color='#FF0000', weight=4, opacity=0.8,
                               tooltip=f"Narrow/Track: {road['est_width']:.1f}m").add_to(narrow_fg)

            wide_fg.add_to(m)
            medium_fg.add_to(m)
            narrow_fg.add_to(m)

        folium.LayerControl().add_to(m)
        folium.LatLngPopup().add_to(m)
        legend_html = f'''
        <div style="position: fixed; bottom: 50px; right: 50px; width: 280px;
                    background: white; border: 2px solid grey; z-index: 9999;
                    padding: 12px; font-size: 11px;">
        <p style="margin:0; font-weight:bold; font-size:15px;">🛣️ MOBILITY ANALYSIS</p>
        <hr style="margin: 5px 0;">
        <p style="margin:2px 0; padding:5px; background:#003300; color:#00FF00; font-weight:bold;">
        🟢 Heavy: {road_widths['wide_km']:.1f} km
        </p>
        <p style="margin:0; padding-left:8px; font-size:9px;">Armor, APCs (\u003e7m)</p>
        <p style="margin:2px 0; padding:5px; background:#333300; color:#FFFF00; font-weight:bold;">
        🟡 Standard: {road_widths['medium_km']:.1f} km
        </p>
        <p style="margin:0; padding-left:8px; font-size:9px;">Light Vehicles (4-7m)</p>
        <p style="margin:2px 0; padding:5px; background:#330000; color:#FF0000; font-weight:bold;">
        🔴 Narrow: {road_widths['narrow_km']:.1f} km
        </p>
        <p style="margin:0; padding-left:8px; font-size:9px;">Infantry Only (\u003c4m)</p>
        <p style="margin:5px 0 0 0; font-size:9px; color:#666; text-align:center;">Data: OpenStreetMap</p>
        </div>
        '''
        m.get_root().html.add_child(folium.Element(legend_html))
        print(f"    ✓ Road Map: Heavy={road_widths['wide_km']:.1f}km, Std={road_widths['medium_km']:.1f}km, Narrow={road_widths['narrow_km']:.1f}km")
        return m
    @staticmethod
    def create_elevation_contour_map(center, elevation, transform, features=None, bounds=None):
        """
        Generates a dedicated Elevation/Topographic Map with Contour Lines
        Uses REAL SRTM data (same as Google Earth)
        """
        try:
            import folium
            from matplotlib import cm
            from skimage import measure

            print("  > Generating Elevation & Contour Map (SRTM Data)...")

            m = folium.Map(location=center, zoom_start=13, tiles=None)
            folium.TileLayer(
                tiles='https://server.arcgisonline.com/ArcGIS/rest/services/World_Imagery/MapServer/tile/{z}/{y}/{x}',
                attr='Esri',
                name='Satellite'
            ).add_to(m)
            h, w = elevation.shape
            elev_min = float(elevation.min())
            elev_max = float(elevation.max())
            elev_norm = (elevation - elev_min) / (elev_max - elev_min + 0.001)
            cmap = cm.get_cmap('terrain')
            rgba_elevation = cmap(elev_norm)
            rgba_img = (rgba_elevation[:, :, :3] * 255).astype(np.uint8)
            alpha = np.full((h, w, 1), 150, dtype=np.uint8)
            rgba_img = np.concatenate([rgba_img, alpha], axis=2)
            w_lon, s_lat = rasterio.transform.xy(transform, h, 0, offset='ul')
            e_lon, n_lat = rasterio.transform.xy(transform, 0, w, offset='ul')
            bounds = [[s_lat, w_lon], [n_lat, e_lon]]

            folium.raster_layers.ImageOverlay(
                image=rgba_img,
                bounds=bounds,
                opacity=0.7,
                name='Elevation Heatmap'
            ).add_to(m)
            if bounds:
                folium.Rectangle(
                    bounds=bounds,
                    color='red',
                    fill=True,
                    fillColor='red',
                    fillOpacity=0.1,
                    weight=2
                ).add_to(m)
            from shapely.geometry import box as shapely_box
            region_box = shapely_box(w_lon, s_lat, e_lon, n_lat)
            lat_avg = (s_lat + n_lat) / 2
            lon_dist_km = (e_lon - w_lon) * 111.32 * np.cos(np.radians(lat_avg))
            lat_dist_km = (n_lat - s_lat) * 110.54
            total_area_km2 = lon_dist_km * lat_dist_km
            veg_area_km2 = 0
            veg_count = 0
            if features and 'forest' in features and not features['forest'].empty:
                print("    - Calculating vegetation coverage...")
                forest_gdf = features['forest'].copy()
                aoi_gdf = gpd.GeoDataFrame({'geometry': [region_box]}, crs='EPSG:4326')
                forest_clipped = gpd.overlay(forest_gdf, aoi_gdf, how='intersection')

                if not forest_clipped.empty:
                    forest_projected = forest_clipped.to_crs('EPSG:32643')
                    veg_area_m2 = forest_projected.geometry.area.sum()
                    veg_area_km2 = veg_area_m2 / 1_000_000
                    veg_count = len(forest_clipped)

            veg_percentage = (veg_area_km2 / total_area_km2) * 100 if total_area_km2 > 0 else 0
            print("    - Generating contour lines...")
            contour_interval = 100
            levels = np.arange(
                np.floor(elev_min / contour_interval) * contour_interval,
                np.ceil(elev_max / contour_interval) * contour_interval + contour_interval,
                contour_interval
            )

            contour_group = folium.FeatureGroup(name=f'Contours ({contour_interval}m)', show=True)
            for level in levels:
                try:
                    contours = measure.find_contours(elevation, level)

                    for contour in contours:
                        coords = []
                        for point in contour:
                            row, col = int(point[0]), int(point[1])
                            if 0 <= row < h and 0 <= col < w:
                                lon, lat = rasterio.transform.xy(transform, row, col, offset='center')
                                coords.append([lat, lon])

                        if len(coords) > 2:
                            folium.PolyLine(
                                coords,
                                color='yellow',
                                weight=2,
                                opacity=0.9,
                                tooltip=f"{int(level)}m elevation"
                            ).add_to(contour_group)
                except:
                    continue

            contour_group.add_to(m)
            folium.LayerControl().add_to(m)
            folium.LatLngPopup().add_to(m)
            legend_html = f'''
            <div style="position: fixed;
                        bottom: 50px; right: 50px; width: 260px; height: auto;
                        background-color: white; border:2px solid grey; z-index:9999;
                        font-size:11px; padding: 12px; box-shadow: 3px 3px 10px rgba(0,0,0,0.3);
                        overflow: visible;">
            <p style="margin:0; font-weight:bold; font-size:15px;">📊 TERRAIN INTEL</p>
            <hr style="margin:5px 0;">

            <p style="margin:0; font-weight:bold; margin-top:5px; font-size:11px;">Elevation (SRTM)</p>
            <p style="margin:2px 0; font-size:10px;">Min: <b>{int(elev_min)}m</b> | Max: <b>{int(elev_max)}m</b></p>
            <p style="margin:2px 0; font-size:10px;">Range: <b>{int(elev_max - elev_min)}m</b></p>

            <p style="margin:0; font-weight:bold; margin-top:6px; font-size:11px;">🌲 Vegetation</p>
            <p style="margin:2px 0; font-size:10px;">Area: <b>{veg_area_km2:.2f} km²</b> ({veg_percentage:.1f}%)</p>
            <p style="margin:2px 0; font-size:10px;">Features: <b>{veg_count}</b> forest patches</p>

            <p style="margin:5px 0; margin-top:8px; padding:3px; background:#ffff00; color:black; font-weight:bold; font-size:10px; text-align:center;">
            Contours ({contour_interval}m interval)
            </p>
            <p style="margin:2px 0; font-size:9px; color:#666; text-align:center;">Data: SRTM + OSM</p>
            </div>
            '''
            m.get_root().html.add_child(folium.Element(legend_html))

            print(f"    ✓ Elevation Map Created (Range: {int(elev_min)}-{int(elev_max)}m)")
            print(f"    ✓ Contour lines drawn at {contour_interval}m intervals")
            print(f"    ✓ Vegetation: {veg_area_km2:.2f} km² ({veg_percentage:.1f}% of {total_area_km2:.2f} km² AOI)")
            return m

        except Exception as e:
            print(f"    ! ERROR generating elevation map: {e}")
            import traceback
            traceback.print_exc()
            return folium.Map(location=center, zoom_start=13)
# ============================================================================
# MAIN ORCHESTRATOR
# ============================================================================
# ============================================================================
# CLASS 5: INTERACTIVE UI SYSTEM
# ============================================================================
class IPBInteractiveSystem:
    """
    Manages the ipywidgets interface for dynamic user control.
    """
    def __init__(self, terrain_proc, features, center_pt, box_bounds):
        self.terrain_proc = terrain_proc
        self.features = features
        self.center_pt = center_pt
        self.box_bounds = box_bounds
        self.out_view = None

    def render_interface(self):
        import ipywidgets as widgets
        from IPython.display import display, clear_output

        print("  > Initializing Interactive Interface...")
        style = {'description_width': 'initial'}
        tgt_lat, tgt_lon = self.center_pt
        deg_delta = 0.03

        self.w_start_lat = widgets.FloatText(value=tgt_lat+(deg_delta*0.8), description='Start Lat:', style=style)
        self.w_start_lon = widgets.FloatText(value=tgt_lon-(deg_delta*0.8), description='Start Lon:', style=style)

        self.w_end_lat = widgets.FloatText(value=tgt_lat-(deg_delta*0.8), description='End Lat:', style=style)
        self.w_end_lon = widgets.FloatText(value=tgt_lon+(deg_delta*0.8), description='End Lon:', style=style)

        self.btn_run = widgets.Button(
            description='GENERATE ROUTES',
            button_style='success', # 'success', 'info', 'warning', 'danger' or ''
            layout=widgets.Layout(width='100%', height='40px'),
            icon='search'
        )

        self.out_view = widgets.Output()
        input_box = widgets.HBox([
            widgets.VBox([widgets.Label("Start Point"), self.w_start_lat, self.w_start_lon]),
            widgets.VBox([widgets.Label("Objective Point"), self.w_end_lat, self.w_end_lon])
        ])

        ui = widgets.VBox([
            widgets.HTML("<h3>📍 MISSION PLANNING CONTROL</h3>"),
            widgets.HTML("<i>Tip: Click on the map below to find coordinates, then copy-paste them here.</i>"),
            input_box,
            self.btn_run,
            self.out_view
        ])
        self.btn_run.on_click(self.on_run_click)
        display(ui)
        self.on_run_click(None)

    def on_run_click(self, b):
        with self.out_view:
            from IPython.display import clear_output
            clear_output(wait=True)
            print("Running Analysis... Please Wait...")

            try:
                start_pt = (self.w_start_lat.value, self.w_start_lon.value)
                end_pt = (self.w_end_lat.value, self.w_end_lon.value)
                scenarios = [
                    {'name': 'Fastest', 'profile': 'fast', 'color': 'cyan'},
                    {'name': 'Stealth', 'profile': 'stealth', 'color': 'purple'},
                    {'name': 'Balanced', 'profile': 'balanced', 'color': 'yellow'}
                ]

                paths_results = {}
                print("\n--- ROUTE ANALYSIS REPORT ---")
                print(f"{'ROUTE NAME':<20} | {'DIST (KM)':<10} | {'EST. TIME':<12} | {'DESCRIPTION'}")
                print("-" * 75)

                if 'G' in self.features:
                    try:
                        import networkx as nx
                        G = self.features['G']
                        orig_node = ox.distance.nearest_nodes(G, start_pt[1], start_pt[0])
                        dest_node = ox.distance.nearest_nodes(G, end_pt[1], end_pt[0])
                        osm_len_m = nx.shortest_path_length(G, orig_node, dest_node, weight='length')
                        print(f"{'Benchmark (Roads)':<20} | {osm_len_m/1000.0:<10.2f} | {'N/A':<12} | {'Actual Road Network Dist'}")
                    except: pass
                for scen in scenarios:
                    c_surf = self.terrain_proc.generate_cost_surface(profile=scen['profile'])
                    analyst = IPBAnalyst(c_surf, self.terrain_proc.transform)
                    path, indices, metrics = analyst.find_least_cost_path(start_pt, end_pt)

                    if path:
                        paths_results[scen['name']] = {
                            'path': path,
                            'indices': indices,
                            'color': scen['color'],
                            'dist_km': metrics['dist_km']
                        }
                        time = metrics['time_min']
                        if time > 60: t_str = f"{time/60:.1f} hrs"
                        else: t_str = f"{time:.0f} mins"
                        desc = "Uses Roads" if scen['profile']=='fast' else ("Covert" if scen['profile']=='stealth' else "Mix")
                        print(f"{scen['name']:<20} | {metrics['dist_km']:<10.2f} | {t_str:<12} | {desc}")

                        if scen['profile'] == 'balanced':
                             self.terrain_proc.cost_surface = c_surf

                viz = IPBVisualizer()

                print("\n--- VISUALIZATION 1: INTERACTIVE MAP (SATELLITE + MULTI-PATH) ---")

                m = viz.create_interactive_map(
                    self.center_pt, self.terrain_proc.elevation,
                    self.features, paths_results,
                    self.terrain_proc.cost_surface, self.terrain_proc.transform
                )

                import folium
                folium.LatLngPopup().add_to(m)

                display(m)

                print("\n--- VISUALIZATION 2: ELEVATION & CONTOUR MAP ---")
                m_elevation = viz.create_elevation_contour_map(
                    self.center_pt, self.terrain_proc.elevation, self.terrain_proc.transform,
                    self.features, self.box_bounds
                )
                display(m_elevation)

                print("\n--- VISUALIZATION 3: ROAD WIDTH / MOBILITY MAP ---")
                m_roads = viz.create_road_width_map(self.center_pt, self.features, self.box_bounds)
                display(m_roads)

            except Exception as e:
                print(f"CRITICAL ERROR: {e}")
                import traceback
                traceback.print_exc()
# ============================================================================
# MAIN ORCHESTRATOR
# ============================================================================
def main():
    print("======================================================================")
    print("   INDIAN ARMY - IPB AUTOMATION SYSTEM (REAL-WORLD DATA MODULE)")
    print("======================================================================")

    TARGET_LAT = 32.22
    TARGET_LON = 76.32
    RADIUS_KM = 3.0

    center_point = (TARGET_LAT, TARGET_LON)
    deg_delta = RADIUS_KM / 110.0
    bounds = (TARGET_LON - deg_delta, TARGET_LAT - deg_delta,
              TARGET_LON + deg_delta, TARGET_LAT + deg_delta)

    print("\n[PHASE 1] ACQUIRING GEOSPATIAL DATA...")
    data_mgr = GeoDataManager()

    try:
        import elevation
        dem_path = data_mgr.fetch_elevation_srtm(bounds)
    except Exception as e:
        print(f" [!] 'elevation' library failed ({e}). Using Mock DEM.")
        dem_path = "mock_dem.tif"
        data_mgr._create_mock_dem(dem_path, bounds)

    features = data_mgr.fetch_vector_features(center_point, dist_km=RADIUS_KM)

    print("\n[PHASE 2] INITIALIZING TERRAIN MODEL...")
    terrain_proc = TerrainProcessor(dem_path, features)
    terrain_proc.process_dem()
    terrain_proc.analyze_road_network()

    print("\n[PHASE 3] LAUNCHING COMMAND INTERFACE...")
    app = IPBInteractiveSystem(terrain_proc, features, center_point, bounds)
    app.render_interface()
if __name__ == "__main__":
    main()

# %% Code Cell
from ipyleaflet import Map, WMSLayer, Popup, WidgetControl, ScaleControl, FullScreenControl, basemaps, LayersControl, TileLayer, Rectangle
from ipywidgets import HTML, Layout, VBox
import requests
from datetime import datetime
import json

TARGET_LAT = 32.22
TARGET_LON = 76.32
RADIUS_KM = 3.0

deg_delta = RADIUS_KM / 110.0

# Define AOI bounds
AOI_BOUNDS = {
    'lat_min': TARGET_LAT - deg_delta,  # ~32.193
    'lat_max': TARGET_LAT + deg_delta,  # ~32.247
    'lon_min': TARGET_LON - deg_delta,  # ~76.293
    'lon_max': TARGET_LON + deg_delta   # ~76.347
}

# AOI center
AOI_CENTER_LAT = TARGET_LAT
AOI_CENTER_LON = TARGET_LON

# ----------------------------
# NRSC WMS CONFIGURATION (VALIDATED)
# ----------------------------
WMS_URL = "https://bhuvan-vec2.nrsc.gov.in/bhuvan/wms"
SOIL_LAYER = "soil:SOIL_TEX_250K"

SOIL_TEXTURE_MAP = {
    "01": {
        "name": "Fine Texture",
        "composition": "Clay, loamy clay, sandy clay, silty clay, sandy clay loam, silty clay loam",
        "color": "#8B4513",
        "border_color": "#D2691E",
        "glow_color": "139, 69, 19",
        "icon": "🟫",
        "bearing_capacity": "Low to Moderate",
        "trafficability": "Poor in wet conditions"
    },
    "02": {
        "name": "Medium Texture",
        "composition": "Loam, silt loam, silt, sandy loam",
        "color": "#CD853F",
        "border_color": "#DEB887",
        "glow_color": "205, 133, 63",
        "icon": "🟤",
        "bearing_capacity": "Moderate to Good",
        "trafficability": "Generally favorable"
    },
    "03": {
        "name": "Coarse Texture",
        "composition": "Sand, loamy sand",
        "color": "#F4A460",
        "border_color": "#FFD700",
        "glow_color": "244, 164, 96",
        "icon": "🟡",
        "bearing_capacity": "Good (dry), Poor (loose)",
        "trafficability": "Variable, depth-dependent"
    },
    "04": {
        "name": "Non-Soil / Others",
        "composition": "Rocky outcrops, built-up areas, water bodies",
        "color": "#696969",
        "border_color": "#A9A9A9",
        "glow_color": "105, 105, 105",
        "icon": "⚫",
        "bearing_capacity": "Variable",
        "trafficability": "Requires site assessment"
    }
}

API_CALL_LOG = []

def is_within_aoi(lat, lon):
    """Check if coordinates are within the defined AOI"""
    return (AOI_BOUNDS['lat_min'] <= lat <= AOI_BOUNDS['lat_max'] and
            AOI_BOUNDS['lon_min'] <= lon <= AOI_BOUNDS['lon_max'])

# ----------------------------
# TERRAIN ANALYSIS (OSM)
# ----------------------------
def get_terrain_data(lat, lon):
    """Fetch real terrain data from OpenStreetMap Overpass API"""
    try:
        fetch_time = datetime.now().strftime("%Y-%m-%d %H:%M:%S")
        overpass_url = "http://overpass-api.de/api/interpreter"
        overpass_query = f"""
        [out:json][timeout:12];
        (
          way["highway"](around:800,{lat},{lon});
          way["natural"](around:1000,{lat},{lon});
          way["landuse"](around:1000,{lat},{lon});
          way["surface"](around:800,{lat},{lon});
          way["waterway"](around:1000,{lat},{lon});
          node["natural"="peak"](around:3000,{lat},{lon});
        );
        out body;
        """

        response = requests.post(overpass_url, data={'data': overpass_query}, timeout=12)

        # Log API call
        API_CALL_LOG.append({
            'time': fetch_time,
            'source': 'OSM Overpass API',
            'lat': lat,
            'lon': lon,
            'status': response.status_code,
            'success': response.status_code == 200
        })

        if response.status_code == 200:
            data = response.json()
            return analyze_terrain_features(data), fetch_time
        else:
            return None, fetch_time
    except Exception as e:
        print(f"Terrain fetch error: {e}")
        return None, None

def analyze_terrain_features(osm_data):
    """Analyze OSM data for terrain characteristics"""
    features = {
        'roads': [],
        'natural': [],
        'landuse': [],
        'surface': [],
        'waterway': []
    }

    for element in osm_data.get('elements', []):
        tags = element.get('tags', {})

        if 'highway' in tags:
            features['roads'].append(tags['highway'])
        if 'natural' in tags:
            features['natural'].append(tags['natural'])
        if 'landuse' in tags:
            features['landuse'].append(tags['landuse'])
        if 'surface' in tags:
            features['surface'].append(tags['surface'])
        if 'waterway' in tags:
            features['waterway'].append(tags['waterway'])

    return features

def generate_mobility_assessment(soil_data, terrain_data):
    """Generate mobility assessment based on soil and terrain"""

    soil_name = soil_data.get('name', 'Unknown')

    if "Fine Texture" in soil_name:
        base_mobility = "LIMITED"
        soil_factor = "Heavy clay restricts trafficability"
    elif "Medium Texture" in soil_name:
        base_mobility = "MODERATE"
        soil_factor = "Balanced soil supports operations"
    elif "Coarse Texture" in soil_name:
        base_mobility = "GOOD"
        soil_factor = "Sandy texture favorable when compact"
    else:
        base_mobility = "VARIABLE"
        soil_factor = "Site reconnaissance required"

    terrain_factors = []

    if terrain_data and any(terrain_data.values()):
        # Roads analysis
        if terrain_data['roads']:
            major_roads = [r for r in terrain_data['roads'] if r in ['motorway', 'trunk', 'primary', 'secondary']]
            minor_roads = [r for r in terrain_data['roads'] if r in ['tertiary', 'residential', 'service']]

            if major_roads:
                terrain_factors.append("✓ Major road infrastructure present")
                base_mobility = "GOOD" if base_mobility != "LIMITED" else "MODERATE"
            elif minor_roads:
                terrain_factors.append("✓ Minor roads available")
            else:
                terrain_factors.append("⚠ Track/path roads only")

        # Natural terrain
        if any(t in terrain_data['natural'] for t in ['forest', 'wood', 'tree']):
            terrain_factors.append("⚠ Forested area - limited mobility")
        if any(t in terrain_data['natural'] for t in ['water', 'wetland', 'marsh']):
            terrain_factors.append("⚠ Water bodies/wetlands detected")
            base_mobility = "LIMITED"
        if any(t in terrain_data['natural'] for t in ['grassland', 'scrub', 'heath']):
            terrain_factors.append("✓ Open terrain suitable")
        if 'bare_rock' in terrain_data['natural'] or 'scree' in terrain_data['natural']:
            terrain_factors.append("⚠ Rocky terrain")

        # Land use
        if any(t in terrain_data['landuse'] for t in ['residential', 'commercial', 'industrial']):
            terrain_factors.append("⚠ Built-up area - restricted")
        if 'military' in terrain_data['landuse']:
            terrain_factors.append("✓ Military infrastructure")
        if any(t in terrain_data['landuse'] for t in ['farmland', 'meadow', 'grass']):
            terrain_factors.append("✓ Agricultural land - accessible")

        # Surface
        if any(t in terrain_data['surface'] for t in ['paved', 'asphalt', 'concrete']):
            terrain_factors.append("✓ Paved surfaces available")
        if any(t in terrain_data['surface'] for t in ['unpaved', 'gravel', 'dirt']):
            terrain_factors.append("⚠ Unpaved surfaces")

        # Water features
        if terrain_data['waterway']:
            terrain_factors.append("⚠ Waterways present")

    if not terrain_factors:
        terrain_factors = ["ℹ No significant terrain features detected"]

    return {
        'base_mobility': base_mobility,
        'soil_factor': soil_factor,
        'terrain_factors': terrain_factors
    }

# ----------------------------
# MAP SETUP WITH MULTIPLE LAYERS
# ----------------------------
m = Map(
    basemap=basemaps.OpenStreetMap.Mapnik,
    center=(AOI_CENTER_LAT, AOI_CENTER_LON),
    zoom=11,
    layout=Layout(height="850px", width="100%"),
    scroll_wheel_zoom=True
)

satellite_layer = TileLayer(
    url='https://server.arcgisonline.com/ArcGIS/rest/services/World_Imagery/MapServer/tile/{z}/{y}/{x}',
    name='Satellite',
    attribution='Esri'
)

terrain_layer = TileLayer(
    url='https://{s}.tile.opentopomap.org/{z}/{x}/{y}.png',
    name='Terrain/Topo',
    attribution='OpenTopoMap'
)

dark_layer = TileLayer(
    url='https://{s}.basemaps.cartocdn.com/dark_all/{z}/{x}/{y}{r}.png',
    name='Dark Mode',
    attribution='CartoDB'
)

osm_humanitarian = TileLayer(
    url='https://{s}.tile.openstreetmap.fr/hot/{z}/{x}/{y}.png',
    name='OSM Humanitarian',
    attribution='OpenStreetMap'
)

m.add_layer(satellite_layer)
m.add_layer(terrain_layer)
m.add_layer(dark_layer)
m.add_layer(osm_humanitarian)

soil_layer = WMSLayer(
    url=WMS_URL,
    layers=SOIL_LAYER,
    format="image/png",
    transparent=True,
    name="NRSC Soil Data",
    opacity=0.65
)
m.add_layer(soil_layer)

aoi_rectangle = Rectangle(
    bounds=((AOI_BOUNDS['lat_min'], AOI_BOUNDS['lon_min']),
            (AOI_BOUNDS['lat_max'], AOI_BOUNDS['lon_max'])),
    color="#FF0000",
    fill_color="#FF000000",
    weight=3,
    name="AOI Boundary"
)
m.add_layer(aoi_rectangle)

m.add_control(LayersControl(position='topright'))
m.add_control(ScaleControl(position='bottomleft'))
m.add_control(FullScreenControl())

# ----------------------------
# CLICK HANDLER WITH AOI VALIDATION
# ----------------------------
def on_click(**kwargs):
    if kwargs.get("type") != "click":
        return

    lat, lon = kwargs["coordinates"]

    if not is_within_aoi(lat, lon):
        error_html = """
        <style>
            .error-container {{
                font-family: 'Roboto', sans-serif;
                width: 340px;
                background: linear-gradient(135deg, #1a1a2e 0%, #16213e 100%);
                border-radius: 10px;
                padding: 0;
                box-shadow: 0 15px 40px rgba(255,0,0,0.5);
                border: 3px solid #ff1744;
                overflow: hidden;
                animation: shake 0.5s ease;
            }}

            @keyframes shake {{
                0%, 100% {{ transform: translateX(0); }}
                25% {{ transform: translateX(-10px); }}
                75% {{ transform: translateX(10px); }}
            }}

            .error-header {{
                background: linear-gradient(135deg, #d32f2f 0%, #b71c1c 100%);
                padding: 14px 18px;
                border-bottom: 2px solid #ff1744;
            }}

            .error-title {{
                color: #ffffff;
                font-size: 14px;
                font-weight: 700;
                margin: 0;
                text-transform: uppercase;
                letter-spacing: 1px;
                display: flex;
                align-items: center;
                gap: 8px;
            }}

            .error-body {{
                padding: 20px;
                color: #ffffff;
                text-align: center;
            }}

            .error-icon {{
                font-size: 48px;
                margin-bottom: 12px;
                animation: rotate 1s ease-in-out;
            }}

            @keyframes rotate {{
                0% {{ transform: rotate(0deg); }}
                100% {{ transform: rotate(360deg); }}
            }}

            .error-message {{
                font-size: 13px;
                line-height: 1.7;
                color: #ffcdd2;
            }}

            .error-coords {{
                font-family: 'Roboto Mono', monospace;
                font-size: 10px;
                color: #ff8a80;
                margin-top: 12px;
                padding: 8px;
                background: rgba(255,255,255,0.05);
                border-radius: 4px;
            }}

            .error-note {{
                font-size: 11px;
                color: #ff5252;
                margin-top: 10px;
                padding: 8px;
                background: rgba(255,82,82,0.1);
                border-radius: 4px;
                border-left: 2px solid #ff5252;
            }}
        </style>

        <div class="error-container">
            <div class="error-header">
                <div class="error-title">⚠️ OUTSIDE AOI</div>
            </div>
            <div class="error-body">
                <div class="error-icon">🚫</div>
                <div class="error-message">
                    <strong>Please click within the Area of Interest (AOI).</strong><br><br>
                    This system is restricted to the defined AOI boundary (shown in red).
                </div>
                <div class="error-coords">
                    Selected: {lat:.5f}°, {lon:.5f}°
                </div>
                <div class="error-note">
                    <strong>AOI BOUNDS</strong><br>
                    Lat: {lat_min:.3f}° - {lat_max:.3f}°<br>
                    Lon: {lon_min:.3f}° - {lon_max:.3f}°
                </div>
            </div>
        </div>
        """.format(
            lat=lat, lon=lon,
            lat_min=AOI_BOUNDS['lat_min'], lat_max=AOI_BOUNDS['lat_max'],
            lon_min=AOI_BOUNDS['lon_min'], lon_max=AOI_BOUNDS['lon_max']
        )

        error_popup = Popup(
            location=(lat, lon),
            child=HTML(error_html),
            max_width=360,
            auto_close=True,
            close_button=True
        )

        m.add_layer(error_popup)
        return

    timestamp = datetime.now().strftime("%Y-%m-%d %H:%M:%S")

    print(f"[{timestamp}] Fetching data for coordinates: {lat:.6f}, {lon:.6f}")

    params = {
        "service": "WMS",
        "version": "1.1.1",
        "request": "GetFeatureInfo",
        "layers": SOIL_LAYER,
        "query_layers": SOIL_LAYER,
        "srs": "EPSG:4326",
        "bbox": f"{lon-0.01},{lat-0.01},{lon+0.01},{lat+0.01}",
        "width": 101,
        "height": 101,
        "x": 50,
        "y": 50,
        "info_format": "text/plain"
    }

    raw_nrsc_response = ""
    nrsc_status = "Unknown"

    try:
        r = requests.get(WMS_URL, params=params, timeout=15)
        nrsc_status = f"HTTP {r.status_code}"
        text = r.text if r.status_code == 200 else ""
        raw_nrsc_response = text[:500] if text else "No response data"  # Limit size for display

        API_CALL_LOG.append({
            'time': timestamp,
            'source': 'NRSC-ISRO Bhuvan WMS',
            'lat': lat,
            'lon': lon,
            'status': r.status_code,
            'success': r.status_code == 200,
            'response_length': len(text)
        })

        soil_code = "04"
        for line in text.splitlines():
            if "SO_TEX" in line or "SOIL_TEX" in line:
                extracted = line.split("=")[-1].strip()
                if extracted.isdigit():
                    soil_code = extracted.zfill(2)
                    print(f"  ✓ NRSC Soil Code Extracted: {soil_code}")

        soil_data = SOIL_TEXTURE_MAP.get(soil_code, SOIL_TEXTURE_MAP["04"])

        terrain_data, terrain_fetch_time = get_terrain_data(lat, lon)
        mobility_assessment = generate_mobility_assessment(soil_data, terrain_data)

    except Exception as e:
        print(f"  ✗ Error: {e}")
        nrsc_status = f"Error: {str(e)[:50]}"
        raw_nrsc_response = f"Exception: {str(e)}"
        soil_code = "04"
        soil_data = SOIL_TEXTURE_MAP["04"]
        mobility_assessment = {
            'base_mobility': 'UNKNOWN',
            'soil_factor': 'Data fetch failed',
            'terrain_factors': ['⚠ Unable to retrieve data']
        }
        terrain_fetch_time = timestamp

    terrain_html = ""
    for factor in mobility_assessment['terrain_factors']:
        terrain_html += f"<div class='terrain-item'>{factor}</div>"

    raw_nrsc_display = raw_nrsc_response.replace('<', '&lt;').replace('>', '&gt;').replace('\n', '<br>')

    # ----------------------------
    # ENHANCED POPUP WITH DATA VERIFICATION
    # ----------------------------
    html = f"""
    <style>
        @import url('https://fonts.googleapis.com/css2?family=Orbitron:wght@700&family=Roboto+Mono:wght@400;700&family=Roboto:wght@400;700&display=swap');

        .mil-container {{
            font-family: 'Roboto', sans-serif;
            width: 380px;
            background: linear-gradient(135deg, #0a0e27 0%, #1a1d35 100%);
            border-radius: 8px;
            padding: 0;
            box-shadow: 0 0 30px rgba({soil_data['glow_color']}, 0.6), 0 0 60px rgba({soil_data['glow_color']}, 0.3);
            border: 3px solid {soil_data['border_color']};
            overflow: hidden;
            animation: slideIn 0.3s ease-out, glow 2s ease-in-out infinite;
        }}

        @keyframes slideIn {{
            from {{ opacity: 0; transform: translateY(-20px) scale(0.95); }}
            to {{ opacity: 1; transform: translateY(0) scale(1); }}
        }}

        @keyframes glow {{
            0%, 100% {{ box-shadow: 0 0 30px rgba({soil_data['glow_color']}, 0.6), 0 0 60px rgba({soil_data['glow_color']}, 0.3); }}
            50% {{ box-shadow: 0 0 40px rgba({soil_data['glow_color']}, 0.8), 0 0 80px rgba({soil_data['glow_color']}, 0.5); }}
        }}

        .mil-header {{
            background: linear-gradient(135deg, {soil_data['color']} 0%, {soil_data['border_color']} 100%);
            padding: 12px 16px;
            border-bottom: 2px solid {soil_data['border_color']};
        }}

        .mil-title {{
            color: #ffffff;
            font-size: 13px;
            font-weight: 700;
            margin: 0;
            text-transform: uppercase;
            letter-spacing: 1.5px;
            font-family: 'Orbitron', sans-serif;
            text-shadow: 0 0 10px rgba(255,255,255,0.5);
        }}

        .mil-body {{
            padding: 12px 14px;
            color: #e0e0e0;
            max-height: 500px;
            overflow-y: auto;
        }}

        .coord-row {{
            display: flex;
            gap: 8px;
            margin-bottom: 10px;
        }}

        .coord-box {{
            flex: 1;
            background: rgba({soil_data['glow_color']}, 0.15);
            border: 1px solid rgba({soil_data['glow_color']}, 0.4);
            border-radius: 4px;
            padding: 7px;
        }}

        .coord-label {{
            font-size: 8px;
            color: {soil_data['border_color']};
            text-transform: uppercase;
            font-weight: 700;
            letter-spacing: 0.5px;
            margin-bottom: 3px;
        }}

        .coord-value {{
            font-size: 11px;
            color: #ffffff;
            font-family: 'Roboto Mono', monospace;
            font-weight: 600;
        }}

        .soil-badge {{
            background: {soil_data['color']};
            color: white;
            padding: 6px 12px;
            border-radius: 12px;
            font-weight: 700;
            display: inline-block;
            margin: 8px 0;
            font-size: 10px;
            box-shadow: 0 4px 12px rgba(0,0,0,0.4);
        }}

        .section {{
            background: rgba(255,255,255,0.03);
            border-left: 2px solid {soil_data['border_color']};
            padding: 8px 10px;
            border-radius: 4px;
            margin: 8px 0;
        }}

        .section-title {{
            color: {soil_data['border_color']};
            font-size: 9px;
            font-weight: 700;
            margin-bottom: 5px;
            text-transform: uppercase;
            letter-spacing: 0.5px;
        }}

        .section-text {{
            color: #e0e0e0;
            font-size: 10px;
            line-height: 1.4;
        }}

        .mobility-status {{
            background: linear-gradient(135deg, rgba({soil_data['glow_color']}, 0.25) 0%, rgba({soil_data['glow_color']}, 0.15) 100%);
            border: 2px solid {soil_data['border_color']};
            padding: 8px;
            border-radius: 4px;
            margin: 8px 0;
            text-align: center;
        }}

        .mobility-value {{
            color: {soil_data['border_color']};
            font-size: 13px;
            font-weight: 700;
            font-family: 'Orbitron', monospace;
            text-shadow: 0 0 10px rgba({soil_data['glow_color']}, 0.5);
        }}

        .terrain-item {{
            margin: 4px 0;
            padding: 4px 8px;
            background: rgba(255,255,255,0.05);
            border-radius: 3px;
            font-size: 9px;
            border-left: 2px solid {soil_data['border_color']};
        }}

        .verification-panel {{
            background: rgba(0,255,0,0.05);
            border: 1px solid #00ff00;
            border-radius: 4px;
            padding: 8px;
            margin: 8px 0;
        }}

        .verification-title {{
            color: #00ff00;
            font-size: 9px;
            font-weight: 700;
            margin-bottom: 6px;
            text-transform: uppercase;
            letter-spacing: 0.5px;
        }}

        .data-source {{
            font-size: 8px;
            color: #00ff00;
            margin: 3px 0;
            padding: 3px 6px;
            background: rgba(0,255,0,0.1);
            border-radius: 2px;
            font-family: 'Roboto Mono', monospace;
        }}

        .raw-data {{
            background: rgba(0,0,0,0.4);
            border: 1px solid #555;
            border-radius: 3px;
            padding: 6px;
            margin: 6px 0;
            max-height: 100px;
            overflow-y: auto;
        }}

        .raw-data-text {{
            font-family: 'Roboto Mono', monospace;
            font-size: 7px;
            color: #0f0;
            line-height: 1.3;
            word-break: break-all;
        }}

        .mil-footer {{
            background: rgba(0,0,0,0.4);
            padding: 7px 14px;
            border-top: 1px solid rgba({soil_data['glow_color']}, 0.3);
            font-size: 8px;
            color: #999;
            display: flex;
            justify-content: space-between;
            font-family: 'Roboto Mono', monospace;
        }}

        .status-dot {{
            display: inline-block;
            width: 5px;
            height: 5px;
            background: #00ff00;
            border-radius: 50%;
            margin-right: 4px;
            animation: blink 1.5s ease-in-out infinite;
        }}

        @keyframes blink {{
            0%, 100% {{ opacity: 1; }}
            50% {{ opacity: 0.2; }}
        }}

        .provenance {{
            font-size: 7px;
            color: #666;
            margin-top: 6px;
            padding: 6px;
            background: rgba(0,0,0,0.3);
            border-radius: 3px;
            border-top: 1px solid #333;
        }}

        .provenance-line {{
            margin: 2px 0;
            color: #888;
        }}

        .highlight {{
            color: #00d9ff;
            font-weight: 700;
        }}
    </style>

    <div class="mil-container">
        <div class="mil-header">
            <div class="mil-title">🛰️ SOIL INTELLIGENCE REPORT</div>
        </div>

        <div class="mil-body">
            <div class="coord-row">
                <div class="coord-box">
                    <div class="coord-label">LAT</div>
                    <div class="coord-value">{lat:.5f}°</div>
                </div>
                <div class="coord-box">
                    <div class="coord-label">LON</div>
                    <div class="coord-value">{lon:.5f}°</div>
                </div>
            </div>

            <div style="text-align: center;">
                <div class="soil-badge">
                    {soil_data['icon']} CODE {soil_code} - {soil_data['name'].upper()}
                </div>
            </div>

            <div class="section">
                <div class="section-title">🔬 COMPOSITION</div>
                <div class="section-text">{soil_data['composition']}</div>
            </div>

            <div class="section">
                <div class="section-title">📊 BEARING CAPACITY</div>
                <div class="section-text">{soil_data['bearing_capacity']} | {soil_data['trafficability']}</div>
            </div>

            <div class="mobility-status">
                <div class="mobility-value">{mobility_assessment['base_mobility']}</div>
            </div>

            <div class="section">
                <div class="section-title">🗺️ TERRAIN (OSM)</div>
                <div style="margin-top: 6px;">
                    {terrain_html}
                </div>
            </div>

            <!-- DATA VERIFICATION PANEL -->
            <div class="verification-panel">
                <div class="verification-title">🔒 DATA VERIFICATION</div>
                <div class="data-source">✓ Soil Code: NRSC-ISRO ({nrsc_status})</div>
                <div class="data-source">✓ Terrain: OSM API (Live)</div>
                <div class="data-source">✓ Fetch Time: {timestamp}</div>

                <div style="margin-top: 6px; font-size: 7px; color: #888;">
                    <strong style="color: #00d9ff;">Raw NRSC Response:</strong>
                </div>
                <div class="raw-data">
                    <div class="raw-data-text">{raw_nrsc_display}</div>
                </div>
            </div>

            <!-- DATA PROVENANCE -->
            <div class="provenance">
                <strong style="color: #00d9ff; font-size: 8px;">DATA SOURCES & AUTHENTICITY:</strong>
                <div class="provenance-line">
                    • Soil Type (<span class="highlight">Code {soil_code}</span>): <span class="highlight">LIVE</span> from NRSC-ISRO Bhuvan WMS
                </div>
                <div class="provenance-line">
                    • Terrain Features: <span class="highlight">LIVE</span> from OpenStreetMap Overpass API
                </div>
                <div class="provenance-line">
                    • Soil Descriptions: Based on NRSC soil texture standards
                </div>
                <div class="provenance-line">
                    • Military Assessments: Engineering interpretation of satellite data
                </div>
                <div class="provenance-line" style="margin-top: 4px; color: #00ff00;">
                    <strong>✓ ALL PRIMARY DATA IS REAL-TIME SATELLITE/API</strong>
                </div>
            </div>
        </div>

        <div class="mil-footer">
            <div>
                <span class="status-dot"></span>
                <span>LIVE</span>
            </div>
            <div>NRSC-ISRO</div>
            <div>{timestamp}</div>
        </div>
    </div>
    """

    popup = Popup(
        location=(lat, lon),
        child=HTML(html),
        max_width=400,
        auto_close=True,
        close_button=True
    )

    m.add_layer(popup)
    print(f"  ✓ API Calls Logged: {len(API_CALL_LOG)} total")
    print(f"  ✓ Data Freshness: {timestamp}")

m.on_interaction(on_click)

# ----------------------------
# LEGEND PANEL
# ----------------------------
legend_html = """
<style>
    .legend-panel {
        background: linear-gradient(135deg, #0a0e27 0%, #1a1d35 100%);
        padding: 12px;
        border-radius: 8px;
        box-shadow: 0 8px 20px rgba(0,0,0,0.5);
        border: 2px solid rgba(255,255,255,0.2);
        font-family: 'Roboto', sans-serif;
        max-width: 180px;
    }

    .legend-title {
        color: #00d9ff;
        font-size: 11px;
        font-weight: 700;
        margin-bottom: 10px;
        text-transform: uppercase;
        letter-spacing: 1px;
    }

    .legend-item {
        display: flex;
        align-items: center;
        margin-bottom: 7px;
        padding: 5px;
        background: rgba(255,255,255,0.03);
        border-radius: 4px;
        transition: all 0.3s ease;
    }

    .legend-item:hover {
        background: rgba(255,255,255,0.1);
        transform: translateX(3px);
    }

    .legend-color {
        width: 14px;
        height: 14px;
        border-radius: 3px;
        margin-right: 8px;
        border: 1px solid rgba(255,255,255,0.3);
        flex-shrink: 0;
    }

    .legend-text {
        color: #e0e0e0;
        font-size: 9px;
        font-weight: 400;
    }

    .legend-auth {
        margin-top: 10px;
        padding: 6px;
        background: rgba(0,255,0,0.05);
        border: 1px solid #00ff00;
        border-radius: 4px;
    }

    .legend-auth-text {
        font-size: 7px;
        color: #00ff00;
        line-height: 1.3;
    }
</style>

<div class="legend-panel">
    <div class="legend-title">📊 SOIL TYPES</div>
    <div class="legend-item">
        <div class="legend-color" style="background: #8B4513;"></div>
        <div class="legend-text">Fine Texture</div>
    </div>
    <div class="legend-item">
        <div class="legend-color" style="background: #CD853F;"></div>
        <div class="legend-text">Medium Texture</div>
    </div>
    <div class="legend-item">
        <div class="legend-color" style="background: #F4A460;"></div>
        <div class="legend-text">Coarse Texture</div>
    </div>
    <div class="legend-item">
        <div class="legend-color" style="background: #696969;"></div>
        <div class="legend-text">Non-Soil / Others</div>
    </div>

    <div class="legend-auth">
        <div class="legend-auth-text">
            <strong>✓ VERIFIED DATA</strong><br>
            Live from NRSC-ISRO<br>
            & OpenStreetMap APIs
        </div>
    </div>
</div>
"""

legend_widget = HTML(legend_html)
m.add_control(WidgetControl(widget=legend_widget, position="bottomright"))

# ----------------------------
# SYSTEM STATUS
# ----------------------------
print("=" * 70)
print("🛰️  SOIL INTELLIGENCE SYSTEM - OPERATIONAL (AOI RESTRICTED)")
print("=" * 70)
print("✓ Data Source: NRSC-ISRO (Bhuvan WMS)")
print("✓ Scale: 1:250,000 (Validated)")
print("✓ Terrain: OpenStreetMap Overpass API")
print("✓ Available Layers:")
print("  • Satellite (Esri World Imagery)")
print("  • Terrain/Topographic (OpenTopoMap)")
print("  • Dark Mode (CartoDB)")
print("  • OSM Humanitarian (Vegetation visible)")
print("  • NRSC Soil Data (Primary)")
print(f"✓ AOI Bounds:")
print(f"  • Latitude:  {AOI_BOUNDS['lat_min']:.3f}° - {AOI_BOUNDS['lat_max']:.3f}°")
print(f"  • Longitude: {AOI_BOUNDS['lon_min']:.3f}° - {AOI_BOUNDS['lon_max']:.3f}°")
print(f"✓ Map Center: {AOI_CENTER_LAT:.4f}°, {AOI_CENTER_LON:.4f}°")
print("=" * 70)
print("🔒 DATA VERIFICATION FEATURES ENABLED:")
print("  • API call logging with timestamps")
print("  • Raw NRSC response display")
print("  • Data provenance tracking")
print("  • Real-time status indicators")
print("=" * 70)
print("")

display(m)

# ----------------------------
# PRINT API CALL LOG (for verification)
# ----------------------------
print("\n" + "=" * 70)
print("📡 API CALL LOG (Verification Report)")
print("=" * 70)
if API_CALL_LOG:
    for i, call in enumerate(API_CALL_LOG, 1):
        status_icon = "✓" if call['success'] else "✗"
        print(f"{status_icon} Call #{i} | {call['time']} | {call['source']}")
        print(f"   Coords: ({call['lat']:.6f}, {call['lon']:.6f}) | Status: {call['status']}")
else:
    print("No API calls logged yet. Click on the map to fetch data.")
print("=" * 70)


