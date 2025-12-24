import numpy as np
import rasterio
from skimage.graph import route_through_array

class IPBAnalyst:

    def __init__(self, cost_surface, transform):
        self.cost_surface = cost_surface
        self.transform = transform

    def find_least_cost_path(self, start_coords, end_coords):
        """
        Calculates optimal route using Scikit-Image MCP / Dijkstra
        coords: (lat, lon)
        """
        try:
            r1, c1 = rasterio.transform.rowcol(self.transform, start_coords[1], start_coords[0])
            r2, c2 = rasterio.transform.rowcol(self.transform, end_coords[1], end_coords[0])
            h, w = self.cost_surface.shape
            
            # Bounds check
            if not (0 <= r1 < h and 0 <= c1 < w):
                return None, None, {'dist_km': 0, 'time_min': 0}
            if not (0 <= r2 < h and 0 <= c2 < w):
                return None, None, {'dist_km': 0, 'time_min': 0}
                
            indices, weight = route_through_array(self.cost_surface, (r1, c1), (r2, c2), geometric=True)
            
            # Calculate distance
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
        res_km = 0.03 # 30m resolution
        
        for i in range(len(indices)-1):
            r1, c1 = indices[i]
            r2, c2 = indices[i+1]
            pix_dist = np.sqrt((r1-r2)**2 + (c1-c2)**2)
            seg_dist_km = pix_dist * res_km
            dist_km += seg_dist_km
            
            # Safe access to cost surface
            try:
                cost_val = cost_surface[r2, c2]
            except IndexError:
                cost_val = 100 # Default high cost if out of bounds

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
