import requests
from datetime import datetime
import streamlit as st

# Constants
WMS_URL = "https://bhuvan-vec2.nrsc.gov.in/bhuvan/wms"
SOIL_LAYER = "soil:SOIL_TEX_250K"

SOIL_TEXTURE_MAP = {
    "01": {"name": "Fine Texture", "composition": "Clay, loamy clay, sandy clay, silty clay", "trafficability": "Poor in wet conditions", "icon": "🟫"},
    "02": {"name": "Medium Texture", "composition": "Loam, silt loam, silt, sandy loam", "trafficability": "Generally favorable", "icon": "🟤"},
    "03": {"name": "Coarse Texture", "composition": "Sand, loamy sand", "trafficability": "Variable, depth-dependent", "icon": "🟡"},
    "04": {"name": "Non-Soil / Others", "composition": "Rocky outcrops, built-up areas", "trafficability": "Requires site assessment", "icon": "⚫"}
}

def fetch_soil_data(lat, lon):
    """
    Fetches soil data from NRSC Bhuvan WMS for the given coordinates.
    """
    timestamp = datetime.now().strftime("%Y-%m-%d %H:%M:%S")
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

    try:
        r = requests.get(WMS_URL, params=params, timeout=10)
        if r.status_code == 200:
            text = r.text
            # Parse soil code
            soil_code = "04"
            for line in text.splitlines():
                if "SO_TEX" in line or "SOIL_TEX" in line:
                    parts = line.split("=")
                    if len(parts) > 1:
                        extracted = parts[-1].strip()
                        if extracted.isdigit():
                            soil_code = extracted.zfill(2)
            
            soil_info = SOIL_TEXTURE_MAP.get(soil_code, SOIL_TEXTURE_MAP["04"])
            return {
                "success": True,
                "lat": lat,
                "lon": lon,
                "timestamp": timestamp,
                "soil_code": soil_code,
                "soil_info": soil_info,
                "raw_response": text[:200]
            }
        else:
            return {"success": False, "error": f"HTTP {r.status_code}"}
    except Exception as e:
        return {"success": False, "error": str(e)}

def fetch_terrain_features_osm(lat, lon):
    """
    Fetches terrain context from OSM Overpass API.
    """
    overpass_url = "http://overpass-api.de/api/interpreter"
    overpass_query = f"""
    [out:json][timeout:10];
    (
      way["highway"](around:500,{lat},{lon});
      way["natural"](around:500,{lat},{lon});
      way["landuse"](around:500,{lat},{lon});
    );
    out body;
    """
    try:
        r = requests.post(overpass_url, data={'data': overpass_query}, timeout=10)
        if r.status_code == 200:
            data = r.json()
            features = []
            for element in data.get('elements', []):
                tags = element.get('tags', {})
                if 'highway' in tags: features.append(f"Road: {tags['highway']}")
                if 'natural' in tags: features.append(f"Natural: {tags['natural']}")
                if 'landuse' in tags: features.append(f"Landuse: {tags['landuse']}")
            
            # De-duplicate
            features = list(set(features))
            return features[:5] # Return top 5 features
    except Exception as e:
        return [f"Error fetching terrain: {e}"]
    return []
