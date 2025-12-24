import streamlit as st
from streamlit_folium import st_folium
import folium
import os

# Import custom modules
from src.data_manager import GeoDataManager
from src.terrain_processor import TerrainProcessor
from src.analyst import IPBAnalyst
from src.visualizer import IPBVisualizer
from src.soil_intel import fetch_soil_data, fetch_terrain_features_osm

st.set_page_config(page_title="IPB Automation System", layout="wide", page_icon="🛰️")

# Initialize Session State
if 'data_manager' not in st.session_state:
    st.session_state['data_manager'] = GeoDataManager()
if 'terrain_processor' not in st.session_state:
    st.session_state['terrain_processor'] = None
if 'features' not in st.session_state:
    st.session_state['features'] = None
if 'bounds' not in st.session_state:
    st.session_state['bounds'] = None
if 'center_point' not in st.session_state:
    st.session_state['center_point'] = (32.22, 76.32)

# --- SIDEBAR ---
st.sidebar.title("Configuration")
target_lat = st.sidebar.number_input("Target Latitude", value=32.22, format="%.4f")
target_lon = st.sidebar.number_input("Target Longitude", value=76.32, format="%.4f")
radius_km = st.sidebar.slider("AOI Radius (km)", 1.0, 10.0, 3.0)

if st.sidebar.button("📡 Load Terrain Data"):
    with st.spinner("Fetching Satellite & Vector Data..."):
        center_point = (target_lat, target_lon)
        deg_delta = radius_km / 110.0
        bounds = (target_lon - deg_delta, target_lat - deg_delta,
                  target_lon + deg_delta, target_lat + deg_delta)
        
        dm = st.session_state['data_manager']
        dem_path = dm.fetch_elevation_srtm(bounds)
        features = dm.fetch_vector_features(center_point, dist_km=radius_km)
        
        tp = TerrainProcessor(dem_path, features)
        if tp.process_dem():
            st.session_state['terrain_processor'] = tp
            st.session_state['features'] = features
            st.session_state['bounds'] = bounds
            st.session_state['center_point'] = center_point
            st.success("Terrain Data Loaded Successfully!")
        else:
            st.error("Failed to process Elevation Data.")

# --- MAIN TABS ---
tab1, tab2 = st.tabs(["🗺️ Mission Planning", "🌱 Soil Intelligence"])

# --- TAB 1: MISSION PLANNING ---
with tab1:
    st.header("Least Cost Path Analysis")
    
    if st.session_state['terrain_processor'] is None:
        st.info("Please load terrain data from the sidebar first.")
    else:
        col1, col2 = st.columns(2)
        with col1:
            st.subheader("Start Point")
            start_lat = st.number_input("Start Lat", value=target_lat + 0.015, format="%.5f")
            start_lon = st.number_input("Start Lon", value=target_lon - 0.015, format="%.5f")
        with col2:
            st.subheader("Objective Point")
            end_lat = st.number_input("End Lat", value=target_lat - 0.015, format="%.5f")
            end_lon = st.number_input("End Lon", value=target_lon + 0.015, format="%.5f")
            
        # Initialize path results in session state if not present
        if 'path_results' not in st.session_state:
            st.session_state['path_results'] = None

        if st.button("🚀 Generate Routes"):
            tp = st.session_state['terrain_processor']
            start_pt = (start_lat, start_lon)
            end_pt = (end_lat, end_lon)
            
            scenarios = [
                {'name': 'Fastest', 'profile': 'fast', 'color': 'cyan'},
                {'name': 'Stealth', 'profile': 'stealth', 'color': 'purple'},
                {'name': 'Balanced', 'profile': 'balanced', 'color': 'yellow'}
            ]
            
            paths_results = {}
            with st.spinner("Analyzing Terrain & Calculating Paths..."):
                for scen in scenarios:
                    c_surf = tp.generate_cost_surface(profile=scen['profile'])
                    analyst = IPBAnalyst(c_surf, tp.transform)
                    path, indices, metrics = analyst.find_least_cost_path(start_pt, end_pt)
                    
                    if path:
                        paths_results[scen['name']] = {
                            'path': path,
                            'indices': indices,
                            'color': scen['color'],
                            'dist_km': metrics['dist_km'],
                            'time_min': metrics['time_min']
                        }
            st.session_state['path_results'] = paths_results

        # Display Results if they exist in session state
        if st.session_state['path_results']:
            paths_results = st.session_state['path_results']
            tp = st.session_state['terrain_processor']
            
            # Display Results
            res_col1, res_col2 = st.columns([2, 1])
            
            with res_col1:
                st.subheader("Interactive Map")
                # Ensure we pass the LATEST cost surface (from Balanced profile usuallly)
                # or regenerate a generic one for visualization background
                display_surf = tp.generate_cost_surface('balanced')
                m = IPBVisualizer.create_interactive_map(
                    st.session_state['center_point'],
                    tp.elevation,
                    st.session_state['features'],
                    paths_results,
                    display_surf,
                    tp.transform
                )
                st_folium(m, height=500, width="100%")
                
            with res_col2:
                st.subheader("Analysis Metrics")
                for name, res in paths_results.items():
                    st.markdown(f"**{name} Route**")
                    st.write(f"- Distance: `{res['dist_km']:.2f} km`")
                    st.write(f"- Est. Time: `{res['time_min']:.0f} min`")
                    st.divider()
            
            # 3D View
            st.subheader("3D Terrain Profile")
            fig_3d = IPBVisualizer.show_3d_view(tp.elevation, paths_results)
            st.plotly_chart(fig_3d, use_container_width=True)

# --- TAB 2: SOIL INTELLIGENCE ---
with tab2:
    st.header("Real-time Soil & Mobility Intelligence")
    st.write("Click anywhere on the map to fetch live soil data from NRSC-ISRO Bhuvan.")
    
    col_map, col_info = st.columns([1.5, 1])
    
    with col_map:
        m_soil = folium.Map(location=[target_lat, target_lon], zoom_start=12)
        folium.TileLayer('OpenStreetMap').add_to(m_soil)
        folium.TileLayer(
            tiles='https://server.arcgisonline.com/ArcGIS/rest/services/World_Imagery/MapServer/tile/{z}/{y}/{x}',
            attr='Esri',
            name='Satellite'
        ).add_to(m_soil)
        
        # Capture click
        map_data = st_folium(m_soil, height=600, width="100%")
    
    with col_info:
        if map_data and map_data.get("last_clicked"):
            coords = map_data["last_clicked"]
            lat, lon = coords["lat"], coords["lng"]
            
            st.markdown(f"### 📍 Analyzed Location\n`{lat:.5f}, {lon:.5f}`")
            
            with st.spinner("Fetching Soil Intelligence..."):
                soil_res = fetch_soil_data(lat, lon)
                
            if soil_res["success"]:
                si = soil_res["soil_info"]
                st.markdown(f"""
                <div style="padding:15px; border-radius:10px; border:2px solid {si.get('border_color', '#grey')}; background-color: rgba(50,50,50,0.5);">
                    <h2 style="margin:0;">{si['icon']} {si['name']}</h2>
                    <hr>
                    <p><b>Composition:</b> {si['composition']}</p>
                    <p><b>Trafficability:</b> {si['trafficability']}</p>
                </div>
                """, unsafe_allow_html=True)
                
                # Fetch Terrain Context
                with st.spinner("Fetching Context..."):
                    terrain_context = fetch_terrain_features_osm(lat, lon)
                
                st.subheader("Terrain Context")
                if terrain_context:
                    for feat in terrain_context:
                        st.markdown(f"- {feat}")
                else:
                    st.info("No immediate terrain features detected.")
                    
            else:
                st.error(f"Failed to fetch data: {soil_res.get('error')}")
        else:
            st.info("Waiting for map click...")

