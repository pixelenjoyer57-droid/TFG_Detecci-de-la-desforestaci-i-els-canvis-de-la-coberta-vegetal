#%%
import ee
import geemap
import os
import numpy as np
import concurrent.futures
import calendar

try:
    ee.Initialize(project='tfg-adrian-uab')
except Exception as e:
    ee.Authenticate()
    ee.Initialize(project='tfg-adrian-uab')

# --- ESTRUCTURA DE CARPETAS COMPLETA ---
base_dir = os.path.join(os.getcwd(), 'dataset')
dirs = {
    'raw_s2': os.path.join(base_dir, 'raw_sentinel'),
    'raw_l8': os.path.join(base_dir, 'raw_landsat'),
    'hls_s2': os.path.join(base_dir, 'harmonized_sentinel'), # Recuperado
    'hls_l8': os.path.join(base_dir, 'harmonized_landsat'),  # Recuperado
    'hls_fused': os.path.join(base_dir, 'hls_fused'),        # Añadido
    'hansen': os.path.join(base_dir, 'hansen')
}

for d in dirs.values():
    os.makedirs(d, exist_ok=True)

#%%
# --- 1. FUNCIONES PARA DATOS CRUDOS ---
def get_raw_s2(image):
    return image.select(['B4', 'B3', 'B2', 'B8A'], ['Red', 'Green', 'Blue', 'NIR']).multiply(0.0001).toFloat()

def get_raw_l8(image):
    return image.select(['B4', 'B3', 'B2', 'B5'], ['Red', 'Green', 'Blue', 'NIR']).multiply(0.0001).toFloat()

# --- 2. FUNCIONES PARA DATOS ARMONIZADOS (LIMPIOS) ---
def process_hlss30(image):
    qa = image.select('Fmask')
    cloud_mask = qa.bitwiseAnd(15).eq(0)
    return image.select(['B4', 'B3', 'B2', 'B8A'], ['Red', 'Green', 'Blue', 'NIR']).updateMask(cloud_mask).multiply(0.0001).toFloat()

def process_hlsl30(image):
    qa = image.select('Fmask')
    cloud_mask = qa.bitwiseAnd(15).eq(0)
    return image.select(['B4', 'B3', 'B2', 'B5'], ['Red', 'Green', 'Blue', 'NIR']).updateMask(cloud_mask).multiply(0.0001).toFloat()

# --- 3. MOTOR DE COMPOSICIÓN Y FUSIÓN ---
def get_monthly_composites(roi, start_date, end_date):
    s30_base = ee.ImageCollection("NASA/HLS/HLSS30/v002").filterBounds(roi).filterDate(start_date, end_date)
    l30_base = ee.ImageCollection("NASA/HLS/HLSL30/v002").filterBounds(roi).filterDate(start_date, end_date)
    
    # Raw: Mediana cruda
    s2_raw = s30_base.map(get_raw_s2).median().unmask(0).clip(roi)
    l8_raw = l30_base.map(get_raw_l8).median().unmask(0).clip(roi)
    
    # Harmonized (Separados para comparar nubes)
    s2_clean_col = s30_base.map(process_hlss30)
    l8_clean_col = l30_base.map(process_hlsl30)
    
    s2_clean = s2_clean_col.median().unmask(0).clip(roi)
    l8_clean = l8_clean_col.median().unmask(0).clip(roi)
    
    # HLS Fused: Fusión de ambos para tapar huecos
    hls_fused_collection = s2_clean_col.merge(l8_clean_col)
    hls_fused = hls_fused_collection.median().unmask(0).clip(roi)
    
    return s2_raw, l8_raw, s2_clean, l8_clean, hls_fused

#%%
# --- WORKER ---
def download_sample(i, lon, lat): 
    print(f"\n[{i+1}] Descargando muestra de 1 AÑO ({lon:.4f}, {lat:.4f})...")
    point = ee.Geometry.Point([lon, lat])
    roi = point.buffer(3840).bounds() 
    
    year = 2023
    
    for month in range(1, 13): 
        last_day = calendar.monthrange(year, month)[1]
        start_d = f'{year}-{month:02d}-01'
        end_d = f'{year}-{month:02d}-{last_day}'
        m_label = f'{year}_{month:02d}'
        
        s2_r, l8_r, s2_c, l8_c, hls_f = get_monthly_composites(roi, start_d, end_d)
        
        try:
            geemap.ee_export_image(s2_r, filename=os.path.join(dirs['raw_s2'], f's2_raw_{i+1}_{m_label}.tif'), scale=30, region=roi, file_per_band=False)
            geemap.ee_export_image(l8_r, filename=os.path.join(dirs['raw_l8'], f'l8_raw_{i+1}_{m_label}.tif'), scale=30, region=roi, file_per_band=False)
            geemap.ee_export_image(s2_c, filename=os.path.join(dirs['hls_s2'], f's2_hls_{i+1}_{m_label}.tif'), scale=30, region=roi, file_per_band=False)
            geemap.ee_export_image(l8_c, filename=os.path.join(dirs['hls_l8'], f'l8_hls_{i+1}_{m_label}.tif'), scale=30, region=roi, file_per_band=False)
            geemap.ee_export_image(hls_f, filename=os.path.join(dirs['hls_fused'], f'hls_fused_{i+1}_{m_label}.tif'), scale=30, region=roi, file_per_band=False)
        except Exception as e:
            pass
    
    try:
        hansen = ee.Image('UMD/hansen/global_forest_change_2024_v1_12')
        loss_mask = hansen.select('lossyear').eq(23).toByte().clip(roi)
        geemap.ee_export_image(loss_mask, filename=os.path.join(dirs['hansen'], f'hansen_{i+1}.tif'), scale=30, region=roi, file_per_band=False)
    except:
        pass
        
    print(f"[{i+1}] ✅ Año completo descargado.")

#%%
if __name__ == "__main__":
    num_samples = 1 
    lons = np.random.uniform(-65.0, -55.0, num_samples)
    lats = np.random.uniform(-8.0, -2.0, num_samples)
    
    with concurrent.futures.ThreadPoolExecutor(max_workers=1) as executor:
        for i in range(num_samples):
            executor.submit(download_sample, i, lons[i], lats[i])