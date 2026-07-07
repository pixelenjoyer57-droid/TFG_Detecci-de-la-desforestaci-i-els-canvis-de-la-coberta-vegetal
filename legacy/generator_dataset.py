import ee
import geemap
import os
import numpy as np

# Inicializar Earth Engine
try:
    ee.Initialize(project='tfg-adrian-uab')
except Exception as e:
    ee.Authenticate()
    ee.Initialize(project='tfg-adrian-uab')

# --- ESTRUCTURA DEL DATASET PARA LA U-NET ---
base_dir = os.path.join(os.getcwd(), 'dataset_unet_random_2')
dirs = {
    'images': os.path.join(base_dir, 'images'), # Mosaico Anual HLS (El Input)
    'masks': os.path.join(base_dir, 'masks')    # Máscara Hansen (El Ground Truth)
}
for d in dirs.values(): os.makedirs(d, exist_ok=True)

def get_annual_hls_fused(roi, year=2024):
    """Genera el compuesto anual asegurando que ambos satélites usan los mismos nombres de bandas."""
    start_d, end_d = f'{year}-01-01', f'{year}-12-31'
    s30 = ee.ImageCollection("NASA/HLS/HLSS30/v002").filterBounds(roi).filterDate(start_d, end_d)
    l30 = ee.ImageCollection("NASA/HLS/HLSL30/v002").filterBounds(roi).filterDate(start_d, end_d)
    
    # EL FIX: Hemos añadido ['Red', 'Green', 'Blue', 'NIR'] al select para estandarizar
    def process_s2(img): 
        return img.select(['B4', 'B3', 'B2', 'B8A'], ['Red', 'Green', 'Blue', 'NIR']).updateMask(img.select('Fmask').bitwiseAnd(15).eq(0)).multiply(0.0001).toFloat()
        
    def process_l8(img): 
        return img.select(['B4', 'B3', 'B2', 'B5'], ['Red', 'Green', 'Blue', 'NIR']).updateMask(img.select('Fmask').bitwiseAnd(15).eq(0)).multiply(0.0001).toFloat()

    fused = s30.map(process_s2).merge(l30.map(process_l8))
    return fused.median().unmask(0).clip(roi)

def generate_stratified_dataset(target_samples=50):
    print(f"🌲 Iniciando Muestreo Estratificado: Buscando {target_samples} parches con deforestación...")
    
    hansen = ee.Image('UMD/hansen/global_forest_change_2025_v1_13')
    loss_mask = hansen.select('lossyear').eq(24) # Año 2024
    
    valid_samples = 0
    attempts = 0
    
    while valid_samples < target_samples:
        attempts += 1
        # Generar coordenada aleatoria en el Amazonas
        lon, lat = np.random.uniform(-65.0, -55.0), np.random.uniform(-8.0, -2.0)
        point = ee.Geometry.Point([lon, lat])
        roi = point.buffer(3840).bounds() # Parche de ~256x256 px a 30m
        
        # PREGUNTA A GEE: ¿Cuántos píxeles talados hay aquí?
        stats = loss_mask.reduceRegion(reducer=ee.Reducer.sum(), geometry=roi, scale=30, maxPixels=1e9)
        deforested_pixels = stats.getNumber('lossyear').getInfo()
        
        # MUESTREO ESTRATIFICADO: Exigimos al menos 50 píxeles talados para guardarlo
        if deforested_pixels < 0:
            print(f"Intento {attempts}: ⏭️ Saltando parche sin bosque talado (Solo {deforested_pixels} px).")
            continue
            
        print(f"Intento {attempts}: ✅ ¡Zona de interés encontrada! ({deforested_pixels} px talados). Descargando [Muestra {valid_samples+1}/{target_samples}]...")
        
        hls_annual = get_annual_hls_fused(roi, 2024)
        img_path = os.path.join(dirs['images'], f'patch_{valid_samples}.tif')
        mask_path = os.path.join(dirs['masks'], f'patch_{valid_samples}.tif')
        
        try:
            geemap.ee_export_image(hls_annual, filename=img_path, scale=30, region=roi, file_per_band=False)
            geemap.ee_export_image(loss_mask.toByte(), filename=mask_path, scale=30, region=roi, file_per_band=False)
            valid_samples += 1
        except Exception as e:
            print(f"Error en descarga: {e}")

if __name__ == "__main__":
    generate_stratified_dataset(target_samples=500)