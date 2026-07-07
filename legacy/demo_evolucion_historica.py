import ee
import geemap
import os
import numpy as np
import rasterio
import matplotlib.pyplot as plt

# 1. Inicializar Earth Engine
try:
    ee.Initialize(project='tfg-adrian-uab')
except Exception as e:
    ee.Authenticate()
    ee.Initialize(project='tfg-adrian-uab')

# 2. Configurar Carpetas
demo_dir = os.path.join(os.getcwd(), 'dataset_demo_historica')
os.makedirs(demo_dir, exist_ok=True)

years = [2020, 2021, 2022, 2023]
hansen_vals = [20, 21, 22, 23] # Los valores internos de Hansen para esos años

# 3. Funciones de Extracción GEE
def get_annual_hls_fused(roi, year):
    start_d, end_d = f'{year}-01-01', f'{year}-12-31'
    s30 = ee.ImageCollection("NASA/HLS/HLSS30/v002").filterBounds(roi).filterDate(start_d, end_d)
    l30 = ee.ImageCollection("NASA/HLS/HLSL30/v002").filterBounds(roi).filterDate(start_d, end_d)
    
    def process_s2(img): 
        return img.select(['B4', 'B3', 'B2', 'B8A'], ['Red', 'Green', 'Blue', 'NIR']).updateMask(img.select('Fmask').bitwiseAnd(15).eq(0)).multiply(0.0001).toFloat()
    def process_l8(img): 
        return img.select(['B4', 'B3', 'B2', 'B5'], ['Red', 'Green', 'Blue', 'NIR']).updateMask(img.select('Fmask').bitwiseAnd(15).eq(0)).multiply(0.0001).toFloat()

    fused = s30.map(process_s2).merge(l30.map(process_l8))
    return fused.median().unmask(0).clip(roi)

# 4. Funciones de Visualización
def load_rgb(filepath):
    if not os.path.exists(filepath): return np.zeros((256, 256, 3))
    with rasterio.open(filepath) as src:
        img = src.read()[:3].astype(np.float32) # Leer RGB (Bands 1,2,3)
    
    # Estandarizar a 256x256 por si GEE exporta un píxel extra
    img = img[:, :256, :256]
    if img.shape[1] < 256 or img.shape[2] < 256:
        img = np.pad(img, ((0,0), (0, 256-img.shape[1]), (0, 256-img.shape[2])))
        
    img = img * 10000.0
    img = np.clip(img / 0.25, 0, 1)
    img = np.power(img, 1/1.4)
    return img.transpose(1, 2, 0) # Convertir a (Alto, Ancho, Canales) para Matplotlib

def generate_evolution_plot(sample_id):
    fig, axes = plt.subplots(2, 4, figsize=(20, 10))
    fig.suptitle(f'Historical Evolution of Deforestation (Sample {sample_id})', fontsize=22, fontweight='bold', y=0.98)
    
    # Cargar la máscara de Hansen global (tiene todos los años)
    hansen_path = os.path.join(demo_dir, f'hansen_all_{sample_id}.tif')
    with rasterio.open(hansen_path) as src:
        hansen_full = src.read(1)
        hansen_full = hansen_full[:256, :256]
        if hansen_full.shape[0] < 256 or hansen_full.shape[1] < 256:
            hansen_full = np.pad(hansen_full, ((0, 256-hansen_full.shape[0]), (0, 256-hansen_full.shape[1])))

    for idx, (year, h_val) in enumerate(zip(years, hansen_vals)):
        img_path = os.path.join(demo_dir, f'hls_{year}_{sample_id}.tif')
        rgb = load_rgb(img_path)
        
        # Fila 1: RGB Crudo (Evolución del paisaje)
        axes[0, idx].imshow(rgb)
        axes[0, idx].set_title(f'NASA HLS (Year {year})', fontsize=16, fontweight='bold')
        axes[0, idx].axis('off')
        
        # Fila 2: RGB + Overlay de Hansen de ESE año específico
        axes[1, idx].imshow(rgb)
        
        # Crear máscara binaria solo para las talas de este año
        mask_current_year = (hansen_full == h_val)
        
        # Crear capa roja semitransparente
        red_overlay = np.zeros((*mask_current_year.shape, 4))
        red_overlay[mask_current_year, 0] = 1.0 # Rojo al máximo
        red_overlay[mask_current_year, 3] = 0.6 # Transparencia al 60%
        
        axes[1, idx].imshow(red_overlay)
        axes[1, idx].set_title(f'Cut detected in{year} (Ground Truth)', fontsize=14, color='darkred', fontweight='bold')
        axes[1, idx].axis('off')

    plt.tight_layout()
    plt.savefig(f'demo_evolucion_{sample_id}.png', dpi=300, bbox_inches='tight')
    plt.close()
    print(f"✅ Gráfica generada: demo_evolucion_{sample_id}.png")

# 5. Motor Principal
if __name__ == "__main__":
    target_samples = 5
    valid_samples = 0
    attempts = 0
    
    hansen_loss = ee.Image('UMD/hansen/global_forest_change_2024_v1_12').select('lossyear')
    
    print(f"🌲 Buscando {target_samples} zonas con deforestación progresiva...")
    
    while valid_samples < target_samples:
        attempts += 1
        lon, lat = np.random.uniform(-65.0, -55.0), np.random.uniform(-8.0, -2.0)
        roi = ee.Geometry.Point([lon, lat]).buffer(3840).bounds()
        
        # Buscamos zonas que sumen mucha deforestación entre 2020 y 2023
        mask_20_23 = hansen_loss.gte(20).And(hansen_loss.lte(23))
        stats = mask_20_23.reduceRegion(reducer=ee.Reducer.sum(), geometry=roi, scale=30, maxPixels=1e9)
        deforested_pixels = stats.getNumber('lossyear').getInfo()
        
        if deforested_pixels < 300: # Exigimos una tala severa (minimo 300 pixeles)
            continue
            
        print(f"\n--- [Muestra {valid_samples+1}/{target_samples}] Zona encontrada! ({deforested_pixels} px talados) ---")
        
        try:
            # Descargar la máscara global de Hansen
            hansen_out = os.path.join(demo_dir, f'hansen_all_{valid_samples}.tif')
            geemap.ee_export_image(hansen_loss.toByte(), filename=hansen_out, scale=30, region=roi, file_per_band=False)
            
            # Descargar los 4 años de HLS
            for year in years:
                print(f"Descargando mosaico {year}...")
                hls_out = os.path.join(demo_dir, f'hls_{year}_{valid_samples}.tif')
                hls_img = get_annual_hls_fused(roi, year)
                geemap.ee_export_image(hls_img, filename=hls_out, scale=30, region=roi, file_per_band=False)
                
            generate_evolution_plot(valid_samples)
            valid_samples += 1
        except Exception as e:
            print(f"Error en descarga: {e}")

    print("\n🎉 ¡Proceso finalizado! Revisa las gráficas demo_evolucion_X.png en la carpeta del proyecto.")