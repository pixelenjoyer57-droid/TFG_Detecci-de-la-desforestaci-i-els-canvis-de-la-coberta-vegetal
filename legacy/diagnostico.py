import rasterio
import numpy as np
import os

def diagnosticar_tif(filepath):
    if not os.path.exists(filepath):
        print(f"❌ El archivo no existe: {filepath}")
        return

    print(f"\n--- 🩺 RADIOGRAFÍA DE: {os.path.basename(filepath)} ---")
    try:
        with rasterio.open(filepath) as src:
            data = src.read() # Leer todas las bandas
            
            print(f"Dimensiones del tensor: {data.shape} (Bandas, Alto, Ancho)")
            print(f"Tipo de dato interno:   {data.dtype}")
            
            # Máscara para ignorar el vacío espacial y ver solo la selva
            selva = data[data > 0]
            
            if len(selva) == 0:
                print("⚠️ ALERTA ROJA: La imagen está COMPLETAMENTE VACÍA (puros ceros o NoData).")
                print("   Esto significa que Google Earth Engine exportó un cuadro negro espacial.")
                return
                
            print(f"Píxeles con datos:      {len(selva)} píxeles reales")
            print(f"Reflectancia MÁXIMA:    {np.nanmax(selva)}")
            print(f"Reflectancia MÍNIMA:    {np.nanmin(selva)}")
            print(f"Reflectancia MEDIA:     {np.nanmean(selva)}")
            
            # Ver los valores crudos del centro de la imagen (banda 1)
            centro_y, centro_x = data.shape[1]//2, data.shape[2]//2
            print(f"Valor en el Píxel Central (Banda 1): {data[0, centro_y, centro_x]}")
            
    except Exception as e:
        print(f"❌ Error al leer el archivo: {e}")

if __name__ == "__main__":
    base_dir = os.path.join(os.getcwd(), 'dataset')
    
    # Vamos a escanear el mes de Agosto (08) de tu muestra 1
    archivos_a_escanear = [
        os.path.join(base_dir, 'raw_sentinel', 's2_raw_1_2023_08.tif'),
        os.path.join(base_dir, 'raw_landsat', 'l8_raw_1_2023_08.tif'),
        os.path.join(base_dir, 'hls_fused', 'hls_fused_1_2023_08.tif')
    ]
    
    for archivo in archivos_a_escanear:
        diagnosticar_tif(archivo)