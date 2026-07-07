import rasterio
import matplotlib.pyplot as plt
import numpy as np
import os
import warnings

# Ignorar advertencias inofensivas de "Mean of empty slice" de numpy
warnings.filterwarnings(action='ignore', message='All-NaN slice encountered')

base_dir = os.path.join(os.getcwd(), 'dataset')
dirs = {
    'raw_s2': os.path.join(base_dir, 'raw_sentinel'),
    'raw_l8': os.path.join(base_dir, 'raw_landsat'),
    'hls_s2': os.path.join(base_dir, 'harmonized_sentinel'),
    'hls_l8': os.path.join(base_dir, 'harmonized_landsat'),
    'hls_combined': os.path.join(base_dir, 'hls_fused'),
    'hansen': os.path.join(base_dir, 'hansen')
}

MONTHS_NUM = [f"{i:02d}" for i in range(1, 13)]
# Añadimos la 13ª columna al final
MONTHS_NAMES = ['Ene', 'Feb', 'Mar', 'Abr', 'May', 'Jun', 'Jul', 'Ago', 'Sep', 'Oct', 'Nov', 'Dic', 'ANUAL']
def load_and_stretch(filepath):
    """Visualización Experta con Auto-Corrección de Escala GEE."""
    if not os.path.exists(filepath): return np.zeros((256, 256, 3))
    try:
        with rasterio.open(filepath) as src:
            r = src.read(1).astype(float)
            g = src.read(2).astype(float)
            b = src.read(3).astype(float)
            rgb = np.dstack((r, g, b))
            
            # 1. LA CURA AL APAGÓN: Devolver los datos a la escala real (0.0 - 1.0)
            # Como vimos en la radiografía, los datos están en 10^-5.
            rgb = rgb * 10000.0
            
            # 2. Ignorar basura espacial
            valid_mask = (rgb > 0) & ~np.isnan(rgb)
            if not np.any(valid_mask): return np.zeros((256, 256, 3))
                
            # 3. Percentiles basados solo en datos reales
            p2 = np.percentile(rgb[valid_mask], 2)
            p98 = np.percentile(rgb[valid_mask], 98)
            
            # 4. El Techo Dinámico (Ahora sí funcionará perfectamente)
            stretch_min = max(0.0, p2)
            stretch_max = np.clip(p98, 0.15, 0.4)
            
            if stretch_max <= stretch_min: stretch_max = stretch_min + 0.01
                
            # 5. Estirar colores
            rgb_stretched = (rgb - stretch_min) / (stretch_max - stretch_min)
            rgb_stretched = np.clip(rgb_stretched, 0, 1)
            
            # 6. Curva Gamma
            rgb_gamma = np.power(rgb_stretched, 1 / 1.5)
            rgb_gamma[~valid_mask] = 0.0
            
            return rgb_gamma
    except Exception as e:
        print(f"Error procesando {filepath}: {e}")
        return np.zeros((256, 256, 3))
        print(f"Error procesando {filepath}: {e}")
        return np.zeros((256, 256, 3))

def compute_annual_median(image_list):
    """Calcula la mediana anual ignorando correctamente los huecos orbitales."""
    valid_images = [img for img in image_list if img.max() > 0]
    if not valid_images: return np.zeros((256, 256, 3))
    
    stack = np.array(valid_images).astype(float)
    
    # Identificamos los huecos orbitales (negros) y los volvemos NaN para que 
    # la función de mediana los ignore y no oscurezca el resultado final.
    holes = (stack[:, :, :, 0] == 0) & (stack[:, :, :, 1] == 0) & (stack[:, :, :, 2] == 0)
    stack[holes] = np.nan
    
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", category=RuntimeWarning)
        annual = np.nanmedian(stack, axis=0)
        
    return np.nan_to_num(annual)


# --- GRÁFICA 1: Sentinel-2 (Crudo vs Armonizado) ---
def plot_13m_sentinel(sample_id):
    print("Generando panel 13 Columnas: Sentinel-2...")
    fig, axes = plt.subplots(2, 13, figsize=(26, 5))
    fig.suptitle('Evolución Sentinel-2: Datos Crudos vs. Armonizados (Fmask)', fontsize=20, fontweight='bold', y=1.05)

    raw_stack, hls_stack = [], []

    for col, (m_num, m_name) in enumerate(zip(MONTHS_NUM, MONTHS_NAMES[:-1])):
        raw_path = os.path.join(dirs['raw_s2'], f's2_raw_{sample_id}_2023_{m_num}.tif')
        hls_path = os.path.join(dirs['hls_s2'], f's2_hls_{sample_id}_2023_{m_num}.tif')
        
        img_raw = load_and_stretch(raw_path)
        img_hls = load_and_stretch(hls_path)
        
        raw_stack.append(img_raw)
        hls_stack.append(img_hls)
        
        axes[0, col].imshow(img_raw)
        axes[0, col].set_title(m_name, fontsize=14, fontweight='bold')
        axes[0, col].axis('off')
        
        axes[1, col].imshow(img_hls)
        axes[1, col].axis('off')

    # Columna 13: ANUAL
    axes[0, 12].imshow(compute_annual_median(raw_stack))
    axes[0, 12].set_title('ANUAL', fontsize=14, fontweight='bold', color='darkred')
    axes[0, 12].axis('off')
    
    axes[1, 12].imshow(compute_annual_median(hls_stack))
    axes[1, 12].axis('off')

    # Nombres de fila a prueba de fallos (usando ylabel)
    axes[0, 0].set_ylabel('Sentinel-2\nCrudo', fontsize=14, fontweight='bold', rotation=0, ha='right', va='center', labelpad=15)
    axes[1, 0].set_ylabel('Sentinel-2\nArmonizado', fontsize=14, fontweight='bold', color='darkblue', rotation=0, ha='right', va='center', labelpad=15)

    # Restaurar el eje Y para que se vean los labels pero ocultar marcas
    for i in range(2):
        axes[i, 0].spines['top'].set_visible(False)
        axes[i, 0].spines['right'].set_visible(False)
        axes[i, 0].spines['bottom'].set_visible(False)
        axes[i, 0].spines['left'].set_visible(False)
        axes[i, 0].set_xticks([])
        axes[i, 0].set_yticks([])

    plt.subplots_adjust(wspace=0.05, hspace=0.05)
    plt.savefig('13m_comparacion_sentinel.png', dpi=300, bbox_inches='tight')
    plt.close()
    print("✅ Panel guardado: '13m_comparacion_sentinel.png'")


# --- GRÁFICA 2: Landsat 8/9 (Crudo vs Armonizado) ---
def plot_13m_landsat(sample_id):
    print("Generando panel 13 Columnas: Landsat 8/9...")
    fig, axes = plt.subplots(2, 13, figsize=(26, 5))
    fig.suptitle('Evolución Landsat 8/9: Datos Crudos vs. Armonizados (Fmask)', fontsize=20, fontweight='bold', y=1.05)

    raw_stack, hls_stack = [], []

    for col, (m_num, m_name) in enumerate(zip(MONTHS_NUM, MONTHS_NAMES[:-1])):
        raw_path = os.path.join(dirs['raw_l8'], f'l8_raw_{sample_id}_2023_{m_num}.tif')
        hls_path = os.path.join(dirs['hls_l8'], f'l8_hls_{sample_id}_2023_{m_num}.tif')
        
        img_raw = load_and_stretch(raw_path)
        img_hls = load_and_stretch(hls_path)
        
        raw_stack.append(img_raw)
        hls_stack.append(img_hls)
        
        axes[0, col].imshow(img_raw)
        axes[0, col].set_title(m_name, fontsize=14, fontweight='bold')
        axes[0, col].axis('off')
        
        axes[1, col].imshow(img_hls)
        axes[1, col].axis('off')

    axes[0, 12].imshow(compute_annual_median(raw_stack))
    axes[0, 12].set_title('ANUAL', fontsize=14, fontweight='bold', color='darkred')
    axes[0, 12].axis('off')
    
    axes[1, 12].imshow(compute_annual_median(hls_stack))
    axes[1, 12].axis('off')

    axes[0, 0].set_ylabel('Landsat 8/9\nCrudo', fontsize=14, fontweight='bold', rotation=0, ha='right', va='center', labelpad=15)
    axes[1, 0].set_ylabel('Landsat 8/9\nArmonizado', fontsize=14, fontweight='bold', color='darkred', rotation=0, ha='right', va='center', labelpad=15)

    for i in range(2):
        axes[i, 0].spines['top'].set_visible(False)
        axes[i, 0].spines['right'].set_visible(False)
        axes[i, 0].spines['bottom'].set_visible(False)
        axes[i, 0].spines['left'].set_visible(False)
        axes[i, 0].set_xticks([])
        axes[i, 0].set_yticks([])

    plt.subplots_adjust(wspace=0.05, hspace=0.05)
    plt.savefig('13m_comparacion_landsat.png', dpi=300, bbox_inches='tight')
    plt.close()
    print("✅ Panel guardado: '13m_comparacion_landsat.png'")


# --- GRÁFICA 3: Sinergia HLS ---
def plot_13m_sinergia(sample_id):
    print("Generando panel 13 Columnas: Sinergia HLS...")
    fig, axes = plt.subplots(3, 13, figsize=(26, 7.5))
    fig.suptitle('Sinergia Anual HLS: Complementariedad Orbital para generar Mosaicos Continuos', fontsize=20, fontweight='bold', y=0.98)

    s2_stack, l8_stack, fused_stack = [], [], []

    for col, (m_num, m_name) in enumerate(zip(MONTHS_NUM, MONTHS_NAMES[:-1])):
        hls_s2_path = os.path.join(dirs['hls_s2'], f's2_hls_{sample_id}_2023_{m_num}.tif')
        hls_l8_path = os.path.join(dirs['hls_l8'], f'l8_hls_{sample_id}_2023_{m_num}.tif')
        hls_fused_path = os.path.join(dirs['hls_combined'], f'hls_fused_{sample_id}_2023_{m_num}.tif')
        
        img_s2 = load_and_stretch(hls_s2_path)
        img_l8 = load_and_stretch(hls_l8_path)
        img_fused = load_and_stretch(hls_fused_path)
        
        s2_stack.append(img_s2)
        l8_stack.append(img_l8)
        fused_stack.append(img_fused)
        
        axes[0, col].imshow(img_s2)
        axes[0, col].set_title(m_name, fontsize=14, fontweight='bold')
        axes[0, col].axis('off')
        
        axes[1, col].imshow(img_l8)
        axes[1, col].axis('off')
        
        axes[2, col].imshow(img_fused)
        axes[2, col].axis('off')

    # Columna 13: ANUAL
    axes[0, 12].imshow(compute_annual_median(s2_stack))
    axes[0, 12].set_title('ANUAL', fontsize=14, fontweight='bold', color='darkmagenta')
    axes[0, 12].axis('off')
    
    axes[1, 12].imshow(compute_annual_median(l8_stack))
    axes[1, 12].axis('off')
    
    axes[2, 12].imshow(compute_annual_median(fused_stack))
    axes[2, 12].axis('off')

    # Títulos de fila garantizados
    axes[0, 0].set_ylabel('Sentinel-2\n(Armonizado)', fontsize=14, fontweight='bold', color='darkblue', rotation=0, ha='right', va='center', labelpad=15)
    axes[1, 0].set_ylabel('Landsat 8/9\n(Armonizado)', fontsize=14, fontweight='bold', color='darkred', rotation=0, ha='right', va='center', labelpad=15)
    axes[2, 0].set_ylabel('NASA HLS\n(Fusión Final)', fontsize=15, fontweight='bold', color='darkgreen', rotation=0, ha='right', va='center', labelpad=15)

    for i in range(3):
        axes[i, 0].spines['top'].set_visible(False)
        axes[i, 0].spines['right'].set_visible(False)
        axes[i, 0].spines['bottom'].set_visible(False)
        axes[i, 0].spines['left'].set_visible(False)
        axes[i, 0].set_xticks([])
        axes[i, 0].set_yticks([])

    plt.subplots_adjust(wspace=0.05, hspace=0.05)
    plt.savefig('13m_sinergia_hls.png', dpi=300, bbox_inches='tight')
    plt.close()
    print("✅ Panel guardado: '13m_sinergia_hls.png'")


if __name__ == "__main__":
    sample_to_plot = 1
    
    plot_13m_sentinel(sample_to_plot)
    plot_13m_landsat(sample_to_plot)
    plot_13m_sinergia(sample_to_plot)
    
    print("\n¡Todas las gráficas de 13 columnas generadas! Revisa los colores y las etiquetas.")