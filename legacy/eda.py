import os
import numpy as np
import rasterio
import matplotlib.pyplot as plt
import seaborn as sns
import pandas as pd
from tqdm import tqdm

# Configure professional visual style
sns.set_theme(style="whitegrid")

def global_exploratory_data_analysis(dataset_dir, max_samples=300):
    print("🔍 Starting GLOBAL Exploratory Data Analysis (EDA)...")
    
    img_dir = os.path.join(dataset_dir, 'images')
    mask_dir = os.path.join(dataset_dir, 'masks')
    
    if not os.path.exists(img_dir) or len(os.listdir(img_dir)) == 0:
        print("❌ Dataset not found. Run generator_dataset.py first.")
        return

    # List files and limit if there are too many
    files = [f for f in os.listdir(img_dir) if f.endswith('.tif')][:max_samples]
    
    # Lists to accumulate a representative sample of pixels
    all_red, all_green, all_blue, all_nir, all_ndvi, all_mask = [], [], [], [], [], []

    print(f"Extracting statistics from {len(files)} patches...")
    for f in tqdm(files):
        img_path = os.path.join(img_dir, f)
        mask_path = os.path.join(mask_dir, f)
        
        with rasterio.open(img_path) as src:
            data = src.read().astype(float)
            data = data * 10000.0 # Unconditional GEE scale fix
            r, g, b, nir = data[0], data[1], data[2], data[3]
            
        with rasterio.open(mask_path) as src:
            mask = src.read(1)
            
        # THE DIMENSION FIX: Crop to the lowest common denominator
        min_h = min(r.shape[0], mask.shape[0])
        min_w = min(r.shape[1], mask.shape[1])
        
        r = r[:min_h, :min_w]
        g = g[:min_h, :min_w]
        b = b[:min_h, :min_w]
        nir = nir[:min_h, :min_w]
        mask = mask[:min_h, :min_w]
        
        # Ignore black pixels from the orbital void
        valid = (r > 0) & (g > 0)
        
        # Calculate NDVI: (NIR - Red) / (NIR + Red)
        denom = (nir + r)
        ndvi = np.zeros_like(r)
        ndvi[denom > 0] = (nir[denom > 0] - r[denom > 0]) / denom[denom > 0]
        
        # Take a random sample of 10% from each patch
        sample_mask = valid & (np.random.rand(*valid.shape) < 0.1)
        
        all_red.extend(r[sample_mask])
        all_green.extend(g[sample_mask])
        all_blue.extend(b[sample_mask])
        all_nir.extend(nir[sample_mask])
        all_ndvi.extend(ndvi[sample_mask])
        all_mask.extend(mask[sample_mask])

    # Convert to Pandas DataFrame
    df = pd.DataFrame({
        'Red': all_red, 'Green': all_green, 'Blue': all_blue, 
        'NIR': all_nir, 'NDVI': all_ndvi, 'Class': all_mask
    })
    
    # Map labels (0: Forest, 1: Deforestation)
    df['Label'] = df['Class'].map({0: 'Intact Forest', 1: 'Deforestation (Logging)'})

    print("\nGenerating individual images for the report...")

    # --- IMAGE 1: NDVI ---
    plt.figure(figsize=(10, 6))
    sns.kdeplot(data=df, x='NDVI', hue='Label', fill=True, palette={'Intact Forest': 'darkgreen', 'Deforestation (Logging)': 'darkred'})
    plt.title('Class Separability based on NDVI Index', fontsize=16, fontweight='bold')
    plt.xlim(-0.2, 1.0)
    plt.tight_layout()
    plt.savefig('eda_1_ndvi_separability.png', dpi=300)
    plt.close()
    print("✅ Saved: eda_1_ndvi_separability.png")

    # --- IMAGE 2: SPECTRAL SIGNATURE (Highlighting NIR) ---
    plt.figure(figsize=(10, 6))
    bands = ['Blue', 'Green', 'Red', 'NIR']
    mean_forest = df[df['Class'] == 0][bands].mean()
    mean_defor = df[df['Class'] == 1][bands].mean()
    
    plt.plot(bands, mean_forest, marker='o', color='darkgreen', linewidth=3, markersize=8, label='Intact Forest')
    plt.plot(bands, mean_defor, marker='s', color='darkred', linewidth=3, markersize=8, label='Deforestation (Logging)')
    
    # Visual shading to highlight the NIR band
    plt.axvspan(2.8, 3.2, color='yellow', alpha=0.2, label='Divergence Zone (NIR)')
    # Annotation arrow
    plt.annotate('Highest mathematical\ncontrast', xy=(3, (mean_forest['NIR'] + mean_defor['NIR'])/2),
                 xytext=(1.5, mean_forest['NIR']*0.8),
                 arrowprops=dict(facecolor='black', shrink=0.05, width=2, headwidth=8), 
                 fontsize=12, fontweight='bold', bbox=dict(boxstyle="round,pad=0.3", fc="white", ec="black", lw=1))

    plt.title('Mean Spectral Signature: The Importance of Near-Infrared', fontsize=16, fontweight='bold')
    plt.ylabel('Reflectance')
    plt.grid(True, linestyle='--', alpha=0.7)
    plt.legend()
    plt.tight_layout()
    plt.savefig('eda_2_spectral_signature.png', dpi=300)
    plt.close()
    print("✅ Saved: eda_2_spectral_signature.png")

    # --- IMAGE 3: BOXPLOT (Highlighting NIR) ---
    plt.figure(figsize=(12, 6))
    df_melted = pd.melt(df, id_vars=['Label'], value_vars=['Red', 'Green', 'Blue', 'NIR'], var_name='Band', value_name='Reflectance')
    sns.boxplot(x='Band', y='Reflectance', hue='Label', data=df_melted, palette={'Intact Forest': 'darkgreen', 'Deforestation (Logging)': 'darkred'}, fliersize=0.5)
    
    # Visual shading over the NIR category (index 3 on the X axis)
    plt.axvspan(2.5, 3.5, color='yellow', alpha=0.2)
    
    plt.title('Radiometric Distribution: RGB Overlap vs NIR Separation', fontsize=16, fontweight='bold')
    plt.tight_layout()
    plt.savefig('eda_3_radiometric_boxplot.png', dpi=300)
    plt.close()
    print("✅ Saved: eda_3_radiometric_boxplot.png")

    # --- IMAGE 4: CLASS IMBALANCE ---
    plt.figure(figsize=(8, 8))
    class_counts = df['Label'].value_counts()
    plt.pie(class_counts, labels=class_counts.index, autopct='%1.2f%%', startangle=90, 
            colors=['#2ecc71', '#e74c3c'], wedgeprops=dict(width=0.4, edgecolor='w'), textprops={'fontsize': 14, 'fontweight': 'bold'})
    plt.title('Global Class Imbalance', fontsize=16, fontweight='bold')
    plt.tight_layout()
    plt.savefig('eda_4_class_imbalance.png', dpi=300)
    plt.close()
    print("✅ Saved: eda_4_class_imbalance.png")

if __name__ == "__main__":
    dataset_path = os.path.join(os.getcwd(), 'dataset_unet')
    global_exploratory_data_analysis(dataset_path)