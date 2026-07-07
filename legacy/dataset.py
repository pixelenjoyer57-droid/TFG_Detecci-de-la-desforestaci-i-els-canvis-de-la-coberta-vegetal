import os
import numpy as np
import rasterio
import torch
from torch.utils.data import Dataset, DataLoader
from sklearn.model_selection import train_test_split
import matplotlib.pyplot as plt

class AmazonDeforestationDataset(Dataset):
    def __init__(self, file_list, augment=False, target_size=256):
        self.file_list = file_list
        self.augment = augment
        self.target_size = target_size

    def __len__(self):
        return len(self.file_list)

    def _crop_or_pad(self, img, mask):
            """Asegura que AMBOS tensores midan independientemente target_size x target_size"""
            
            # 1. ESTANDARIZAR LA IMAGEN (img)
            c, h_i, w_i = img.shape
            crop_hi = min(h_i, self.target_size)
            crop_wi = min(w_i, self.target_size)
            img = img[:, :crop_hi, :crop_wi] # Recortar
            
            if crop_hi < self.target_size or crop_wi < self.target_size:
                pad_hi = self.target_size - crop_hi
                pad_wi = self.target_size - crop_wi
                img = np.pad(img, ((0, 0), (0, pad_hi), (0, pad_wi)), mode='constant', constant_values=0)

            # 2. ESTANDARIZAR LA MÁSCARA (mask) INDEPENDIENTEMENTE
            h_m, w_m = mask.shape
            crop_hm = min(h_m, self.target_size)
            crop_wm = min(w_m, self.target_size)
            mask = mask[:crop_hm, :crop_wm] # Recortar
            
            if crop_hm < self.target_size or crop_wm < self.target_size:
                pad_hm = self.target_size - crop_hm
                pad_wm = self.target_size - crop_wm
                mask = np.pad(mask, ((0, pad_hm), (0, pad_wm)), mode='constant', constant_values=0)
                
            return img, mask

    def __getitem__(self, idx):
        img_name, base_dir = self.file_list[idx]
        
        img_path = os.path.join(base_dir, 'images', img_name)
        mask_path = os.path.join(base_dir, 'masks', img_name)

        # 1. Cargar tensores
        with rasterio.open(img_path) as src:
            img = src.read().astype(np.float32)
            
        with rasterio.open(mask_path) as src:
            mask = src.read(1).astype(np.float32)

        # 2. ESTANDARIZAR DIMENSIONES
        img, mask = self._crop_or_pad(img, mask)

        # 3. Escala GEE y Normalización (RESTAURADA A TU VERSIÓN ORIGINAL)
        img = img * 10000.0
        img = np.clip(img / 0.25, 0, 1) 

        # 4. DATA AUGMENTATION
        if self.augment:
            if np.random.rand() > 0.5:
                img = np.flip(img, axis=2).copy()
                mask = np.flip(mask, axis=1).copy()
            if np.random.rand() > 0.5:
                img = np.flip(img, axis=1).copy()
                mask = np.flip(mask, axis=0).copy()
            k = np.random.randint(0, 4)
            img = np.rot90(img, k, axes=(1, 2)).copy()
            mask = np.rot90(mask, k, axes=(0, 1)).copy()

        # Convertir a Tensores de PyTorch
        img_tensor = torch.from_numpy(img)
        mask_tensor = torch.from_numpy(mask).unsqueeze(0)

        return img_tensor, mask_tensor

# =====================================================================
# FUNCIÓN PARA CREAR DATALOADERS ESTRATIFICADOS
# =====================================================================
def create_stratified_dataloaders(base_dir, batch_size=4):
    high_dir = os.path.join(base_dir, 'dataset_high_deforestation')
    low_dir = os.path.join(base_dir, 'dataset_low_deforestation')
    extra_dir = os.path.join(base_dir, 'dataset_extra_random') # NUEVA CARPETA
    
    # Comprobar carpetas
    for d in [high_dir, low_dir, extra_dir]:
        if not os.path.exists(d): print(f"Aviso: No se encontró la carpeta {d}")

    # Cargar listas de archivos
    high_images = [(f, high_dir) for f in os.listdir(os.path.join(high_dir, 'images')) if f.endswith('.tif')] if os.path.exists(high_dir) else []
    low_images = [(f, low_dir) for f in os.listdir(os.path.join(low_dir, 'images')) if f.endswith('.tif')] if os.path.exists(low_dir) else []
    extra_images = [(f, extra_dir) for f in os.listdir(os.path.join(extra_dir, 'images')) if f.endswith('.tif')] if os.path.exists(extra_dir) else []
    
    # Función auxiliar para hacer el split seguro
    def split_data(data_list):
        if len(data_list) == 0: return [], [], []
        train, temp = train_test_split(data_list, test_size=0.2, random_state=42)
        val, test = train_test_split(temp, test_size=0.5, random_state=42)
        return train, val, test

    # Hacer Splits
    high_train, high_val, high_test = split_data(high_images)
    low_train, low_val, low_test = split_data(low_images)
    extra_train, extra_val, extra_test = split_data(extra_images) # SPLIT DE LOS NUEVOS DATOS

    # Unir todo
    train_files = high_train + low_train + extra_train
    val_files = high_val + low_val + extra_val
    test_files = high_test + low_test + extra_test

    print("--- Resumen de Partición (1300 imágenes) ---")
    print(f"Train: {len(train_files)} | Val: {len(val_files)} | Test: {len(test_files)}\n")

    # Crear Datasets y Loaders
    train_dataset = AmazonDeforestationDataset(train_files, augment=True)
    val_dataset = AmazonDeforestationDataset(val_files, augment=False)
    test_dataset = AmazonDeforestationDataset(test_files, augment=False)
    
    train_loader = DataLoader(train_dataset, batch_size=batch_size, shuffle=True)
    val_loader = DataLoader(val_dataset, batch_size=batch_size, shuffle=False)
    test_loader = DataLoader(test_dataset, batch_size=batch_size, shuffle=False)
    
    return train_loader, val_loader, test_loader

# =====================================================================
# BLOQUE DE EJECUCIÓN / PRUEBA
# =====================================================================
if __name__ == "__main__":
    directorio_raiz = os.getcwd() 
    
    # Llamamos a la función
    train_loader, val_loader, test_loader = create_stratified_dataloaders(directorio_raiz, batch_size=4)
    
    if train_loader:
        # Extraer un lote (batch) de prueba
        images, masks = next(iter(train_loader))
        print(f"Forma del tensor de entrada: {images.shape}")
        print(f"Forma del tensor de máscara: {masks.shape}")
        
        # Visualizar la primera imagen del Batch
        plt.figure(figsize=(10, 5))
        plt.subplot(1, 2, 1)
        plt.title("Input U-Net (RGB)")
        
        # Transponer de (Canales, H, W) a (H, W, Canales) para matplotlib
        rgb_display = images[0, :3, :, :].numpy().transpose(1, 2, 0)
        # Ajuste simple de gamma para que no se vea tan oscuro
        plt.imshow(np.power(rgb_display, 1/1.4)) 
        
        plt.subplot(1, 2, 2)
        plt.title("Ground Truth (Máscara)")
        plt.imshow(masks[0, 0, :, :].numpy(), cmap='Reds')
        
        plt.show()