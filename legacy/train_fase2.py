import os
import torch
import torch.optim as optim
from tqdm import tqdm
import matplotlib.pyplot as plt
import numpy as np

# Importamos tus archivos locales
from dataset import create_stratified_dataloaders
from model import AmazonTransferUNet, CombinedLoss

# ==========================================
# CONFIGURACIÓN ESPECÍFICA PARA FASE 2
# ==========================================
def setup_phase2_model(device, checkpoint_path):
    model = AmazonTransferUNet(num_classes=1).to(device)
    
    # 1. Cargar el "cerebro" de la Fase 1
    if os.path.exists(checkpoint_path):
        model.load_state_dict(torch.load(checkpoint_path))
        print(f"✅ Pesos de la Fase 1 ('{checkpoint_path}') cargados con éxito.")
    else:
        print(f"❌ ERROR: No se encontró el modelo {checkpoint_path}.")
        return None, None

    # 2. DESCONGELAR TODO EL MODELO
    print("\n[FASE 2] Iniciando Fine-Tuning completo...")
    print("Descongelando todas las capas de la ResNet34 y el Decoder para adaptación milimétrica.")
    for param in model.parameters():
        param.requires_grad = True

    # 3. Learning Rate bajísimo (1e-5) para no destruir lo aprendido en la Fase 1
    optimizer = optim.Adam(model.parameters(), lr=1e-5)
    
    return model, optimizer

# ==========================================
# EVALUACIÓN, MÉTRICAS Y VISUALIZACIÓN
# ==========================================
def evaluate_and_visualize(model, test_loader, device):
    print("\nIniciando evaluación final en el conjunto de TEST...")
    model.eval() 
    
    ious, precisions, recalls, f1s = [], [], [], []
    vis_images, vis_masks, vis_preds = None, None, None
    
    with torch.no_grad():
        for i, (images, masks) in enumerate(test_loader):
            images = images.to(device)
            masks = masks.to(device)
            
            preds = model(images)
            preds_bin = (preds > 0.5).float()
            
            TP = (preds_bin * masks).sum()
            FP = (preds_bin * (1 - masks)).sum()
            FN = ((1 - preds_bin) * masks).sum()
            eps = 1e-6 
            
            iou = TP / (TP + FP + FN + eps)
            precision = TP / (TP + FP + eps)
            recall = TP / (TP + FN + eps)
            f1 = 2 * (precision * recall) / (precision + recall + eps)
            
            ious.append(iou.item())
            precisions.append(precision.item())
            recalls.append(recall.item())
            f1s.append(f1.item())
            
            if i == 0:
                vis_images, vis_masks, vis_preds = images.cpu(), masks.cpu(), preds_bin.cpu()

    print("\n" + "="*50)
    print("🏆 RESULTADOS FINALES (FASE 2) EN TEST 🏆")
    print("="*50)
    print(f"🔹 IoU (Intersection over Union): {sum(ious)/len(ious):.4f}")
    print(f"🔹 F1-Score:                      {sum(f1s)/len(f1s):.4f}")
    print(f"🔹 Precision (Precisión):         {sum(precisions)/len(precisions):.4f}")
    print(f"🔹 Recall (Sensibilidad):         {sum(recalls)/len(recalls):.4f}")
    print("="*50)

    print("\nGenerando imagen comparativa...")
    num_vis = min(3, vis_images.shape[0]) 
    fig, axes = plt.subplots(num_vis, 3, figsize=(12, 4 * num_vis))
    if num_vis == 1: axes = [axes] 
    
    # Título principal de la figura
    fig.suptitle('Attention Res-UNet Inference (Phase 2 vs Ground Truth)', fontsize=16, fontweight='bold', y=0.98)
    
    for j in range(num_vis):
        # Procesamiento del RGB para que se vea claro (Ecualización básica)
        rgb = vis_images[j, :3].permute(1, 2, 0).numpy()
        rgb = np.clip(np.power(rgb, 1/1.5), 0, 1) # Gamma correction para brillo
        
        gt = vis_masks[j, 0].numpy()
        pred = vis_preds[j, 0].numpy()
        
        # 1. Imagen Satelital
        axes[j][0].imshow(rgb)
        if j == 0: axes[j][0].set_title("Input (HLS RGB)", fontsize=14, fontweight='bold', pad=10)
        axes[j][0].axis('off')
        
        # 2. Ground Truth (Hansen) - Fondo negro, deforestación en rojo brillante
        axes[j][1].imshow(gt, cmap='Reds', vmin=0, vmax=1)
        if j == 0: axes[j][1].set_title("Ground Truth (Hansen)", fontsize=14, fontweight='bold', pad=10)
        axes[j][1].axis('off')
        
        # 3. Predicción del Modelo
        axes[j][2].imshow(pred, cmap='Reds', vmin=0, vmax=1)
        if j == 0: axes[j][2].set_title("Prediction (Phase 2)", fontsize=14, fontweight='bold', pad=10)
        axes[j][2].axis('off')
        
        # Añadir un borde sutil alrededor de las imágenes
        for ax_col in range(3):
            rect = plt.Rectangle((0,0), 255, 255, fill=False, color='#cccccc', linewidth=1)
            axes[j][ax_col].add_patch(rect)
        
    plt.tight_layout(rect=[0, 0, 1, 0.95]) # Deja espacio para el suptitle
    plt.savefig("predicciones_Fase2_TFG_HD.png", dpi=300, bbox_inches='tight', facecolor='white')
    print("✅ ¡Imagen guardada en HD como 'predicciones_Fase2_TFG_HD.png'!")

# ==========================================
# BUCLE PRINCIPAL DE ENTRENAMIENTO (FASE 2)
# ==========================================
def train_phase2():
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    print(f"Ejecutando Fase 2 en: {device}")

    # 1. Cargar Datos
    directorio_raiz = os.getcwd() 
    train_loader, val_loader, test_loader = create_stratified_dataloaders(directorio_raiz, batch_size=8)
    
    # 2. Inicializar Modelo cargando los pesos de la Fase 1
    ruta_modelo_fase1 = 'attention_unet_amazon.pth'
    model, optimizer = setup_phase2_model(device, checkpoint_path=ruta_modelo_fase1)
    
    if model is None: return # Se detiene si no encuentra el archivo .pth
    
    criterion = CombinedLoss(weight_dice=0.5, weight_focal=0.5)
    
    # 3. Configuración del Checkpointing para la Fase 2
    num_epochs = 40
    best_val_loss = float('inf')
    
    for epoch in range(num_epochs):
        model.train()
        train_loss = 0.0
        
        loop = tqdm(train_loader, desc=f'Epoch FASE 2 [{epoch+1}/{num_epochs}]')
        for images, masks in loop:
            images, masks = images.to(device), masks.to(device)
            
            predictions = model(images)
            loss = criterion(predictions, masks)
            
            optimizer.zero_grad()
            loss.backward()
            optimizer.step()
            
            train_loss += loss.item()
            loop.set_postfix(loss=loss.item())
            
        # Validación
        model.eval()
        val_loss = 0.0
        with torch.no_grad():
            for images, masks in val_loader:
                images, masks = images.to(device), masks.to(device)
                predictions = model(images)
                val_loss += criterion(predictions, masks).item()
                
        avg_train_loss = train_loss/len(train_loader)
        avg_val_loss = val_loss/len(val_loader)
        print(f"Fin Epoch {epoch+1} | Train Loss: {avg_train_loss:.4f} | Val Loss: {avg_val_loss:.4f}")

        # Model Checkpointing de la Fase 2
        if avg_val_loss < best_val_loss:
            best_val_loss = avg_val_loss
            torch.save(model.state_dict(), 'modelo_definitivo_fase2.pth')
            print(f"🌟 ¡Mejora detectada! Modelo Fase 2 guardado (Val Loss: {best_val_loss:.4f})")

    # Al terminar, evaluamos el mejor modelo guardado
    print("\nCargando el mejor modelo de la Fase 2 para la evaluación final...")
    model.load_state_dict(torch.load('modelo_definitivo_fase2.pth'))
    evaluate_and_visualize(model, test_loader, device)

if __name__ == "__main__":
    train_phase2()