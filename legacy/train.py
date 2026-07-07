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
# APLICANDO EL EJEMPLO DEL PROFESOR (OGUZ)
# ==========================================
def setup_model_and_optimizer(device, checkpoint_path=None, fine_tuning=False):
    model = AmazonTransferUNet(num_classes=1).to(device)
    
    # 1. Si tenemos pesos preentrenados, los cargamos
    if checkpoint_path and os.path.exists(checkpoint_path):
        model.load_state_dict(torch.load(checkpoint_path))
        print("Pesos preentrenados cargados con éxito.")

        # 2. La lógica de 'freeze_model' de tu profesor para Feature Extraction
        if not fine_tuning:
                print("\n[FASE 1] Congelando el Encoder ResNet34 (Transfer Learning)...")
                # Congelamos las capas de la ResNet
                for param in model.encoder0.parameters(): param.requires_grad = False
                for param in model.encoder1.parameters(): param.requires_grad = False
                for param in model.encoder2.parameters(): param.requires_grad = False
                for param in model.encoder3.parameters(): param.requires_grad = False
                for param in model.encoder4.parameters(): param.requires_grad = False
                
                # Descongelamos la nueva capa de 4 canales
                for param in model.conv1.parameters(): param.requires_grad = True

    # 3. La recolección de parámetros para el Optimizador (CÓDIGO DE TU PROFESOR)
    params_to_update = []
    for name, param in model.named_parameters():
        if param.requires_grad == True:
            params_to_update.append(param)
            
    # Asignamos al optimizador SOLO los parámetros que no están congelados
    optimizer = optim.Adam(params_to_update, lr=1e-4)
    return model, optimizer


# ==========================================
# EVALUACIÓN, MÉTRICAS Y VISUALIZACIÓN
# ==========================================
def evaluate_and_visualize(model, test_loader, device):
    print("\nIniciando evaluación en el conjunto de TEST...")
    model.eval() # Modo evaluación (apaga Dropouts, etc.)
    
    ious, precisions, recalls, f1s = [], [], [], []
    
    # Variables para guardar un batch y dibujarlo luego
    vis_images, vis_masks, vis_preds = None, None, None
    
    with torch.no_grad():
        for i, (images, masks) in enumerate(test_loader):
            images = images.to(device)
            masks = masks.to(device)
            
            # 1. Obtener la predicción
            preds = model(images)
            
            # 2. Binarizar la predicción (umbral de 0.5)
            # Todo lo que tenga >50% de probabilidad de ser deforestación, se marca como 1
            preds_bin = (preds > 0.5).float()
            
            # 3. Calcular Verdaderos/Falsos Positivos/Negativos
            TP = (preds_bin * masks).sum()
            FP = (preds_bin * (1 - masks)).sum()
            FN = ((1 - preds_bin) * masks).sum()
            
            # Pequeño valor para evitar divisiones por cero
            eps = 1e-6 
            
            # 4. Calcular métricas matemáticas del TFG
            iou = TP / (TP + FP + FN + eps)
            precision = TP / (TP + FP + eps)
            recall = TP / (TP + FN + eps)
            f1 = 2 * (precision * recall) / (precision + recall + eps)
            
            ious.append(iou.item())
            precisions.append(precision.item())
            recalls.append(recall.item())
            f1s.append(f1.item())
            
            # Guardamos el primer batch para hacer la imagen de muestra
            if i == 0:
                vis_images = images.cpu()
                vis_masks = masks.cpu()
                vis_preds = preds_bin.cpu()

    # --- IMPRIMIR RESULTADOS PARA TU MEMORIA ---
    print("\n" + "="*50)
    print("🏆 RESULTADOS FINALES EN EL CONJUNTO DE TEST 🏆")
    print("="*50)
    print(f"🔹 IoU (Intersection over Union): {sum(ious)/len(ious):.4f}")
    print(f"🔹 F1-Score:                      {sum(f1s)/len(f1s):.4f}")
    print(f"🔹 Precision (Precisión):         {sum(precisions)/len(precisions):.4f}")
    print(f"🔹 Recall (Sensibilidad):         {sum(recalls)/len(recalls):.4f}")
    print("="*50)

    # --- GENERAR IMAGEN COMPARATIVA ---
    print("\nGenerando imagen comparativa...")
    # Mostraremos hasta 3 imágenes del batch
    num_vis = min(3, vis_images.shape[0]) 
    fig, axes = plt.subplots(num_vis, 3, figsize=(12, 4 * num_vis))
    
    if num_vis == 1: axes = [axes] # Ajuste por si el batch size es 1
    
    for j in range(num_vis):
        # 1. Imagen RGB Original (Corregida de color para que se vea bien)
        rgb = vis_images[j, :3].permute(1, 2, 0).numpy()
        rgb = np.clip(np.power(rgb, 1/1.4), 0, 1) 
        
        # 2. Máscaras
        gt = vis_masks[j, 0].numpy()
        pred = vis_preds[j, 0].numpy()
        
        # Plot Input
        axes[j][0].imshow(rgb)
        axes[j][0].set_title("Input HLS (RGB)")
        axes[j][0].axis('off')
        
        # Plot Ground Truth
        axes[j][1].imshow(gt, cmap='Reds')
        axes[j][1].set_title("Ground Truth (Hansen)")
        axes[j][1].axis('off')
        
        # Plot Predicción del Modelo
        axes[j][2].imshow(pred, cmap='Reds')
        axes[j][2].set_title("Predicción (Attention U-Net)")
        axes[j][2].axis('off')
        
    plt.tight_layout()
    plt.savefig("predicciones_TFG.png", dpi=300, bbox_inches='tight')
    print("✅ ¡Imagen guardada exitosamente como 'predicciones_TFG.png' en tu carpeta!")


# ==========================================
# BUCLE PRINCIPAL DE ENTRENAMIENTO
# ==========================================
def train_model():
    # Detectar Tarjeta Gráfica
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    print(f"Entrenando en: {device}")

    # 1. Cargar Datos Estratificados (Tu código de dataset.py)
    directorio_raiz = os.getcwd() 
    train_loader, val_loader, test_loader = create_stratified_dataloaders(directorio_raiz, batch_size=8)
    
    # 2. Inicializar Modelo y Optimizador
    # Como por ahora no tenemos un .pth de los autores, entrenamos todo (fine_tuning=True no congela nada)
    model, optimizer = setup_model_and_optimizer(device, fine_tuning=True)
    
    # 3. Función de Pérdida contra el Desbalance
    criterion = CombinedLoss(weight_dice=0.5, weight_focal=0.5)
    
    num_epochs = 40 # Para tu futura Fase 2
    
    # 1. Creamos una variable para recordar el mejor Val Loss (infinito al empezar)
    best_val_loss = float('inf') 
    
    # EMPIEZA EL ENTRENAMIENTO
    for epoch in range(num_epochs):
        model.train()
        train_loss = 0.0
        
        loop = tqdm(train_loader, desc=f'Epoch [{epoch+1}/{num_epochs}]')
        for images, masks in loop:
            images = images.to(device); masks = masks.to(device)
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
        
        print(f"Fin de Epoch {epoch+1} | Train Loss: {avg_train_loss:.4f} | Val Loss: {avg_val_loss:.4f}")

        # ================= NUEVO: MODEL CHECKPOINTING =================
        # Si este Val Loss es el mejor que hemos visto hasta ahora, guardamos el modelo
        if avg_val_loss < best_val_loss:
            best_val_loss = avg_val_loss
            torch.save(model.state_dict(), 'mejor_modelo_amazon.pth')
            print(f"🌟 ¡Nuevo mejor modelo guardado! (Val Loss bajó a {best_val_loss:.4f})")


    # Evaluar en el Test Set y sacar imágenes
    evaluate_and_visualize(model, test_loader, device)

if __name__ == "__main__":
    train_model()