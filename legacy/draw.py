import matplotlib.pyplot as plt
import numpy as np

def generate_metrics_comparison():
    # --- DATOS DE LAS MÉTRICAS ---
    labels = ['IoU', 'F1-Score', 'Precision', 'Recall']
    phase1_scores = [0.2139, 0.3259, 0.4233, 0.2982]
    phase2_scores = [0.2307, 0.3429, 0.4195, 0.3200]
    improvements = ['+ 7.8%', '+ 5.2%', 'Stable', '+ 7.3%']

    x = np.arange(len(labels))  # Localización de las etiquetas
    width = 0.35  # Ancho de las barras

    # --- CREAR LA GRÁFICA ---
    fig, ax = plt.subplots(figsize=(10, 6))
    
    # Dibujar las barras
    rects1 = ax.bar(x - width/2, phase1_scores, width, label='Phase 1 (Frozen Backbone)', color='#95a5a6', edgecolor='black')
    rects2 = ax.bar(x + width/2, phase2_scores, width, label='Phase 2 (Fine-Tuning)', color='#2980b9', edgecolor='black')

    # --- FORMATO Y TEXTOS ---
    ax.set_ylabel('Metric Score', fontsize=12, fontweight='bold')
    ax.set_title('Test Set Performance: Phase 1 vs Phase 2', fontsize=14, fontweight='bold', pad=20)
    ax.set_xticks(x)
    ax.set_xticklabels(labels, fontsize=12, fontweight='bold')
    ax.set_ylim(0, 0.55) # Límite Y ampliado para dejar espacio a los textos
    ax.legend(loc='upper right', fontsize=11)

    # Añadir los números exactos encima de cada barra
    def autolabel(rects):
        for rect in rects:
            height = rect.get_height()
            ax.annotate(f'{height:.4f}',
                        xy=(rect.get_x() + rect.get_width() / 2, height),
                        xytext=(0, 3),  # 3 puntos de offset vertical
                        textcoords="offset points",
                        ha='center', va='bottom', fontsize=10)

    autolabel(rects1)
    autolabel(rects2)

    # Añadir las "Etiquetas de Mejora" (Porcentajes)
    for i in range(len(labels)):
        is_positive = '+' in improvements[i]
        color = '#27ae60' if is_positive else '#7f8c8d'
        weight = 'bold' if is_positive else 'normal'
        
        # Calcular altura máxima entre las dos barras para colocar el cartel encima
        max_height = max(phase1_scores[i], phase2_scores[i])
        
        ax.annotate(improvements[i],
                    xy=(x[i], max_height + 0.04),
                    ha='center', va='bottom', fontsize=11, color=color, fontweight=weight,
                    bbox=dict(boxstyle="round,pad=0.3", fc="white", ec=color, alpha=0.9))

    # Limpiar bordes y añadir rejilla
    ax.spines['top'].set_visible(False)
    ax.spines['right'].set_visible(False)
    ax.grid(axis='y', linestyle='--', alpha=0.5)

    # Guardar en Alta Resolución
    plt.tight_layout()
    plt.savefig('metrics_comparison_phase1_vs_phase2.png', dpi=300, bbox_inches='tight', facecolor='white')
    print("✅ ¡Imagen guardada como 'metrics_comparison_phase1_vs_phase2.png'!")
    plt.show()

generate_metrics_comparison()