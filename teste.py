import torch
import torch.nn as nn
import matplotlib.pyplot as plt
import numpy as np

# --- 1. RECRIA A ESTRUTURA DA REDE (Exatamente igual ao treino) ---
z_dim = 100
n_classes = 10
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

class AprendizDCGAN(nn.Module):
    def __init__(self):
        super().__init__()
        self.label_emb = nn.Embedding(n_classes, n_classes)
        self.l1 = nn.Sequential(
            nn.Linear(z_dim + n_classes, 256 * 7 * 7),
            nn.BatchNorm1d(256 * 7 * 7),
            nn.LeakyReLU(0.2)
        )
        self.conv_blocks = nn.Sequential(
            nn.ConvTranspose2d(256, 128, 4, 2, 1),
            nn.BatchNorm2d(128),
            nn.LeakyReLU(0.2),
            nn.ConvTranspose2d(128, 64, 4, 2, 1),
            nn.BatchNorm2d(64),
            nn.LeakyReLU(0.2),
            nn.Conv2d(64, 1, 3, 1, 1),
            nn.Tanh()
        )

    def forward(self, z, labels):
        c = self.label_emb(labels)
        x = torch.cat([z, c], 1)
        x = self.l1(x).view(-1, 256, 7, 7)
        return self.conv_blocks(x)

# --- 2. CARREGA O MODELO SALVO ---
model = AprendizDCGAN().to(device)

# Certifique-se que o caminho do arquivo está correto
caminho_arquivo = "modelos_salvos/aprendiz_treinado.pth"

try:
    model.load_state_dict(torch.load(caminho_arquivo, map_location=device))
    print("Modelo carregado com sucesso!")
except FileNotFoundError:
    print(f"ERRO: Não encontrei o arquivo em '{caminho_arquivo}'. Verifique o nome.")
    exit()

model.eval()

# --- 3. FERRAMENTA DE INTERPOLAÇÃO (MORPHING) ---
# Vamos ver como o modelo desenha variações do MESMO número
def visualizar_variacoes(numero_escolhido):
    print(f"Gerando variações do número {numero_escolhido}...")
    
    # Criamos 2 ruídos diferentes (Estilo A e Estilo B)
    ruido_a = torch.randn(1, z_dim).to(device)
    ruido_b = torch.randn(1, z_dim).to(device)
    
    label = torch.tensor([numero_escolhido]).to(device)
    
    # Vamos criar 10 passos entre o Estilo A e o Estilo B
    steps = 10
    fig, axes = plt.subplots(1, steps, figsize=(15, 2))
    
    with torch.no_grad():
        for i in range(steps):
            alpha = i / (steps - 1) # Vai de 0.0 até 1.0
            
            # Matemática vetorial: Mistura os dois ruídos
            ruido_interpolado = (1 - alpha) * ruido_a + alpha * ruido_b
            
            img = model(ruido_interpolado, label).cpu().squeeze()
            
            axes[i].imshow(img, cmap='gray')
            axes[i].axis('off')
            
    plt.suptitle(f"Morphing: Variações de estilo do número {numero_escolhido}")
    plt.show()

# --- EXECUÇÃO ---
# Escolha um número para ver ele mudando de forma
visualizar_variacoes(6) # Tente mudar para 3, 5, 9...