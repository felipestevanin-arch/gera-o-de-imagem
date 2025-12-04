import torch
import torch.nn as nn
import torch.optim as optim
from torchvision import datasets, transforms
from torch.utils.data import DataLoader, Subset
import matplotlib.pyplot as plt
import numpy as np
from collections import Counter

# --- CONFIGURAÇÕES GERAIS ---
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
lr = 0.0002
batch_size = 64
epochs = 100  # Quantidade de treinos
z_dim = 100  # Tamanho do vetor de ruído
n_classes = 10
img_dim = 28 * 28

print(f"Executando em: {device}")

# ==============================================================================
# 1. CARREGAMENTO E BALANCEAMENTO DE DADOS
# ==============================================================================
print("\n--- 1. Preparando Dataset ---")

transform = transforms.Compose([
    transforms.ToTensor(),
    transforms.Normalize((0.5,), (0.5,))
])

dataset_full = datasets.MNIST(root=".", train=True, download=True, transform=transform)

# Analisar distribuição original
targets = dataset_full.targets.numpy()
contagem_original = Counter(targets)
classes = range(10)
valores_orig = [contagem_original[i] for i in classes]

# Descobrir a menor classe para nivelar por baixo (Undersampling)
min_amostras = min(contagem_original.values())
print(f"Menor classe possui {min_amostras} imagens. Nivelando todas para este valor...")

# Criar lista de índices balanceados
indices_balanceados = []
for i in range(10):
    indices_classe = np.where(targets == i)[0]
    indices_balanceados.extend(indices_classe[:min_amostras])

# Criar o dataset final balanceado
dataset_balanceado = Subset(dataset_full, indices_balanceados)

# Verificar nova distribuição
targets_balanceados = targets[indices_balanceados]
contagem_balanceada = Counter(targets_balanceados)
valores_bal = [contagem_balanceada[i] for i in classes]

# --- PLOTAR GRÁFICOS DE BALANCEAMENTO ---
fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(14, 5))

# Gráfico 1: Original
ax1.bar(classes, valores_orig, color='salmon')
ax1.set_title('Distribuição Original (Desbalanceada)')
ax1.set_xticks(classes)
ax1.set_ylim(0, 7000)
for i, v in enumerate(valores_orig):
    ax1.text(i, v + 50, str(v), ha='center', fontsize=9)

# Gráfico 2: Balanceado
ax2.bar(classes, valores_bal, color='skyblue')
ax2.set_title(f'Distribuição Final (Balanceada em {min_amostras})')
ax2.set_xticks(classes)
ax2.set_ylim(0, 7000)
for i, v in enumerate(valores_bal):
    ax2.text(i, v + 50, str(v), ha='center', fontsize=9)

plt.suptitle("Balanceamento do Dataset MNIST")
plt.show()

# Criar o DataLoader com os dados balanceados
dataloader = DataLoader(dataset_balanceado, batch_size=batch_size, shuffle=True)

# ==============================================================================
# 2. DEFINIÇÃO DAS REDES (cGAN)
# ==============================================================================

# O APRENDIZ (Gerador)
class Aprendiz(nn.Module):
    def __init__(self):
        super().__init__()
        self.label_emb = nn.Embedding(n_classes, n_classes)

        self.model = nn.Sequential(
            nn.Linear(z_dim + n_classes, 256),
            nn.LeakyReLU(0.2),
            nn.Linear(256, 512),
            nn.LeakyReLU(0.2),
            nn.Linear(512, 1024),
            nn.LeakyReLU(0.2),
            nn.Linear(1024, img_dim),
            nn.Tanh() # Saída entre -1 e 1
        )

    def forward(self, z, labels):
        c = self.label_emb(labels)
        x = torch.cat([z, c], 1)
        return self.model(x).view(-1, 1, 28, 28)

# O TREINADOR (Discriminador)
class Treinador(nn.Module):
    def __init__(self):
        super().__init__()
        self.label_emb = nn.Embedding(n_classes, n_classes)

        self.model = nn.Sequential(
            nn.Linear(img_dim + n_classes, 512),
            nn.LeakyReLU(0.2),
            nn.Linear(512, 512),
            nn.Dropout(0.3),
            nn.LeakyReLU(0.2),
            nn.Linear(512, 1),
            nn.Sigmoid() # Saída probabilidade 0 a 1
        )

    def forward(self, img, labels):
        img_flat = img.view(-1, img_dim)
        c = self.label_emb(labels)
        x = torch.cat([img_flat, c], 1)
        return self.model(x)

# Inicializar Modelos
aprendiz = Aprendiz().to(device)
treinador = Treinador().to(device)

opt_aprendiz = optim.Adam(aprendiz.parameters(), lr=lr)
opt_treinador = optim.Adam(treinador.parameters(), lr=lr)
criterion = nn.BCELoss()

# ==============================================================================
# 3. LOOP DE TREINAMENTO
# ==============================================================================
# --- AJUSTES PARA CORRIGIR O ERRO ---
# 1. Diminuímos a velocidade de aprendizado do Treinador (para ele não aprender tão rápido)
lr_aprendiz = 0.0002
lr_treinador = 0.00005 # Bem mais lento que o aprendiz

opt_aprendiz = optim.Adam(aprendiz.parameters(), lr=lr_aprendiz)
opt_treinador = optim.Adam(treinador.parameters(), lr=lr_treinador)
criterion = nn.BCELoss()

print("\n--- 2. Iniciando Treinamento (Com Label Smoothing) ---")

for epoch in range(epochs):
    for batch_idx, (real_imgs, labels) in enumerate(dataloader):
        real_imgs = real_imgs.to(device)
        labels = labels.to(device)
        curr_batch_size = real_imgs.size(0)

        # ==================================================================
        # TRUQUE: LABEL SMOOTHING (O Segredo para não dar erro 0.0000)
        # ==================================================================
        # Em vez de 1.0 (certeza absoluta), usamos algo entre 0.9 e 1.0
        real_target = (torch.rand(curr_batch_size, 1) * 0.1 + 0.9).to(device)

        # Em vez de 0.0 (falso absoluto), usamos algo entre 0.0 e 0.1
        fake_target = (torch.rand(curr_batch_size, 1) * 0.1).to(device)
        # ==================================================================

        # ---------------------
        # A. Treinar o TREINADOR
        # ---------------------
        opt_treinador.zero_grad()

        # 1. Imagens REAIS
        output_real = treinador(real_imgs, labels)
        loss_real = criterion(output_real, real_target) # Compara com 0.9~1.0

        # 2. Imagens FALSAS
        ruido = torch.randn(curr_batch_size, z_dim).to(device)
        gen_labels = torch.randint(0, 10, (curr_batch_size,)).to(device)
        imgs_falsas = aprendiz(ruido, gen_labels)

        output_falso = treinador(imgs_falsas.detach(), gen_labels)
        loss_falso = criterion(output_falso, fake_target) # Compara com 0.0~0.1

        loss_treinador = loss_real + loss_falso
        loss_treinador.backward()
        opt_treinador.step()

        # ---------------------
        # B. Treinar o APRENDIZ
        # ---------------------
        opt_aprendiz.zero_grad()

        # O aprendiz quer enganar o treinador (fazer ele achar que é 1.0 real)
        # Aqui para o aprendiz, usamos target 1.0 cravado para forçar ele a ser bom
        target_para_aprendiz = torch.ones(curr_batch_size, 1).to(device)

        output = treinador(imgs_falsas, gen_labels)
        loss_aprendiz = criterion(output, target_para_aprendiz)

        loss_aprendiz.backward()
        opt_aprendiz.step()

    # Log ajustado para monitorar melhor
    if epoch % 1 == 0:
        print(f"Época [{epoch+1}/{epochs}] | Loss D: {loss_treinador.item():.4f} | Loss G: {loss_aprendiz.item():.4f}")

        # Se Loss D for muito baixo (< 0.05), o treino pode estar colapsando novamente
        if loss_treinador.item() < 0.01:
            print(" -> Aviso: O Treinador está forte demais.")
# ==============================================================================
# 4. VISUALIZAÇÃO FINAL
# ==============================================================================
print("\n--- 3. Gerando Resultado Final (0 a 9) ---")
aprendiz.eval()

with torch.no_grad():
    # Criar um pedido específico: Gere um de cada (0 a 9)
    labels_pedidos = torch.arange(0, 10).long().to(device)
    ruido = torch.randn(10, z_dim).to(device)

    imgs_geradas = aprendiz(ruido, labels_pedidos).cpu()

# Plotar
fig, axes = plt.subplots(1, 10, figsize=(15, 3))
for i, ax in enumerate(axes):
    ax.imshow(imgs_geradas[i].squeeze(), cmap='gray')
    ax.set_title(f"{i}")
    ax.axis('off')

plt.suptitle("Imagens Geradas pelo Aprendiz após Treino")
plt.show()