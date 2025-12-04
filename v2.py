import torch
import torch.nn as nn
import torch.optim as optim
from torchvision import datasets, transforms
from torch.utils.data import DataLoader
import matplotlib.pyplot as plt
import numpy as np
import os

# --- CONFIGURAÇÕES ---
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
lr = 0.0002
batch_size = 64
epochs = 200 
z_dim = 100
n_classes = 10

print(f"Executando treinamento em: {device}")

# ==============================================================================
# 1. DATASET
# ==============================================================================
transform = transforms.Compose([
    transforms.ToTensor(),
    transforms.Normalize((0.5,), (0.5,))
])
# Usando dataset completo (o balanceamento é opcional aqui pois DCGAN lida bem, 
# mas se quiser garantir, pode usar o código de balanceamento anterior)
dataset_full = datasets.MNIST(root=".", train=True, download=True, transform=transform)
dataloader = DataLoader(dataset_full, batch_size=batch_size, shuffle=True)

# ==============================================================================
# 2. ARQUITETURA DCGAN
# ==============================================================================
def weights_init_normal(m):
    classname = m.__class__.__name__
    if classname.find("Conv") != -1:
        torch.nn.init.normal_(m.weight.data, 0.0, 0.02)
    elif classname.find("BatchNorm2d") != -1:
        torch.nn.init.normal_(m.weight.data, 1.0, 0.02)
        torch.nn.init.constant_(m.bias.data, 0.0)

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

class TreinadorDCGAN(nn.Module):
    def __init__(self):
        super().__init__()
        self.label_emb = nn.Embedding(n_classes, n_classes)
        self.conv_blocks = nn.Sequential(
            nn.Conv2d(1, 64, 4, 2, 1),
            nn.LeakyReLU(0.2),
            nn.Conv2d(64, 128, 4, 2, 1),
            nn.BatchNorm2d(128),
            nn.LeakyReLU(0.2),
        )
        self.final_layer = nn.Sequential(
            nn.Linear(128 * 7 * 7 + n_classes, 1),
            nn.Sigmoid()
        )

    def forward(self, img, labels):
        features = self.conv_blocks(img).view(img.size(0), -1)
        c = self.label_emb(labels)
        x = torch.cat([features, c], 1)
        return self.final_layer(x)

# Inicializar
aprendiz = AprendizDCGAN().to(device)
treinador = TreinadorDCGAN().to(device)
aprendiz.apply(weights_init_normal)
treinador.apply(weights_init_normal)

opt_aprendiz = optim.Adam(aprendiz.parameters(), lr=lr, betas=(0.5, 0.999))
opt_treinador = optim.Adam(treinador.parameters(), lr=lr, betas=(0.5, 0.999))
criterion = nn.BCELoss()

# ==============================================================================
# 3. TREINAMENTO
# ==============================================================================
print("\n--- Iniciando Treinamento ---")
hist_loss_d = []
hist_loss_g = []

for epoch in range(epochs):
    loss_d_epoch = 0.0
    loss_g_epoch = 0.0
    
    for i, (real_imgs, labels) in enumerate(dataloader):
        real_imgs = real_imgs.to(device)
        labels = labels.to(device)
        curr_batch_size = real_imgs.size(0)

        real_target = (torch.rand(curr_batch_size, 1) * 0.1 + 0.9).to(device)
        fake_target = (torch.rand(curr_batch_size, 1) * 0.1).to(device)

        # Treinador
        opt_treinador.zero_grad()
        output_real = treinador(real_imgs, labels)
        loss_real = criterion(output_real, real_target)

        ruido = torch.randn(curr_batch_size, z_dim).to(device)
        gen_labels = torch.randint(0, 10, (curr_batch_size,)).to(device)
        imgs_falsas = aprendiz(ruido, gen_labels)

        output_falso = treinador(imgs_falsas.detach(), gen_labels)
        loss_falso = criterion(output_falso, fake_target)
        
        loss_treinador = loss_real + loss_falso
        loss_treinador.backward()
        opt_treinador.step()

        # Aprendiz
        opt_aprendiz.zero_grad()
        target_para_aprendiz = torch.ones(curr_batch_size, 1).to(device)
        output = treinador(imgs_falsas, gen_labels)
        loss_aprendiz = criterion(output, target_para_aprendiz)
        loss_aprendiz.backward()
        opt_aprendiz.step()

        loss_d_epoch += loss_treinador.item()
        loss_g_epoch += loss_aprendiz.item()

    # Média e Histórico
    avg_loss_d = loss_d_epoch / len(dataloader)
    avg_loss_g = loss_g_epoch / len(dataloader)
    hist_loss_d.append(avg_loss_d)
    hist_loss_g.append(avg_loss_g)

    print(f"Época [{epoch+1}/{epochs}] | D Loss: {avg_loss_d:.4f} | G Loss: {avg_loss_g:.4f}")

# ==============================================================================
# 4. SALVAMENTO DO MODELO (NOVA PARTE)
# ==============================================================================
print("\n--- Salvando Modelos ---")
if not os.path.exists("modelos_salvos"):
    os.makedirs("modelos_salvos")

# Salvar Aprendiz (Gerador) - O mais importante
torch.save(aprendiz.state_dict(), "modelos_salvos/aprendiz_treinado.pth")
# Salvar Treinador (Discriminador) - Opcional, caso queira continuar treinando
torch.save(treinador.state_dict(), "modelos_salvos/treinador_treinado.pth")

print("✅ Modelos salvos com sucesso na pasta 'modelos_salvos'!")
print(f"Arquivos: aprendiz_treinado.pth e treinador_treinado.pth")

# ==============================================================================
# 5. GRÁFICO E RESULTADOS
# ==============================================================================
plt.figure(figsize=(10, 5))
plt.title("Evolução do Erro")
plt.plot(hist_loss_d, label="Treinador", color='blue')
plt.plot(hist_loss_g, label="Aprendiz", color='orange')
plt.xlabel("Épocas")
plt.ylabel("Loss")
plt.legend()
plt.show()

# Gerar imagem final
aprendiz.eval()
with torch.no_grad():
    labels_pedidos = torch.arange(0, 10).long().to(device)
    ruido = torch.randn(10, z_dim).to(device)
    imgs_geradas = aprendiz(ruido, labels_pedidos).cpu()

fig, axes = plt.subplots(1, 10, figsize=(15, 3))
for i, ax in enumerate(axes):
    ax.imshow(imgs_geradas[i].squeeze(), cmap='gray')
    ax.set_title(f"{i}")
    ax.axis('off')
plt.suptitle("Resultado Final (Modelo Salvo)")
plt.show()