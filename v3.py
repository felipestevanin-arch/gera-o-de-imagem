import torch
import torch.nn as nn
import torch.optim as optim
from torchvision import datasets, transforms
from torch.utils.data import DataLoader
import matplotlib.pyplot as plt
import numpy as np
import os
from sklearn.metrics import confusion_matrix
import seaborn as sns

# ==============================================================================
# 0. PRÉ-REQUISITOS (Execute no Terminal do VS Code uma vez)
# ==============================================================================
# pip install torch torchvision matplotlib numpy seaborn scikit-learn

# ==============================================================================
# 1. CONFIGURAÇÕES GLOBAIS E DEFINIÇÕES DE CLASSE
# ==============================================================================
# Configurações globais
z_dim = 100 
n_classes = 10 
lr = 0.0002
batch_size = 64
epochs = 50 # Mude para 100 se desejar um treinamento mais longo

def weights_init_normal(m):
    """Inicializa os pesos das camadas de Conv e BatchNorm."""
    classname = m.__class__.__name__
    if classname.find("Conv") != -1:
        torch.nn.init.normal_(m.weight.data, 0.0, 0.02)
    elif classname.find("BatchNorm2d") != -1:
        torch.nn.init.normal_(m.weight.data, 1.0, 0.02)
        torch.nn.init.constant_(m.bias.data, 0.0)

class AprendizDCGAN(nn.Module):
    """Gerador - Cria imagens MNIST 28x28 a partir de ruído (z) e um rótulo (c)."""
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

class TreinadorACGAN(nn.Module):
    """Discriminador/Classificador Auxiliar - Decide se a imagem é Real/Falsa e classifica o rótulo."""
    def __init__(self):
        super().__init__()
        self.conv_blocks = nn.Sequential(
            nn.Conv2d(1, 64, 4, 2, 1), nn.LeakyReLU(0.2, inplace=True), nn.Dropout(0.25),
            nn.Conv2d(64, 128, 4, 2, 1), nn.BatchNorm2d(128), nn.LeakyReLU(0.2, inplace=True), nn.Dropout(0.25),
            nn.Conv2d(128, 256, 4, 2, 1), nn.BatchNorm2d(256), nn.LeakyReLU(0.2, inplace=True), nn.Dropout(0.25),
        )

        ds_size = 256 * 3 * 3
        self.adv_layer = nn.Sequential(nn.Linear(ds_size, 1), nn.Sigmoid())
        self.aux_layer = nn.Sequential(nn.Linear(ds_size, n_classes), nn.Softmax(dim=1))

    def forward(self, img):
        features = self.conv_blocks(img)
        features = features.view(features.shape[0], -1)
        validity = self.adv_layer(features)
        label_pred = self.aux_layer(features)
        return validity, label_pred

# ==============================================================================
# 2. EXECUÇÃO PRINCIPAL (TREINAMENTO E SALVAMENTO)
# ==============================================================================
if __name__ == "__main__":
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Executando AC-GAN em: {device}")

    # --- 2.1. DATASET E BALANCEAMENTO ---
    transform = transforms.Compose([
        transforms.ToTensor(),
        transforms.Normalize((0.5,), (0.5,))
    ])
    dataset_full = datasets.MNIST(root=".", train=True, download=True, transform=transform)

    # Implementação do WeightedRandomSampler para balanceamento de dados
    print("Calculando pesos para WeightedRandomSampler...")
    target_list = dataset_full.targets.tolist()
    class_counts = np.bincount(target_list)
    class_weights = 1. / class_counts
    sample_weights = class_weights[target_list]

    sampler = torch.utils.data.WeightedRandomSampler(
        weights=sample_weights,
        num_samples=len(sample_weights),
        replacement=True
    )

    # DataLoader usando o sampler para amostragem balanceada
    # num_workers=2 funciona bem no if __name__ == "__main__"
    dataloader = DataLoader(
        dataset_full, 
        batch_size=batch_size, 
        sampler=sampler, 
        num_workers=2
    )
    print(f"DataLoader configurado com amostragem balanceada. Início do Treinamento para {epochs} épocas.")

    # --- 2.2. INICIALIZAR REDES E OTIMIZADORES ---
    aprendiz = AprendizDCGAN().to(device)
    treinador = TreinadorACGAN().to(device)

    aprendiz.apply(weights_init_normal)
    treinador.apply(weights_init_normal)

    opt_aprendiz = optim.Adam(aprendiz.parameters(), lr=lr, betas=(0.5, 0.999))
    opt_treinador = optim.Adam(treinador.parameters(), lr=lr, betas=(0.5, 0.999))

    adversarial_loss = nn.BCELoss()
    auxiliary_loss = nn.CrossEntropyLoss()
    
    # Variáveis para visualização
    hist_loss_d = []
    hist_loss_g = []
    fixed_noise = torch.randn(10, z_dim).to(device)
    fixed_labels = torch.arange(0, 10).long().to(device)

    # --- 2.3. LOOP DE TREINAMENTO ---
    for epoch in range(epochs):
        loss_d_epoch = 0.0
        loss_g_epoch = 0.0

        for i, (real_imgs, labels) in enumerate(dataloader):
            real_imgs = real_imgs.to(device)
            labels = labels.to(device)
            curr_batch_size = real_imgs.size(0)

            # Targets (Smooth Labels)
            real_target = (torch.rand(curr_batch_size, 1) * 0.1 + 0.9).to(device)
            fake_target = (torch.rand(curr_batch_size, 1) * 0.1).to(device)

            # --- TREINADOR (D) ---
            opt_treinador.zero_grad()
            
            # Real
            real_pred, real_aux = treinador(real_imgs)
            d_loss_real = adversarial_loss(real_pred, real_target) + auxiliary_loss(real_aux, labels)

            # Falso
            ruido = torch.randn(curr_batch_size, z_dim).to(device)
            gen_labels = torch.randint(0, n_classes, (curr_batch_size,)).to(device)
            imgs_falsas = aprendiz(ruido, gen_labels)

            fake_pred, fake_aux = treinador(imgs_falsas.detach())
            d_loss_fake = adversarial_loss(fake_pred, fake_target) + auxiliary_loss(fake_aux, gen_labels)

            loss_treinador = (d_loss_real + d_loss_fake) / 2
            loss_treinador.backward()
            opt_treinador.step()

            # --- APRENDIZ (G) ---
            opt_aprendiz.zero_grad()
            validity, pred_label = treinador(imgs_falsas)

            g_loss_adv = adversarial_loss(validity, real_target)
            g_loss_aux = auxiliary_loss(pred_label, gen_labels)

            loss_aprendiz = g_loss_adv + g_loss_aux
            loss_aprendiz.backward()
            opt_aprendiz.step()

            loss_d_epoch += loss_treinador.item()
            loss_g_epoch += loss_aprendiz.item()

        avg_loss_d = loss_d_epoch / len(dataloader)
        avg_loss_g = loss_g_epoch / len(dataloader)
        hist_loss_d.append(avg_loss_d)
        hist_loss_g.append(avg_loss_g)

        print(f"Época [{epoch+1}/{epochs}] | D Loss: {avg_loss_d:.4f} | G Loss: {avg_loss_g:.4f}")

        # Visualização de teste
        if (epoch + 1) % 10 == 0:
            aprendiz.eval()
            with torch.no_grad():
                test_imgs = aprendiz(fixed_noise, fixed_labels).cpu()

                fig, axes = plt.subplots(1, n_classes, figsize=(12, 2))
                for k, ax in enumerate(axes):
                    ax.imshow(test_imgs[k].squeeze(), cmap='gray')
                    ax.set_title(f"{fixed_labels[k].item()}")
                    ax.axis('off')
                plt.suptitle(f"Teste na Época {epoch+1}")
                plt.show()
            aprendiz.train()
    
    # --- 2.4. SALVAR MODELOS E HISTÓRICO ---
    if not os.path.exists("modelos_salvos"):
        os.makedirs("modelos_salvos")

    torch.save(aprendiz.state_dict(), "modelos_salvos/aprendiz_acgan.pth")
    torch.save(treinador.state_dict(), "modelos_salvos/treinador_acgan.pth")
    loss_history = {'d_loss': hist_loss_d, 'g_loss': hist_loss_g}
    torch.save(loss_history, "modelos_salvos/loss_history.pth")
    print("\nModelos e Histórico de Perdas Salvos!")

    # ==============================================================================
    # 3. VISUALIZAÇÃO E AVALIAÇÃO FINAL (A PARTIR DOS DADOS JÁ COLETADOS)
    # ==============================================================================
    print("\n--- Gerando Gráficos de Avaliação Final ---")

    # --- GRÁFICO 1: PERDAS ---
    plt.figure(figsize=(10, 5))
    plt.title("Perda do Aprendiz (G) vs. Perda do Treinador (D)")
    plt.plot(range(1, epochs + 1), hist_loss_g, label="Perda do Aprendiz (G)")
    plt.plot(range(1, epochs + 1), hist_loss_d, label="Perda do Treinador (D)")
    plt.xlabel("Épocas")
    plt.ylabel("Perda Média")
    plt.legend()
    plt.grid(True)
    plt.show()

    # --- GRÁFICO 2: MATRIZ DE CONFUSÃO (Classificador Auxiliar) ---
    treinador.eval()

    # DataLoader usado apenas para coletar as previsões do dataset original
    dataloader_test = DataLoader(dataset_full, batch_size=128, shuffle=False)

    all_labels = []
    all_predictions = []

    # Coleta de previsões
    print("Calculando Matriz de Confusão...")
    for i, (real_imgs, labels) in enumerate(dataloader_test):
        real_imgs = real_imgs.to(device)
        labels_cpu = labels.cpu().numpy()

        with torch.no_grad():
            _, pred_aux = treinador(real_imgs) # Usa o classificador auxiliar
        
        predictions = torch.argmax(pred_aux, dim=1).cpu().numpy()

        all_labels.extend(labels_cpu)
        all_predictions.extend(predictions)

        # Limitar a coleta para acelerar a execução
        if i * 128 > 10000: 
            break

    # Calcula e plota
    cm = confusion_matrix(all_labels, all_predictions)
    accuracy = np.trace(cm) / np.sum(cm)
    print(f"Acurácia do Classificador Auxiliar: {accuracy:.4f}")

    plt.figure(figsize=(10, 8))
    sns.heatmap(cm, annot=True, fmt='d', cmap='Blues', 
                xticklabels=range(n_classes), yticklabels=range(n_classes))
    plt.xlabel('Rótulo Predito')
    plt.ylabel('Rótulo Verdadeiro')
    plt.title('Matriz de Confusão do Classificador Auxiliar (AC-GAN)')
    plt.show()