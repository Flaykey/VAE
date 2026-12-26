import torch
import pandas as pd
from torch.utils.data import DataLoader , TensorDataset
import matplotlib.pyplot as plt
import numpy as np
from scipy.stats import norm
from datasets import getTrainData , getTestData , classes
import time
from sklearn.decomposition import PCA


device = "cuda" if torch.cuda.is_available() else "cpu"

train_X , test_Y = getTrainData()

def preprocess(imgs):
    imgs = imgs
    imgs = torch.tensor(imgs , dtype=torch.float32)
    return imgs

class Encoder(torch.nn.Module):

    def __init__(self,):
        super().__init__()
        self.model = torch.nn.Sequential(
            torch.nn.Conv2d(in_channels= 3 , out_channels= 32 , kernel_size= 3 , stride= 2 , padding=1),
            torch.nn.ReLU(),
            torch.nn.Conv2d(in_channels= 32 , out_channels= 64 , kernel_size= 3 , stride= 2 , padding=1),
            torch.nn.ReLU(),
            torch.nn.Conv2d(in_channels= 64 , out_channels= 128 , kernel_size= 3 , stride= 2 , padding=1),
            torch.nn.ReLU(),
            torch.nn.Flatten(),
        )
        self.z_mean = torch.nn.Linear(in_features=128*4*4, out_features=512)
        self.z_log_var = torch.nn.Linear(in_features=128*4*4, out_features=512)

        self.sample_layer = SamplingLayer()

    def forward(self,x):
        x = self.model(x)
        zmean = self.z_mean(x)
        zlogvar = self.z_log_var(x)
        z = self.sample_layer((zmean , zlogvar))
        return z , zmean , zlogvar

class Decoder(torch.nn.Module):

    def __init__(self):
        super().__init__()

        self.model = torch.nn.Sequential(
            torch.nn.Linear(in_features= 512 , out_features= 128 * 4*4),
            torch.nn.Unflatten(1 , (128 , 4 , 4)),
            torch.nn.ReLU(),
            torch.nn.ConvTranspose2d(in_channels= 128 , out_channels= 64 , kernel_size= 3 , stride= 2 , padding= 1,  output_padding=1),
            torch.nn.ReLU(),

            torch.nn.ConvTranspose2d(in_channels= 64 , out_channels= 32 , kernel_size= 3 , stride= 2 ,padding= 1,  output_padding=1),
            torch.nn.ReLU(),

            torch.nn.ConvTranspose2d(in_channels= 32 , out_channels= 3 , kernel_size= 3 , stride = 2, padding= 1,  output_padding=1),
            torch.nn.Sigmoid(),
        )

    def forward(self,x):
        return self.model(x)

class SamplingLayer(torch.nn.Module):
    def __init__(self):
        super().__init__()

    def forward(self,x : torch.tensor) -> torch.tensor:
        z_mean ,z_log_var = x
        epsilon = torch.randn_like(z_mean)

        return z_mean + torch.exp(z_log_var * 0.5) * epsilon

class AutoEncoder(torch.nn.Module):
    def __init__(self):
        super().__init__()
        self.encoder = Encoder()
        self.decoder = Decoder()

    def forward(self , x):
        z , z_mean , z_log_var = self.encoder(x)

        return self.decoder(z) , z_mean , z_log_var

train_X = preprocess(train_X)
dataset = TensorDataset(train_X, train_X)
train_loader = DataLoader(
    dataset= dataset,
    batch_size= 128,
    shuffle=True
)


auto_encoder = AutoEncoder().to(device)

optimizer = torch.optim.Adam(auto_encoder.parameters(),lr = 0.001)
loss_fn = torch.nn.MSELoss(reduction="sum").to(device=device)
# auto_encoder.load_state_dict(torch.load("cifar-10-MSELOSS-final-vae_weightsv4.pth"))
epochs = 50

loss_history = []
recon_history = []
kl_history = []

beta = 0.1

auto_encoder.train()
for e in range(epochs):

    if torch.cuda.is_available():
        torch.cuda.synchronize()
    start_time = time.perf_counter()
    total_loss = 0
    total_recon = 0
    total_kl = 0
    samples = 0
    for x , _ in train_loader:
        x = x.to(device)
        optimizer.zero_grad()

        pred , z_mean , z_log_var = auto_encoder(x)
        kl_loss = -0.5 * torch.sum(1 + z_log_var - z_mean.pow(2) - z_log_var.exp() ,dim= 1).mean()
        reconstruction_loss = loss_fn(pred , x) / x.shape[0]
        loss = reconstruction_loss + kl_loss * beta
        loss.backward()
        optimizer.step()
        total_loss += loss.item() * x.shape[0]
        total_recon += reconstruction_loss.item() * x.shape[0]
        total_kl += kl_loss.item() * x.shape[0]
        samples += x.shape[0]
    if torch.cuda.is_available():
        torch.cuda.synchronize()
    epoch_time = time.perf_counter() - start_time
    loss_history.append(total_loss / samples)
    recon_history.append(total_recon / samples)
    kl_history.append(total_kl / samples)
    print(
        f"Epoch: {e+1} | "
        f"Total: {total_loss / samples:.4f} | "
        f"Reconstruction: {total_recon / samples:.4f} | "
        f"KL: {total_kl / samples:.4f} | "
        f"Time: {epoch_time:.2f}s"
    )


torch.save(auto_encoder.state_dict() , "cifar-10-MSELOSS-final-b1vae_weightsv4.pth")

fig, axes = plt.subplots(1, 2, figsize=(12, 4))

axes[0].plot(loss_history, label="Total")
axes[0].plot(recon_history, label="Reconstruction")
axes[0].set_title("Total and Reconstruction Loss ")
axes[0].legend()

axes[1].plot(kl_history, label="KL Divergence")
axes[1].set_title("KL Divergence")
axes[1].legend()

plt.tight_layout()
plt.show()


test_X , test_Y = getTestData()

test_X = preprocess(test_X)
dataset = TensorDataset(test_X, torch.tensor(test_Y))
test_loader = DataLoader(
    dataset= dataset,
    batch_size= 5,
    shuffle=True
)

auto_encoder.eval()
x, y = next(iter(test_loader))
x = x.to(device)

with torch.no_grad():
    _, mu, _ = auto_encoder.encoder(x)
    recon = auto_encoder.decoder(mu)

fig, ax = plt.subplots(2, len(x), figsize=(10, 4))
for i in range(len(x)):
    ax[0, i].imshow(x[i].cpu().permute(1, 2, 0))
    ax[1, i].imshow(recon[i].cpu().permute(1, 2, 0))
    ax[0, i].set_title(classes[y[i]])
    ax[0, i].axis("off")
    ax[1, i].axis("off")
plt.show()

auto_encoder.eval()

with torch.no_grad():
    z = torch.randn(5, 512).to(device)
    generated = auto_encoder.decoder(z)
generated = generated.cpu()

fig , axes = plt.subplots(1 , 5, figsize = (10 ,4))

for i, ax in enumerate(axes):
    img = generated[i].permute(1, 2, 0).numpy()

    ax.imshow(img)
    ax.axis("off")
    ax.set_title(f"Generated {i+1}")

plt.show()

auto_encoder.eval()

with torch.no_grad():
    embeddings = []
    labels = []

    for x, y in test_loader:
        x = x.to(device)

        _, z_mean, _ = auto_encoder.encoder(x)

        embeddings.append(z_mean.cpu())
        labels.append(y)

embeddings = torch.cat(embeddings).numpy()
labels = torch.cat(labels).numpy()

pca = PCA(n_components=2)

pca_embeddings = pca.fit_transform(embeddings)

print("Explained variance:", pca.explained_variance_ratio_)
print("Total explained variance:", pca.explained_variance_ratio_.sum())

plt.figure(figsize=(10, 8))

scatter = plt.scatter(
    pca_embeddings[:, 0],
    pca_embeddings[:, 1],
    c=labels,
    cmap="tab10",
    alpha=0.5,
    s=5
)

plt.xlabel("Principal Component 1")
plt.ylabel("Principal Component 2")
plt.title("CIFAR-10 VAE Latent Space (PCA)")

cbar = plt.colorbar(scatter, ticks=range(10))
cbar.ax.set_yticklabels(classes)

plt.show()