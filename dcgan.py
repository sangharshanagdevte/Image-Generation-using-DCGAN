import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import DataLoader
from torchvision import datasets, transforms
from models import Generator, Discriminator
from utils import save_generated_images
import os

# Hyperparameters
dataroot = "data/celeba"
batch_size = 128
image_size = 64
nc = 3  # number of channels (3 for RGB)
nz = 100  # size of latent vector
ngf = 64  # generator feature maps
ndf = 64  # discriminator feature maps
num_epochs = 20
lr = 0.0002
beta1 = 0.5
outputs_dir = "outputs"

# Device
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

# Data loading and preprocessing
transform = transforms.Compose([
    transforms.Resize(image_size),
    transforms.CenterCrop(image_size),
    transforms.ToTensor(),
    transforms.Normalize([0.5]*nc, [0.5]*nc)
])

dataset = datasets.ImageFolder(root=dataroot, transform=transform)
dataloader = DataLoader(dataset, batch_size=batch_size, shuffle=True, num_workers=2)

# Create models
netG = Generator(nz, ngf, nc).to(device)
netD = Discriminator(nc, ndf).to(device)

# Loss and optimizers
criterion = nn.BCELoss()
optimizerD = optim.Adam(netD.parameters(), lr=lr, betas=(beta1, 0.999))
optimizerG = optim.Adam(netG.parameters(), lr=lr, betas=(beta1, 0.999))

# For fixed noise to visualize progress
fixed_noise = torch.randn(64, nz, 1, 1, device=device)

real_label = 1.
fake_label = 0.

os.makedirs(outputs_dir, exist_ok=True)

print("Starting Training Loop...")
for epoch in range(1, num_epochs+1):
    for i, (real_images, _) in enumerate(dataloader):
        # Update Discriminator
        netD.zero_grad()
        real_images = real_images.to(device)
        b_size = real_images.size(0)
        label = torch.full((b_size,), real_label, dtype=torch.float, device=device)
        output = netD(real_images)
        errD_real = criterion(output, label)
        errD_real.backward()
        D_x = output.mean().item()

        # Generate fake images
        noise = torch.randn(b_size, nz, 1, 1, device=device)
        fake_images = netG(noise)
        label.fill_(fake_label)
        output = netD(fake_images.detach())
        errD_fake = criterion(output, label)
        errD_fake.backward()
        D_G_z1 = output.mean().item()
        errD = errD_real + errD_fake
        optimizerD.step()

        # Update Generator
        netG.zero_grad()
        label.fill_(real_label)
        output = netD(fake_images)
        errG = criterion(output, label)
        errG.backward()
        D_G_z2 = output.mean().item()
        optimizerG.step()

        if i % 100 == 0:
            print(f"[{epoch}/{num_epochs}][{i}/{len(dataloader)}] "
                  f"Loss_D: {errD.item():.4f} Loss_G: {errG.item():.4f} "
                  f"D(x): {D_x:.4f} D(G(z)): {D_G_z1:.4f}/{D_G_z2:.4f}")

    # Save generated images at end of each epoch
    with torch.no_grad():
        fake = netG(fixed_noise).detach().cpu()
    save_generated_images(fake, epoch, out_dir=outputs_dir)
    torch.save(netG.state_dict(), os.path.join(outputs_dir, f"netG_epoch_{epoch}.pth"))
    torch.save(netD.state_dict(), os.path.join(outputs_dir, f"netD_epoch_{epoch}.pth"))

print("Training finished!")