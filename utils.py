import matplotlib.pyplot as plt
import numpy as np
import torch
import os

def save_generated_images(images, epoch, out_dir="outputs", nrow=8):
    os.makedirs(out_dir, exist_ok=True)
    grid = make_grid(images, nrow=nrow, normalize=True)
    npimg = grid.cpu().numpy()
    plt.figure(figsize=(10,10))
    plt.axis("off")
    plt.title(f"Generated Images at Epoch {epoch}")
    plt.imshow(np.transpose(npimg, (1,2,0)))
    plt.savefig(os.path.join(out_dir, f"epoch_{epoch}.png"))
    plt.close()

def make_grid(tensor, nrow=8, padding=2, normalize=False):
    # Fallback if torchvision.utils is not available
    try:
        from torchvision.utils import make_grid as tv_make_grid
        return tv_make_grid(tensor, nrow=nrow, padding=padding, normalize=normalize)
    except ImportError:
        # Simple implementation if torchvision is missing, just return the tensor
        return tensor