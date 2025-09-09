# DCGAN Image Generation Starter

This project uses a Deep Convolutional GAN (DCGAN) in PyTorch to generate images (e.g., faces with CelebA). You can adapt the code for other image datasets (e.g., MNIST, CIFAR-10).

## Folder Structure

```
dcgan-project/
│
├── data/                # Place your dataset here (ImageFolder format)
├── outputs/             # Generated images and model checkpoints
├── dcgan.py             # Main training script
├── models.py            # Generator/Discriminator models
├── utils.py             # Helper functions (e.g., image saving)
├── requirements.txt     # Python dependencies
└── README.md            # This file
```

## Setup

1. Install dependencies:
   ```
   pip install -r requirements.txt
   ```

2. Download the CelebA dataset (or your dataset) and extract it to `data/celeba`.

   - Images should be in `data/celeba/img_align_celeba/`.

3. Run training:
   ```
   python dcgan.py
   ```

## Results

Generated images after each epoch will appear in the `outputs/` directory.

## Modify for Other Datasets

- For MNIST or CIFAR-10, change the dataset loading code in `dcgan.py`.
- Adjust `nc` (number of channels) and image size as needed.

## References
- [DCGAN Paper](https://arxiv.org/abs/1511.06434)
- [PyTorch DCGAN Tutorial](https://pytorch.org/tutorials/beginner/dcgan_faces_tutorial.html)