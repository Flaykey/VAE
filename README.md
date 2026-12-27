# CIFAR-10 Variational Autoencoder (VAE)

A convolutional Variational Autoencoder implemented from scratch using **PyTorch**, trained on the CIFAR-10 dataset.

The project explores how the KL-divergence weighting factor (\(\beta\)) affects the trade-off between reconstruction quality and latent-space regularization, and how this influences the quality of generated images.

## Overview

A Variational Autoencoder learns a probabilistic latent representation of input data. Unlike a traditional autoencoder, it learns a distribution over latent variables rather than mapping each input to a single fixed vector.

The model consists of:

- **Encoder:** Extracts image features and predicts the mean and log-variance of the latent distribution.
- **Sampling layer:** Uses the reparameterization trick to sample latent vectors.
- **Decoder:** Reconstructs images from sampled latent vectors.

### Architecture

- Dataset: CIFAR-10
- Input dimensions: 3 × 32 × 32
- Encoder: Convolutional neural network
- Decoder: Transposed convolutional neural network
- Latent dimensions: 512
- Optimizer: Adam
- Learning rates: 0.0001, 0.001, 0.01, 0.1
- Loss: Binary Cross-Entropy + KL Divergence

## Objective Function

The VAE is trained using the following objective:

\[
L = L_{\text{reconstruction}} + \beta L_{\text{KL}}
\]

Where:

- **Reconstruction loss:** Measures how accurately the decoder reconstructs the input image.
- **KL divergence:** Regularizes the learned latent distributions toward a standard normal distribution.
- **β:** Controls the strength of latent-space regularization.

## Experiments: Effect of β

Different β values are tested to investigate how latent-space regularization affects reconstruction and generation.

Each experiment is trained independently using the same architecture and training configuration, changing only β.

### Experiment 1: β = 0.0001

**Loss Curves**

![Loss curves for beta 0.0001](imgs/final_graph.png)

**Reconstructed Images**

![Reconstructed images for beta 0.0001](imgs/final_reconstruction.png)

**Randomly Generated Images**

![Generated images for beta 0.0001](imgs/gen1.png)

### Experiment 2: β = 0.001

**Loss Curves**

![Loss curves for beta 0.001](imgs/final_b001.png)

**Reconstructed Images**

![Reconstructed images for beta 0.001](imgs/img_b001.png)

**Randomly Generated Images**

![Generated images for beta 0.001](imgs/genb001.png)

### Experiment 3: β = 0.01

**Loss Curves**

![Loss curves for beta 0.01](imgs/graphb01.png)

**Reconstructed Images**

![Reconstructed images for beta 0.01](imgs/reconstructionb01.png)

**Randomly Generated Images**

![Generated images for beta 0.01](imgs/gen01.png)

### Experiment 3: β = 0.1

**Loss Curves**

![Loss curves for beta 0.01](imgs/loss_b1.png)

**Reconstructed Images**

![Reconstructed images for beta 0.01](imgs/reconstructionb1.png)

**Randomly Generated Images**

![Generated images for beta 0.01](imgs/genb1.png)

**Latent Space through PCA**
![Latent space of a 512 dimension embeding](imgs/pcab1.png)
## Observations

The experiments are intended to explore the following:

1. How increasing β affects reconstruction quality.
2. How strongly the learned latent distributions align with the standard normal prior.
3. Whether stronger regularization improves random image generation.
4. The trade-off between reconstruction fidelity and generative capability.

Results and observations will be updated as experiments are completed.

## Technologies

- Python
- PyTorch
- NumPy
- Matplotlib
- Scikit-learn

## Future Improvements

- Experiment with different latent dimensions.
- Explore β scheduling and KL annealing.
- Experiment with more advanced VAE architectures.
- Investigate techniques for improving generated image quality.
