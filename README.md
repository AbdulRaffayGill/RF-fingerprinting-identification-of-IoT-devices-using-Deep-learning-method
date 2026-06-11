# Radio Frequency Fingerprinting for IoT Device Authentication

## Project Overview

This repository explores physical layer security for wireless Internet of Things devices by extracting unique hardware fingerprints from radio signals.

The core architecture is based on the Device Authentication Code framework proposed by Bassey et al. The original methodology trains an unsupervised Convolutional Autoencoder on raw In phase and Quadrature signal samples sourced exclusively from authorized devices. To authenticate a device, the system runs a Kolmogorov Smirnov two sample test on the signal reconstruction errors. This approach allows the network to detect unseen rogue intruders without ever requiring intruder data during the training phase.

---

## The Hardware Precision Challenge

During our initial implementation using the ORACLE dataset, which features precision Ettus USRP X310 radios, we encountered a significant hardware barrier. These research grade radios are meticulously manufactured to eliminate analog component imperfections. Consequently, collapsing their incredibly subtle signal differences into a single scalar Mean Square Error washes away the physical fingerprint. This results in a very narrow authentication gap between trusted devices and rogue intruders.

To address this limitation and prove both algorithmic and hardware dependencies, this repository is split into two distinct experimental branches.

---

## Repository Branches

### Branch One: Latent Vector Analysis on Precision Hardware

This branch implements an algorithmic upgrade explicitly designed to handle high end precision radios. It utilizes the ORACLE dataset but replaces the standard model with a Contractive Autoencoder. Instead of calculating the scalar reconstruction error, authentication is performed by applying statistical tests directly to the compressed multidimensional latent vectors. By doing this, the regularized feature extractor successfully distinguishes nearly identical precision radios by capturing their rich structural embeddings. This advanced extraction concept is heavily validated by recent 5G and FutureG radio frequency fingerprinting research.

### Branch Two: Standard Architecture on Consumer Hardware

This branch preserves the exact lightweight Convolutional Autoencoder proposed in the original literature but applies it to the SMoRFFI dataset. This dataset contains signals from 123 inexpensive M5Stack Core2 consumer devices. Because these cheaper components naturally possess prominent manufacturing variations and louder physical flaws, this branch empirically demonstrates that the original fully unsupervised algorithm works highly reliably when deployed on proper low cost hardware environments.
