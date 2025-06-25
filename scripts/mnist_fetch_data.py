"""Fetch the MNIST dataset and write to a local directory."""

from fl_core.mnist.data import fetch_dataset

fetch_dataset("data/processed/mnist")
