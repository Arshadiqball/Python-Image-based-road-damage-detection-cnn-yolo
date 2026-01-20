#!/bin/bash
# Installation script for Road Damage Detection

echo "Installing dependencies..."

# Upgrade pip first
pip install --upgrade pip setuptools wheel

# Install Pillow separately first (often has build issues)
echo "Installing Pillow..."
pip install --upgrade pillow

# Install other dependencies
echo "Installing other dependencies..."
pip install -r requirements.txt

echo "Installation complete!"

