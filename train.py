# train.py — сокращённый скрипт обучения
import argparse
from model import Net
import torch
import torch.optim as optim
import torch.nn as nn
import torchvision
import torchvision.transforms as transforms