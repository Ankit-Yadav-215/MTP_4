import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import Dataset, DataLoader
from torchvision import transforms
import os
import random
from PIL import Image

# Import the model from the main pipeline
from head_analysis import GroomingEmbeddingNet 

class TripletHairDataset(Dataset):
    def __init__(self, neat_dir, messy_dir, transform=None):
        self.neat_images = [os.path.join(neat_dir, f) for f in os.listdir(neat_dir) if f.endswith(('.jpg', '.png', '.jpeg'))]
        self.messy_images = [os.path.join(messy_dir, f) for f in os.listdir(messy_dir) if f.endswith(('.jpg', '.png', '.jpeg'))]
        self.transform = transform

    def __len__(self):
        # The epoch size is based on the number of "Neat" (compliant) images we have
        return len(self.neat_images)

    def __getitem__(self, idx):
        # 1. ANCHOR: Pick a neat hair image
        anchor_path = self.neat_images[idx]
        
        # 2. POSITIVE: Pick a DIFFERENT neat hair image
        positive_path = random.choice(self.neat_images)
        # Avoid infinite loops if there's only 1 image
        if len(self.neat_images) > 1:
            while positive_path == anchor_path: 
                positive_path = random.choice(self.neat_images)
            
        # 3. NEGATIVE: Pick a messy hair image
        negative_path = random.choice(self.messy_images)

        # Load images (Assuming they are already Gabor filtered grayscale images)
        anchor_img = Image.open(anchor_path).convert('L')
        positive_img = Image.open(positive_path).convert('L')
        negative_img = Image.open(negative_path).convert('L')

        if self.transform:
            anchor_img = self.transform(anchor_img)
            positive_img = self.transform(positive_img)
            negative_img = self.transform(negative_img)

        return anchor_img, positive_img, negative_img

def train_embedding_network():
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    
    # Initialize your model 
    model = GroomingEmbeddingNet().to(device)
    
    # Transformations
    transform = transforms.Compose([
        transforms.Resize((64, 64)),
        transforms.ToTensor(),
        transforms.Normalize(mean=[0.5], std=[0.5])
    ])
    
    # Load the Triplet Dataset
    neat_dir = os.path.join("dataset", "neat_hair")
    messy_dir = os.path.join("dataset", "messy_hair")
    
    # Create the directories if they don't exist
    os.makedirs(neat_dir, exist_ok=True)
    os.makedirs(messy_dir, exist_ok=True)
    
    # Check if directories have images
    if not os.listdir(neat_dir) or not os.listdir(messy_dir):
        print(f"CRITICAL: Please add some Gabor-filtered grayscale images to:")
        print(f"- {os.path.abspath(neat_dir)}")
        print(f"- {os.path.abspath(messy_dir)}")
        print("before training.")
        return
                                 
    dataset = TripletHairDataset(neat_dir=neat_dir, 
                                 messy_dir=messy_dir, 
                                 transform=transform)
                                 
    dataloader = DataLoader(dataset, batch_size=16, shuffle=True)
    
    # Initialize Triplet Margin Loss
    # margin=1.0 forces the distance between (Anchor, Negative) to be 
    # at least 1.0 greater than the distance between (Anchor, Positive).
    criterion = nn.TripletMarginLoss(margin=1.0, p=2)
    optimizer = optim.Adam(model.parameters(), lr=0.001)
    
    epochs = 20
    print(f"Starting Triplet Training on {device}...")
    
    for epoch in range(epochs):
        model.train()
        running_loss = 0.0
        
        for anchor, positive, negative in dataloader:
            anchor = anchor.to(device)
            positive = positive.to(device)
            negative = negative.to(device)
            
            optimizer.zero_grad()
            
            # Get the 128-d embeddings for all three images
            emb_anchor = model(anchor)
            emb_positive = model(positive)
            emb_negative = model(negative)
            
            # Calculate the Triplet Loss
            loss = criterion(emb_anchor, emb_positive, emb_negative)
            
            loss.backward()
            optimizer.step()
            
            running_loss += loss.item()
            
        print(f"Epoch [{epoch+1}/{epochs}] - Loss: {running_loss/len(dataloader):.4f}")
        
    # SAVE THE TRAINED WEIGHTS!
    trained_weights_path = "trained_hair_embedder.pth"
    torch.save(model.state_dict(), trained_weights_path)
    print(f"Training complete. Weights saved to '{trained_weights_path}'")

if __name__ == "__main__":
    train_embedding_network()
