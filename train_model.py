import os
import torch
import torch.nn as nn
import torch.optim as optim
import matplotlib.pyplot as plt
from tqdm import tqdm
from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score, confusion_matrix, roc_auc_score
import seaborn as sns

from dataset_loader import get_dataloaders
from model import get_deepfake_model

def evaluate_model(model, dataloader, criterion, device, desc="Eval"):
    model.eval()
    val_loss = 0.0
    correct = 0
    total = 0
    
    all_labels = []
    all_preds = []
    all_probs = []
    
    val_bar = tqdm(dataloader, desc=desc)
    with torch.no_grad():
        for inputs, labels in val_bar:
            inputs, labels = inputs.to(device), labels.to(device)
            
            outputs = model(inputs)
            loss = criterion(outputs, labels)
            val_loss += loss.item() * inputs.size(0)
            
            probs = torch.softmax(outputs, dim=1)[:, 1]
            _, predicted = torch.max(outputs.data, 1)
            
            total += labels.size(0)
            correct += (predicted == labels).sum().item()
            
            all_labels.extend(labels.cpu().numpy())
            all_preds.extend(predicted.cpu().numpy())
            all_probs.extend(probs.cpu().numpy())
            
    epoch_loss = val_loss / len(dataloader.dataset)
    epoch_acc = 100 * correct / total
    
    metrics = {
        'loss': epoch_loss,
        'acc': epoch_acc,
        'accuracy_score': accuracy_score(all_labels, all_preds),
        'precision': precision_score(all_labels, all_preds, zero_division=0),
        'recall': recall_score(all_labels, all_preds, zero_division=0),
        'f1': f1_score(all_labels, all_preds, zero_division=0),
        'auc': roc_auc_score(all_labels, all_probs) if len(set(all_labels)) > 1 else 0.0,
        'conf_matrix': confusion_matrix(all_labels, all_preds)
    }
    return metrics

def train_model(data_dir, num_epochs=5, batch_size=32, learning_rate=0.00001, save_path="deepfake_detector.pth", finetune=True):
    # Device configuration
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    print(f"Using device: {device}")
    
    # 1. Load Data
    print("Loading datasets...")
    train_loader, val_loader, test_loader = get_dataloaders(data_dir, batch_size=batch_size)
    
    # 2. Init Model
    if finetune and os.path.exists(save_path):
        # Fine-tuning: load existing trained weights
        print(f"Fine-tuning mode: Loading existing model from '{save_path}'...")
        model = get_deepfake_model(pretrained=False)
        checkpoint = torch.load(save_path, map_location=device)
        model.load_state_dict(checkpoint['model_state_dict'])
        print(f"Loaded model (previous best Val AUC: {checkpoint.get('best_val_auc', 'N/A'):.4f})")
    else:
        # Fresh training
        print("Fresh training mode: Initializing new model with ImageNet weights...")
        model = get_deepfake_model(pretrained=True)
    model = model.to(device)
    
    # 3. Loss and Optimizer
    criterion = nn.CrossEntropyLoss()
    optimizer = optim.AdamW(model.parameters(), lr=learning_rate, weight_decay=1e-4)
    
    # History for plotting
    history = {
        'train_loss': [],
        'val_loss': [],
        'val_acc': []
    }
    
    best_val_auc = 0.0
    
    # 4. Training Loop
    print("Starting training...")
    for epoch in range(num_epochs):
        model.train()
        running_loss = 0.0
        
        # tqdm for progress bar
        train_bar = tqdm(train_loader, desc=f"Epoch {epoch+1}/{num_epochs} [Train]")
        for inputs, labels in train_bar:
            inputs, labels = inputs.to(device), labels.to(device)
            
            # Forward pass
            outputs = model(inputs)
            loss = criterion(outputs, labels)
            
            # Backward and optimize
            optimizer.zero_grad()
            loss.backward()
            optimizer.step()
            
            running_loss += loss.item() * inputs.size(0)
            train_bar.set_postfix(loss=loss.item())
            
        epoch_train_loss = running_loss / len(train_loader.dataset)
        
        # Validation Phase
        val_metrics = evaluate_model(model, val_loader, criterion, device, desc=f"Epoch {epoch+1}/{num_epochs} [Val]")
        epoch_val_loss = val_metrics['loss']
        epoch_val_acc = val_metrics['acc']
        epoch_val_auc = val_metrics['auc']
        
        print(f"Epoch [{epoch+1}/{num_epochs}] "\
              f"Train Loss: {epoch_train_loss:.4f}, "\
              f"Val Loss: {epoch_val_loss:.4f}, Val Acc: {epoch_val_acc:.2f}%, Val AUC: {epoch_val_auc:.4f}")
        
        # Save history
        history['train_loss'].append(epoch_train_loss)
        history['val_loss'].append(epoch_val_loss)
        history['val_acc'].append(epoch_val_acc)
        
        # Save best model based on AUC
        if epoch_val_auc > best_val_auc:
            best_val_auc = epoch_val_auc
            print(f"Validation AUC improved. Saving model to {save_path}")
            torch.save({
                'epoch': epoch,
                'model_state_dict': model.state_dict(),
                'optimizer_state_dict': optimizer.state_dict(),
                'best_val_auc': best_val_auc,
                'class_mapping': {0: 'REAL', 1: 'FAKE'}
            }, save_path)
            
    # 5. Final Evaluation Metrics on Validation Set
    print("\n--- Final Model Evaluation (on Validation Set) ---")
    val_metrics = evaluate_model(model, val_loader, criterion, device, desc="Final Val Eval")
    print(f"Accuracy:  {val_metrics['accuracy_score']:.4f}")
    print(f"Precision: {val_metrics['precision']:.4f}")
    print(f"Recall:    {val_metrics['recall']:.4f}")
    print(f"F1 Score:  {val_metrics['f1']:.4f}")
    print(f"AUC:       {val_metrics['auc']:.4f}")
    print("Confusion Matrix:")
    print(val_metrics['conf_matrix'])

    plot_training_curves(history)
    plot_confusion_matrix(val_metrics['conf_matrix'])

    # 6. Unseen Test Set Evaluation
    if test_loader is not None:
        print("\n--- Testing Model on UNSEEN Test Set ---")
        # Load best model for testing
        if os.path.exists(save_path):
            checkpoint = torch.load(save_path)
            model.load_state_dict(checkpoint['model_state_dict'])
            print(f"Loaded best model with Val AUC: {checkpoint['best_val_auc']:.4f}")
        
        test_metrics = evaluate_model(model, test_loader, criterion, device, desc="Test Eval")
        print(f"Test Accuracy:  {test_metrics['accuracy_score']:.4f}")
        print(f"Test Precision: {test_metrics['precision']:.4f}")
        print(f"Test Recall:    {test_metrics['recall']:.4f}")
        print(f"Test F1 Score:  {test_metrics['f1']:.4f}")
        print(f"Test AUC:       {test_metrics['auc']:.4f}")
        print("Test Confusion Matrix:")
        print(test_metrics['conf_matrix'])
        plot_confusion_matrix(test_metrics['conf_matrix'], filename='test_confusion_matrix.png')

def plot_training_curves(history):
    epochs = range(1, len(history['train_loss']) + 1)
    
    plt.figure(figsize=(12, 5))
    
    # Loss curve
    plt.subplot(1, 2, 1)
    plt.plot(epochs, history['train_loss'], 'b-', label='Training Loss')
    plt.plot(epochs, history['val_loss'], 'r-', label='Validation Loss')
    plt.title('Training and Validation Loss')
    plt.xlabel('Epochs')
    plt.ylabel('Loss')
    plt.legend()
    
    # Accuracy curve
    plt.subplot(1, 2, 2)
    plt.plot(epochs, history['val_acc'], 'g-', label='Validation Accuracy')
    plt.title('Validation Accuracy')
    plt.xlabel('Epochs')
    plt.ylabel('Accuracy (%)')
    plt.legend()
    
    plt.tight_layout()
    plt.savefig('training_curves.png')
    print("Saved training curves as 'training_curves.png'")

def plot_confusion_matrix(conf_matrix, filename='confusion_matrix.png'):
    plt.figure(figsize=(6, 5))
    sns.heatmap(conf_matrix, annot=True, fmt='d', cmap='Blues', 
                xticklabels=['REAL', 'FAKE'], 
                yticklabels=['REAL', 'FAKE'])
    plt.title(f"{filename.replace('.png', '').replace('_', ' ').title()}")
    plt.xlabel('Predicted Label')
    plt.ylabel('True Label')
    plt.savefig(filename)
    print(f"Saved confusion matrix as '{filename}'")

if __name__ == "__main__":
    # Fine-tuning on combined dataset (existing + new smartphone photos)
    # Uses lower learning rate (0.00001) and fewer epochs (5) to gently
    # adapt the model without overwriting previously learned AI detection knowledge.
    train_model(
        data_dir="dataset",
        num_epochs=5,
        batch_size=32,
        learning_rate=0.00001,
        finetune=True
    )
