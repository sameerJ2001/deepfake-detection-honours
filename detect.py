import os
import torch
import torch.nn as nn
import shap
from torch.optim.lr_scheduler import OneCycleLR
from torch.utils.data import random_split, DataLoader
import matplotlib.pyplot as plt
from tqdm import tqdm
import gc
import argparse
import numpy as np
from sklearn.metrics import precision_recall_fscore_support, confusion_matrix
import seaborn as sns
from models import ImprovedUFDClassifier, EnsembleModel, ImprovedDeepfakeDataset
from transformers import CLIPModel, CLIPProcessor

def set_seed(seed=42):
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)
    np.random.seed(seed)

def evaluate(model, dataloader, criterion, device):
    model.eval()
    running_loss = 0.0
    all_preds = []
    all_labels = []
    
    with torch.no_grad():
        for images, labels in dataloader:
            images = images.to(device)
            labels = labels.to(device)
            
            outputs = model(images)
            loss = criterion(outputs, labels)
            running_loss += loss.item()
            
            _, predicted = torch.max(outputs.data, 1)
            all_preds.extend(predicted.cpu().numpy())
            all_labels.extend(labels.cpu().numpy())
    
    accuracy = 100 * sum(np.array(all_preds) == np.array(all_labels)) / len(all_labels)
    precision, recall, f1, _ = precision_recall_fscore_support(
        all_labels, all_preds, average='weighted', zero_division=0)
    
    # Calculate confusion matrix
    cm = confusion_matrix(all_labels, all_preds)
    
    metrics = {
        'precision': precision,
        'recall': recall,
        'f1': f1,
        'confusion_matrix': cm
    }
    
    return running_loss / len(dataloader), accuracy, metrics

def train_model(model, train_loader, val_loader, device, class_weights, num_epochs=10):
    print("\nStarting training...")
    criterion = nn.CrossEntropyLoss(
        weight=class_weights.to(device),
        label_smoothing=0.1  # Add label smoothing
    )
    
    optimizer = torch.optim.AdamW(
        model.parameters(),
        lr=1e-4,
        weight_decay=0.01,
        betas=(0.9, 0.999)
    )
    
    # Use OneCycleLR for better training dynamics
    scheduler = OneCycleLR(
        optimizer,
        max_lr=3e-4,
        epochs=num_epochs,
        steps_per_epoch=len(train_loader),
        pct_start=0.3,
        anneal_strategy='cos'
    )
    
    best_val_accuracy = 0
    best_val_loss = float('inf')
    history = {'train_loss': [], 'train_acc': [], 'val_loss': [], 'val_acc': []}
    patience = 5
    patience_counter = 0
    
    for epoch in range(num_epochs):
        # Training phase
        model.train()
        running_loss = 0.0
        correct = 0
        total = 0
        
        progress_bar = tqdm(train_loader, desc=f'Epoch {epoch+1}/{num_epochs}')
        for i, (images, labels) in enumerate(progress_bar):
            try:
                images = images.to(device)
                labels = labels.to(device)
                
                optimizer.zero_grad()
                
                # Forward pass
                outputs = model(images)
                loss = criterion(outputs, labels)
                
                # Backward pass
                loss.backward()
                
                # Gradient clipping
                torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
                
                optimizer.step()
                scheduler.step()
                
                running_loss += loss.item()
                _, predicted = torch.max(outputs.data, 1)
                total += labels.size(0)
                correct += (predicted == labels).sum().item()
                
                # Update progress bar
                progress_bar.set_postfix({
                    'loss': f'{loss.item():.4f}',
                    'accuracy': f'{100 * correct / total:.2f}%',
                    'lr': f'{scheduler.get_last_lr()[0]:.6f}'
                })
                
            except Exception as e:
                print(f"\nError in batch {i}: {str(e)}")
                continue
        
        train_loss = running_loss / len(train_loader)
        train_accuracy = 100 * correct / total
        
        # Validation phase
        val_loss, val_accuracy, val_metrics = evaluate(model, val_loader, criterion, device)
        
        # Save history
        history['train_loss'].append(train_loss)
        history['train_acc'].append(train_accuracy)
        history['val_loss'].append(val_loss)
        history['val_acc'].append(val_accuracy)
        
        print(f'\nEpoch {epoch+1} Summary:')
        print(f'Train Loss: {train_loss:.4f}, Train Accuracy: {train_accuracy:.2f}%')
        print(f'Val Loss: {val_loss:.4f}, Val Accuracy: {val_accuracy:.2f}%')
        print(f'Val Metrics: {val_metrics}')
        
        # Early stopping check
        if val_loss < best_val_loss:
            best_val_loss = val_loss
            patience_counter = 0
        else:
            patience_counter += 1
        
        # Save best model
        if val_accuracy > best_val_accuracy:
            best_val_accuracy = val_accuracy
            torch.save({
                'epoch': epoch,
                'model_state_dict': model.state_dict(),
                'optimizer_state_dict': optimizer.state_dict(),
                'scheduler_state_dict': scheduler.state_dict(),
                'accuracy': val_accuracy,
                'metrics': val_metrics
            }, 'best_model.pth')
            print(f"Saved new best model with validation accuracy: {val_accuracy:.2f}%")
        
        # Plot confusion matrix
        if epoch % 2 == 0:  # Plot every 2 epochs
            plot_confusion_matrix(val_metrics['confusion_matrix'], 
                               f'confusion_matrix_epoch_{epoch+1}.png')
        
        if patience_counter >= patience:
            print(f"Early stopping triggered after {epoch + 1} epochs")
            break
    
    plot_training_history(history)
    return best_val_accuracy, history

def plot_training_history(history):
    plt.figure(figsize=(15, 5))
    
    plt.subplot(1, 2, 1)
    plt.plot(history['train_loss'], label='Train Loss')
    plt.plot(history['val_loss'], label='Val Loss')
    plt.title('Training and Validation Loss')
    plt.xlabel('Epoch')
    plt.ylabel('Loss')
    plt.legend()
    
    plt.subplot(1, 2, 2)
    plt.plot(history['train_acc'], label='Train Accuracy')
    plt.plot(history['val_acc'], label='Val Accuracy')
    plt.title('Training and Validation Accuracy')
    plt.xlabel('Epoch')
    plt.ylabel('Accuracy (%)')
    plt.legend()
    
    plt.tight_layout()
    plt.savefig('training_history.png')
    plt.close()

def plot_confusion_matrix(cm, filename):
    plt.figure(figsize=(8, 6))
    sns.heatmap(cm, annot=True, fmt='d', cmap='Blues')
    plt.title('Confusion Matrix')
    plt.ylabel('True Label')
    plt.xlabel('Predicted Label')
    plt.savefig(filename)
    plt.close()

def generate_shap_visualizations(model, test_loader, device, num_samples=5):
    print("\nGenerating model interpretability visualizations...")
    try:
        # Get a batch of test images
        batch = next(iter(test_loader))
        images, labels = batch
        images = images[:num_samples].to(device)
        labels = labels[:num_samples]

        # Create activation visualization
        model.eval()
        with torch.no_grad():
            # Get model predictions and features
            outputs = model(images)
            _, predictions = torch.max(outputs, 1)

        # Generate and save activation maps
        plt.figure(figsize=(15, 3 * num_samples))
        for i in range(num_samples):
            img = images[i].cpu().permute(1, 2, 0).numpy()
            
            # Normalize image for display
            img = (img - img.min()) / (img.max() - img.min())
            
            # Plot original image
            plt.subplot(num_samples, 2, 2*i + 1)
            plt.imshow(img)
            plt.title(f'Original (Label: {labels[i]}, Pred: {predictions[i]})')
            plt.axis('off')
            
            # Create activation heatmap
            activation = torch.abs(outputs[i]).cpu().detach().numpy()
            activation = activation.reshape(-1)  # Flatten activations
            
            # Plot activation heatmap
            plt.subplot(num_samples, 2, 2*i + 2)
            plt.imshow(img)
            plt.imshow(np.ones((224, 224)) * activation.mean(), 
                      cmap='hot', alpha=0.5)
            plt.title('Activation Heatmap')
            plt.axis('off')
        
        plt.tight_layout()
        plt.savefig('model_interpretability.png')
        plt.close()
        
        # Generate feature importance plot
        feature_importance = torch.abs(outputs).mean(dim=0).cpu().numpy()
        plt.figure(figsize=(10, 5))
        plt.bar(range(len(feature_importance)), feature_importance)
        plt.title('Feature Importance Analysis')
        plt.xlabel('Output Dimension')
        plt.ylabel('Average Activation Magnitude')
        plt.savefig('feature_importance.png')
        plt.close()
        
        print("Visualizations saved as 'model_interpretability.png' and 'feature_importance.png'")
        
        # Additional analysis
        correct = predictions == labels
        print("\nModel Analysis:")
        print(f"Sample Accuracy: {correct.sum().item()/len(correct)*100:.2f}%")
        print("\nPrediction Confidence:")
        confidence = torch.nn.functional.softmax(outputs, dim=1)
        for i in range(num_samples):
            print(f"Sample {i+1}: {confidence[i][predictions[i]].item()*100:.2f}% " + 
                  f"({'Correct' if correct[i] else 'Incorrect'})")
        
    except Exception as e:
        print(f"Error in visualization: {str(e)}")
        import traceback
        traceback.print_exc()



def main():
    set_seed(42)
    
    parser = argparse.ArgumentParser()
    parser.add_argument('--test-only', action='store_true', help='Run only testing on saved model')
    parser.add_argument('--epochs', type=int, default=10, help='Number of training epochs')
    parser.add_argument('--batch-size', type=int, default=32, help='Batch size')
    parser.add_argument('--ensemble', action='store_true', help='Use ensemble model')
    args = parser.parse_args()
    
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Using device: {device}")
    
    # Load CLIP model
    print("Loading CLIP model...")
    clip_model = CLIPModel.from_pretrained("openai/clip-vit-base-patch32")
    processor = CLIPProcessor.from_pretrained("openai/clip-vit-base-patch32")
    
    # Create model
    if args.ensemble:
        print("Using ensemble model")
        model = EnsembleModel(clip_model)
    else:
        model = ImprovedUFDClassifier(clip_model)
    model = model.to(device)
    
    # Set paths
    base_dir = "/Users/SameerJawad/Downloads/deepfake_detection"
    image_dir = os.path.join(base_dir, "deepfake_dataset", "image-data")
    metadata_csv = os.path.join(base_dir, "deepfake_dataset", "image-metadata-publish.csv")
    
    # Create full dataset
    full_dataset = ImprovedDeepfakeDataset(metadata_csv, image_dir, processor, train=True)
    class_weights = full_dataset.class_weights
    
    if args.test_only:
        if os.path.exists('best_model.pth'):
            checkpoint = torch.load('best_model.pth', map_location=device, weights_only=True)
            model.load_state_dict(checkpoint['model_state_dict'])
            print(f"Loaded model with accuracy: {checkpoint['accuracy']:.2f}%")
            
            test_loader = DataLoader(full_dataset, batch_size=args.batch_size, shuffle=False)
            criterion = nn.CrossEntropyLoss(weight=class_weights.to(device))
            _, accuracy, metrics = evaluate(model, test_loader, criterion, device)
            
            print(f"\nTest Results:")
            print(f"Accuracy: {accuracy:.2f}%")
            print(f"Metrics: {metrics}")
            
            # Plot final confusion matrix
            plot_confusion_matrix(metrics['confusion_matrix'], 'final_confusion_matrix.png')
            return
        else:
            print("No saved model found. Please train first.")
            return
    
    # Split dataset
    total_size = len(full_dataset)
    train_size = int(0.6 * total_size)
    val_size = int(0.2 * total_size)
    test_size = total_size - train_size - val_size
    
    train_dataset, val_dataset, test_dataset = random_split(
        full_dataset, [train_size, val_size, test_size])
    
    # Create data loaders
    train_loader = DataLoader(train_dataset, batch_size=args.batch_size, shuffle=True)
    val_loader = DataLoader(val_dataset, batch_size=args.batch_size)
    test_loader = DataLoader(test_dataset, batch_size=args.batch_size)
    
    try:
        # Train the model
        best_accuracy, history = train_model(model, train_loader, val_loader, device, class_weights, args.epochs)
        
        # Load best model for testing
        checkpoint = torch.load('best_model.pth', map_location=device)
        model.load_state_dict(checkpoint['model_state_dict'])
        
        print("\nEvaluating on test set...")
        criterion = nn.CrossEntropyLoss(weight=class_weights.to(device))
        _, test_accuracy, test_metrics = evaluate(model, test_loader, criterion, device)
        
        print(f"\nFinal Results:")
        print(f"Best Validation Accuracy: {best_accuracy:.2f}%")
        print(f"Test Accuracy: {test_accuracy:.2f}%")
        print(f"Test Metrics: {test_metrics}")
        
        # Plot final confusion matrix
        plot_confusion_matrix(test_metrics['confusion_matrix'], 'final_confusion_matrix.png')
        
        # Generate SHAP visualizations
        print("\nGenerating model interpretability visualizations...")
        generate_shap_visualizations(model, test_loader, device)
        
        # Save final model
        torch.save({
            'model_state_dict': model.state_dict(),
            'accuracy': test_accuracy,
            'metrics': test_metrics
        }, os.path.join(base_dir, 'deepfake_detector.pth'))
        
    except KeyboardInterrupt:
        print("\nTraining interrupted by user")
    except Exception as e:
        print(f"\nAn error occurred: {str(e)}")
        raise
    finally:
        print("\nCleaning up...")
        gc.collect()
        if torch.cuda.is_available():
            torch.cuda.empty_cache()

if __name__ == "__main__":
    main()