"""
Main Training Script

This is the main entry point for training CLIP models with mutual learning.
The script is organized for clarity and reproducibility, suitable for paper submission.

Usage:
    python train_main.py
"""

import torch
import clip
from torch.utils.data import DataLoader
from torch.optim import Adam
from torch import optim
import sys
import os

# Add project root to path
sys.path.append(os.path.dirname(os.path.abspath(__file__)))

from src.config import parse_run_config, TrainingConfig, ModelConfig, LossConfig
from src.trainer import CLIPTrainer
from src.utils import get_device, format_model_name, save_checkpoint
from src.datasets import T3G_Dataset


def create_optimizer(model: torch.nn.Module, config: TrainingConfig):
    """
    Create optimizer based on configuration.
    
    Args:
        model: Model to optimize
        config: Training configuration
        
    Returns:
        Optimizer instance
    """
    if config.optimizer_type == "Adam":
        return Adam(model.parameters(), lr=config.learning_rate)
    else:
        raise ValueError(f"Unsupported optimizer type: {config.optimizer_type}")


def create_scheduler(optimizer: torch.optim.Optimizer, config: TrainingConfig):
    """
    Create learning rate scheduler based on configuration.
    
    Args:
        optimizer: Optimizer to schedule
        config: Training configuration
        
    Returns:
        Scheduler instance
    """
    if config.scheduler_type == "StepLR":
        return optim.lr_scheduler.StepLR(
            optimizer,
            step_size=config.scheduler_step_size,
            gamma=config.scheduler_gamma
        )
    else:
        raise ValueError(f"Unsupported scheduler type: {config.scheduler_type}")


def main():
    """
    Main training function.
    
    This function orchestrates the training process:
    1. Loads configuration
    2. Initializes model, dataset, and data loader
    3. Creates optimizer and scheduler
    4. Trains the model for specified epochs
    5. Saves checkpoints
    """
    # Initialize configurations
    train_config, _ = parse_run_config()
    model_config = ModelConfig()
    loss_config = LossConfig()
    
    # Get device
    device = get_device(train_config.device)
    print(f"Using device: {device}")
    
    # Training loop over models and descriptions
    for model_name in train_config.model_names:
        for description in train_config.descriptions:
            print(f"\n{'='*60}")
            print(f"Training Configuration:")
            print(f"  Model: {model_name}")
            print(f"  Description: {description}")
            print(f"  Device: {device}")
            print(f"{'='*60}\n")
            
            # Load CLIP model
            print(f"Loading CLIP model: {model_name}")
            model, preprocess = clip.load(model_name, device=device)
            model_name_clean = format_model_name(model_name)
            
            # Create dataset and data loader
            print(f"Creating dataset with description: {description}, dataset: {train_config.dataset_name}")
            dataset = T3G_Dataset('train', description, dataset_name=train_config.dataset_name)
            dataloader = DataLoader(
                dataset,
                batch_size=train_config.batch_size,
                shuffle=True,
                num_workers=train_config.num_workers
            )
            
            # Create optimizer and scheduler
            optimizer = create_optimizer(model, train_config)
            scheduler = create_scheduler(optimizer, train_config)
            
            # Create trainer
            trainer = CLIPTrainer(
                model=model,
                dataloader=dataloader,
                optimizer=optimizer,
                scheduler=scheduler,
                config=train_config,
                loss_config=loss_config,
                device=device
            )
            
            # Training loop
            print(f"\nStarting training for {train_config.num_epochs} epochs...")
            for epoch in range(train_config.num_epochs):
                # Train one epoch
                metrics = trainer.train_epoch(epoch)
                
                # Print epoch summary
                print(f"\nEpoch {epoch+1}/{train_config.num_epochs} Summary:")
                print(f"  Average Loss: {metrics['loss']:.6f}")
                print(f"  Loss1 (Quantity): {metrics['loss1']:.6f}")
                print(f"  Loss2 (Hot Zones): {metrics['loss2']:.6f}")
                print(f"  Loss3 (Fusion): {metrics['loss3']:.6f}")
                if 'mi_loss' in metrics:
                    print(f"  Mutual Information Loss: {metrics['mi_loss']:.6f}")
                print(f"  Learning Rate: {metrics['learning_rate']:.2e}")
                
                # Save checkpoint
                if train_config.save_every_epoch:
                    checkpoint_path = save_checkpoint(
                        model=model,
                        epoch=epoch,
                        checkpoint_dir=train_config.checkpoint_dir,
                        model_name=model_name_clean,
                        description=description,
                        dataset_name=train_config.dataset_name,
                        optimizer=optimizer,
                        scheduler=scheduler,
                        additional_info={'metrics': metrics}
                    )
                    print(f"  Checkpoint saved: {checkpoint_path}")
            
            print(f"\n{'='*60}")
            print(f"Training completed for {model_name} with {description}")
            print(f"{'='*60}\n")


if __name__ == "__main__":
    main()

