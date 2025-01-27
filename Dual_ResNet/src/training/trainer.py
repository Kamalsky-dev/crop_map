import logging
from pathlib import Path
import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import DataLoader
from typing import Optional, Dict, Any
import time
from tqdm import tqdm

from ..models.dual_stream import DualStreamNetwork
from ..models.config import ModelConfig, TrainingConfig
from .loss import DualStreamLoss
from .metrics import calculate_metrics

logger = logging.getLogger(__name__)

class DualStreamTrainer:
    """Trainer for DualStream network."""
    
    def __init__(
        self,
        model_config: ModelConfig,
        training_config: TrainingConfig,
        run_name: Optional[str] = None
    ):
        self.model_config = model_config
        self.training_config = training_config
        self.run_name = run_name or time.strftime("%Y%m%d_%H%M%S")
        
        # Initialize model
        self.model = DualStreamNetwork(
            s1_channels=model_config.s1_channels,
            s2_channels=model_config.s2_channels,
            hidden_dim=model_config.hidden_dim,
            output_channels=model_config.output_channels,
            debug=model_config.debug
        ).to(model_config.device)
        
        # Initialize optimizer
        self.optimizer = optim.Adam(
            self.model.parameters(),
            lr=model_config.learning_rate,
            betas=(model_config.beta1, model_config.beta2),
            weight_decay=model_config.weight_decay
        )
        
        # Initialize scheduler
        self.scheduler = optim.lr_scheduler.ReduceLROnPlateau(
            self.optimizer,
            mode='min',
            patience=model_config.scheduler_patience,
            factor=model_config.scheduler_factor,
            min_lr=model_config.min_lr
        )
        
        # Initialize loss function
        self.criterion = DualStreamLoss(
            l1_weight=model_config.l1_weight,
            ssim_weight=model_config.ssim_weight,
            perceptual_weight=model_config.perceptual_weight,
            device=model_config.device
        )
        
        # Setup paths
        self.checkpoint_dir = Path(model_config.checkpoint_dir) / self.run_name
        self.checkpoint_dir.mkdir(parents=True, exist_ok=True)
        
        self.log_dir = Path(training_config.log_dir) / self.run_name
        self.log_dir.mkdir(parents=True, exist_ok=True)
        
        # Save configs
        self.model_config.save_yaml(self.log_dir / "model_config.yaml")
        self.training_config.save_yaml(self.log_dir / "training_config.yaml")
        
        # Initialize best validation score
        self.best_val_loss = float('inf')
        
    def train(
        self,
        train_loader: DataLoader,
        val_loader: Optional[DataLoader] = None
    ) -> None:
        """Main training loop.
        
        Args:
            train_loader: DataLoader for training data
            val_loader: Optional DataLoader for validation data
        """
        for epoch in range(self.model_config.num_epochs):
            # Training phase
            train_metrics = self._train_epoch(train_loader, epoch)
            
            # Validation phase
            if val_loader and epoch % self.training_config.val_frequency == 0:
                val_metrics = self._validate(val_loader, epoch)
                
                # Learning rate scheduling
                self.scheduler.step(val_metrics['loss'])
                
                # Save best model
                if val_metrics['loss'] < self.best_val_loss:
                    self.best_val_loss = val_metrics['loss']
                    self.save_checkpoint(f"best_model.pth")
            
            # Regular checkpoint saving
            if epoch % self.model_config.save_frequency == 0:
                self.save_checkpoint(f"epoch_{epoch}.pth")
    
    def _train_epoch(
        self,
        train_loader: DataLoader,
        epoch: int
    ) -> Dict[str, float]:
        """Train for one epoch."""
        self.model.train()
        total_loss = 0
        metrics_sum = {}
        
        # Initialize CUDA events
        start_event = torch.cuda.Event(enable_timing=True)
        end_event = torch.cuda.Event(enable_timing=True)
        
        pbar = tqdm(train_loader, desc=f"Epoch {epoch}")
        for batch_idx, batch in enumerate(pbar):
            # Start timing
            start_event.record()
            
            # Move data to device
            s1_input = batch['s1_input'].to(self.model_config.device)
            temporal_context = batch['temporal_context'].to(self.model_config.device)
            temporal_mask = batch.get('temporal_mask')
            if temporal_mask is not None:
                temporal_mask = temporal_mask.to(self.model_config.device)
            target = batch['s2_label'].to(self.model_config.device)
            
            # Forward pass
            self.optimizer.zero_grad()
            output, attention = self.model(s1_input, temporal_context, temporal_mask)
            
            # Calculate loss
            loss = self.criterion(output, target)
            
            # Backward pass
            loss.backward()
            self.optimizer.step()
            
            # End timing
            end_event.record()
            torch.cuda.synchronize()
            batch_time = start_event.elapsed_time(end_event) / 1000  # Convert to seconds
            
            # Update metrics
            total_loss += loss.item()
            batch_metrics = calculate_metrics(output, target)
            
            for k, v in batch_metrics.items():
                metrics_sum[k] = metrics_sum.get(k, 0) + v
            
            # Update progress bar with current batch information
            current_loss = loss.item()
            current_avg_loss = total_loss / (batch_idx + 1)
            
            pbar.set_postfix({
                'loss': f"{current_loss:.6f}",
                'avg_loss': f"{current_avg_loss:.6f}",
                'lr': f"{self.optimizer.param_groups[0]['lr']:.6f}",
                'time': f"{batch_time:.3f}s",
                'GPU': f"{torch.cuda.memory_allocated() / 1e9:.2f}GB"
            })
            
            # Additional detailed logging at intervals
            if batch_idx % self.training_config.log_frequency == 0:
                logger.info(f"\nBatch {batch_idx}/{len(train_loader)} metrics:")
                for k, v in batch_metrics.items():
                    logger.info(f"{k}: {v:.6f}")
        
        # Calculate final epoch metrics
        num_batches = len(train_loader)
        metrics = {
            'loss': total_loss / num_batches,
            **{k: v / num_batches for k, v in metrics_sum.items()}
        }
        
        # Print epoch summary
        print(f"\nEpoch {epoch} Summary:")
        print(f"Average loss: {metrics['loss']:.6f}")
        print(f"GPU memory: {torch.cuda.max_memory_allocated() / 1e9:.2f}GB")
        torch.cuda.reset_peak_memory_stats()
        
        return metrics
    
    def _validate(
        self,
        val_loader: DataLoader,
        epoch: int
    ) -> Dict[str, float]:
        """Validate current model.
        
        Args:
            val_loader: DataLoader for validation data
            epoch: Current epoch number
            
        Returns:
            Dictionary of validation metrics
        """
        self.model.eval()
        total_loss = 0
        metrics_sum = {}
        
        with torch.no_grad():
            for batch in tqdm(val_loader, desc="Validation"):
                # Move data to device
                s1_input = batch['s1_input'].to(self.model_config.device)
                temporal_context = batch['temporal_context'].to(self.model_config.device)
                temporal_mask = batch.get('temporal_mask')
                if temporal_mask is not None:
                    temporal_mask = temporal_mask.to(self.model_config.device)
                target = batch['s2_label'].to(self.model_config.device)
                
                # Forward pass
                output, attention = self.model(s1_input, temporal_context, temporal_mask)
                
                # Calculate loss and metrics
                loss = self.criterion(output, target)
                total_loss += loss.item()
                
                batch_metrics = calculate_metrics(output, target)
                for k, v in batch_metrics.items():
                    metrics_sum[k] = metrics_sum.get(k, 0) + v
        
        # Calculate validation metrics
        num_batches = len(val_loader)
        metrics = {
            'loss': total_loss / num_batches,
            **{k: v / num_batches for k, v in metrics_sum.items()}
        }
        
        return metrics
    
    def save_checkpoint(self, filename: str) -> None:
        """Save model checkpoint.
        
        Args:
            filename: Name of checkpoint file
        """
        checkpoint = {
            'epoch': self.current_epoch,
            'model_state_dict': self.model.state_dict(),
            'optimizer_state_dict': self.optimizer.state_dict(),
            'scheduler_state_dict': self.scheduler.state_dict(),
            'best_val_loss': self.best_val_loss,
            'model_config': self.model_config,
            'training_config': self.training_config
        }
        torch.save(checkpoint, self.checkpoint_dir / filename)
    
    def load_checkpoint(self, checkpoint_path: Path) -> None:
        """Load model checkpoint.
        
        Args:
            checkpoint_path: Path to checkpoint file
        """
        checkpoint = torch.load(checkpoint_path)
        self.model.load_state_dict(checkpoint['model_state_dict'])
        self.optimizer.load_state_dict(checkpoint['optimizer_state_dict'])
        self.scheduler.load_state_dict(checkpoint['scheduler_state_dict'])
        self.current_epoch = checkpoint['epoch']
        self.best_val_loss = checkpoint['best_val_loss']