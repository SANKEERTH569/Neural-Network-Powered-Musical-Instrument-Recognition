"""
Hyperparameter tuning utilities
Includes grid search and random search for model optimization
"""
import numpy as np
import itertools
import json
from datetime import datetime
import tensorflow as tf
from tensorflow import keras


class HyperparameterTuner:
    """
    Hyperparameter tuning for CNNs
    """
    
    def __init__(self, model_builder, X_train, y_train, X_val, y_val):
        """
        Initialize tuner
        
        Args:
            model_builder: Function that builds model given hyperparameters
            X_train, y_train: Training data
            X_val, y_val: Validation data
        """
        self.model_builder = model_builder
        self.X_train = X_train
        self.y_train = y_train
        self.X_val = X_val
        self.y_val = y_val
        self.results = []
    
    def grid_search(self, param_grid, epochs=30, batch_size=32, verbose=1):
        """
        Grid search over hyperparameters
        
        Args:
            param_grid: Dictionary of parameter names to lists of values
            epochs: Number of epochs per trial
            batch_size: Batch size
            verbose: Verbosity level
            
        Returns:
            Best parameters and results
        """
        print("=" * 80)
        print("GRID SEARCH")
        print("=" * 80)
        
        # Generate all combinations
        param_names = list(param_grid.keys())
        param_values = list(param_grid.values())
        combinations = list(itertools.product(*param_values))
        
        print(f"\nTotal combinations: {len(combinations)}")
        print(f"Parameters: {param_names}\n")
        
        best_val_acc = 0
        best_params = None
        
        for i, params in enumerate(combinations):
            param_dict = dict(zip(param_names, params))
            print(f"\n{'=' * 80}")
            print(f"Trial {i+1}/{len(combinations)}")
            print(f"Parameters: {param_dict}")
            print(f"{'=' * 80}")
            
            # Build model with these parameters
            model = self.model_builder(**param_dict)
            
            # Compile
            optimizer = keras.optimizers.Adam(learning_rate=param_dict.get('learning_rate', 0.001))
            model.compile(
                optimizer=optimizer,
                loss='sparse_categorical_crossentropy',
                metrics=['accuracy']
            )
            
            # Train
            history = model.fit(
                self.X_train, self.y_train,
                validation_data=(self.X_val, self.y_val),
                epochs=epochs,
                batch_size=batch_size,
                verbose=verbose
            )
            
            # Get best validation accuracy
            val_acc = max(history.history['val_accuracy'])
            val_loss = min(history.history['val_loss'])
            
            # Store results
            result = {
                'params': param_dict,
                'val_accuracy': val_acc,
                'val_loss': val_loss,
                'history': history.history
            }
            self.results.append(result)
            
            print(f"\nValidation Accuracy: {val_acc:.4f}")
            print(f"Validation Loss: {val_loss:.4f}")
            
            # Update best
            if val_acc > best_val_acc:
                best_val_acc = val_acc
                best_params = param_dict
                print("*** NEW BEST ***")
        
        print("\n" + "=" * 80)
        print("GRID SEARCH COMPLETE")
        print("=" * 80)
        print(f"\nBest Parameters: {best_params}")
        print(f"Best Validation Accuracy: {best_val_acc:.4f}")
        
        return best_params, self.results
    
    def random_search(self, param_distributions, n_trials=10, epochs=30, batch_size=32, verbose=1):
        """
        Random search over hyperparameters
        
        Args:
            param_distributions: Dictionary of parameter names to sampling functions
            n_trials: Number of random trials
            epochs: Number of epochs per trial
            batch_size: Batch size
            verbose: Verbosity level
            
        Returns:
            Best parameters and results
        """
        print("=" * 80)
        print("RANDOM SEARCH")
        print("=" * 80)
        print(f"\nTotal trials: {n_trials}")
        print(f"Parameters: {list(param_distributions.keys())}\n")
        
        best_val_acc = 0
        best_params = None
        
        for i in range(n_trials):
            # Sample parameters
            param_dict = {
                name: sampler() if callable(sampler) else np.random.choice(sampler)
                for name, sampler in param_distributions.items()
            }
            
            print(f"\n{'=' * 80}")
            print(f"Trial {i+1}/{n_trials}")
            print(f"Parameters: {param_dict}")
            print(f"{'=' * 80}")
            
            # Build model
            model = self.model_builder(**param_dict)
            
            # Compile
            optimizer = keras.optimizers.Adam(learning_rate=param_dict.get('learning_rate', 0.001))
            model.compile(
                optimizer=optimizer,
                loss='sparse_categorical_crossentropy',
                metrics=['accuracy']
            )
            
            # Train
            history = model.fit(
                self.X_train, self.y_train,
                validation_data=(self.X_val, self.y_val),
                epochs=epochs,
                batch_size=batch_size,
                verbose=verbose
            )
            
            # Get best validation accuracy
            val_acc = max(history.history['val_accuracy'])
            val_loss = min(history.history['val_loss'])
            
            # Store results
            result = {
                'params': param_dict,
                'val_accuracy': val_acc,
                'val_loss': val_loss,
                'history': history.history
            }
            self.results.append(result)
            
            print(f"\nValidation Accuracy: {val_acc:.4f}")
            print(f"Validation Loss: {val_loss:.4f}")
            
            # Update best
            if val_acc > best_val_acc:
                best_val_acc = val_acc
                best_params = param_dict
                print("*** NEW BEST ***")
        
        print("\n" + "=" * 80)
        print("RANDOM SEARCH COMPLETE")
        print("=" * 80)
        print(f"\nBest Parameters: {best_params}")
        print(f"Best Validation Accuracy: {best_val_acc:.4f}")
        
        return best_params, self.results
    
    def save_results(self, filepath='results/tuning_results.json'):
        """
        Save tuning results to file
        
        Args:
            filepath: Path to save results
        """
        # Convert numpy types to Python types
        serializable_results = []
        for result in self.results:
            serializable = {
                'params': {k: float(v) if isinstance(v, (np.floating, np.integer)) else v 
                          for k, v in result['params'].items()},
                'val_accuracy': float(result['val_accuracy']),
                'val_loss': float(result['val_loss'])
            }
            serializable_results.append(serializable)
        
        with open(filepath, 'w') as f:
            json.dump(serializable_results, f, indent=2)
        
        print(f"\nResults saved to {filepath}")


# Example hyperparameter configurations
def get_learning_rate_grid():
    """Learning rate grid"""
    return {
        'learning_rate': [0.0001, 0.0005, 0.001, 0.005, 0.01]
    }


def get_architecture_grid():
    """Architecture hyperparameters grid"""
    return {
        'num_filters_base': [16, 32, 64],
        'num_blocks': [3, 4, 5],
        'dropout_rate': [0.3, 0.4, 0.5]
    }


def get_optimizer_grid():
    """Optimizer hyperparameters grid"""
    return {
        'learning_rate': [0.0001, 0.0005, 0.001],
        'optimizer': ['adam', 'sgd', 'rmsprop']
    }


def get_random_search_distributions():
    """Random search distributions"""
    return {
        'learning_rate': lambda: 10 ** np.random.uniform(-5, -2),
        'dropout_rate': lambda: np.random.uniform(0.2, 0.6),
        'num_filters_base': lambda: np.random.choice([16, 32, 64, 128]),
        'num_blocks': lambda: np.random.randint(3, 6)
    }
