import torch
import torchvision.datasets as datasets
from pathlib import Path
from pythae.models import VAE, VAEConfig
from pythae.trainers import BaseTrainerConfig
from pythae.pipelines.training import TrainingPipeline
from pythae.models.nn.benchmarks.mnist import Encoder_Conv_VAE_MNIST, Decoder_Conv_AE_MNIST

absolute_path = Path(__file__).resolve().parent

def train(train_dataset, eval_dataset, folder_name):
    config = BaseTrainerConfig(
        output_dir=str(absolute_path / 'results' / folder_name),
        learning_rate=1e-4,
        per_device_train_batch_size=64,
        per_device_eval_batch_size=64,
        num_epochs=100, # Change this to train the model a bit more
        optimizer_cls="AdamW",
        optimizer_params={"weight_decay": 0.05, "betas": (0.91, 0.99)}
    )


    model_config = VAEConfig(
        input_dim=(1, 28, 28),
        latent_dim=16
    )

    model = VAE(
        model_config=model_config,
        encoder=Encoder_Conv_VAE_MNIST(model_config), 
        decoder=Decoder_Conv_AE_MNIST(model_config) 
    )
    pipeline = TrainingPipeline(
        training_config=config,
        model=model
    )
    pipeline(
        train_data=train_dataset,
        eval_data=eval_dataset
    )


def main():
  device = "cuda" if torch.cuda.is_available() else "cpu"
  
  mnist_trainset = datasets.MNIST(root='../../data', train=True, download=True, transform=None)
  mnist_evalset = datasets.MNIST(root='../../data', train=False, download=True, transform=None)
  
  train_dataset = mnist_trainset.data.reshape(-1, 1, 28, 28) / 255.
  eval_dataset = mnist_evalset.data.reshape(-1, 1, 28, 28) / 255.

  latent_dims = [16] # [1,2,3,4,5,6,7,8,16,32,64]
  rec_loss = ["mse"]
  models = len(latent_dims) * len(rec_loss)
  i = 1
  for ld in latent_dims:
    print(f"train model: vae_mnist_{ld}_{rec_loss[0]}  | ({i}/{models})")
    try:
      train(
        train_dataset=train_dataset, 
        eval_dataset=eval_dataset,  
        folder_name=f"vae_model_mnist_{ld}_{rec_loss[0]}"
      )
    except Exception as e:
      print(f"Operation failed: {e}")
    i = i+1

if __name__ == "__main__":
  main()