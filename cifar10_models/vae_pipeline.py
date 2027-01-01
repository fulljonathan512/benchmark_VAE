import logging
import pathlib
from pathlib import Path

import mlflow
from dvae_pipeline import getDataset

from pythae.models import VAE, VAEConfig
from pythae.pipelines import TrainingPipeline
from pythae.trainers import BaseTrainerConfig
from pythae.trainers.training_callbacks import MLFlowCallback
from pythae.models.nn.benchmarks.cifar import Encoder_Conv_VAE_CIFAR, Decoder_Conv_AE_CIFAR

logger = logging.getLogger(__name__)

logging.disable(logging.CRITICAL)

absolute_path = Path(__file__).resolve().parent

def vaeModels(train_data, eval_data, latent_dim, rec_loss, folder_name):
  model_config = VAEConfig(
    input_dim=(3, 32, 32),
    latent_dim=latent_dim,
    reconstruction_loss=rec_loss,
  )

  model = VAE(
    model_config=model_config,
    encoder=Encoder_Conv_VAE_CIFAR(model_config), 
    decoder=Decoder_Conv_AE_CIFAR(model_config) 
  )

  training_config = BaseTrainerConfig(
        output_dir=str(absolute_path / 'results' / folder_name),
        learning_rate=1e-4,
        per_device_train_batch_size=100,
        per_device_eval_batch_size=100,
        num_epochs=100,
        optimizer_cls="AdamW",
        optimizer_params={"weight_decay": 0.05, "betas": (0.91, 0.99)}
    )

  
  mlflow_db_path = pathlib.Path(f"{absolute_path}/../results/mlflow.db")
  mlflow.set_tracking_uri(f"sqlite:///{mlflow_db_path}")
  mlflow.set_experiment("CIFAR10-Training")

  callbacks = []
  mlflow_cb = MLFlowCallback()
  mlflow_cb.setup(
  training_config=training_config,
  model_config=model_config,
  run_name=folder_name
  )
  callbacks.append(mlflow_cb)

  pipeline = TrainingPipeline(training_config=training_config, model=model)

  pipeline(train_data=train_data, eval_data=eval_data,callbacks=callbacks)

  
def main():
  train_set, eval_set = getDataset("./data/CIFAR10")

  latent_dims = [1,2,3,4,5,6,7,8,16,32,64]
  rec_loss = ["mse"]
  models = len(latent_dims) * len(rec_loss)
  i = 1
  for ld in latent_dims:
    print(f"train model: vae_{ld}_{rec_loss[0]}  | ({i}/{models})")
    try:
      vaeModels(
        train_data=train_set, 
        eval_data=eval_set, 
        latent_dim=ld, 
        rec_loss=rec_loss[0], 
        folder_name=f"vae_{ld}_{rec_loss[0]}"
      )
    except Exception as e:
      print(f"Operation failed: {e}")
    i = i+1

if __name__ == "__main__":
  main()