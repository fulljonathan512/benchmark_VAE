import logging
import pathlib
from pathlib import Path

import mlflow
from dvae_pipeline import getDataset

from pythae.models import VAE, VAEConfig
from pythae.models.nn.benchmarks.mnist import (
  Encoder_Conv_VAE_MNIST,
  Decoder_Conv_AE_MNIST,
)
from pythae.pipelines import TrainingPipeline
from pythae.trainers import BaseTrainerConfig
from pythae.trainers.training_callbacks import MLFlowCallback

logger = logging.getLogger(__name__)

# Configure logging at the ROOT level so INFO messages from every module
# (pythae trainer, metric printer, mlflow, ...) reach the console. Loggers are
# hierarchical: messages from child loggers (e.g. "pythae.trainers...") are
# handled by their own handlers if any, otherwise they propagate to the root
# logger. With no handler on the root logger, INFO output is silently dropped
# at the root's default WARNING level.
#
# This is what makes logs appear in the Docker image too: there pythae is
# installed fresh from Git (`-e git+...benchmark_VAE.git#egg=pythae`), which
# does not carry the per-module console handlers used in the local checkout.
#
# logging.disable() undoes any global logging.disable() side-effect triggered
# by importing a module such as dvae_pipeline / fcdvae_pipeline (process-wide
# mute, sets the disable level to CRITICAL).
logging.disable(logging.NOTSET)

# Idempotent root setup: basicConfig only installs a handler if the root
# logger has none, and this same block exists in the other pipeline scripts.
if not logging.root.handlers:
    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s | %(levelname)-7s | %(name)s | %(message)s",
        datefmt="%H:%M:%S",
    )

absolute_path = Path(__file__).resolve().parent

def vaeModels(train_data, eval_data, latent_dim, rec_loss, folder_name):
  model_config = VAEConfig(
    input_dim=(1, 28, 28),
    latent_dim=latent_dim,
    reconstruction_loss=rec_loss,
  )

  model = VAE(
    model_config=model_config,
    # encoder=Encoder_Conv_VAE_MNIST(model_config),
    # decoder=Decoder_Conv_AE_MNIST(model_config),
  )

  training_config_path = absolute_path / 'base_training_config.json'
  training_config = BaseTrainerConfig.from_json_file(str(training_config_path))
  training_config.output_dir = str(absolute_path / 'results' / folder_name)
  
  mlflow_db_path = pathlib.Path(f"{absolute_path}/../results/mlflow.db")
  mlflow.set_tracking_uri(f"sqlite:///{mlflow_db_path}")
  mlflow.set_experiment("MNIST-Dataset")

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
  train_data, eval_data = getDataset("./data/MNIST")

  latent_dims = [2] #,3,4,5,6,7,8,16,32,64,128,256]
  rec_loss = ["bce"]
  models = len(latent_dims) * len(rec_loss)
  i = 1
  for ld in latent_dims:
    print(f"train model: vae_mnist_{ld}_{rec_loss[0]}  | ({i}/{models})")
    try:
      vaeModels(
        train_data=train_data, 
        eval_data=eval_data, 
        latent_dim=ld, 
        rec_loss=rec_loss[0], 
        folder_name=f"vae_model_mnist_{ld}_{rec_loss[0]}"
      )
    except Exception as e:
      print(f"Operation failed: {e}")
    i = i+1

if __name__ == "__main__":
  main()