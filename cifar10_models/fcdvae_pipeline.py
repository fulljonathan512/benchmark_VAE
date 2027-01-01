import logging
import pathlib
from pathlib import Path

import mlflow
from dvae_pipeline import getDataset

from pythae.models import FCDVAE, FCDVAEConfig
from pythae.models.nn.benchmarks.cifar import Encoder_Conv_FCDVAE_CIFAR, Decoder_Conv_AE_CIFAR
from pythae.pipelines import TrainingPipeline
from pythae.trainers import BaseTrainerConfig
from pythae.trainers.training_callbacks import MLFlowCallback

logger = logging.getLogger(__name__)

logging.disable(logging.CRITICAL)

absolute_path = Path(__file__).resolve().parent

def fcdvaeModels(train_data, eval_data, latent_dim, rec_loss, gauss_app, num_gauss_p, folder_name):
  model_config = FCDVAEConfig(
    input_dim=(3, 32, 32),
    latent_dim=latent_dim,
    reconstruction_loss=rec_loss,
    gaussian_approximation= gauss_app,
    number_gaussian_points=num_gauss_p
  )

  model = FCDVAE(
    model_config=model_config,
    encoder=Encoder_Conv_FCDVAE_CIFAR(model_config),
    decoder=Decoder_Conv_AE_CIFAR(model_config)
  )


  training_config = BaseTrainerConfig(
    output_dir = str(absolute_path / 'results' / folder_name),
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

  pipeline(train_data=train_data, eval_data=eval_data, callbacks=callbacks)

def main():
  train_data, eval_data = getDataset("./data/CIFAR10")
  
  latent_dims = [1,2,3,4,5,6,7,8,16,32,64]
  rec_loss = ["mse"]
  gaus_approxs = ["lcd", "fib"]
  num_gauss_ps = [1,2,3,4,5,6,7,8,9,10]
  models = len(latent_dims) * len(rec_loss) * len(gaus_approxs) * len(num_gauss_ps)
  i = 1
  for ld in latent_dims:
    for ga in gaus_approxs:
      for ngp in num_gauss_ps:
        if(ga != "fib" or ld <= 6):
          print(f"train model: fcdvae_{ld}_{rec_loss[0]}_{ga}_{ngp}  | ({i}/{models})")
          try:
              fcdvaeModels(
                train_data=train_data, 
                eval_data=eval_data, 
                latent_dim=ld, 
                rec_loss=rec_loss[0], 
                gauss_app= ga, 
                num_gauss_p=ngp,
                folder_name=f"fcdvae_{ld}_{rec_loss[0]}_{ga}_{ngp}"
              )
          except Exception as e:
              print(f"Operation failed: {e}")
        i = i+1

if __name__ == "__main__":
  main()