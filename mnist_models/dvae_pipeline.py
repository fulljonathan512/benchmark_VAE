import logging
import pathlib
from pathlib import Path

import mlflow
import numpy as np
from pythae.models import DVAE, DVAEConfig
from pythae.pipelines import TrainingPipeline
from pythae.trainers import BaseTrainerConfig
from pythae.trainers.training_callbacks import MLFlowCallback
from torchvision import datasets, transforms

logger = logging.getLogger(__name__)

# NOTE: the former `logging.disable(logging.CRITICAL)` line was removed. That
# call mutes EVERY logger in the whole process (trainer, metric printer,
# mlflow, ...) and is what made INFO logs disappear (process-wide disable).
# Configure the ROOT logger instead so child loggers propagate to the console.
# logging.disable(logging.NOTSET) simply guarantees no global mute is active.
logging.disable(logging.NOTSET)

if not logging.root.handlers:
    logging.basicConfig(
        level=logging.INFO,
        format="%(message)s",
        datefmt="%H:%M:%S",
    )

absolute_path = Path(__file__).resolve().parent

def dvaeModels(train_data, eval_data, latent_dim, rec_loss, gauss_app, num_gauss_p, folder_name):
  model_config = DVAEConfig(
    input_dim=(1, 28, 28),
    latent_dim=latent_dim,
    reconstruction_loss=rec_loss,
    gaussian_approximation= gauss_app,
    number_gaussian_points=num_gauss_p
  )

  model = DVAE(
    model_config=model_config
  )

  # Load trainer config from JSON next to this script (works both locally and in Docker)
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

def getDataset(folderpath):  
  # Ensure the dataset directory exists inside the container / project before saving
  dataset_dir = Path(f"{absolute_path}/data")
  
  if not dataset_dir.exists():
    dataset_dir.mkdir(parents=True, exist_ok=True)

  train_set = datasets.MNIST(
    root=dataset_dir,
    train=True,
    download=True,
    transform=transforms.ToTensor()
  )
  train_data = train_set.data.unsqueeze(1).float() / 255.0
  

  eval_set = datasets.MNIST(
    root=dataset_dir,
    train=False,
    download=True,
    transform=transforms.ToTensor()
  )
  eval_data = eval_set.data.unsqueeze(1).float() / 255.0
  
  return train_data, eval_data
  
def main():
  train_data, eval_data = getDataset("data/MNIST")
  
  latent_dims = [2,3,4,5,6,7,8,16,32,64,128,256]
  rec_loss = ["mse"]
  gaus_approxs = ["fib", "lcd"]
  num_gauss_ps = [1,2,3,4,5,6,7,8,9,10]
  models = len(latent_dims) * len(rec_loss) * len(gaus_approxs) * len(num_gauss_ps)
  i = 1
  for ld in latent_dims:
    for ga in gaus_approxs:
      for ngp in num_gauss_ps:
        if(ga != "fib" or ld <= 6):
          print(f"train model: dvae_mnist_{ld}_{rec_loss[0]}_{ga}_{ngp}  | ({i}/{models})")
          try:
              dvaeModels(
                train_data=train_data, 
                eval_data=eval_data, 
                latent_dim=ld, 
                rec_loss=rec_loss[0], 
                gauss_app= ga, 
                num_gauss_p=ngp,
                folder_name=f"dvae_model_mnist_{ld}_{rec_loss[0]}_{ga}_{ngp}"
              )
          except Exception as e:
              print(f"Operation failed: {e}")
        i = i+1

if __name__ == "__main__":
  main()