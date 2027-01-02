from __future__ import annotations

import gc
import json
import os
from pathlib import Path
from random import shuffle
from typing import List, Tuple

import numpy as np
# from mvae.datasets.vector_to_torch import train_loader
import torch
import torchvision.utils as vutils
from torch.utils.data import DataLoader
from torchvision import datasets, transforms
import mlflow
from pytorch_fid.fid_score import compute_statistics_of_path
from pytorch_fid.inception import InceptionV3
from scipy import linalg

from pythae.models import DVAE, FCDVAE, VAE, DVAEConfig, FCDVAEConfig, VAEConfig
from pythae.trainers.trainer_utils import set_seed
from sklearn import mixture
from pythae.models import AutoModel
from pythae.samplers import GaussianMixtureSampler, GaussianMixtureSamplerConfig


# Feature dimension of the Inception-v3 pool3 layer used for FID (pytorch_fid default).
FID_DIMS = 2048
FID_BATCH_SIZE = 50


def get_project_root() -> Path:
    return Path(__file__).resolve().parents[1]


def find_mnist_model_dirs(mnist_models_root: Path) -> List[Path]:
    """Find all MNIST model directories."""

    model_dirs: List[Path] = []
    for p in mnist_models_root.glob("*vae_*_mse*"):
        if p.is_dir():
          for f in p.iterdir():
           if f.is_dir()  and (f / "final_model" / "model.pt").is_file():
            model_dirs.append(f / "final_model")

    return model_dirs


def load_model_from_dir(model_dir: Path) -> DVAE:
    """Load a FCDVAE, DVAE or VAE instance from a "final_model" directory."""
    trained_model = AutoModel.load_from_folder(model_dir)
    trained_model.eval()
    
    return trained_model


def prepare_mnist_data(project_root: Path):
    mnist_trainset = datasets.MNIST(root='../../data', train=True, download=True, transform=None)
    mnist_evalset = datasets.MNIST(root='../../data', train=False, download=True, transform=None)
  
    train_dataset = mnist_trainset.data.reshape(-1, 1, 28, 28) / 255.
    eval_dataset = mnist_evalset.data.reshape(-1, 1, 28, 28) / 255.
    
    return train_dataset, eval_dataset

def evaluate_model(model_dir: Path, eval_gt_dir, num_gt, eval_dataset, train_dataset, device, inception) -> None:
    """Evaluate one DVAE MNIST model and log metrics to mlflow."""

    trained_model = load_model_from_dir(model_dir)
    trained_model.to(device)
    
    # Prepare data & directories
    recon_img_dir = model_dir / "recon_img"
    sampled_img_dir = model_dir / "sampled_img"
    interp_img_dir = model_dir / "interp_img"
    Path(recon_img_dir).mkdir(exist_ok=True)
    Path(sampled_img_dir).mkdir(exist_ok=True)
    Path(interp_img_dir).mkdir(exist_ok=True)


    metrics = {}

    gmm_sampler_config = GaussianMixtureSamplerConfig(n_components=10)

    # create gmm sampler
    gmm_sampler = GaussianMixtureSampler(
        sampler_config=gmm_sampler_config,
        model=trained_model
    )

    # fit the sampler
    gmm_sampler.fit(train_dataset)

    sampled_images = gmm_sampler.sample(num_samples=num_gt)
    save_images(sampled_images, sampled_img_dir)
    del sampled_images

    # Reconstruct batch-wise: iterating directly over the eval tensor yields single
    # unbatched images of shape [C x H x W], but the model expects [B x C x H x W].
    reconstructed_images = []
    eval_loader = DataLoader(eval_dataset, batch_size=64, shuffle=False)
    with torch.no_grad():
        for batch in eval_loader:
            reconstructed_batch = trained_model.reconstruct(batch.to(device)).detach().cpu()
            reconstructed_images.append(reconstructed_batch)
    reconstructed_images = torch.cat(reconstructed_images, dim=0)

    save_images(reconstructed_images, recon_img_dir)
    del reconstructed_images

    interp_images = []
    granularity = 3
    interp_batch_size = 256
    pairs = torch.randint(len(eval_dataset), (num_gt, 2))
    with torch.no_grad():
        for start in range(0, num_gt, interp_batch_size):
            pair_batch = pairs[start : start + interp_batch_size]
            first = eval_dataset[pair_batch[:, 0]].to(device)
            second = eval_dataset[pair_batch[:, 1]].to(device)
            # interpolate returns [B x granularity x C x H x W]: keep the middle step
            interp_batch = trained_model.interpolate(first, second, granularity)[:, granularity // 2]
            for img in interp_batch.detach().cpu():
                interp_images.append(img)

    save_images(interp_images, interp_img_dir)
    del interp_images

    # save recon images and compute fid
    recon_fid = compute_fid_on_datasets(recon_img_dir, eval_gt_dir, inception, device)
    # metrics.update({"recon_fid": recon_fid})

    # save random samples and compute fid
    sample_fid = compute_fid_on_datasets(sampled_img_dir, eval_gt_dir, inception, device)
    # metrics.update({"sample_fid": sample_fid})

    interp_fid = compute_fid_on_datasets(interp_img_dir, eval_gt_dir, inception, device)
    # metrics.update({"interp_fid": interp_fid})

    print(f"FID: Reconstruction ({recon_fid}) / Random sample ({sample_fid}) / Interpolation ({interp_fid}) ")

    run_name = f"metrics_{model_dir.parent.name}"
    with mlflow.start_run(run_name=run_name):
        mlflow.log_param("model_dir", str(model_dir))
        mlflow.log_param("latent_dim", trained_model.model_config.latent_dim)
        mlflow.log_param("num_images", num_gt)

        mlflow.log_metric("Recon FID", recon_fid)
        mlflow.log_metric("Sample FID", sample_fid)
        mlflow.log_metric("Interpolated FID", interp_fid)

    # Drop the model and release the cached GPU memory before the next model is loaded.
    del trained_model, gmm_sampler
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()


def build_fid_inception(device: torch.device) -> InceptionV3:
    """Build the Inception-v3 feature extractor used for every FID computation.

    Instantiating ``InceptionV3`` loads (and, on the very first run, downloads) the
    pretrained weights, so it is created once in ``main()`` and reused for all
    generated image folders and all models instead of being rebuilt for every FID.
    """
    inception = InceptionV3([InceptionV3.BLOCK_INDEX_BY_DIM[FID_DIMS]]).to(device)
    inception.eval()
    return inception


def compute_fid_on_datasets(path1: Path, path2: Path, inception: InceptionV3, device: torch.device) -> float:
    """
    Computes FID metric between two datasets in path1 and path2.
    """
    size1 = len([n for n in os.listdir(path1) if os.path.isfile(os.path.join(path1, n))])
    size2 = len([n for n in os.listdir(path2) if os.path.isfile(os.path.join(path2, n))])
    assert (
        size1 == size2
    ), f"The sizes of FID computation datasets do not match: {size1} =/= {size2}"

    device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")
    dims = 2048
    inception = InceptionV3([InceptionV3.BLOCK_INDEX_BY_DIM[dims]]).to(device)

    # pytorch_fid expects string paths (it calls path.endswith('.npz'))
    m1, s1 = compute_statistics_of_path(str(path1), inception, FID_BATCH_SIZE, FID_DIMS, device)
    m2, s2 = compute_statistics_of_path(str(path2), inception, FID_BATCH_SIZE, FID_DIMS, device)
    fid = float(calculate_frechet_distance(m1, s1, m2, s2))

    # Free the Inception net (it is re-created for every call) before the next FID.
    del inception
    if torch.cuda.is_available():
        torch.cuda.empty_cache()

    return fid


def calculate_frechet_distance(mu1, sigma1, mu2, sigma2, eps: float = 1e-6) -> float:
    """
    Frechet distance between N(mu1, sigma1) and N(mu2, sigma2):
        d^2 = ||mu1 - mu2||^2 + Tr(sigma1 + sigma2 - 2*sqrt(sigma1*sigma2)).

    Same computation as pytorch_fid.fid_score.calculate_frechet_distance, but
    without the `disp` argument of scipy.linalg.sqrtm, which newer SciPy
    versions no longer accept.
    """
    mu1 = np.atleast_1d(mu1)
    mu2 = np.atleast_1d(mu2)
    sigma1 = np.atleast_2d(sigma1)
    sigma2 = np.atleast_2d(sigma2)

    assert mu1.shape == mu2.shape, "Mean vectors have different lengths"
    assert sigma1.shape == sigma2.shape, "Covariances have different dimensions"

    diff = mu1 - mu2

    # Product might be almost singular
    covmean = linalg.sqrtm(sigma1.dot(sigma2))
    if not np.isfinite(covmean).all():
        print(f"fid calculation produces singular product; adding {eps} to diagonal of cov estimates")
        offset = np.eye(sigma1.shape[0]) * eps
        covmean = linalg.sqrtm((sigma1 + offset).dot(sigma2 + offset))

    # Numerical error might give slight imaginary component
    if np.iscomplexobj(covmean):
        if not np.allclose(np.diagonal(covmean).imag, 0, atol=1e-3):
            m = np.max(np.abs(covmean.imag))
            raise ValueError(f"Imaginary component {m}")
        covmean = covmean.real

    return diff.dot(diff) + np.trace(sigma1) + np.trace(sigma2) - 2 * np.trace(covmean)

def save_images(images, dir, max_images: int | None = None) -> int:
    dir.mkdir(parents=True, exist_ok=True)

    count = 0

    for img in images:
        if max_images is not None and count >= max_images:
            break

        out_path = dir / f"img_{count}.png"
        vutils.save_image(img, os.path.join(dir,f"img_{count}.png"), normalize=True)
        count += 1

    return count

def setup_mlflow(mlflow_db_path: Path, experiment_name: str = "MNIST-FID") -> None:
    mlflow.set_tracking_uri(f"sqlite:///{mlflow_db_path}")
    mlflow.set_experiment(experiment_name)

def main() -> None:
    set_seed(8)

    project_root = get_project_root()
    mnist_models_root = project_root / "mnist_models/results"

    model_dirs = find_mnist_model_dirs(mnist_models_root)
    if not model_dirs:
        print("No *_model_mnist_* model directories with final_model/model.pt found.")
        return

    print("Found model directories:")
    for d in model_dirs:
        print(" -", d)

    mlflow_db_path = project_root / "results/mlflow.db"
    setup_mlflow(mlflow_db_path)

    train_dataset, eval_dataset = prepare_mnist_data(project_root / "mnist_models")
    eval_gt_dir = project_root / "mnist_models/eval_gt"
    print(eval_dataset.size())
    # max_images = None
    # num_gt = save_images(eval_dataset, eval_gt_dir, max_images=max_images)
    # print(num_gt)
    num_gt = 10000
    device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")
    inception = build_fid_inception(device)

    for model_dir in model_dirs:
        print(f"\nEvaluating model in: {model_dir}")
        # try:
        evaluate_model(model_dir, eval_gt_dir, num_gt, eval_dataset, train_dataset, device, inception)
        # except Exception as e:
        #     print(f"[ERROR] Evaluation failed for {model_dir}: {e}")


if __name__ == "__main__":
    main()
