<h2 align="center">
  <b>SceneFoundry: Generating Interactive Infinite 3D Worlds</b>
</h2>

[**Paper**](https://arxiv.org/pdf/2601.05810) | [**arXiv**](https://arxiv.org/abs/2601.05810) | [**Video**](#) | [**Project Page**](https://anc891203.github.io/SceneFoundry-Demo/)

<h2 align="center">
  <div style="text-align: center">
  <img src="image/teaser.png"  />
  </div>
</h2>

## ⚙️ Installation & Dependencies

Check [INSTALL.md](INSTALL.md) for installation details.

## 🛒 Prepare Data

You can refer to [DATA.md](DATA.md) to download the original datasets and preprocess the data.

## 🚀 Diffusion Model for Scene Synthesis

<!-- ####  Training
```
sh run/train_livingroom.sh exp_dir
# for example:
# sh run/train_livingroom.sh outputs/livingroom
``` -->

#### Pretrained Weight

Release soon.

#### Evaluation

1. Generate scenes (save as json file) and test CKL & physical metrics.

```
sh run/test_livingroom.sh exp_dir
```

There are three constraints could be set in the shell file.

2. Test SCA, KID, and FID

```
# SCA
python synthetic_vs_real_classifier.py --path_to_real_renderings data/preprocessed_data/LivingRoom/ --path_to_synthesized_renderings your/generated/image/folder
# KID and FID
python compute_fid_scores.py --path_to_real_renderings data/preprocessed_data/LivingRoom/ --path_to_synthesized_renderings your/generated/image/folder
```

## 📂 Repository Structure

```
.
├── ChamferDistancePytorch                    # PyTorch extension for Chamfer Distance calculation
├── configs
│   ├── autoencoder.yamlsettings for the Autoencoder
│   ├── default.yaml
│   ├── obj_autoencoder
│   │   ├── bed_living_diningrooms_lat32.yaml # Settings for specific room types (Latent size 32)
│   │   └── bed_living_diningrooms.yaml       # General settings
│   ├── optimizer
│   │   └── collision.yaml                    # Parameters for collision avoidance
│   ├── pickle_data.yaml
│   ├── preprocess_data.yaml
│   ├── task                                  # Scene generation configurations per room type
│   │   ├── scene_bedroom.yaml
│   │   ├── scene_diningroom.yaml
│   │   └── scene_livingroom.yaml
│   └── visualizer                            # Visualization settings
│       └── topdown.yaml
├── DATA.md
├── datasets                                  # Dataset classes and loaders
│   ├── base.py                               # Base dataset class
│   ├── common.py
│   ├── gapartnet_dataset.py                  # Dataloader for GAPartNet (Articulated objects)
│   ├── __init__.py
│   ├── preprocess_articulated_objects        # Scripts for handling articulated parts
│   │   ├── add_cover.py                      # Script to add covers/surfaces
│   │   ├── check_miss_file.py                # Utility to check for missing files
│   │   ├── extrac_files.py                   # File extraction utility
│   │   ├── extract_doors.py                  # Extracts geometry for doors/drawers
│   │   ├── get_good_idx.py                   # Filters valid object indices
│   │   └── texture_0.jpg                     # Default texture placeholder
│   ├── retrieve_by_latent.py                 # Retrieval logic based on latent codes
│   ├── splits_builder.py                     # Script to build Train/Val/Test splits
│   ├── threed_front_dataset.py               # Dataloader for 3D-FRONT (Scene data)
│   ├── threed_front.py                       # 3D-FRONT data structures
│   ├── threed_front_scene.py                 # Logic for handling individual scenes
│   ├── threed_future_dataset.py              # Dataloader for 3D-FUTURE (Furniture models)
│   ├── utils_io.py
│   ├── utils.py
│   └── utils_text.py
├── debug
├── image
│   └── teaser.png
├── INSTALL.md
├── models                                    # Neural networks and loss functions
│   ├── base.py                               # Base model class
│   ├── loss                                  # Loss function definitions
│   │   ├── box_intersection_2d.py            # 2D Bounding Box intersection calculation
│   │   ├── cuda_op                           # CUDA operators
│   │   ├── min_enclosing_box.py              # Minimum enclosing box calculation
│   │   ├── oriented_iou_loss.py              # IoU loss for oriented bounding boxes
│   ├── models                                # Directory for trained model weights
│   │   └── model_134000                      # Pretrained model weights
│   ├── networks                              # Network architectures
│   │   ├── denoise_net.py                    # Denoising network
│   │   ├── diffusion_ddpm.py                 # DDPM base implementation
│   │   ├── diffusion_scene_layout_ddpm.py    # Scene layout processing
│   │   ├── feature_extractors.py
│   │   ├── foldingnet_autoencoder.py
│   │   ├── frozen_batchnorm.py
│   │   ├── __init__.py
│   │   └── loss.py                           # loss calculations
│   ├── optimizer                             # Post-generation optimization
│   │   ├── collision.py                      # Collision detection logic
│   │   ├── co.py
│   │   └── optimizer.py                      # Main optimizer script
│   └── stats_logger.py
├── README.md
├── requirements.txt
├── run
│   ├── objautoencoder.sh                     # Script to run object autoencoder
│   ├── pickle_3dfuture_dataset.sh            # Script to process 3D-FUTURE dataset
│   ├── pickle_pcd.sh                         # Script to process point clouds
│   ├── preprocess_data.sh                    # Main data preprocessing script
│   ├── test_bedroom.sh                       # Script to generate/test bedroom scenes
│   ├── test_livingroom.sh                    # Script to generate/test living room scenes
│   └── test_procthor_bbox.sh                 # Script to test ProcThor bounding boxes
├── scripts
│   ├── eval
│   │   ├── calc_ckl.py                       # Main Entry & Calculate Class KL Divergence
│   │   ├── compute_fid_scores.py
│   │   ├── __init__.py
│   │   ├── synthetic_vs_real_classifier.py   # Classifier for Real vs. Synthetic metric
│   │   ├── walkable_map_visual.py
│   │   └── walkable_metric.py
│   ├── generate
│   │   ├── generate_3dfront.py               # Main script for 3D-FRONT generation
│   │   ├── generate_bbox.py                  # Generate bounding boxes
│   │   ├── generate_objautoencoder.py        # Generate object latents
│   │   ├── generate_procthor.py              # Generate ProcThor scenes
│   │   └── visual_results.py
│   ├── __init__.py
│   └── preprocess
│       ├── pickle_gapartnet_pointcloud.py    # Pickle GAPartNet point clouds
│       ├── pickle_threed_future_dataset.py   # Pickle 3D-FUTURE dataset
│       ├── pickle_threed_future_pointcloud.py# Pickle 3D-FUTURE point clouds
│       ├── preprocess_data_prothor.py        # Preprocess ProcThor data
│       └── preprocess_data.py                # General data preprocessing
└── utils
    ├── __init__.py
    ├── io.py
    ├── open3d_vis_utils.py
    ├── overlap.py
    ├── plotly_utils.py
    ├── plot.py
    ├── registry.py
    ├── rot6d.py
    ├── smplx_utils.py
    ├── transformation.py
    ├── utils_preprocess.py
    ├── utils.py
    └── visualize.py
```

## 👋🏻 Acknowledgements

The code of this project is adapted from [ATISS](https://github.com/nv-tlabs/ATISS), [DiffuScene](https://github.com/tangjiapeng/DiffuScene), and [PhyScene](https://github.com/PhyScene/PhyScene), we sincerely thank the authors for open-sourcing their awesome projects.
