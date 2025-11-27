<h2 align="center">
  <b>SceneFoundry: Generating Interactive Infinite 3D Worlds</b>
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

## 👋🏻 Acknowledgements

The code of this project is adapted from [ATISS](https://github.com/nv-tlabs/ATISS), [DiffuScene](https://github.com/tangjiapeng/DiffuScene), and [PhyScene](https://github.com/PhyScene/PhyScene), we sincerely thank the authors for open-sourcing their awesome projects.
