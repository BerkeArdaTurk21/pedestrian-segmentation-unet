# Data

The Penn-Fudan Pedestrian dataset is not stored in this repository. The notebook downloads it from the official page:
https://www.cis.upenn.edu/~jshi/ped_html/PennFudanPed.zip (53.7 MB, 170 images).

- `PNGImages/<name>.png` — street images (96 from around the University of Pennsylvania, 74 from around Fudan University)
- `PedMasks/<name>_mask.png` — instance masks: 0 = background, 1…N = one ID per pedestrian
- 423 pedestrian instances in the masks: 345 from the original labelling plus 78 small or occluded pedestrians listed in `added-object-list.txt`

`split.csv` lists the image-level train / validation / test assignment (seed 42) used for training and evaluation.
