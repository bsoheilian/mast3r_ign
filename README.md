# MAST3R: IGN's fork
This fork is done to test the [MAST3R](https://github.com/naver/mast3r) functionalities for street-level image localization using orthophotos or oriented aerial images as reference.


| Oriented Street-level image | Georeferenced ortho-image  |
|---------|---------|
| <img src="./ign_samples/rgb_sample.jpg" width="300" height="200" alt="alt text"> | <img src="./ign_samples/qgis_ortho.png" width="300" height="200" alt="alt text"> |
| *Image & pose (R,T)* | *Ortho-view in QGis* | 

## Installation
```bash
git clone --recursive https://github.com/bsoheilian/mast3r_ign
cd mast3r_ign/docker #only CUDA-based docker is handled for now

#build CUDA docker image
./docker_build

#run docker
./docker_run
```

### CUDA Docker on a local machine or over SSH

Install Docker Compose and NVIDIA Container Toolkit on the machine running Docker,
and install a compatible NVIDIA driver. Initialize the `dust3r` submodule before
building (`git submodule update --init --recursive`). The checkout and `dchan`
are mounted into the container; `dchan` defaults to the sibling `../dchan`.

Optionally copy `docker/docker.local.sh.example` to `docker/docker.local.sh` and
adjust it separately on each machine. The file is ignored by Git and is sourced
as shell code, so only use trusted configuration. It can set the `dchan` and data
paths, GPU, CUDA architecture and proxy.
Shell environment variables are also supported; settings in the file take
precedence. Configured directories must exist:

| Host setting | Container path | Purpose |
|---|---|---|
| `HOST_DCHAN_ROOT` | `/dchan` | dchan source; defaults to the sibling `../dchan` |
| `HOST_OUTPUT_DATA_ROOT` | `/mnt/store_dai` | Results (read-write) |
| `HOST_INPUT_STEREOPOLIS_DATA_ROOT` | `/mnt/store_opolis` | Stereopolis input (read-only) |
| `HOST_REFERENCE_DATA_ROOT` | `/mnt/store_ref` | Aerial reference data (read-only) |

The data settings are optional; set them on each machine to make those
directories available. The dchan mount is read-write, subject to host permissions.
For compatibility, the old optional `HOST_DATA_ROOT` still mounts
at `/mast3r_ign/data`, hiding the checkout's `data` directory inside the
container. PyElas, FLAIR and the entire host `/mnt` are not mounted.
Update existing commands that use `/output_data` or `/input_stereopolis_data`
to use the new paths. Restart the container after changing mounts.

`GPU_ID` selects one GPU by index or UUID, defaulting to `0`; `GPU_ID=all`
exposes all GPUs but does not parallelize the application. This is not an
exclusive GPU reservation. The build detects compute capability with
`nvidia-smi`; set `TORCH_CUDA_ARCH_LIST` explicitly if detection is unavailable
or a single image must support multiple architectures, e.g. `"7.5;12.0"`.
Changing it rebuilds PyTorch3D. Check that the base image's CUDA toolkit and
PyTorch support the selected architectures.

The launcher uses X11 authentication without changing `xhost` permissions.
Locally it uses the current `DISPLAY`; remotely, log in with `ssh -X` (or
`ssh -Y` if required by the application and server policy) and run it on the
server. X11 forwarding and `xauth` must be available on the server. With no
`DISPLAY` the container runs headlessly; use `DISPLAY= ./docker_run` to force
this. `/dev/dri` is passed through when available and a display is requested.

```bash
# Example: select GPU 1 for a headless server run
GPU_ID=1 DISPLAY= ./docker_run
```

These scripts assume the Docker daemon runs on the same machine as the script;
remote Docker contexts are not supported. Host networking is retained for SSH
X11 forwarding. Configure proxy variables in `docker.local.sh` if needed.

### Step-by-step: launch on the computing server

**1. Connect from your local machine.** Replace `USER@SERVER` with your SSH
login or configured SSH alias:

```bash
ssh USER@SERVER
```

For graphical windows, use `ssh -X USER@SERVER` instead. Your local machine
must have a running X server; the server must allow X11 forwarding and have
`xauth` installed. All remaining commands run **on the server**, not locally.

**2. Open the server checkout and check prerequisites.**

```bash
# Adjust this path if your checkout is elsewhere.
cd /home/BSoheilian/work/dev/mast3r_ign
git submodule update --init --recursive
docker compose version
docker info
nvidia-smi --query-gpu=index,name,compute_cap --format=csv
```

If Docker access or NVIDIA support is missing, ask the server administrator
to configure Docker, NVIDIA Container Toolkit and your access permissions.
Select a GPU according to the server's allocation policy; the launcher does
not reserve it exclusively.

**3. Configure this machine once.**

```bash
cd docker
# Do not overwrite an existing configuration.
test -f docker.local.sh || cp docker.local.sh.example docker.local.sh
nano docker.local.sh
```

Uncomment and adjust the settings you need. For example:

```bash
HOST_DCHAN_ROOT=/home/BSoheilian/work/dev/dchan
GPU_ID=0
# Set these to existing server directories:
HOST_OUTPUT_DATA_ROOT=/absolute/path/to/output
HOST_INPUT_STEREOPOLIS_DATA_ROOT=/absolute/path/to/stereopolis
HOST_REFERENCE_DATA_ROOT=/absolute/path/to/reference
```

Leave `TORCH_CUDA_ARCH_LIST` unset for automatic detection; Tesla T4 GPUs use
`7.5`. Configure proxy variables only if the server requires a proxy. Paths must
refer to files on the server. No data configuration is needed to open a shell.
Remove obsolete `HOST_PYELAS_ROOT`, `HOST_FLAIR_ROOT`, `DISPLAY_MODE`,
`ENABLE_DRI` and `MOUNT_HOST_MNT` settings from an existing configuration.

**4. Build the image.**

```bash
./docker_build
```

The first build downloads dependencies and compiles PyTorch3D, so it can take
some time. Rebuild after changing the GPU architecture or Dockerfile.
`docker_run` uses the built image without rebuilding it.

**5. Verify GPU access, then open the container shell.**

```bash
DISPLAY= ./docker_run -c 'nvidia-smi -L'
./docker_run
```

The container should see the selected GPU, and the shell starts in
`/mast3r_ign`. Host GPU 1, if selected, becomes device `cuda:0` inside a
single-GPU container. Type `exit` to stop and remove the container; files written
to mounted directories remain on the server.

**6. Run a command without opening an interactive shell.** For example:

```bash
DISPLAY= ./docker_run -c \
  'python -c "import torch; print(torch.cuda.get_device_name(0))"'
```

Run your application commands manually inside the container.
For long-running headless jobs, use an approved job scheduler or a persistent
terminal such as `tmux`; do not rely on an SSH session staying connected.

**7. Optional: check SSH X11 forwarding.** In an `ssh -X` session, from the
server's `docker` directory:

```bash
echo "$DISPLAY"
command -v xauth
./docker_run
```

`DISPLAY` should be populated, commonly with `localhost:10.0`. Do not replace it
with `:0` or run `xhost +`. The launcher copies the authentication cookie into
the container and removes the temporary file on exit. If `DISPLAY` is empty,
fix SSH forwarding first. Some applications require trusted forwarding
(`ssh -Y`); use it only when permitted and you trust the remote machine.
Forwarded X11 does not guarantee that every OpenGL application will work.

### Hugging Face access for SAM3

SAM3 requires access to the gated [facebook/sam3](https://huggingface.co/facebook/sam3)
model. In a browser, sign in to your Hugging Face account and request or confirm
access to the model. Create a personal token with read access; for a fine-grained
token, also grant access to gated repositories.

On the machine running Docker, open the container and log in **inside it**:

```bash
cd /home/BSoheilian/work/dev/mast3r_ign/docker  # adjust for your checkout
./docker_run
hf auth login
hf auth whoami
```

Paste the token when prompted; do not put it in a command, script, or chat.
Then run your program inside the container. Authentication is saved in the
mounted `mast3r_ign/.cache/huggingface` directory and persists across container
restarts. Treat this cache as private because it contains credentials.

If you still receive a 401 error, confirm that `hf auth whoami` reports the
account approved for SAM3 and that the token has permission to access the model.

## Checkpoint
Download the MAST3R model:
```bash
# to run from host before running docker (docker_run)
mkdir -p checkpoints/
wget https://download.europe.naverlabs.com/ComputerVision/MASt3R/MASt3R_ViTLarge_BaseDecoder_512_catmlpdpt_metric.pth -P checkpoints/
```

## Dependency
> ⚠️ **WARNING:** This package uses `oriented_image` from the [dchan](https://github.com/IGNF/dchan) repository. It is mounted when the Docker container runs. This needs to be refactored. For now, before running Docker (from the host), checkout the repository:

```bash
    # The dchan repository should be checked out and mounted to Docker here:
    # ../../dchan:/dchan #for dchan project
    cd mast3r_ign/..
    git clone --branch test/oriented_image https://github.com/IGNF/dchan.git
```


## Usage
There are two main functionalities. Both can be run from the docker container. The minimal data to run examples are included in ```mast3r_ign/ign_samples```

### ign_samples directory structure
```
ign_samples/
├── rgb_sample.jpg  #input rgb image
├── R.txt           # Rotation matrix (image2world)
├── T.txt           # 3D coordinates of camera center in world system
└── output/         # outputs will be written here
```

### Depth image inference from a single image
Mast3r inference is used to obtain a depth map from one single image:
```bash
# run the example for depth from single image
cd mast3r_ign
python oriented_image_to_ortho/depth_from_img.py
```
This will provide in ```./ign_samples/output```:
- `rgb_image.npy` - Resampled rgb image (max(H,W) = 512)
- `depth_map.png` - Depth value per pixel (max(H,W) = 512)
- `pose.txt`      - unused projection matrix (ignore it)
- `intrinsic.txt` - intrinsic matrix compatible with rgb_image.npy

<div align="center">
  <img src="./ign_samples/depth_fig.png" width="300" height="200" alt="alt text">
  
  *Provided depth map*
</div>

### 3D reconstruction and ortho-image generation
Depth map together with the estimated intrinsic parameters enable to project every pixel to 3D. Extrinsic parameters ```(R,T)``` are used to georeference the 3D points (cf. Fig. below). However the scale of depth is unknown. It can be obtained by measuring a known distance in 3D (width of a zebra-crossing for example). 

<div align="center">
  <img src="./ign_samples/3D_fig.png" width="300" height="200" alt="alt text">
  
  *Georeferences 3D points*
</div>

The PyTorch3D functionalities are used to generate an ortho-view on GPUs. 

The following command shows an example of how to generate an ortho-image from color images, a depth map, and extrinsic parameters:

```bash
cd mast3r_ign
python oriented_image_to_ortho/ortho_from_dept_and_ori.py
```
This will provide in ```./ign_samples/output```:
- `ortho.png` - colored ortho-image
- `ortho.vrt` - Georeferencing file

<div align="center">
  <img src="./ign_samples/qgis_ortho.png" width="300" height="200" alt="alt text">
  
  *Georeferenced ortho image of 5 cm GSD overlaid on aerial-based ortho-image in QGIS*
</div>

### Full pipeline from street-level image to ortho-image
The full pipeline can be run using the following command: 
```bash
cd mast3r_ign
# to run an example using the included data in the package
python run_ori_img_to_ortho.py --z_scale 2.5 --trans ./ign_samples/T.txt --rot ./ign_samples/R.txt
#to run on other examples use help
python run_ori_img_to_ortho.py --help
```
This pipeline creates a georeferenced ortho from: 
- rgb image
- rotation and translation in RGF93 system.
- GSD 
- z_scale to be estimated manually 

## Observations and comments
MAST3R inference provides depth maps and intrinsic parameters with a scale ambiguity, which is expected. Due to this ambiguity, the scale of reconstruction is unknown. The model appears to be very sensitive to the input RGB image pixel values. In other words, slight changes in pixel values—without any changes in image geometry (no deformation, no image size change)—can lead to completely different pairs of depth maps and intrinsic parameters. 

<table>
<!-- <tr>
<th style="width: 100%;">input rgb images and corfresponding histogram</th>
<th style="width: 95%;">Georeferenced ortho-image</th>
</tr> -->
<tr>
<td style="width: 5%;"><div style="transform: rotate(90deg); white-space: nowrap; transform-origin: center;">RGB image 1</div></td>
<td style="width: 95%;"><img src="./doc/img/rgb_sample.png" width="600"  alt="alt text"></td>
</tr>
<tr>
<td style="width: 5%;"><div style="transform: rotate(90deg); white-space: nowrap; transform-origin: center;">RGB image 2</div></td>
<td style="width: 95%;"><img src="./doc/img/rgb_sampled_dif.png" width="600" alt="alt text"></td>
</tr>
<tr>
<td style="width: 5%;"><em>samples</em></td>
<td style="width: 95%;"><em>Image and histograme</em></td>
</tr>
</table> 

One can observe that the two images above are very similar. From a geometric point of view, they can be perfectly overlaid without any changes. From a radiometric point of view, they are slightly different. In fact, before injecting the RGB image into the pipeline, it undergoes two resampling operations:
- Subsampling
- Distortion correction

In theory, these two operations can be performed in any order. Reordering would introduce small differences due to floating-point operation errors, leading to minor histogram differences. However, these small differences are sufficient to produce completely different pairs of intrinsics and depth maps, as shown below:

- The estimated focal length
- The estimated depth range

When using a pair of intrinsics and depth maps to project points in 3D, one can notice a significant change in the estimated scale factor. 

<table>
<tr>
<td style="width: 5%;"><div style="transform: rotate(90deg); white-space: nowrap; transform-origin: center;"></div>focal= 370, dept: (1.53,67.09)</td>
<td style="width: 95%;"><img src="./doc/img/depth_sample.png" width="600"  alt="alt text"></td>
</tr>
<tr>
<td style="width: 5%;"><div style="transform: rotate(90deg); white-space: nowrap; transform-origin: center;"></div>focal = 273, dept: (1.29,60.45) </div></td>
<td style="width: 95%;"><img src="./doc/img/depth_sampled_dif.png" width="600" alt="alt text"></td>
</tr>
<tr>
<td style="width: 5%;"><em>samples</em></td>
<td style="width: 95%;"><em>Image and histograme</em></td>
</tr>
</table> 


## Conclusions and perspectives
The provided pipeline enables the generation of ortho-views from street-level images. There are multiple possible usages:

### Refine the image georeferencing
If the initial georeferencing parameters are known ```(R,T)```, the current tools make it possible to compare the resulting ortho against the reference ortho-images in RGE. The problem to solve is an image alignment for which:
- ```(R,T)``` are to be refined
- Scale factor is to be resolved

### Generate reference data for learning new model adapted to aligning aerial-street level images 
Once the georeferencing of existing data is refined they can be used as reference data to learn another model like that of [AerialMegaDepth](https://github.com/kvuong2711/aerial-megadepth) to adapt the same structure/architecture of model to our problem namely: street-level image georeferencing. 

### Use refinement approach for georeferencing by relaxing the unknowns ```(R,T)```


 
 ## IGNAerialMegaDepth
 The base for training would be Mast3r training : 
 The nearest inspiration would be that of AerialMegaDepth: 
 ```
torchrun --nproc_per_node=4 train_aerial.py \
  --train_dataset "100_000 @ MegaDepthAerial(split='train', ROOT='/path/to/megadepth_aerial_processed', split_file='/path/to/data_splits/aerial_megadepth_train_part1.npz', resolution=224, aug_crop=16, transform=ColorJitter)" \
  --test_dataset "1_000 @ MegaDepthAerial(split='val', ROOT='/path/to/megadepth_aerial_processed', split_file='/path/to/data_splits/aerial_megadepth_train_part1.npz', resolution=224, seed=777)" \
  --lr 1e-5 \
  --batch_size 4 \
  --output_dir checkpoints/aerial_dust3r
 ```

 For that a class called ```MegaDepthAerial``` was created based on ```BaseStereoViewDataset``` this  is because AerialMegaDepth repo provides only the training pipeline for Duster based approach. That of Mast3r is not provided even if it is done in AerialMegaDepth. 

 As we plan mainly to train for feature head that is available in Mast3r and not in Duster, the way to go is:
 - to inspire from Aerial Mega depth how their dataloader (```class MegaDepthAerial```) is implemented but do it in ``` class MASt3RBaseStereoViewDataset ``` style as only this dataloader manage to generate the required 2D correspondances from images, oris and depth maps. @todo understand where those correspondances are coded: done they are codded as follows:

 ```
            views[0]['corres'] = corres1
            views[1]['corres'] = corres2
            views[0]['valid_corres'] = valid
            views[1]['valid_corres'] = valid
 ```

 I plan to creat somethingcalled ```IGNMegaDepth``` based on ```BaseStereoViewDataset``` and following the same process as ``` class MASt3RBaseStereoViewDataset ``` in what is concerning correspondance generation but without setting pp at the center of image. 

 In fact the way Mast3r set the pp to the center of image is only valid for pp that are near enough to the center but in ourcase it can be far away due to crops in aerial images. 

 The concept of data augmentation shall also be followed. 

 Also check if a dryrun is possible for running train. 

 A dataviewer that can be random (choossing randomly the sets ) and showing the pair in 3D together with eventually the correspondances can be very helpful. 

 for that inspire form the __main__ in megadepth_aerial.py file 

There are two ways to create ```IGNMegaDepth``` that is based on ```BaseStereoViewDataset```:  
- to implement only ```_get_views``` and let ```__getitem__(self, idx)``` of ```BaseStereoViewDataset``` to manage.
- to implement directly our own ```__getitem__(self, idx)``` like what ``` class MASt3RBaseStereoViewDataset ``` did.

### Architecture
Create dataloader in `mast3r_ign/misc_ign_data/ign_aerial_ground.py`
create ign_aerial_ground_train in `mast3r_ign/ign_aerial_ground_train.py`


