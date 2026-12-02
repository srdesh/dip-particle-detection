# Particle Detection and Size Analysis of Powder Materials Using Synthetic SEM Images

Description:
Scanning electron microscope (SEM) images of powder materials carry valuable information about particle size, shape and distribution, but measuring thousands
of particles by hand is slow and subjective. This project investigates how effectively classical digital image processing can segment powder particles from the background.

A five-stage pipeline was implemented in Python with OpenCV: grayscale conversion and median filtering, Otsu and adaptive thresholding, morphological processing, connected component detection, and the extraction of four features per particle (area, perimeter, diameter and
circularity). 2,048 powder images with 8 particle size distributions, each has 256 images size of 512x512 pixels, used for this project from DeCost and Holm synthetic SEM dataset.

Created by:
Salman Rahman Desh

Course:
GACS-7205 Digital Image Processing, 
University of Winnipeg, MB, Canada

Research question:
How effectively can digital image processing techniques segment
powder particles from the background in synthetic SEM images?

![Project Screenshot](results/figures/architecture.png)

---

### Software and dependency requirements

Project was built and tested with following version of tools and environments.

**Programming language**
- Python 3.11.9

**Python libraries**
- opencv-python 5.1.0 (grayscale, median filter, Otsu and adaptive threshold, morphology, connected components)
- numpy 2.4.6 (array and pixel calculations)
- pandas 3.1.1 (results tables and CSV files)
- scipy 1.17.1 (associated with bumpy)
- matplotlib 3.11.2 (figures and plots)
- scikit-image 0.26.0 (segmentation, analysis)
- tqdm 4.70.1 (terminal progress bar for batch runs)
- pytest 9.2.0 (unit tests)

**Notebook environment**
- Jupyter 1.1.1
- Jupyter Notebook 7.6.5
- JupyterLab 4.6.6
- IPython 9.19.1
- ipykernel 7.4.0

**Applications and tools**
- Visual Studio Code 1.148.0
- Git 2.56.1
- Git LFS 3.8.1
- macOS 26.3 (Apple Silicon)

---

### Download the project ⬇️

Some result files are stored with **Git LFS** (Large File Storage) because they are large
(for example `results/tables/ground_truth_particles.csv.gz`, about 98 MB).
Install Git LFS before cloning, otherwise those files arrive as small placeholder text files.

1. Install Git LFS:
   - macOS: `brew install git-lfs`
   - Windows: included with [Git for Windows](https://git-scm.com/download/win)
   - Linux: `sudo apt install git-lfs`

2. Turn it on (once per computer):

```bash
git lfs install
```

3. Clone the repository (LFS files download automatically):

```bash
git clone https://github.com/srdesh/dip-particle-detection.git
```

```bash
cd dip-particle-detection
```

4. Run this inside the project folder to download the real large files, otherwise arrive as small placeholder text files:

```bash
git lfs pull
```

---

### Installation & Environment Setup (bash command) 🛠️

1. Create python environment:

```bash
python3 -m venv .venv
```

2. Activate python environment:

```bash
source .venv/bin/activate
```

3. Install all the applications listed in requirements text file:

```
pip install -r requirements.txt
```

---

### Datasource

For this project I'm using "A large dataset of synthetic SEM images of powder materials and their ground truth 3D structures"
Link: https://data.mendeley.com/datasets/tj4syyj9mr/1

This dataset already included in git repository. Which can be found over here: `application/dataset/`

---

### Running (main program) 🚀

1. Run in terminal for comparing, batch, and report generating:
 
```bash
python main.py all
```

2. Run in terminal to get each stage, analysis, and results:

```bash
jupyter notebook analysis.ipynb
```

![Project Screenshot](results/figures/demo/a001_pipeline.png)
![Project Screenshot](results/figures/size_distributions.png)


**Other Runs (testing purpose)**

- Run `python main.py demo --image a001`
Runs the pipeline on one image and saves step-by-step figures, a histogram and a feature CSV.

- Run `python main.py compare --per-class 4`
Runs all 24 method combinations (2 filters × 2 thresholds × 3 morphology × 2 connectivities) and saves the best one to `results/best_config.json`

- Run `python main.py batch`
Runs the chosen configuration on all 2,048 images.

---

### Repository Structure (for file exploration)


#### Dataset

Get the dataset			`application/dataset/`


#### Methodology Directories

Image processing              	`sem_particles/preprocessing.py`

Segmentation	 		`sem_particles/segmentation.py`

Morphological processing	`sem_particles/morphology.p`

Particle detection		`sem_particles/detection.py`

Feature extraction & analysis	`sem_particles/features.py`

Evaluation 			`sem_particles/evaluation.py` & `ground_truth.py`

All parameters are in		`sem_particles/config.py`


#### Results Directories

All the results				`results` (folder)

Chosen by compare		        `results/best_config.json`

Config used for the batch run	   	`results/batch_config.json`

All the csv file metrics	       	`results/tables/`

All generated figures or images  	`results/figures/`


