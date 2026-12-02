# Particle Detection and Size Analysis of Powder Materials Using Synthetic SEM Images

Created by:
Salman Rahman Desh

Course:
GACS-7205 Digital Image Processing, 
University of Winnipeg, MB, Canada

Research question:
How effectively can digital image processing techniques segment
powder particles from the background in synthetic SEM images?

Dataset:
A large dataset of synthetic SEM images of powder materials and their ground truth 3D structures
Link: https://data.mendeley.com/datasets/tj4syyj9mr/1?utm_source=chatgpt.com

![Project Screenshot](results/figures/demo/a001_pipeline.png)

---

### Requirement or Technologies Used
- opencv-python >= 4.8 (threshold, filter)
- numpy >= 1.24 (calculation)
- pandas >= 2.0 (csv table)
- matplotlib >= 3.8 (visualization)
- scipy >= 1.10 (calculation work with numpy)
- scikit-image >= 0.21 (segmentation, analysis)
- tqdm >= 4.65 (terminal progress bar)
- jupyter (run snippet code)
- pytest (small unit test)

---

### Setup (bash command)

```bash
cd application
```

```bash
python3 -m venv .venv
```

```bash
source .venv/bin/activate
```

```
pip install -r requirements.txt
```

Dataset directory is "application/dataset/"


---

### Running

- Run `jupyter notebook notebooks/analysis.ipynb`
To get each stage, analysis, and results.

- Run `python main.py demo --image a001`
Runs the pipeline on one image and saves step-by-step figures, a histogram and a feature CSV.

- Run `python main.py compare --per-class 4`
Runs all 24 method combinations (2 filters × 2 thresholds × 3 morphology × 2 connectivities) and saves the best one to `results/best_config.json`
- Run `python main.py batch`
Runs the chosen configuration on all 2,048 images.

- Run `python main.py batch --per-class 16`
Quicker batch run on 16 images per class.


- Run `python main.py all`
For comparing, batch, and report generating.

---

### Methodology Directories

Image processing              	`sem_particles/preprocessing.py`

Segmentation	 		`sem_particles/segmentation.py`

Morphological processing	`sem_particles/morphology.p`

Particle detection		`sem_particles/detection.py`

Feature extraction & analysis	`sem_particles/features.py`

Evaluation 			`sem_particles/evaluation.py` & `ground_truth.py`

All parameters are in		`sem_particles/config.py`

---

### Results Directories

All the results				`results` (folder)

Chosen by compare		        `results/best_config.json`

Config used for the batch run	   	`results/batch_config.json`

All the csv file metrics	       	`results/tables/`

All generated figures or images  	`results/figures/`


