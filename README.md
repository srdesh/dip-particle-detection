Particle Detection and Size Analysis of Powder Materials Using Synthetic SEM Images

Created by:
Salman Rahman Desh (3200370)

Course:
GACS-7205 Digital Image Processing

Research question:
How effectively can digital image processing techniques segment
powder particles from the background in synthetic SEM images?

Dataset:
A large dataset of synthetic SEM images of powder materials and their ground truth 3D structures
Link: https://data.mendeley.com/datasets/tj4syyj9mr/1?utm_source=chatgpt.com

##########################

Step-1: Setup (bash command)

=> cd application
=> python3 -m venv .venv
=> source .venv/bin/activate
=> pip install -r requirements.txt

Dataset directory "application/dataset/"



###########################

2. Running

=> Run "jupyter notebook notebooks/analysis.ipynb"
To get each stage, analysis, and results.

=> Run "python main.py demo --image a001"
Runs the pipeline on one image and saves step-by-step figures, a histogram and a feature CSV.

=> Run "python main.py compare --per-class 4"
Runs all 24 method combinations (2 filters × 2 thresholds × 3 morphology × 2 connectivities) and saves the best one to "results/best_config.json"

=> Run "python main.py batch"
Runs the chosen configuration on all 2,048 images.

=> Run "python main.py batch --per-class 16"
Quicker batch run on 16 images per class.


=> Run "python main.py all"
For comparing, batch, and report generating.


############################

3. Methodology Directories

Image processing		"sem_particles/preprocessing.py"

Segmentation	 		"sem_particles/segmentation.py"

Morphological processing	"sem_particles/morphology.p"

Particle detection		"sem_particles/detection.py"

Feature extraction & analysis	"sem_particles/features.py"

Evaluation 			"sem_particles/evaluation.py" & "ground_truth.py"

All parameters are in		"sem_particles/config.py"

###########################

4. Results Directories

All the results			 "results" (folder)

Chosen by compare		 "results/best_config.json"

Config used for the batch run	 "results/batch_config.json"

All the csv file metrics	 "results/tables/"

All generated figures or images	 "results/figures/"


